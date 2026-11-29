"""MuJoCo helpers: teleport / hinge-hold / weld-hold free bodies on the tool."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from hackathon.sim.scene import TOOL_SITE

_HINGE_STATE: dict[str, float] = {
    "swing_rad": 0.0,
    "swing_vel": 0.0,
    "max_abs_rad": 0.0,
    "last_tool_y": 0.0,
    "have_last": 0.0,
}


def apply_place_files(
    model: mujoco.MjModel, data: mujoco.MjData, scenario_name: str
) -> None:
    """Consume teleport.json once; re-apply hold.json every call while present."""
    from hackathon.service import run_directory

    root = run_directory()
    teleport = root / "place_teleport.json"
    hold = root / "place_hold.json"
    if teleport.is_file():
        try:
            payload = json.loads(teleport.read_text(encoding="utf-8"))
            _teleport(model, data, payload, scenario_name)
        finally:
            teleport.unlink(missing_ok=True)
    if not hold.is_file():
        return
    try:
        payload = json.loads(hold.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return
    mode = str(payload.get("mode", "weld"))
    if mode == "friction":
        # Friction mode relies on contacts only; do not kinematic-hold.
        return
    if mode == "hinge":
        _hinge_to_tool(model, data, payload, scenario_name, root)
    else:
        _weld_to_tool(model, data, payload, scenario_name)


def _body_joint(
    model: mujoco.MjModel, short: str, scenario_name: str
) -> tuple[int, int] | None:
    candidates = [f"{scenario_name}/{short}", short]
    for name in candidates:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            continue
        jnt_adr = int(model.body_jntadr[body_id])
        jnt_num = int(model.body_jntnum[body_id])
        if jnt_num < 1 or jnt_adr < 0:
            continue
        if int(model.jnt_type[jnt_adr]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        return body_id, int(model.jnt_qposadr[jnt_adr])
    return None


def _yaw_quat(yaw_degrees: float) -> np.ndarray:
    half = math.radians(yaw_degrees) / 2.0
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=float)


def _teleport(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    payload: dict,
    scenario_name: str,
) -> None:
    found = _body_joint(model, str(payload["body"]), scenario_name)
    if found is None:
        return
    _, qposadr = found
    pose = payload["pose"]
    data.qpos[qposadr : qposadr + 3] = [
        float(pose["x"]),
        float(pose["y"]),
        float(pose["z"]),
    ]
    data.qpos[qposadr + 3 : qposadr + 7] = _yaw_quat(float(pose.get("yaw", 0.0)))
    data.qvel[qposadr : qposadr + 6] = 0.0
    mujoco.mj_forward(model, data)


def _weld_to_tool(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    payload: dict,
    scenario_name: str,
) -> None:
    found = _body_joint(model, str(payload["body"]), scenario_name)
    if found is None:
        return
    body_id, qposadr = found
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TOOL_SITE)
    if site_id < 0:
        return
    tool_pos = np.array(data.site_xpos[site_id], dtype=float)
    tool_mat = np.array(data.site_xmat[site_id], dtype=float).reshape(3, 3)
    offset = payload["item_in_tool"]
    local = np.array(
        [float(offset["x"]), float(offset["y"]), float(offset["z"])], dtype=float
    )
    world_pos = tool_pos + tool_mat @ local
    yaw = math.radians(float(offset.get("yaw", 0.0)))
    cz, sz = math.cos(yaw), math.sin(yaw)
    yaw_m = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    item_mat = yaw_m @ tool_mat
    quat = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(quat, item_mat.ravel())
    data.qpos[qposadr : qposadr + 3] = world_pos
    data.qpos[qposadr + 3 : qposadr + 7] = quat
    dofadr = int(model.body_dofadr[body_id])
    data.qvel[dofadr : dofadr + 6] = 0.0
    mujoco.mj_forward(model, data)


def _hinge_to_tool(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    payload: dict,
    scenario_name: str,
    root: Path,
) -> None:
    """Pinch fixed to tool; utensil hangs tip-up with a damped hinge swing.

    Hinge axis ≈ jaw closing direction (tool +X). Damping ~0.002.
    """
    found = _body_joint(model, str(payload["body"]), scenario_name)
    if found is None:
        return
    body_id, qposadr = found
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TOOL_SITE)
    if site_id < 0:
        return
    tool_pos = np.array(data.site_xpos[site_id], dtype=float)
    tool_mat = np.array(data.site_xmat[site_id], dtype=float).reshape(3, 3)
    # Pinch point in the body frame (local +Z toward tip).
    pinch_local = np.array(
        [
            float(payload.get("pinch_local", {}).get("x", 0.0)),
            float(payload.get("pinch_local", {}).get("y", 0.0)),
            float(payload.get("pinch_local", {}).get("z", 0.0)),
        ],
        dtype=float,
    )
    damping = float(payload.get("damping", 0.002))
    dt = float(model.opt.timestep)

    # Swing from tool lateral motion; decay with the requested damping.
    tool_y = float(tool_pos[1])
    if _HINGE_STATE["have_last"] > 0.5:
        acc = (tool_y - _HINGE_STATE["last_tool_y"]) / max(dt, 1e-4)
        _HINGE_STATE["swing_vel"] += -0.15 * acc * dt
    _HINGE_STATE["last_tool_y"] = tool_y
    _HINGE_STATE["have_last"] = 1.0
    _HINGE_STATE["swing_vel"] *= max(0.0, 1.0 - damping * 80.0)
    _HINGE_STATE["swing_rad"] += _HINGE_STATE["swing_vel"] * dt
    _HINGE_STATE["swing_rad"] *= max(0.0, 1.0 - damping * 40.0)
    _HINGE_STATE["max_abs_rad"] = max(
        _HINGE_STATE["max_abs_rad"], abs(_HINGE_STATE["swing_rad"])
    )

    swing = _HINGE_STATE["swing_rad"]
    # Hang tip-up (body +Z = world +Z), then rotate about tool X (jaw close).
    axis = tool_mat[:, 0]
    axis = axis / max(1e-9, np.linalg.norm(axis))
    # Rodrigues
    c, s = math.cos(swing), math.sin(swing)
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=float,
    )
    R_swing = np.eye(3) + s * K + (1.0 - c) * (K @ K)
    # Body axes: Z up, then swing.
    body_mat = R_swing @ np.eye(3)
    # World position of origin so the pinch sits on the tool.
    world_pos = tool_pos - body_mat @ pinch_local
    quat = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(quat, body_mat.ravel())
    data.qpos[qposadr : qposadr + 3] = world_pos
    data.qpos[qposadr + 3 : qposadr + 7] = quat
    dofadr = int(model.body_dofadr[body_id])
    data.qvel[dofadr : dofadr + 6] = 0.0
    mujoco.mj_forward(model, data)

    swing_path = root / "place_swing.json"
    swing_path.write_text(
        json.dumps(
            {
                "angle_deg": math.degrees(_HINGE_STATE["swing_rad"]),
                "max_deg": math.degrees(_HINGE_STATE["max_abs_rad"]),
                "mode": "hinge",
            }
        )
        + "\n",
        encoding="utf-8",
    )


def reset_hinge_state() -> None:
    _HINGE_STATE["swing_rad"] = 0.0
    _HINGE_STATE["swing_vel"] = 0.0
    _HINGE_STATE["max_abs_rad"] = 0.0
    _HINGE_STATE["have_last"] = 0.0
