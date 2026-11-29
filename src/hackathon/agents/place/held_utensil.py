"""Held utensil setup: hinge (default) or friction, selected with --held."""

from __future__ import annotations

import asyncio
import json
import math

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ArmMode,
    GraspOrientation,
    NamedApproach,
)

from hackathon.agents.dish_shiny.dish_rack import EffortLimit, move, recover
from hackathon.agents.place.catalog import UtensilSpec, load_catalog
from hackathon.agents.place.config import REACH_MAX_METERS, REACH_MIN_METERS
from hackathon.agents.place.hold_apply import reset_hinge_state
from hackathon.agents.place.sim_hold import stop_hold, teleport_body
from hackathon.agents.place.types import HeldItem, PoseXYZY
from hackathon.service import run_directory

# Attach height: handle must clear the table once the utensil hangs.
STUB_TOOL_XY = (0.220, 0.100)
# Tip-up hang: handle ~13 cm below pinch — keep tool well above the table.
STUB_TOOL_Z = 0.220


def pinch_local_z(spec: UtensilSpec) -> float:
    """Body-frame +Z of the pinch (origin at geometric centre, +Z toward tip)."""
    return spec.total_length_m / 2.0 - spec.pinch_from_tip_m


def item_in_tool_for_hang(spec: UtensilSpec) -> PoseXYZY:
    """Item origin in tool frame when tip-up and pinch sits at the TCP."""
    return PoseXYZY(0.0, 0.0, -pinch_local_z(spec), 0.0)


def read_swing() -> tuple[float, float]:
    """Return (current_deg, max_deg) from the sim hinge writer."""
    path = run_directory() / "place_swing.json"
    if not path.is_file():
        return 0.0, 0.0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return 0.0, 0.0
    return float(data.get("angle_deg", 0.0)), float(data.get("max_deg", 0.0))


def start_hinge_hold(
    body: str, spec: UtensilSpec, *, scenario: str = "place_only"
) -> None:
    reset_hinge_state()
    payload_offset = item_in_tool_for_hang(spec)
    # Re-use start_hold file format with hinge fields.
    path = run_directory() / "place_hold.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "body": body,
                "scenario": scenario,
                "mode": "hinge",
                "damping": 0.002,
                "pinch_local": {
                    "x": 0.0,
                    "y": 0.0,
                    "z": pinch_local_z(spec),
                },
                "item_in_tool": {
                    "x": payload_offset.x,
                    "y": payload_offset.y,
                    "z": payload_offset.z,
                    "yaw": payload_offset.yaw,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


async def hold_utensil(
    station: StationClient,
    arm_name: str,
    kind: str,
    *,
    held_mode: str = "hinge",
    scenario: str = "place_only",
    item_id: str | None = None,
) -> tuple[HeldItem, str, UtensilSpec]:
    """Put a catalog utensil in the jaws. Prints and returns the hold mode used."""
    if held_mode not in ("hinge", "friction"):
        raise ValueError(f"held_mode must be hinge or friction, got {held_mode!r}")
    catalog = load_catalog()
    if kind not in catalog:
        raise KeyError(f"kind {kind!r} not in object_catalog.toml")
    spec = catalog[kind]
    if spec.skill == "insert_stick_handle_first":
        raise RuntimeError(f"{kind} maps to stub skill {spec.skill}")
    if not spec.pinch_ok:
        print(
            f"WARNING: {kind} pinch is on the handle side of the balance point",
            flush=True,
        )

    stop_hold()
    reset_hinge_state()
    cx, cy = STUB_TOOL_XY
    cz = STUB_TOOL_Z
    obj_id = item_id or f"{kind}_0"
    offset = item_in_tool_for_hang(spec)

    async with station.holding_lease(f"hold {kind}") as lease:
        arm = station.arm(arm_name)
        mover = lease.arm(arm_name)
        await recover(station, mover, arm_name, stuck=True)
        if (await arm.state()).mode != ArmMode.holding:
            enabled = await arm.enable()
            if not enabled.completed:
                raise RuntimeError(f"enable failed: {enabled}")
        rehomed = await mover.rehome()
        if not rehomed.completed:
            raise RuntimeError(f"rehome failed: {rehomed}")

        # Lift the empty gripper, then attach so the hang clears the table.
        # If the lift hits effort / miss, fall back to the stub carry pose, then
        # still attach — demos need a held utensil more than a perfect lift.
        await mover.set_gripper(0.8)
        orientation = GraspOrientation(
            approach=NamedApproach.down, jaw_yaw_degrees=90.0
        )
        tool = (await arm.state()).tool
        if tool is not None and tool.position is not None:
            tx0, ty0 = float(tool.position[0]), float(tool.position[1])
        else:
            tx0, ty0 = cx, cy
        tx, ty, tz = tx0, ty0, cz
        try:
            lifted = await move(
                mover, tx0, ty0, cz, orientation, station, mover, arm_name
            )
            if lifted != "ok":
                print(f"hold lift missed ({lifted}), trying stub pose", flush=True)
                await move(
                    mover, cx, cy, cz, orientation, station, mover, arm_name
                )
        except EffortLimit as error:
            print(f"hold lift effort ({error}), recover then stub pose", flush=True)
            await recover(station, mover, arm_name, stuck=True)
            try:
                await move(
                    mover, cx, cy, cz, orientation, station, mover, arm_name
                )
            except EffortLimit:
                print(
                    "stub pose also effort-limited; attaching at current tool pose",
                    flush=True,
                )

        tool = (await arm.state()).tool
        if tool is not None and tool.position is not None:
            tx, ty, tz = (
                float(tool.position[0]),
                float(tool.position[1]),
                float(tool.position[2]),
            )
        dist = math.hypot(tx, ty)
        if dist < REACH_MIN_METERS or dist > REACH_MAX_METERS:
            print(
                f"warning: hold tool {dist:.3f} m outside "
                f"[{REACH_MIN_METERS}, {REACH_MAX_METERS}], attaching anyway",
                flush=True,
            )

        if held_mode == "hinge":
            await mover.set_gripper(0.0)
            start_hinge_hold(kind, spec, scenario=scenario)
            mode_used = "hinge"
            print(
                f"held_utensil mode={mode_used} (hinge at pinch, damping=0.002) "
                f"tool=({tx:.3f},{ty:.3f},{tz:.3f})",
                flush=True,
            )
        else:
            pinch_z = pinch_local_z(spec)
            teleport_body(
                kind,
                PoseXYZY(tx, ty, tz - pinch_z, 0.0),
                scenario=scenario,
            )
            await asyncio.sleep(0.2)
            await mover.set_gripper(0.0)
            mode_used = "friction"
            print(
                f"held_utensil mode={mode_used} (condim=4 neck squeeze, no hinge) "
                f"tool=({tx:.3f},{ty:.3f},{tz:.3f})",
                flush=True,
            )

        await asyncio.sleep(0.4)
        tool = (await arm.state()).tool
        if tool is not None and tool.position is not None:
            tool_pose = PoseXYZY(
                float(tool.position[0]),
                float(tool.position[1]),
                float(tool.position[2]),
                90.0,
            )
        else:
            tool_pose = PoseXYZY(tx, ty, tz, 90.0)

    held = HeldItem(
        item_id=obj_id,
        kind=kind,
        grasp_type="stub_attach",
        tool_at_grasp=tool_pose,
        item_in_tool=offset,
        rim_side_degrees=90.0,
        up_axis=(0.0, 0.0, 1.0),
        release_mode="handle_first",
        confidence=1.0,
    )
    return held, mode_used, spec
