"""Held-fork setup for place_only: rigid weld to the tool if possible."""

from __future__ import annotations

import asyncio

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ArmMode,
    GraspOrientation,
    NamedApproach,
)

from hackathon.agents.dish_shiny.dish_rack import EffortLimit, move, recover
from hackathon.agents.place.config import REACH_MAX_METERS, REACH_MIN_METERS
from hackathon.agents.place.sim_hold import start_hold, stop_hold
from hackathon.agents.place.types import HeldItem, PoseXYZY

# Neck is 4 cm below the tine tips; tip at +0.09, neck at +0.05 from centre (guess).
FORK_LENGTH = 0.180
FORK_NECK_Z = FORK_LENGTH / 2.0 - 0.040  # +0.050
# item origin in tool frame: neck at TCP, +Z up along the fork toward the tines.
FORK_IN_TOOL = PoseXYZY(0.0, 0.0, -FORK_NECK_Z, 0.0)

# Carry pose: exact pose that succeeded for the plate stub hold.
STUB_TOOL_XY = (0.220, 0.100)
# High enough that a vertical fork in the jaws clears the table.
STUB_TOOL_Z = 0.200


def caddy_pose_from_scenario(
    scenario: str = "place_only",
) -> tuple[float, float, float, float]:
    """Return caddy centre x, y, rim_z, yaw from scenario truth.

    Works for ``place_only`` and ``fork_caddy_faceup`` (same caddy layout).
    """
    from hackathon.scenario import load

    scene = load(scenario)
    base = next(o for o in scene.objects if o.name == "caddy_base")
    wall = next(o for o in scene.objects if o.name == "caddy_wall_near")
    rim_z = float(wall.pos[2]) + float(wall.size[2]) / 2.0
    return float(base.pos[0]), float(base.pos[1]), rim_z, 0.0


def compartment_centre(
    caddy_x: float, caddy_y: float, compartment: int
) -> tuple[float, float]:
    """1-indexed compartment centres along +X (divider at caddy_x)."""
    # Each compartment ~7.35 cm long (guess); centres ± half that from divider.
    half = 0.0735 / 2.0
    if compartment == 1:
        return caddy_x - half, caddy_y
    if compartment == 2:
        return caddy_x + half, caddy_y
    raise ValueError(f"compartment must be 1 or 2, got {compartment}")


async def hold_fork_vertical(
    station: StationClient,
    arm_name: str,
    *,
    scenario: str = "place_only",
    item_id: str = "fork_0",
    lean_degrees: float = 0.0,
) -> tuple[HeldItem, str]:
    """Put the fork in the jaws vertical (tines up). Prefer sticky weld.

    Returns (HeldItem, hold_mode) where hold_mode is 'weld' or 'friction'.
    """
    stop_hold()
    cx, cy = STUB_TOOL_XY
    cz = STUB_TOOL_Z
    # Approach straight down; fork +Z stays world-up via the sticky hold.
    orientation = GraspOrientation(
        approach=NamedApproach.down, jaw_yaw_degrees=90.0
    )

    async with station.holding_lease(f"hold fork {item_id}") as lease:
        arm = station.arm(arm_name)
        mover = lease.arm(arm_name)
        await recover(station, mover, arm_name, stuck=True)
        if (await arm.state()).mode != ArmMode.holding:
            enabled = await arm.enable()
            if not enabled.completed:
                raise RuntimeError(f"enable failed: {enabled}")
        # Rehome can trip if a previous hold left geometry colliding — recover
        # and continue to the stub pose instead of aborting.
        rehomed = await mover.rehome()
        if not rehomed.completed:
            print(f"rehome incomplete ({rehomed.outcome}), recovering", flush=True)
            await recover(station, mover, arm_name, stuck=True)

        dist = (cx * cx + cy * cy) ** 0.5
        if dist < REACH_MIN_METERS or dist > REACH_MAX_METERS:
            raise RuntimeError(
                f"stub hold pose {dist:.3f} m outside "
                f"[{REACH_MIN_METERS}, {REACH_MAX_METERS}]"
            )

        await mover.set_gripper(0.8)
        try:
            arrived = await move(
                mover, cx, cy, cz, orientation, station, mover, arm_name
            )
        except EffortLimit as error:
            await recover(station, mover, arm_name, stuck=True)
            raise RuntimeError(f"could not reach stub hold pose: {error}") from error
        if arrived != "ok":
            raise RuntimeError("could not reach stub hold pose")
        await mover.set_gripper(0.0)

        # Cheap rigid attach: kinematic weld to the tool site (same as place stub).
        start_hold("fork", FORK_IN_TOOL, scenario=scenario)
        hold_mode = "weld"
        print(f"held_fork mode={hold_mode} (sticky tool attach)", flush=True)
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
            tool_pose = PoseXYZY(cx, cy, cz, 90.0)

    held = HeldItem(
        item_id=item_id,
        kind="fork",
        grasp_type="stub_attach",
        tool_at_grasp=tool_pose,
        item_in_tool=FORK_IN_TOOL,
        rim_side_degrees=90.0,
        up_axis=(0.0, 0.0, 1.0),
        release_mode="handle_first",
        confidence=1.0,
    )
    # lean_degrees reserved for step-7 fallback; recorded on extras by caller.
    _ = lean_degrees
    return held, hold_mode
