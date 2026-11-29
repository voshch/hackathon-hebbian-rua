"""Pick providers: stub attach in sim, or teammate adapter."""

from __future__ import annotations

import asyncio
import math

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ArmMode,
    GraspOrientation,
    NamedApproach,
)

from hackathon.agents.dish_shiny.dish_rack import move, recover
from hackathon.agents.place.adapters import held_item_from_teammate
from hackathon.agents.place.config import (
    STUB_CARRY_POSE,
    STUB_CARRY_YAW,
    STUB_PLATE_IN_TOOL,
)
from hackathon.agents.place.sim_hold import start_hold, stop_hold
from hackathon.agents.place.types import HeldItem, PoseXYZY

# Body short names in the scenario MJCF (prefix added by the sim).
STUB_BODIES = {
    "plate": "plate",
    "fork": "fork",
    "spoon": "spoon",
    "teaspoon": "teaspoon",
    "knife": "knife",
    "chopstick": "chopstick",
    "bowl": "shallow_bowl",
    "cup": "cup",
    "mug": "mug",
}


async def held_from(
    source: str,
    *,
    station: StationClient,
    arm_name: str,
    scenario: str,
    kind: str = "plate",
    item_id: str | None = None,
) -> HeldItem:
    if source == "stub":
        return await stub_hold_item(
            station, arm_name, scenario=scenario, kind=kind, item_id=item_id
        )
    if source == "teammate":
        return held_item_from_teammate(scenario, item_id)
    raise ValueError(f"unknown --pick-from={source!r}; use stub or teammate")


async def stub_hold_item(
    station: StationClient,
    arm_name: str,
    *,
    scenario: str,
    kind: str = "plate",
    item_id: str | None = None,
) -> HeldItem:
    """Move to a known carry pose, close the jaws, sticky-attach the body.

    Does not call or modify pick / under-edge / reach-limit code.
    """
    body = STUB_BODIES.get(kind)
    if body is None:
        raise ValueError(f"stub pick has no body mapping for kind {kind!r}")
    obj_id = item_id or f"{kind}_0"
    offset = PoseXYZY(*STUB_PLATE_IN_TOOL) if kind == "plate" else PoseXYZY(0.0, 0.0, -0.02, 0.0)
    cx, cy, cz = STUB_CARRY_POSE
    yaw = STUB_CARRY_YAW
    orientation = GraspOrientation(
        approach=NamedApproach.down, jaw_yaw_degrees=yaw
    )

    stop_hold()
    async with station.holding_lease(f"place stub hold {obj_id}") as lease:
        arm = station.arm(arm_name)
        mover = lease.arm(arm_name)
        # stuck=True clears trips left by a previous sticky-hold collision.
        await recover(station, mover, arm_name, stuck=True)
        if (await arm.state()).mode != ArmMode.holding:
            enabled = await arm.enable()
            if not enabled.completed:
                raise RuntimeError(f"could not enable arm: {enabled}")
        rehomed = await mover.rehome()
        if not rehomed.completed:
            raise RuntimeError(f"rehome failed: {rehomed}")
        await mover.set_gripper(0.8)
        arrived = await move(
            mover, cx, cy, cz, orientation, station, mover, arm_name
        )
        if arrived != "ok":
            raise RuntimeError(
                f"stub carry pose unreachable at {cx:.3f},{cy:.3f},{cz:.3f}"
            )
        await mover.set_gripper(0.0)
        start_hold(body, offset, scenario=scenario)
        # Let the sim apply the hold for a couple of control cycles.
        await asyncio.sleep(0.4)

        tool = (await arm.state()).tool
        if tool is not None and tool.position is not None:
            tool_pose = PoseXYZY(
                float(tool.position[0]),
                float(tool.position[1]),
                float(tool.position[2]),
                yaw,
            )
        else:
            tool_pose = PoseXYZY(cx, cy, cz, yaw)

    return HeldItem(
        item_id=obj_id,
        kind=kind,
        grasp_type="stub_attach",
        tool_at_grasp=tool_pose,
        item_in_tool=offset,
        rim_side_degrees=yaw,
        up_axis=(0.0, 0.0, 1.0),
        confidence=1.0,
    )


def tool_target_for_slot(
    slot_x: float,
    slot_y: float,
    slot_z: float,
    slot_yaw: float,
    item_in_tool: PoseXYZY,
) -> PoseXYZY:
    """World tool pose so the held item origin lands on the slot pose.

    Assumes yaw-only frames and item_in_tool expressed in the tool frame.
    tool = slot ⊖ item_in_tool  (approximately, for planar yaw).
    """
    yaw = math.radians(slot_yaw - item_in_tool.yaw)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    # item_world = tool_world ⊕ item_in_tool  => tool = item ⊖ R*offset
    dx = item_in_tool.x * cos_y - item_in_tool.y * sin_y
    dy = item_in_tool.x * sin_y + item_in_tool.y * cos_y
    return PoseXYZY(
        slot_x - dx,
        slot_y - dy,
        slot_z - item_in_tool.z,
        slot_yaw - item_in_tool.yaw,
    )
