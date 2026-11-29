"""place_fork_in_caddy: held fork → caddy compartment, handle first / tines up."""

from __future__ import annotations

import asyncio
import math
import time

from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    NamedApproach,
)
from hebbian_rua.client.station_client import StationClient

from hackathon.agents.dish_shiny.dish_rack import EffortLimit, move, recover
from hackathon.agents.place.checks import check_fork_in_caddy
from hackathon.agents.place.config import REACH_MAX_METERS, REACH_MIN_METERS
from hackathon.agents.place.held_fork import (
    FORK_LENGTH,
    caddy_pose_from_scenario,
    compartment_centre,
)
from hackathon.agents.place.sim_hold import stop_hold
from hackathon.agents.place.skills.registry import register
from hackathon.agents.place.types import HeldItem, PlaceResult, PoseXYZY, SlotPose

HANDLE_BELOW_RIM = 0.020
RETREAT_UP = 0.060


def _reach_reason(x: float, y: float) -> str:
    distance = math.hypot(x, y)
    if distance < REACH_MIN_METERS:
        return f"reach: {distance:.3f} m inside minimum {REACH_MIN_METERS:.2f} m"
    if distance > REACH_MAX_METERS:
        return f"reach: {distance:.3f} m past maximum {REACH_MAX_METERS:.2f} m"
    return ""


def tool_for_handle_end(
    handle_x: float,
    handle_y: float,
    handle_z: float,
    item_in_tool: PoseXYZY,
) -> PoseXYZY:
    """Tool pose so the handle end sits at (handle_x, handle_y, handle_z)."""
    centre_z = handle_z + FORK_LENGTH / 2.0
    tool_z = centre_z - item_in_tool.z
    tool_x = handle_x - item_in_tool.x
    tool_y = handle_y - item_in_tool.y
    return PoseXYZY(tool_x, tool_y, tool_z, 90.0)


def slot_from_caddy(
    compartment: int = 1, *, scenario: str | None = None
) -> SlotPose:
    if scenario is None:
        try:
            from hackathon.agents.fork_shiny.config import SCENARIO as scenario
        except ImportError:  # pragma: no cover
            scenario = "place_only"
    cx, cy, rim_z, yaw = caddy_pose_from_scenario(scenario)
    sx, sy = compartment_centre(cx, cy, compartment)
    return SlotPose(
        slot_id=f"caddy_{compartment}",
        accepts=["fork"],
        x=sx,
        y=sy,
        z=rim_z,
        yaw=yaw,
        occupied=False,
    )


@register("place_fork_in_caddy")
async def place_fork_in_caddy(
    arm: object,
    station: StationClient,
    mover: object,
    arm_name: str,
    held_fork: HeldItem,
    caddy_pose: SlotPose | None = None,
    compartment: int = 1,
    *,
    lean_degrees: float = 0.0,
) -> PlaceResult:
    """Carry a vertical fork over a compartment, lower handle-first, release."""
    started = time.monotonic()
    if held_fork.kind != "fork":
        return PlaceResult(
            False,
            "wrong_kind",
            seconds=time.monotonic() - started,
            detail=f"expected fork, got {held_fork.kind}",
            item_id=held_fork.item_id,
        )

    slot = caddy_pose or slot_from_caddy(compartment)
    if "fork" not in slot.accepts:
        return PlaceResult(
            False,
            "wrong_kind",
            seconds=time.monotonic() - started,
            detail=f"slot {slot.slot_id} does not accept fork",
            slot_id=slot.slot_id,
            item_id=held_fork.item_id,
        )
    if slot.occupied:
        return PlaceResult(
            False,
            "occupied",
            seconds=time.monotonic() - started,
            slot_id=slot.slot_id,
            item_id=held_fork.item_id,
        )

    handle_z = slot.z - HANDLE_BELOW_RIM
    lowered = tool_for_handle_end(slot.x, slot.y, handle_z, held_fork.item_in_tool)
    carry = PoseXYZY(lowered.x, lowered.y, lowered.z + 0.050, lowered.yaw)

    for label, pose in (("carry", carry), ("lowered", lowered)):
        reason = _reach_reason(pose.x, pose.y)
        if reason:
            print(f"place_fork_in_caddy {label} {reason}", flush=True)
            return PlaceResult(
                False,
                "reach",
                seconds=time.monotonic() - started,
                detail=f"{label} {reason}",
                slot_id=slot.slot_id,
                item_id=held_fork.item_id,
            )

    if lean_degrees == 0.0:
        orientation = GraspOrientation(
            approach=NamedApproach.down, jaw_yaw_degrees=90.0
        )
    else:
        tilt = math.radians(lean_degrees)
        orientation = GraspOrientation(
            approach=ApproachDirection([-math.sin(tilt), 0.0, -math.cos(tilt)]),
            jaw_yaw_degrees=90.0,
        )

    print(
        f"place_fork_in_caddy compartment={compartment} "
        f"carry=({carry.x:.3f},{carry.y:.3f},{carry.z:.3f}) "
        f"lower=({lowered.x:.3f},{lowered.y:.3f},{lowered.z:.3f}) "
        f"lean={lean_degrees:.0f}",
        flush=True,
    )

    try:
        if (
            await move(
                mover, carry.x, carry.y, carry.z, orientation, station, mover, arm_name
            )
            != "ok"
        ):
            return PlaceResult(
                False,
                "reach",
                seconds=time.monotonic() - started,
                detail="carry move missed",
                slot_id=slot.slot_id,
                item_id=held_fork.item_id,
            )
        if (
            await move(
                mover,
                lowered.x,
                lowered.y,
                lowered.z,
                orientation,
                station,
                mover,
                arm_name,
            )
            != "ok"
        ):
            return PlaceResult(
                False,
                "reach",
                seconds=time.monotonic() - started,
                detail="lower move missed",
                slot_id=slot.slot_id,
                item_id=held_fork.item_id,
            )
    except EffortLimit as error:
        await recover(station, mover, arm_name, stuck=True)
        return PlaceResult(
            False,
            "effort_limit",
            seconds=time.monotonic() - started,
            detail=str(error),
            slot_id=slot.slot_id,
            item_id=held_fork.item_id,
        )

    stop_hold()
    await mover.set_gripper(0.8)
    await asyncio.sleep(0.35)
    try:
        await move(
            mover,
            lowered.x,
            lowered.y,
            lowered.z + RETREAT_UP,
            orientation,
            station,
            mover,
            arm_name,
        )
    except EffortLimit:
        await recover(station, mover, arm_name, stuck=True)

    await asyncio.sleep(0.5)
    ok, reason, final_pose, detail = check_fork_in_caddy(slot, compartment)
    return PlaceResult(
        ok,
        "ok" if ok else reason,
        final_item_pose=final_pose,
        seconds=time.monotonic() - started,
        detail=detail,
        slot_id=slot.slot_id,
        item_id=held_fork.item_id,
    )
