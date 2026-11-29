"""insert_utensil_handle_first: dangle / handle-down place into a caddy compartment."""

from __future__ import annotations

import asyncio
import math
import time

from hebbian_rua.client.contract.station_api import GraspOrientation, NamedApproach
from hebbian_rua.client.station_client import StationClient

from hackathon.agents.dish_shiny.dish_rack import EffortLimit, recover
from hackathon.agents.place.catalog import load_caddy, load_catalog
from hackathon.agents.place.checks import check_utensil_in_caddy
from hackathon.agents.place.config import REACH_MAX_METERS, REACH_MIN_METERS
from hackathon.agents.place.held_fork import (
    caddy_pose_from_scenario,
    compartment_centre,
)
from hackathon.agents.place.held_utensil import read_swing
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
        accepts=["fork", "spoon", "teaspoon", "knife", "dessert_fork"],
        x=sx,
        y=sy,
        z=rim_z,
        yaw=yaw,
        occupied=False,
    )


def tool_for_hanging_handle_end(
    handle_x: float,
    handle_y: float,
    handle_z: float,
    handle_end_from_pinch_m: float,
) -> PoseXYZY:
    return PoseXYZY(
        handle_x,
        handle_y,
        handle_z + handle_end_from_pinch_m,
        90.0,
    )


async def _slow_move(
    mover: object,
    x: float,
    y: float,
    z: float,
    orientation: GraspOrientation,
    station: StationClient,
    arm_name: str,
    speed: float,
) -> str:
    result = await mover.move_to_pose([x, y, z], orientation, max_joint_speed=speed)
    print(f"move {x:.3f} {y:.3f} {z:.3f}: {result.outcome}", flush=True)
    detail = str(getattr(result, "detail", ""))
    if "effort" in detail.lower() or "effort" in str(result.outcome).lower():
        await recover(station, mover, arm_name, stuck=True)
        raise EffortLimit(detail or "Effort limit")
    return "ok" if result.completed else "missed"


@register("insert_utensil_handle_first")
async def insert_utensil_handle_first(
    arm: object,
    station: StationClient,
    mover: object,
    arm_name: str,
    held_utensil: HeldItem,
    caddy_pose: SlotPose | None = None,
    compartment: int = 1,
) -> PlaceResult:
    """Dangle place: everything from the catalog, handle end into the compartment."""
    started = time.monotonic()
    catalog = load_catalog()
    caddy = load_caddy()
    spec = catalog.get(held_utensil.kind)
    if spec is None:
        return PlaceResult(
            False,
            "wrong_kind",
            seconds=time.monotonic() - started,
            detail=f"{held_utensil.kind} not in catalog",
            item_id=held_utensil.item_id,
        )
    if spec.skill != "insert_utensil_handle_first":
        return PlaceResult(
            False,
            "precondition",
            seconds=time.monotonic() - started,
            detail=f"{held_utensil.kind} skill is {spec.skill}",
            item_id=held_utensil.item_id,
        )

    slot = caddy_pose or slot_from_caddy(compartment)
    max_head = caddy["compartment_width_m"] - caddy["wall_clearance_m"]
    if spec.head_width_m > max_head:
        detail = (
            f"head_too_wide: head {spec.head_width_m*100:.1f}cm > "
            f"open {max_head*100:.1f}cm"
        )
        print(detail, flush=True)
        return PlaceResult(
            False,
            "head_too_wide",
            seconds=time.monotonic() - started,
            detail=detail,
            slot_id=slot.slot_id,
            item_id=held_utensil.item_id,
        )

    handle_z = slot.z - HANDLE_BELOW_RIM
    lowered = tool_for_hanging_handle_end(
        slot.x, slot.y, handle_z, spec.handle_end_from_pinch_m
    )
    carry = PoseXYZY(lowered.x, lowered.y, lowered.z + 0.05, lowered.yaw)

    for label, pose in (("carry", carry), ("lowered", lowered)):
        reason = _reach_reason(pose.x, pose.y)
        if reason:
            print(f"insert_utensil_handle_first {label} {reason}", flush=True)
            return PlaceResult(
                False,
                "reach",
                seconds=time.monotonic() - started,
                detail=f"{label} {reason}",
                slot_id=slot.slot_id,
                item_id=held_utensil.item_id,
            )

    orientation = GraspOrientation(
        approach=NamedApproach.down, jaw_yaw_degrees=90.0
    )
    speed = float(spec.carry_speed)
    settle = float(spec.settle_wait_s)
    print(
        f"insert_utensil_handle_first kind={held_utensil.kind} "
        f"compartment={compartment} carry_speed={speed} settle={settle}s "
        f"carry=({carry.x:.3f},{carry.y:.3f},{carry.z:.3f}) "
        f"lower=({lowered.x:.3f},{lowered.y:.3f},{lowered.z:.3f})",
        flush=True,
    )

    await asyncio.sleep(settle)
    swing_now, swing_max = read_swing()
    print(
        f"after settle: swing_deg={swing_now:.1f} max_so_far={swing_max:.1f}",
        flush=True,
    )

    # Lift straight up first so a hanging utensil clears the table before
    # moving sideways over the caddy.
    try:
        tool = (await station.arm(arm_name).state()).tool
        if tool is not None and tool.position is not None:
            lift = PoseXYZY(
                float(tool.position[0]),
                float(tool.position[1]),
                carry.z,
                90.0,
            )
            if (
                await _slow_move(
                    mover,
                    lift.x,
                    lift.y,
                    lift.z,
                    orientation,
                    station,
                    arm_name,
                    speed,
                )
                != "ok"
            ):
                return PlaceResult(
                    False,
                    "reach",
                    seconds=time.monotonic() - started,
                    detail="lift move missed",
                    slot_id=slot.slot_id,
                    item_id=held_utensil.item_id,
                )
        if (
            await _slow_move(
                mover, carry.x, carry.y, carry.z, orientation, station, arm_name, speed
            )
            != "ok"
        ):
            return PlaceResult(
                False,
                "reach",
                seconds=time.monotonic() - started,
                detail="carry move missed",
                slot_id=slot.slot_id,
                item_id=held_utensil.item_id,
            )
    except EffortLimit as error:
        return PlaceResult(
            False,
            "effort_limit",
            seconds=time.monotonic() - started,
            detail=str(error),
            slot_id=slot.slot_id,
            item_id=held_utensil.item_id,
        )

    await asyncio.sleep(settle)
    swing_at_lower, swing_max = read_swing()
    print(
        f"before lower: swing_deg={swing_at_lower:.1f} max_so_far={swing_max:.1f}",
        flush=True,
    )

    try:
        if (
            await _slow_move(
                mover,
                lowered.x,
                lowered.y,
                lowered.z,
                orientation,
                station,
                arm_name,
                speed,
            )
            != "ok"
        ):
            return PlaceResult(
                False,
                "reach",
                seconds=time.monotonic() - started,
                detail="lower move missed",
                slot_id=slot.slot_id,
                item_id=held_utensil.item_id,
            )
    except EffortLimit as error:
        return PlaceResult(
            False,
            "effort_limit",
            seconds=time.monotonic() - started,
            detail=str(error),
            slot_id=slot.slot_id,
            item_id=held_utensil.item_id,
        )

    stop_hold()
    await mover.set_gripper(0.8)
    await asyncio.sleep(0.35)
    try:
        await _slow_move(
            mover,
            lowered.x,
            lowered.y,
            lowered.z + RETREAT_UP,
            orientation,
            station,
            arm_name,
            speed,
        )
    except EffortLimit:
        await recover(station, mover, arm_name, stuck=True)

    await asyncio.sleep(0.5)
    _, swing_max = read_swing()
    ok, reason, final_pose, detail = check_utensil_in_caddy(
        slot, held_utensil.kind, spec.total_length_m
    )
    detail = (
        f"{detail}; max_swing_deg={swing_max:.1f}; "
        f"swing_at_lower_deg={swing_at_lower:.1f}"
    )
    return PlaceResult(
        ok,
        "ok" if ok else reason,
        final_item_pose=final_pose,
        seconds=time.monotonic() - started,
        detail=detail,
        slot_id=slot.slot_id,
        item_id=held_utensil.item_id,
    )
