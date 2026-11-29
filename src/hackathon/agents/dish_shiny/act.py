"""Cutlery motions: a top-down handle grasp, then a drop into the caddy.

Neither motion is the plate rim pinch.
"""

import math
from dataclasses import dataclass

from hebbian_rua.client.contract.station_api import GraspOrientation, NamedApproach

from hackathon.agents.dish_shiny.config import (
    CADDY_CARRY_Z,
    CADDY_DROP_Z,
    CADDY_RETREAT_Z,
    CADDY_X,
    CADDY_Y,
    CLOSE_INTO_HANDLE,
    CLOSE_SPEED,
    CUTLERY_THICKNESS,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    HOVER_CLEARANCE,
    JAW_ACROSS_DEGREES,
    JAW_CENTER_METERS,
    MOVE_SPEED,
    RETRY_VARIATIONS,
)


@dataclass(frozen=True)
class HandlePose:
    """Tool position that puts the jaw center on the handle, and the jaw yaw."""

    x: float
    y: float
    hover_z: float
    grasp_z: float
    jaw_yaw_degrees: float

    @property
    def orientation(self) -> GraspOrientation:
        return GraspOrientation(
            approach=NamedApproach.down,
            jaw_yaw_radians=math.radians(self.jaw_yaw_degrees),
        )


@dataclass(frozen=True)
class DropPose:
    """Tool position that holds the handle over the caddy, then above its rim."""

    x: float
    y: float
    carry_z: float
    drop_z: float
    retreat_z: float
    jaw_yaw_degrees: float

    @property
    def orientation(self) -> GraspOrientation:
        return GraspOrientation(
            approach=NamedApproach.down,
            jaw_yaw_radians=math.radians(self.jaw_yaw_degrees),
        )


@dataclass(frozen=True)
class ActResult:
    ok: bool
    reason: str


def jaw_yaw(handle_yaw_degrees: float) -> float:
    """Jaw yaw perpendicular to the handle. Degrees, wrapped to [-180, 180)."""
    yaw = handle_yaw_degrees + JAW_ACROSS_DEGREES
    return (yaw + 180.0) % 360.0 - 180.0


def handle_pose(
    x: float,
    y: float,
    z_bottom: float,
    thickness: float,
    handle_yaw_degrees: float,
    depth: float = CLOSE_INTO_HANDLE,
    along: float = 0.0,
) -> HandlePose:
    """Grasp the handle from above.

    x, y are the handle origin. thickness is the handle height. The tool is
    shifted so the jaw center, not the tool point, sits on the grasp point.
    depth is how far the tool goes below the top of the handle. along moves the
    grasp point down the handle, toward the head when positive.
    """
    yaw = jaw_yaw(handle_yaw_degrees)
    radians = math.radians(yaw)
    handle = math.radians(handle_yaw_degrees)
    top = z_bottom + thickness
    return HandlePose(
        x=x + along * math.cos(handle) + JAW_CENTER_METERS * math.cos(radians),
        y=y + along * math.sin(handle) + JAW_CENTER_METERS * math.sin(radians),
        hover_z=top + HOVER_CLEARANCE,
        grasp_z=top - depth,
        jaw_yaw_degrees=yaw,
    )


def drop_pose(jaw_yaw_degrees: float) -> DropPose:
    """Hold the handle flat over the caddy and release it above the rim.

    The jaw yaw is the one from the grasp, so the utensil is not spun on the way.
    The tool is shifted so the jaw center, which is holding the handle, is over
    the cup. The drop height is above the walls.
    """
    yaw = (jaw_yaw_degrees + 180.0) % 360.0 - 180.0
    radians = math.radians(yaw)
    return DropPose(
        x=CADDY_X + JAW_CENTER_METERS * math.cos(radians),
        y=CADDY_Y + JAW_CENTER_METERS * math.sin(radians),
        carry_z=CADDY_CARRY_Z,
        drop_z=CADDY_DROP_Z,
        retreat_z=CADDY_RETREAT_Z,
        jaw_yaw_degrees=yaw,
    )


def _effort(result: object) -> bool:
    text = f"{getattr(result, 'outcome', '')} {getattr(result, 'detail', '')}"
    return "Effort limit" in text


async def _move(arm: object, x: float, y: float, z: float, orientation: object) -> str:
    result = await arm.move_to_pose([x, y, z], orientation, max_joint_speed=MOVE_SPEED)
    print(f"cutlery move {x:.3f} {y:.3f} {z:.3f}: {result.outcome}", flush=True)
    if _effort(result):
        return "effort_limit"
    return "ok" if result.completed else "unreachable"


async def grasp_handle(
    arm: object,
    x: float,
    y: float,
    z_bottom: float,
    thickness: float,
    handle_yaw_degrees: float,
    attempt: int = 0,
) -> ActResult:
    """Open, come down on the handle, close, lift, and check it is still held.

    attempt picks the depth and shift from RETRY_VARIATIONS, so a retry is not the
    same motion. Does not choose the next motion.
    """
    depth, along = RETRY_VARIATIONS[min(attempt, len(RETRY_VARIATIONS) - 1)]
    pose = handle_pose(x, y, z_bottom, thickness, handle_yaw_degrees, depth, along)
    print(
        f"cutlery grasp at {x:.3f}, {y:.3f} yaw {pose.jaw_yaw_degrees:.0f} "
        f"attempt {attempt} depth {depth * 1000:.0f} mm along {along * 1000:.0f} mm",
        flush=True,
    )
    await arm.set_gripper(GRIPPER_OPEN)
    arrived = await _move(arm, pose.x, pose.y, pose.hover_z, pose.orientation)
    if arrived != "ok":
        return ActResult(ok=False, reason=arrived)
    arrived = await _move(arm, pose.x, pose.y, pose.grasp_z, pose.orientation)
    if arrived != "ok":
        return ActResult(ok=False, reason=arrived)
    closed = await arm.set_gripper(GRIPPER_CLOSED, max_joint_speed=CLOSE_SPEED)
    detail = str(getattr(closed, "detail", ""))
    print(f"cutlery close: {closed.outcome} {detail}", flush=True)
    if _effort(closed):
        return ActResult(ok=False, reason="effort_limit")
    if "holding" not in detail:
        return ActResult(ok=False, reason="not_held")
    # Lift, then close again. A utensil that slipped out on the way up reads as
    # not holding here instead of being carried to the caddy empty.
    lifted = await _move(arm, pose.x, pose.y, pose.hover_z, pose.orientation)
    if lifted != "ok":
        return ActResult(ok=False, reason=lifted)
    again = await arm.set_gripper(GRIPPER_CLOSED, max_joint_speed=CLOSE_SPEED)
    again_detail = str(getattr(again, "detail", ""))
    print(f"cutlery verify: {again.outcome} {again_detail}", flush=True)
    if _effort(again):
        return ActResult(ok=False, reason="effort_limit")
    if "holding" in again_detail:
        return ActResult(ok=True, reason="")
    return ActResult(ok=False, reason="dropped_on_lift")


async def place_utensil(arm: object, jaw_yaw_degrees: float) -> ActResult:
    """Carry the utensil over the caddy, lower it, open, and retreat.

    The drop stays above the rim. There is no slot to line up with.
    """
    pose = drop_pose(jaw_yaw_degrees)
    print(
        f"cutlery place over {CADDY_X:.3f}, {CADDY_Y:.3f} yaw {pose.jaw_yaw_degrees:.0f}",
        flush=True,
    )
    arrived = await _move(arm, pose.x, pose.y, pose.carry_z, pose.orientation)
    if arrived != "ok":
        return ActResult(ok=False, reason=arrived)
    lowered = await _move(arm, pose.x, pose.y, pose.drop_z, pose.orientation)
    if lowered == "effort_limit":
        return ActResult(ok=False, reason=lowered)
    await arm.set_gripper(GRIPPER_OPEN)
    print("cutlery release", flush=True)
    retreated = await _move(arm, pose.x, pose.y, pose.retreat_z, pose.orientation)
    if lowered != "ok":
        return ActResult(ok=False, reason=lowered)
    if retreated != "ok":
        return ActResult(ok=False, reason=retreated)
    return ActResult(ok=True, reason="")


def main() -> None:
    """Print the handle pose for each piece lying at yaw 90, as in the scene."""
    places = {
        "chopstick": (0.250, 0.270),
        "teaspoon": (0.285, 0.270),
        "knife": (0.320, 0.270),
        "fork": (0.350, 0.270),
        "spoon": (0.375, 0.270),
    }
    for name, (x, y) in places.items():
        pose = handle_pose(x, y, 0.008, CUTLERY_THICKNESS[name], 90.0)
        print(
            f"{name:10s} tool {pose.x:.3f} {pose.y:.3f} "
            f"hover {pose.hover_z:.3f} grasp {pose.grasp_z:.3f} "
            f"jaw {pose.jaw_yaw_degrees:.0f}"
        )
    drop = drop_pose(-180.0)
    print(
        f"caddy drop tool {drop.x:.3f} {drop.y:.3f} "
        f"carry {drop.carry_z:.3f} drop {drop.drop_z:.3f} "
        f"retreat {drop.retreat_z:.3f}"
    )


if __name__ == "__main__":
    main()
