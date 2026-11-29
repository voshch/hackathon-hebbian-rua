"""One planned step to robot motions. Does not choose the next step."""

import math

from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    NamedApproach,
)

from hackathon.agents.blocks_shiny.config import (
    EDGE_METERS,
    GREEN_DROP_X,
    GREEN_DROP_Y,
    GREEN_TILT_DEGREES,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    HOVER_Z,
    JAW_YAW_DEGREES,
    MOVE_SPEED,
    PICK_Z,
    PLACE_Z,
    RELEASE_Z,
)
from hackathon.agents.blocks_shiny.records import Step, StepResult


def _param(step: Step, name: str) -> float | str | None:
    for key, value in step.params:
        if key == name:
            return value
    return None


def _tilted(step: Step) -> bool:
    return float(_param(step, "tilted") or 0.0) != 0.0


def _orientation(tilted: bool, x: float, y: float) -> GraspOrientation:
    """Green is at the wrist stop when the head points straight down.

    A small upward tilt points the gripper down and slightly forward.
    """
    if not tilted:
        return GraspOrientation(
            approach=NamedApproach.down,
            jaw_yaw_radians=math.radians(JAW_YAW_DEGREES),
        )
    tilt = math.radians(GREEN_TILT_DEGREES)
    outward = math.atan2(y, x)
    approach = ApproachDirection(
        [
            math.sin(tilt) * math.cos(outward),
            math.sin(tilt) * math.sin(outward),
            -math.cos(tilt),
        ]
    )
    return GraspOrientation(
        approach=approach, jaw_yaw_radians=math.radians(JAW_YAW_DEGREES)
    )


async def _move(
    arm: object, x: float, y: float, z: float, orientation: GraspOrientation
) -> bool:
    result = await arm.move_to_pose(
        [x, y + EDGE_METERS, z], orientation, max_joint_speed=MOVE_SPEED
    )
    print(f"move {x:.3f} {y + EDGE_METERS:.3f} {z:.3f}: {result.outcome}", flush=True)
    return bool(result.completed)


async def _pick(arm: object, step: Step) -> StepResult:
    color = str(_param(step, "color") or step.target)
    tilted = _tilted(step)
    print(
        f"sorting {color}{' with the head tilted up' if tilted else ''}",
        flush=True,
    )
    orientation = _orientation(tilted, step.location.x, step.location.y)
    await arm.set_gripper(GRIPPER_OPEN)
    await _move(arm, step.location.x, step.location.y, HOVER_Z, orientation)
    if not await _move(arm, step.location.x, step.location.y, PICK_Z, orientation):
        await _move(arm, step.location.x, step.location.y, PICK_Z, orientation)
    closed = await arm.set_gripper(GRIPPER_CLOSED)
    print(f"close: {closed.outcome} {getattr(closed, 'detail', '')}", flush=True)
    detail = str(getattr(closed, "detail", ""))
    if tilted and "holding" not in detail:
        print("green was not held, leaving it", flush=True)
        return StepResult(ok=False, reason="not_held")
    await _move(arm, step.location.x, step.location.y, HOVER_Z, orientation)
    return StepResult(ok=True, reason="")


async def _place(arm: object, step: Step) -> StepResult:
    tilted = _tilted(step)
    aim_x = float(_param(step, "aim_x") if _param(step, "aim_x") is not None else 0.0)
    aim_y = float(_param(step, "aim_y") if _param(step, "aim_y") is not None else 0.0)
    orientation = _orientation(tilted, aim_x, aim_y)
    # Straight down, the cube sits 2.5 cm toward -Y of the tool. With the head tilted,
    # the held cube sits 1.1 cm toward the robot and 4.2 cm toward +Y of the tool.
    if tilted:
        drop_x = step.location.x + GREEN_DROP_X
        drop_y = step.location.y - GREEN_DROP_Y - EDGE_METERS
    else:
        drop_x = step.location.x
        drop_y = step.location.y
    await _move(arm, drop_x, drop_y, HOVER_Z, orientation)
    await _move(arm, drop_x, drop_y, PLACE_Z, orientation)
    await arm.set_gripper(GRIPPER_OPEN)
    await _move(arm, drop_x, drop_y, RELEASE_Z, orientation)
    return StepResult(ok=True, reason="")


async def execute(arm: object, step: Step) -> StepResult:
    """Run a single pick, place, or reset. The caller decides what follows."""
    if step.action == "pick":
        return await _pick(arm, step)
    if step.action == "place":
        return await _place(arm, step)
    if step.action == "reset":
        await arm.rehome()
        return StepResult(ok=True, reason="")
    return StepResult(ok=False, reason="unknown")
