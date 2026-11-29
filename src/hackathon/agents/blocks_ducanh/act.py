"""Action: execute one pick-and-place move with a reachable straddling grasp.

Grasp depth, jaw offsets, release and carry heights all come from the object's
perceived size and the target surface, not from constants for one object type.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    NamedApproach,
)

from hackathon.agents.blocks_ducanh.perceive import SceneObject
from hackathon.agents.blocks_ducanh.plan import Move
from hackathon.agents.blocks_ducanh.rua import RuaConnection

BACK_OFF = 0.025
PICK_REACH_METERS = 0.005
PLACE_REACH_METERS = 0.008
BACK_OFF_SLACK = 0.02
CARRY_Z = 0.08
MAX_CARRY_Z = 0.15
CARRY_CLEARANCE = 0.015
SAFE_WRIST_ROLL = 2.4
OPEN = 0.4
# Jaws open: the fixed jaw sits this far outside the object's face.
FIXED_JAW_CLEARANCE = 0.016
# Jaws closed: the object's face rests this close to the fixed jaw.
HELD_SLACK = 0.001
MAX_GRIP_WIDTH = 0.05
MAX_GRASP_DEPTH = 0.03
MIN_GRASP_Z = 0.008
RELEASE_SLACK = 0.003
EMPTY_GRIPPER = 0.05
TILTS_DEGREES = (15, 30, 45)
YAWS_DEGREES = (0, 90, 180, 270)


@dataclass(frozen=True)
class ActionResult:
    """Outcome of attempting one move, and whether the arm moved (changing table state)."""

    outcome: str
    state_changed: bool


def orientations(x: float, y: float) -> list[GraspOrientation]:
    """Straight down first, then tilted along cardinal axes that do not lean back
    into the base. The jaws close level and square to the table axes.

    ponytail: assumes objects stay square to the table; ask Gemini for each
    object's yaw if pushes start turning them.
    """
    approaches: list[NamedApproach | ApproachDirection] = [NamedApproach.down]
    for tilt in map(math.radians, TILTS_DEGREES):
        for axis in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if axis[0] * x + axis[1] * y >= -0.05:
                approaches.append(
                    ApproachDirection(
                        [
                            math.sin(tilt) * axis[0],
                            math.sin(tilt) * axis[1],
                            -math.cos(tilt),
                        ]
                    )
                )
    options = [
        GraspOrientation(approach=approach, jaw_yaw_radians=math.radians(yaw))
        for approach in approaches
        for yaw in YAWS_DEGREES
    ]
    return [option for option in options if abs(jaw_direction(option)[2]) < 0.05]


def _approach(orientation: GraspOrientation) -> list[float]:
    if orientation.approach == NamedApproach.down:
        return [0.0, 0.0, -1.0]
    if orientation.approach == NamedApproach.forward:
        return [1.0, 0.0, 0.0]
    return orientation.approach.root


def _along(position: list[float], direction: list[float], meters: float) -> list[float]:
    return [
        value + meters * step for value, step in zip(position, direction, strict=True)
    ]


def backed_off(position: list[float], orientation: GraspOrientation) -> list[float]:
    """BACK_OFF meters back along the approach: where the jaws come from and leave to."""
    return _along(position, _approach(orientation), -BACK_OFF)


def jaw_direction(orientation: GraspOrientation) -> list[float]:
    """World direction from the fixed jaw, which the station's tool point is the tip
    of, to the moving jaw.

    The tool x axis is world +X projected off the approach and turned by the jaw
    yaw about minus the approach; the moving jaw sits on its negative side.
    """
    a = _approach(orientation)
    reference = [0.0, 1.0, 0.0] if abs(a[0]) > 0.95 else [1.0, 0.0, 0.0]
    along = sum(r * v for r, v in zip(reference, a, strict=True))
    e0 = [r - along * v for r, v in zip(reference, a, strict=True)]
    norm = math.hypot(*e0)
    e0 = [v / norm for v in e0]
    n = [-v for v in a]
    e1 = [
        n[1] * e0[2] - n[2] * e0[1],
        n[2] * e0[0] - n[0] * e0[2],
        n[0] * e0[1] - n[1] * e0[0],
    ]
    yaw = orientation.jaw_yaw_radians
    return [
        -(u * math.cos(yaw) + v * math.sin(yaw)) for u, v in zip(e0, e1, strict=True)
    ]


def jaw_span(orientation: GraspOrientation, obj: SceneObject) -> float:
    """Width of the object's footprint along the line the jaws close on."""
    jx, jy, _ = jaw_direction(orientation)
    return abs(jx) * obj.size_x + abs(jy) * obj.size_y


def grasp_height(obj: SceneObject) -> float:
    """Tool height for a grasp: halfway down the object, no deeper than MAX_GRASP_DEPTH."""
    depth = min(obj.height / 2, MAX_GRASP_DEPTH)
    return max(obj.top - depth, obj.base + MIN_GRASP_Z)


def carry_height(
    obj: SceneObject, grasp_z: float, objects: dict[str, SceneObject]
) -> float:
    """Tool height that carries the held object's bottom over everything else."""
    tallest = max((o.top for o in objects.values() if o is not obj), default=0.0)
    needed = tallest + (grasp_z - obj.base) + CARRY_CLEARANCE
    return min(max(CARRY_Z, needed), MAX_CARRY_Z)


async def reachable_pose(
    rua: RuaConnection,
    center: list[float],
    jaw_offset: Callable[[GraspOrientation], float | None],
    *,
    reach_meters: float = PICK_REACH_METERS,
) -> tuple[list[float], GraspOrientation, float]:
    """Tool point, orientation and offset that put `center` jaw_offset(orientation)
    meters from the fixed jaw toward the moving one, picked so the arm gets
    closest there. Orientations whose offset is None do not fit and are skipped.

    Near the edge of the workspace a joint limit stops the arm a few millimeters
    short of most poses, so the best one within `reach_meters` wins. The back-off
    above it is only a waypoint in free space and may fall BACK_OFF_SLACK short.
    Poses that turn the wrist roll near its limit lose: a move that ends there
    leaves the next pose without room to solve.
    """
    options = [
        (orientation, offset)
        for orientation in orientations(center[0], center[1])
        if (offset := jaw_offset(orientation)) is not None
    ]
    if not options:
        raise RuntimeError(f"the jaws fit around nothing at {center}")
    tools = [
        _along(center, jaw_direction(orientation), -offset)
        for orientation, offset in options
    ]
    poses = [
        (target, orientation)
        for (orientation, _), tool in zip(options, tools, strict=True)
        for target in (tool, backed_off(tool, orientation))
    ]
    checks = await rua.preview_poses(poses)
    errors = [
        (checks[2 * index].error, checks[2 * index + 1].error)
        for index in range(len(options))
    ]
    usable = [
        index
        for index, (low, high) in enumerate(errors)
        if low <= reach_meters and high <= BACK_OFF_SLACK
    ]
    if not usable:
        closest = min(low for low, _ in errors)
        raise RuntimeError(
            f"no grasp reaches {[round(value, 3) for value in center]} "
            f"(closest {closest * 1000:.0f} mm off)"
        )

    def rank(index: int) -> tuple[bool, float, float]:
        roll = max(checks[2 * index].wrist_roll, checks[2 * index + 1].wrist_roll)
        return (roll > SAFE_WRIST_ROLL, *errors[index])

    best = min(usable, key=rank)
    return tools[best], *options[best]


async def _plan_grasps(
    rua: RuaConnection, move: Move, objects: dict[str, SceneObject]
) -> tuple[list[float], GraspOrientation, list[float], GraspOrientation, float]:
    """Preview and select pick and place poses before moving the arm."""
    obj = move.obj
    grasp_z = grasp_height(obj)

    def open_offset(orientation: GraspOrientation) -> float | None:
        span = jaw_span(orientation, obj)
        return None if span > MAX_GRIP_WIDTH else span / 2 + FIXED_JAW_CLEARANCE

    pick, grasp, opened = await reachable_pose(
        rua, [obj.x, obj.y, grasp_z], open_offset, reach_meters=PICK_REACH_METERS
    )
    held = opened - FIXED_JAW_CLEARANCE + HELD_SLACK
    release_z = move.surface + (grasp_z - obj.base) + RELEASE_SLACK
    place, release, _ = await reachable_pose(
        rua,
        [move.x, move.y, release_z],
        lambda _: held,
        reach_meters=PLACE_REACH_METERS,
    )
    carry = carry_height(obj, grasp_z, objects)
    return pick, grasp, place, release, carry


async def _execute_pick_and_place(
    rua: RuaConnection,
    move: Move,
    pick: list[float],
    grasp: GraspOrientation,
    place: list[float],
    release: GraspOrientation,
    carry: float,
) -> None:
    obj = move.obj
    await rua.set_gripper(OPEN)
    await rua.move_to_pose(backed_off(pick, grasp), grasp, f"approach {obj.label}")
    await rua.move_to_pose(pick, grasp, f"down to {obj.label}")
    await rua.set_gripper(0.0)
    opening = await rua.gripper_opening()
    await rua.move_to_pose(backed_off(pick, grasp), grasp, "lift")
    if opening < EMPTY_GRIPPER:
        raise RuntimeError("the gripper closed on nothing")
    await rua.move_to_pose([*pick[:2], carry], grasp, "carry up")
    await rua.move_to_pose([*place[:2], carry], release, "carry over")
    await rua.move_to_pose(backed_off(place, release), release, f"over {move.target}")
    await rua.move_to_pose(place, release, f"down to {move.target}")
    await rua.set_gripper(OPEN)
    await rua.move_to_pose(backed_off(place, release), release, "clear")


async def pick_and_place(
    rua: RuaConnection, move: Move, objects: dict[str, SceneObject]
) -> None:
    """Pick `move.obj` and set it down at the move's target through `rua`."""
    pick, grasp, place, release, carry = await _plan_grasps(rua, move, objects)
    await _execute_pick_and_place(rua, move, pick, grasp, place, release, carry)


async def act(
    rua: RuaConnection, move: Move, objects: dict[str, SceneObject]
) -> ActionResult:
    """Execute one move and return home.

    If pre-flight pose previews fail before the arm moves, returns immediately with
    `state_changed=False` so the agent does not re-capture or re-perceive an unchanged scene.
    """
    print(f"moving {move}", flush=True)
    try:
        pick, grasp, place, release, carry = await _plan_grasps(rua, move, objects)
    except RuntimeError as error:
        outcome = f"failed: {error}"
        print(f"  {outcome}", flush=True)
        return ActionResult(outcome=outcome, state_changed=False)

    try:
        await _execute_pick_and_place(rua, move, pick, grasp, place, release, carry)
    except RuntimeError as error:
        outcome = f"failed: {error}"
        print(f"  {outcome}", flush=True)
        await rua.recover_and_go_home(OPEN)
        return ActionResult(outcome=outcome, state_changed=True)

    await rua.go_home()
    return ActionResult(outcome="executed", state_changed=True)
