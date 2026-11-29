"""Planning: Gemini reads the task, the image and the perceived scene and decides
what to move next, or that the task is done or blocked.

Gemini names objects by label; `resolve` turns its step into a concrete move
(where to put the object down and at what height), so the action layer needs no
knowledge of the task.
"""

import math
from dataclasses import dataclass
from typing import Literal

from google.genai import types
from pydantic import BaseModel

from hackathon.agents.blocks_ducanh.perceive import SceneObject
from hackathon.gemini import Gemini

REACH_X = (0.15, 0.31)
REACH_Y = (-0.16, 0.16)
MIN_RADIUS = 0.16
MAX_RADIUS = 0.31
SWEET_SPOT = (0.24, 0.0)
CLEARANCE_CAP = 0.08
SURFACE_MARGIN = 0.01
FREE_GRID = 0.02
FREE = "free"
POINT = "point"

PROMPT = """\
You control a robot arm with a two-finger gripper above a table. It can pick up
one movable object at a time and set it down somewhere. Positions are in meters
in the robot base frame: +x forward from the robot, +y to its left. The arm
reaches an arc roughly {r_min:.2f} to {r_max:.2f} m from the base (best near
x 0.22 to 0.28, y -0.12 to 0.12; tall stacks are harder to reach very close to
the base).

Task: {task}

Objects seen now (the attached image is the same top-down view):
{objects}

Steps already tried this run, oldest first:
{history}

First decide the status, judging by the objects and the image:
- "done": the task is complete (give the reason and no steps).
- "blocked": the task cannot be completed (give the reason and no steps).
- "continue": more steps are needed; list the pick-and-place steps still needed,
  in order. Only the first step runs before re-evaluating, so put the next step
  first.

For each step:
- pick: the exact label of a movable object with nothing resting on top of it
  (always unstack top-down).
- place_on: the exact label of the object or region to set it on (its center,
  shifted by x_cm, y_cm, usually 0); or "free" for clear reachable table space
  chosen for you (x_cm, y_cm ignored); or "point" to set it at the table
  position x_cm, y_cm given in centimeters.
If a target is blocked by something that has to move, move that first, for
example to "free". Do not repeat a step that failed the same way twice."""


class Step(BaseModel):
    pick: str
    place_on: str
    x_cm: float
    y_cm: float


class Decision(BaseModel):
    status: Literal["continue", "done", "blocked"]
    reason: str
    steps: list[Step]


@dataclass(frozen=True)
class Move:
    """Pick `obj` and set it down centered on (x, y) on a surface `surface` meters high."""

    obj: SceneObject
    target: str
    x: float
    y: float
    surface: float

    def __str__(self) -> str:
        return (
            f"{self.obj} -> {self.target} "
            f"({self.x:.3f}, {self.y:.3f}, surface {self.surface:.3f})"
        )


def describe(objects: dict[str, SceneObject]) -> str:
    lines = []
    for o in objects.values():
        where = f"on {o.resting_on}" if o.resting_on else "on the table"
        lines.append(
            f"- {o.label}: {o.description}, {o.color}, "
            f"{'movable' if o.movable else 'not movable'}, "
            f"center ({o.x:.3f}, {o.y:.3f}), "
            f"footprint {o.size_x * 100:.1f} x {o.size_y * 100:.1f} cm, "
            f"height {o.height * 100:.1f} cm, {where}"
        )
    return "\n".join(lines) or "(nothing seen)"


async def plan(
    gemini: Gemini,
    task: str,
    jpeg: bytes,
    objects: dict[str, SceneObject],
    history: list[str],
) -> Decision:
    """Gemini's verdict on the task and the steps it still needs."""
    prompt = PROMPT.format(
        r_min=MIN_RADIUS,
        r_max=MAX_RADIUS,
        task=task,
        objects=describe(objects),
        history="\n".join(f"- {line}" for line in history) or "(none)",
    )
    return await gemini.ask(
        [types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), prompt], Decision
    )


def surface_at(
    objects: dict[str, SceneObject],
    x: float,
    y: float,
    moving: SceneObject,
    *,
    margin: float = SURFACE_MARGIN,
) -> float:
    """Height of the highest object under (x, y) other than the one moving, 0 for table."""
    return max(
        (
            o.top
            for o in objects.values()
            if o is not moving and o.contains(x, y, margin=margin)
        ),
        default=0.0,
    )


def free_spot(
    objects: dict[str, SceneObject], moving: SceneObject
) -> tuple[float, float]:
    """A reachable, central table point clear of every other object."""
    others = [o for o in objects.values() if o is not moving]

    def clearance(point: tuple[float, float]) -> float:
        return min(
            (
                math.dist(point, (o.x, o.y)) - math.hypot(o.size_x, o.size_y) / 2
                for o in others
            ),
            default=math.inf,
        )

    def score(point: tuple[float, float]) -> tuple[float, float]:
        # Once clear by CLEARANCE_CAP, prefer spots near the workspace center over edges.
        return (min(clearance(point), CLEARANCE_CAP), -math.dist(point, SWEET_SPOT))

    steps_x = round((REACH_X[1] - REACH_X[0]) / FREE_GRID)
    steps_y = round((REACH_Y[1] - REACH_Y[0]) / FREE_GRID)
    grid = [
        (x, y)
        for i in range(steps_x + 1)
        for j in range(steps_y + 1)
        if MIN_RADIUS
        <= math.hypot(x := REACH_X[0] + i * FREE_GRID, y := REACH_Y[0] + j * FREE_GRID)
        <= MAX_RADIUS
        and not (x < 0.18 and abs(y) < 0.06)
    ]
    return max(grid, key=score)


def resolve(step: Step, objects: dict[str, SceneObject]) -> Move:
    """The concrete move for a planned step. ValueError when it cannot be done."""
    obj = objects.get(step.pick)
    if obj is None:
        raise ValueError(f"no object labeled {step.pick!r}")
    if not obj.movable:
        raise ValueError(f"{step.pick!r} is not movable")
    on_top = [o.label for o in objects.values() if o.resting_on == obj.label]
    if on_top:
        raise ValueError(
            f"cannot pick {obj.label!r} while {', '.join(on_top)} rests on it; "
            "move what is on top first"
        )
    place = step.place_on.strip()
    if place == FREE:
        x, y = free_spot(objects, obj)
        target = "free table"
        surface = surface_at(objects, x, y, obj)
    elif place == POINT:
        x, y = step.x_cm / 100, step.y_cm / 100
        target = "table point"
        surface = surface_at(objects, x, y, obj)
    else:
        on = objects.get(place)
        if on is None:
            raise ValueError(f"no place labeled {place!r}")
        if on is obj:
            raise ValueError(f"cannot put {obj.label!r} on itself")
        x, y = on.x + step.x_cm / 100, on.y + step.y_cm / 100
        target = on.label
        surface = surface_at(objects, x, y, obj)
        if on.contains(x, y, margin=SURFACE_MARGIN):
            surface = max(surface, on.top)
    return Move(obj, target, x, y, surface)
