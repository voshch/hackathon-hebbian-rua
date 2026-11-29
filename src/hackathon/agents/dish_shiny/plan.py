"""Order the dish rack: pick then place, spoon first and the plate last.

A piece whose tool point sits outside the downward reach this arm has already
used is left out, with the reason printed. Each piece that is planned may be
tried once more after a failure, and then not again.
"""

import math
from dataclasses import dataclass

from hackathon.agents.dish_shiny.act import drop_pose, handle_pose
from hackathon.agents.dish_shiny.config import (
    CUTLERY_THICKNESS,
    REACH_MAX_METERS,
    REACH_MIN_METERS,
)
from hackathon.agents.dish_shiny.dish_rack import DEFAULTS, Item, remembered_tool
from hackathon.agents.dish_shiny.perceive import Utensil

ORDER = ("spoon", "fork", "teaspoon", "knife", "chopstick", "plate")
# One retry: the first attempt, then a single repeat, then the next piece.
MAX_RETRIES = 1
# Same release height put() uses for the plate.
PLATE_DROP_Z = 0.10


@dataclass(frozen=True)
class DishStep:
    """One pick or place. retries is how many repeats are still allowed."""

    action: str
    target: str
    x: float
    y: float
    z: float
    jaw_yaw_degrees: float
    retries: int = MAX_RETRIES


@dataclass(frozen=True)
class Skip:
    target: str
    reason: str


def _plate() -> Item:
    for item in DEFAULTS:
        if item.kind == "plate":
            return item
    raise RuntimeError("the dish defaults have no plate")


def reach_reason(x: float, y: float, what: str) -> str:
    """Empty when the tool point is inside the downward reach, else why not."""
    distance = math.hypot(x, y)
    place = f"{what} at ({x:.3f}, {y:.3f}) is {distance:.3f} m from the base"
    if distance < REACH_MIN_METERS:
        return f"{place}, inside {REACH_MIN_METERS:.3f} m"
    if distance > REACH_MAX_METERS:
        return f"{place}, past {REACH_MAX_METERS:.3f} m"
    return ""


def _cutlery_steps(item: Utensil) -> tuple[DishStep, DishStep, str]:
    pose = handle_pose(
        item.x, item.y, item.z, CUTLERY_THICKNESS[item.kind], item.yaw_degrees
    )
    drop = drop_pose(pose.jaw_yaw_degrees)
    reasons = [
        reason
        for reason in (
            reach_reason(pose.x, pose.y, "pick"),
            reach_reason(drop.x, drop.y, "caddy drop"),
        )
        if reason
    ]
    pick = DishStep(
        "pick", item.kind, pose.x, pose.y, pose.grasp_z, pose.jaw_yaw_degrees
    )
    place = DishStep(
        "place", item.kind, drop.x, drop.y, drop.drop_z, drop.jaw_yaw_degrees
    )
    return pick, place, "; ".join(reasons)


def _plate_steps(plate: Item) -> tuple[DishStep, DishStep, str]:
    x, y, low = remembered_tool(plate)
    parked = Item(
        plate.name,
        plate.kind,
        plate.dest_x,
        plate.dest_y,
        plate.radius,
        plate.height,
        0.0,
        0.0,
    )
    dest_x, dest_y, dest_low = remembered_tool(parked)
    reasons = [
        reason
        for reason in (
            reach_reason(x, y, "pick"),
            reach_reason(dest_x, dest_y, "slot"),
        )
        if reason
    ]
    pick = DishStep("pick", "plate", x, y, low, 90.0)
    place = DishStep(
        "place", "plate", dest_x, dest_y, max(dest_low, PLATE_DROP_Z), 90.0
    )
    return pick, place, "; ".join(reasons)


def build(
    utensils: list[Utensil], plate: Item | None = None
) -> tuple[list[DishStep], list[Skip]]:
    """Pick then place each piece. Unreachable pieces are skipped, not moved later."""
    by_kind = {item.kind: item for item in utensils}
    steps: list[DishStep] = []
    skipped: list[Skip] = []
    chosen = plate or _plate()
    for kind in ORDER:
        if kind == "plate":
            pick, place, reason = _plate_steps(chosen)
        else:
            item = by_kind.get(kind)
            if item is None:
                reason = "not in the scene"
                print(f"skipping {kind}: {reason}", flush=True)
                skipped.append(Skip(kind, reason))
                continue
            pick, place, reason = _cutlery_steps(item)
        if reason:
            print(f"skipping {kind}: {reason}", flush=True)
            skipped.append(Skip(kind, reason))
            continue
        print(
            f"plan {pick.action} {kind} at {pick.x:.3f}, {pick.y:.3f} z {pick.z:.3f}",
            flush=True,
        )
        print(
            f"plan {place.action} {kind} at {place.x:.3f}, {place.y:.3f} z {place.z:.3f}",
            flush=True,
        )
        steps.extend((pick, place))
    return steps, skipped


def main() -> None:
    """Plan the scene poses, without calling Gemini or moving the arm."""
    from hackathon.agents.dish_shiny.perceive import scene_truth

    truth = scene_truth()
    utensils = [
        Utensil(kind, x, y, z, yaw, "scene") for kind, (x, y, z, yaw) in truth.items()
    ]
    build(utensils)


if __name__ == "__main__":
    main()
