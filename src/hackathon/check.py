"""Judge a scenario from simulator ground truth.

Sorting: each block inside the pad named after it.
Dish rack: the deep plate upright in the near upper slot, and each utensil
inside the caddy. Bowls, cups, and the lunchbox are not part of this check.
"""

import json
import math
from dataclasses import dataclass

from hackathon import scenario as scenarios
from hackathon.service import objects_file

PAD_SUFFIX = "_pad"
# The plate mesh origin is the center of its bottom face, and the plate is 2 cm tall.
PLATE_CENTER_Z = 0.010
# Local +Z is the plate normal. Upright means that axis is within 30 degrees of horizontal.
UPRIGHT_NORMAL_Z = 0.5
UTENSILS = ("spoon", "fork", "teaspoon", "knife", "chopstick")
PLATE_BODY = "deep_plate"


@dataclass(frozen=True)
class Placement:
    block: str
    pad: str
    offset_mm: tuple[float, float]
    height_mm: float
    inside: bool


def sorting(
    loaded: scenarios.Scenario, positions: dict[str, list[float]]
) -> list[Placement]:
    """One placement per block that has a pad named <block>_pad."""
    objects = {item.name: item for item in loaded.objects}
    placements = []
    for pad in objects.values():
        if not pad.name.endswith(PAD_SUFFIX):
            continue
        block = objects.get(pad.name.removesuffix(PAD_SUFFIX))
        if block is None:
            continue
        bx, by, bz = positions[block.name]
        px, py, _ = positions[pad.name]
        dx, dy = bx - px, by - py
        resting = bz <= block.height * 1.5
        inside = abs(dx) <= pad.size[0] / 2 and abs(dy) <= pad.size[1] / 2 and resting
        placements.append(
            Placement(block.name, pad.name, (dx * 1000, dy * 1000), bz * 1000, inside)
        )
    return placements


@dataclass(frozen=True)
class DishCheck:
    name: str
    destination: str
    ok: bool
    detail: str


def _box(loaded: scenarios.Scenario, name: str) -> scenarios.SceneObject:
    for item in loaded.objects:
        if item.name == name:
            return item
    raise RuntimeError(f"scenario {loaded.name} has no {name}")


def _near_slot(
    loaded: scenarios.Scenario,
) -> tuple[float, float, float, float, float, float, float]:
    """Inner opening of the slot between the first two tines, and the board top.

    Returns x_lo, x_hi, y_lo, y_hi, board_top, center_x, center_y.
    """
    near = _box(loaded, "rack_tine_1")
    far = _box(loaded, "rack_tine_2")
    board = _box(loaded, "rack_upper_board")
    y_hi = near.pos[1] - near.size[1] / 2
    y_lo = far.pos[1] + far.size[1] / 2
    half_x = near.size[0] / 2
    x_lo = near.pos[0] - half_x
    x_hi = near.pos[0] + half_x
    board_top = board.pos[2] + board.size[2] / 2
    return x_lo, x_hi, y_lo, y_hi, board_top, near.pos[0], (y_lo + y_hi) / 2


def _caddy(
    loaded: scenarios.Scenario,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Inner opening of the utensil cup.

    Returns x_lo, x_hi, y_lo, y_hi, floor_top, wall_top, center_x, center_y.
    """
    floor = _box(loaded, "rack_caddy_floor")
    front = _box(loaded, "rack_caddy_front")
    back = _box(loaded, "rack_caddy_back")
    near = _box(loaded, "rack_caddy_near")
    far = _box(loaded, "rack_caddy_far")
    return (
        front.pos[0] + front.size[0] / 2,
        back.pos[0] - back.size[0] / 2,
        far.pos[1] + far.size[1] / 2,
        near.pos[1] - near.size[1] / 2,
        floor.pos[2] + floor.size[2] / 2,
        near.pos[2] + near.size[2] / 2,
        floor.pos[0],
        floor.pos[1],
    )


def _plate_center(
    pos: list[float], xmat: list[float]
) -> tuple[float, float, float, float]:
    """World center of the plate, and the vertical part of its normal."""
    rotation = (
        (xmat[0], xmat[1], xmat[2]),
        (xmat[3], xmat[4], xmat[5]),
        (xmat[6], xmat[7], xmat[8]),
    )
    center = tuple(pos[axis] + rotation[axis][2] * PLATE_CENTER_Z for axis in range(3))
    return center[0], center[1], center[2], rotation[2][2]


def dish(
    loaded: scenarios.Scenario, bodies: dict[str, dict[str, list[float]]]
) -> list[DishCheck]:
    """Plate upright in the near slot, and each utensil down inside the caddy."""
    x_lo, x_hi, y_lo, y_hi, board_top, slot_x, slot_y = _near_slot(loaded)
    cx_lo, cx_hi, cy_lo, cy_hi, floor_top, wall_top, caddy_x, caddy_y = _caddy(loaded)
    checks: list[DishCheck] = []
    plate = bodies.get(PLATE_BODY)
    if plate is None:
        checks.append(
            DishCheck("plate", "slot", False, "missing from the ground truth")
        )
    else:
        px, py, pz, normal_z = _plate_center(plate["pos"], plate["xmat"])
        upright = abs(normal_z) <= UPRIGHT_NORMAL_Z
        in_slot = x_lo <= px <= x_hi and y_lo <= py <= y_hi and pz > board_top
        lean = math.degrees(math.asin(min(1.0, abs(normal_z))))
        checks.append(
            DishCheck(
                "plate",
                "slot",
                upright and in_slot,
                f"center ({(px - slot_x) * 1000:+.0f}, {(py - slot_y) * 1000:+.0f}) mm, "
                f"normal {lean:.0f} deg above horizontal",
            )
        )
    for name in UTENSILS:
        body = bodies.get(name)
        if body is None:
            checks.append(
                DishCheck(name, "caddy", False, "missing from the ground truth")
            )
            continue
        x, y, z = body["pos"]
        inside = (
            cx_lo <= x <= cx_hi
            and cy_lo <= y <= cy_hi
            and floor_top - 0.002 <= z <= wall_top
        )
        checks.append(
            DishCheck(
                name,
                "caddy",
                inside,
                f"offset ({(x - caddy_x) * 1000:+.0f}, {(y - caddy_y) * 1000:+.0f}) mm, "
                f"height {(z - floor_top) * 1000:.0f} mm",
            )
        )
    return checks


def _lines(ok: bool, name: str, destination: str, detail: str) -> str:
    return f"{'ok  ' if ok else 'MISS'} {name:10s} -> {destination:6s} {detail}"


def report() -> tuple[bool, list[str]]:
    """Whether the running scenario is solved, and one line per checked item."""
    try:
        record = json.loads(objects_file().read_text())
    except FileNotFoundError as error:
        raise RuntimeError(
            "no simulator ground truth, is a sim stack running? (hk up)"
        ) from error
    loaded = scenarios.load(record["scenario"])
    if loaded.name == "dish_rack":
        checks = dish(loaded, record.get("bodies", {}))
        lines = [
            _lines(item.ok, item.name, item.destination, item.detail) for item in checks
        ]
        return all(item.ok for item in checks), lines
    placements = sorting(loaded, record["objects"])
    if not placements:
        raise RuntimeError(
            f"scenario {loaded.name} has no <block>{PAD_SUFFIX} pairs to check"
        )
    lines = [
        f"{'ok  ' if placement.inside else 'MISS'} {placement.block:8s} -> {placement.pad:10s}"
        f" offset ({placement.offset_mm[0]:+.0f}, {placement.offset_mm[1]:+.0f}) mm,"
        f" height {placement.height_mm:.0f} mm"
        for placement in placements
    ]
    return all(placement.inside for placement in placements), lines
