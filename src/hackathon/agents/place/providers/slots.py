"""Slot providers: truth from scenario.toml, or teammate adapter."""

from __future__ import annotations

from hackathon.agents.place.adapters import slots_from_teammate
from hackathon.agents.place.config import (
    PLATE_RACK_BODY,
    PLATE_RACK_SLOT_OFFSETS,
)
from hackathon.agents.place.types import SlotPose
from hackathon.scenario import load as load_scenario


def slots_from(source: str, scenario: str) -> list[SlotPose]:
    if source == "truth":
        return slots_from_truth(scenario)
    if source == "teammate":
        return slots_from_teammate(scenario)
    raise ValueError(f"unknown --slots-from={source!r}; use truth or teammate")


def slots_from_truth(scenario: str) -> list[SlotPose]:
    """Derive destinations from the scenario file. No Gemini."""
    if scenario == "plate_rack":
        return _plate_rack_slots(scenario)
    if scenario == "dish_rack":
        return _dish_rack_slots(scenario)
    raise ValueError(f"no truth slot map for scenario {scenario!r}")


def _plate_rack_slots(scenario: str) -> list[SlotPose]:
    scene = load_scenario(scenario)
    rack = next(obj for obj in scene.objects if obj.name == PLATE_RACK_BODY)
    rx, ry = float(rack.pos[0]), float(rack.pos[1])
    rz = float(rack.pos[2]) if len(rack.pos) > 2 else 0.0
    slots: list[SlotPose] = []
    for slot_id, dx, dy, dz, accepts in PLATE_RACK_SLOT_OFFSETS:
        slots.append(
            SlotPose(
                slot_id=slot_id,
                accepts=list(accepts),
                x=rx + dx,
                y=ry + dy,
                z=rz + dz,
                yaw=0.0,
                occupied=False,
            )
        )
    return slots


def _dish_rack_slots(scenario: str) -> list[SlotPose]:
    """Upper plate slots, caddy, lower-grid central spot, and two bowl bays."""
    scene = load_scenario(scenario)
    by_name = {obj.name: obj for obj in scene.objects}
    slots: list[SlotPose] = []

    # Plate slots: midpoints between consecutive upper tines.
    tines = [by_name[f"rack_tine_{i}"] for i in range(1, 6)]
    for index in range(len(tines) - 1):
        a, b = tines[index], tines[index + 1]
        slots.append(
            SlotPose(
                slot_id=f"upper_slot_{index}",
                accepts=["plate"],
                x=float(a.pos[0]),
                y=(float(a.pos[1]) + float(b.pos[1])) / 2.0,
                z=float(a.pos[2]),
                yaw=0.0,
                occupied=False,
            )
        )

    floor = by_name["rack_caddy_floor"]
    slots.append(
        SlotPose(
            slot_id="caddy",
            accepts=["fork", "spoon", "teaspoon", "knife", "chopstick"],
            x=float(floor.pos[0]),
            y=float(floor.pos[1]),
            z=float(floor.pos[2]) + float(floor.size[2]) / 2.0 + 0.02,
            yaw=0.0,
            occupied=False,
        )
    )

    # Wire-grid central spot: centre of the lower board / wire cross.
    lower = by_name["rack_lower_board"]
    slots.append(
        SlotPose(
            slot_id="grid_center",
            accepts=["plate", "bowl", "cup", "mug"],
            x=float(lower.pos[0]),
            y=float(lower.pos[1]),
            z=float(lower.pos[2]) + float(lower.size[2]) / 2.0 + 0.01,
            yaw=0.0,
            occupied=False,
        )
    )

    # Bowl bays either side of the divider (for completeness; set_in_central_spot
    # uses grid_center, insert uses upper slots).
    split = by_name["rack_bowl_split"]
    near = by_name["rack_lower_near"]
    far = by_name["rack_lower_far"]
    slots.append(
        SlotPose(
            slot_id="bay_near",
            accepts=["bowl"],
            x=float(split.pos[0]),
            y=(float(near.pos[1]) + float(split.pos[1])) / 2.0,
            z=float(lower.pos[2]) + float(lower.size[2]) / 2.0 + 0.02,
            yaw=0.0,
            occupied=False,
        )
    )
    slots.append(
        SlotPose(
            slot_id="bay_far",
            accepts=["bowl"],
            x=float(split.pos[0]),
            y=(float(far.pos[1]) + float(split.pos[1])) / 2.0,
            z=float(lower.pos[2]) + float(lower.size[2]) / 2.0 + 0.02,
            yaw=0.0,
            occupied=False,
        )
    )
    return slots
