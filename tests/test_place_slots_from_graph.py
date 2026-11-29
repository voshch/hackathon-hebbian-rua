import pytest

from hackathon import scenario
from hackathon.agents.place.adapters import slot_poses
from hackathon.agents.place.providers.slots import slots_from_truth
from hackathon.scene_graph import Item, SceneGraph, dish_rack_places


def test_the_graph_gives_place_the_same_slots_as_the_truth_stub() -> None:
    graph = SceneGraph(dish_rack_places(scenario.load("dish_rack")))
    truth = {slot.slot_id: slot for slot in slots_from_truth("dish_rack")}
    mine = {slot.slot_id: slot for slot in slot_poses(graph)}
    assert mine.keys() == truth.keys()
    for slot_id, slot in mine.items():
        expected = truth[slot_id]
        assert (slot.x, slot.y) == pytest.approx((expected.x, expected.y), abs=1e-3)
        assert slot.z == pytest.approx(expected.z, abs=0.01)  # caddy floor: 7 mm
        assert slot.accepts == expected.accepts


def test_a_standing_plate_makes_its_slot_occupied() -> None:
    graph = SceneGraph(dish_rack_places(scenario.load("dish_rack")))
    slot = graph.place("rack.slot_1")
    graph.observe(
        [
            Item(
                "",
                "dish",
                slot.x,
                slot.y,
                0.15,
                upright=True,
                length=0.14,
                top=(0, 0, 1),
            )
        ]
    )
    occupied = {slot.slot_id: slot.occupied for slot in slot_poses(graph)}
    assert occupied["upper_slot_0"]
    assert not occupied["upper_slot_1"]


def test_a_plate_with_an_unknown_lean_still_takes_its_slot() -> None:
    from hackathon.observe import unsure

    graph = SceneGraph(dish_rack_places(scenario.load("dish_rack")))
    slot = graph.place("rack.slot_4")
    plate = Item(
        "", "dish", 0.40, -0.40, 0.30, upright=True, length=0.14, top=(0.5, 0, 0.8)
    )
    unsure(plate, slot, 0.14)
    graph.observe([plate])
    dish = next(iter(graph.items.values()))
    assert graph.place_of(dish) == slot
    assert {s.slot_id: s.occupied for s in slot_poses(graph)}["upper_slot_3"]
