import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hackathon import scenario
from hackathon.agents.rack_ducanh.agent import HELD, RackDucanh, spoken, where_to
from hackathon.lean import Standing, as_item, feet
from hackathon.scene_graph import Item, SceneGraph, dish_rack_places
from hackathon.watch import teed


@pytest.mark.parametrize(
    ("kind", "variant", "name"),
    [
        ("dish", "", "plate"),
        ("bowl", "shallow", "shallow bowl"),
        ("cup", "handle", "mug"),
        ("cup", "plain", "cup"),
        ("spoon", "tea", "teaspoon"),
        ("fork", "", "fork"),
    ],
)
def test_items_are_named_the_way_teach_and_the_knowledge_base_name_them(
    kind: str, variant: str, name: str
) -> None:
    assert spoken(Item("x", kind, 0, 0, 0, variant=variant)) == name


def test_gemini_is_told_where_the_plate_goes_and_how_it_must_lean() -> None:
    graph = SceneGraph(dish_rack_places(scenario.load("dish_rack")))
    slot_1, slot_2 = graph.place("rack.slot_1"), graph.place("rack.slot_2")
    axis = graph.slot_axis()
    foot = feet(slot_1, axis, 0.008, 18.0)[0]
    leaning = as_item(Standing(slot_1, 18.0, foot, 0.0), axis, 0.14, 0.008)
    graph.observe([leaning, Item("", "dish", 0.21, 0.02, 0.016)])
    plate = graph.items["dish_2"]
    text = where_to(graph, plate, slot_2)
    assert "the plate to move is at (0.210, 0.020)" in text
    assert "rack.slot_2" in text
    assert "must lean toward the next slot" in text


@pytest.mark.parametrize(
    ("opening", "held"),
    [(0.0, False), (0.07, True), (0.3, True), (1.0, False), (None, False)],
)
def test_held_means_closed_on_something(opening: float | None, held: bool) -> None:
    agent = RackDucanh.__new__(RackDucanh)  # only _holding is used
    state = SimpleNamespace(gripper_opening=opening)
    arm = SimpleNamespace(state=lambda: asyncio.sleep(0, state))
    agent.context = SimpleNamespace(station=SimpleNamespace(arm=lambda name: arm))
    assert asyncio.run(agent._holding()) is held
    assert HELD[0] < HELD[1]


def test_nested_teed_blocks_write_each_line_once(tmp_path: Path) -> None:
    log = tmp_path / "output.log"
    with teed(log), teed(log):
        print("once")
        sys.stdout.flush()
    assert log.read_text() == "once\n"
