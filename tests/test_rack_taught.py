import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hackathon import scenario
from hackathon.agents.rack_ducanh.agent import RackDucanh, spoken, where_to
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
    ("detail", "held"),
    [
        ("holding at 0.09, the jaws stopped on an object", True),
        ("Reached 0.000 rad", False),  # closed on nothing: after a release
    ],
)
def test_held_means_the_jaws_stopped_on_something(detail: str, held: bool) -> None:
    agent = RackDucanh.__new__(RackDucanh)  # only _holding is used
    closed = SimpleNamespace(detail=detail)
    agent._hand = SimpleNamespace(set_gripper=lambda *a, **k: asyncio.sleep(0, closed))
    assert asyncio.run(agent._holding()) is held


def test_nested_teed_blocks_write_each_line_once(tmp_path: Path) -> None:
    log = tmp_path / "output.log"
    with teed(log), teed(log):
        print("once")
        sys.stdout.flush()
    assert log.read_text() == "once\n"


def test_placing_tells_gemini_the_item_is_held_and_how_the_caddy_is_reached() -> None:
    graph = SceneGraph(dish_rack_places(scenario.load("dish_rack")))
    graph.observe([Item("", "fork", 0.27, 0.10, 0.008, yaw=88.0)])
    text = where_to(graph, graph.items["fork"], graph.place("rack.caddy"), held=True)
    assert "already held in the gripper" in text
    assert "0.270, 0.100" not in text  # not sent back to where it was picked
    assert "out of reach" in text and "lower to z=110 mm" in text
