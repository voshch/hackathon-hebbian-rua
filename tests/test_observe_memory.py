import io

from PIL import Image

from hackathon import scenario
from hackathon.camera import Camera
from hackathon.observe import not_in_view_slots
from hackathon.scene_graph import Item, SceneGraph, dish_rack_places

SCENE = scenario.load("dish_rack")


def fork_at(x: float = 0.27, y: float = 0.10) -> Item:
    return Item("", "fork", x, y, 0.008, yaw=90.0)


def test_an_item_the_last_look_missed_is_not_the_next_move() -> None:
    graph = SceneGraph(dish_rack_places(SCENE))
    graph.observe([fork_at()])
    assert graph.next_move()[0].id == "fork"
    graph.observe([])  # moved, taken, or hidden
    assert graph.next_move() is None
    assert ("missing", "fork", "not seen since look 1") in graph.relations()
    graph.observe([fork_at(0.28, 0.11)])  # seen again near where it was
    assert graph.next_move()[0].id == "fork"
    assert not graph.missing(graph.items["fork"])


def test_a_placed_plate_the_camera_does_not_see_in_its_slot_is_dropped() -> None:
    graph = SceneGraph(dish_rack_places(SCENE))
    graph.observe([Item("", "dish", 0.21, 0.02, 0.016)])
    graph.placed("dish", graph.place("rack.slot_1"), upright=True)
    graph.observe([])  # the look's plate fits found nothing in slot_1
    out = io.BytesIO()
    Image.new("RGB", (640, 480)).save(out, "JPEG")
    frames = [("top", out.getvalue(), Camera.simulated(SCENE))]
    assert not_in_view_slots(graph, frames, 0.14) == ["dish"]
    assert "dish" not in graph.items
