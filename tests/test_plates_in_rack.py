import asyncio
import io

import numpy as np
import pytest
from PIL import Image

from hackathon import observe, scenario
from hackathon.camera import Camera
from hackathon.lean import Standing
from hackathon.scene_graph import Item, SceneGraph, dish_rack_places

SCENE = scenario.load("dish_rack")
SIZE = (640, 480)


def frame() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", SIZE).save(out, "JPEG")
    return out.getvalue()


def box_at(camera: Camera, x: float, y: float) -> tuple[float, float, float, float]:
    u, v = camera.pixels(np.array([[x, y, 0.15]]), SIZE)[0]
    return (u - 20, v - 40, u + 20, v + 40)


def test_only_plate_boxes_over_the_rack_are_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = SceneGraph(dish_rack_places(SCENE))
    top = Camera.simulated(SCENE)
    slot = graph.place("rack.slot_2")
    plate = Item("", "dish", slot.x, slot.y, 0.15)
    over_rack = Standing(slot, 5.0, 0.0, 1.0, box_at(top, slot.x, slot.y))
    over_tray = Standing(slot, 5.0, 0.0, 1.0, box_at(top, 0.30, 0.25))
    asked = []

    async def boxes(*args: object) -> list[tuple[Item, Standing]]:
        asked.append(args)
        return [(plate, over_rack), (plate, over_tray)]

    monkeypatch.setattr(observe, "standing_plates", boxes)
    kept = asyncio.run(
        observe._plates_in_rack(None, frame(), top, graph, (0.14, 0.008))
    )
    assert [fitted for _, fitted in kept] == [over_rack]

    away = Camera(
        position=np.array(
            [0.3, 0.6, 0.3]
        ),  # behind the tray, looking away from the rack
        rotation=Camera.simulated(SCENE).rotation @ np.diag([-1.0, -1.0, 1.0]),
        fovy_degrees=50.0,
    )
    asked.clear()
    assert (
        asyncio.run(observe._plates_in_rack(None, frame(), away, graph, (0.14, 0.008)))
        == []
    )
    assert asked == []  # no slot in view: Gemini is not asked
