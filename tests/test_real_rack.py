import math

import pytest

from hackathon.real_rack import (
    LOOP_HEIGHT,
    PITCH,
    PLATE,
    loops_spread,
    places,
    solve_lean,
    standing_plate,
)
from hackathon.scene_graph import SceneGraph

PX = 150.0  # pixels per pitch along the rack in the made-up image


def side_view(lean: float, shift: float = 12.0) -> tuple[list, tuple, tuple]:
    """Loops along +u with bases on one row (a front view), tops shifted `shift`
    pixels along the rack by perspective, and a plate leaning `lean` degrees."""
    loops = [
        (k, (100 + PX * (k - 1), 900.0 + 2 * k), (100 + PX * (k - 1) + shift, 500.0))
        for k in range(1, 7)
    ]
    radians = math.radians(lean)
    diameter = PLATE[0] / PITCH * PX
    foot = (100 + PX * 1.5, 905.0)
    top = (
        foot[0]
        + diameter * math.sin(radians)
        + shift * PLATE[0] / LOOP_HEIGHT * math.cos(radians),
        foot[1] - 600,
    )
    return loops, foot, top


@pytest.mark.parametrize("lean", [-14.0, 0.0, 20.0, 55.0])
def test_the_lean_comes_back_from_the_image_points(lean: float) -> None:
    loops, foot, top = side_view(lean)
    found, s_foot = solve_lean(loops, foot, top)
    assert found == pytest.approx(lean, abs=0.5)
    assert s_foot == pytest.approx(1.5, abs=0.05)


def test_uneven_loops_are_not_trusted() -> None:
    loops, _, _ = side_view(0.0)
    assert loops_spread(loops) < 0.05
    bunched = [(k, (100 + 20.0 * k, 900.0), top) for k, _, top in loops]
    bunched[5] = (6, (900.0, 900.0), loops[5][2])
    assert loops_spread(bunched) > 0.3


def test_a_plate_leaning_on_the_next_loop_tells_that_slot_how_to_lean() -> None:
    graph = SceneGraph(places())
    plate = standing_plate(graph, 20.0, 0.5)
    graph.observe([plate])
    dish = next(iter(graph.items.values()))
    assert graph.place_of(dish).name == "rack.slot_1"
    assert graph.leans_toward(dish).name == "rack.slot_2"
    assert graph.lean_needed(graph.place("rack.slot_2")) == 1
