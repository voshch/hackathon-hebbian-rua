from hackathon import scenario
from hackathon.check import dish, sorting

BLOCK_RESTING = 0.015


def positions(**blocks: tuple[float, float, float]) -> dict[str, list[float]]:
    loaded = scenario.load("sort_pads")
    placed = {item.name: [item.pos[0], item.pos[1], 0.001] for item in loaded.objects}
    placed.update({name: list(position) for name, position in blocks.items()})
    return placed


def test_scenario_start_has_every_block_off_its_pad() -> None:
    loaded = scenario.load("sort_pads")
    start = {
        item.name: [item.pos[0], item.pos[1], BLOCK_RESTING] for item in loaded.objects
    }
    placements = sorting(loaded, start)
    assert {placement.block for placement in placements} == {"red", "green", "blue"}
    assert not any(placement.inside for placement in placements)


def test_blocks_resting_on_their_pads_count_as_sorted() -> None:
    loaded = scenario.load("sort_pads")
    placed = positions(
        red=(0.19, 0.11, BLOCK_RESTING),
        green=(0.26, 0.02, BLOCK_RESTING),
        blue=(0.17, -0.12, BLOCK_RESTING),
    )
    assert all(placement.inside for placement in sorting(loaded, placed))


def test_held_block_above_its_pad_is_not_sorted() -> None:
    loaded = scenario.load("sort_pads")
    placed = positions(red=(0.18, 0.12, 0.08))
    red = next(p for p in sorting(loaded, placed) if p.block == "red")
    assert not red.inside


# Ninety degrees about X: the plate normal, local +Z, lies along -Y.
UPRIGHT = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0]
FLAT = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]


def _bodies() -> dict[str, dict[str, list[float]]]:
    """A fresh dish rack: the plate and the cutlery still on the tray."""
    resting = {
        "deep_plate": [0.210, 0.020, 0.008],
        "spoon": [0.375, 0.270, 0.008],
        "fork": [0.350, 0.270, 0.008],
        "teaspoon": [0.285, 0.270, 0.008],
        "knife": [0.320, 0.270, 0.008],
        "chopstick": [0.250, 0.270, 0.008],
    }
    return {name: {"pos": pos, "xmat": list(FLAT)} for name, pos in resting.items()}


def test_fresh_dish_rack_is_not_solved() -> None:
    loaded = scenario.load("dish_rack")
    checks = dish(loaded, _bodies())
    assert [item.name for item in checks] == [
        "plate",
        "spoon",
        "fork",
        "teaspoon",
        "knife",
        "chopstick",
    ]
    assert not any(item.ok for item in checks)


def test_upright_plate_in_the_near_slot_counts() -> None:
    loaded = scenario.load("dish_rack")
    bodies = _bodies()
    # The upright center is 1 cm toward -Y from the origin, on the slot center.
    bodies["deep_plate"] = {"pos": [0.230, -0.152, 0.140], "xmat": list(UPRIGHT)}
    plate = next(item for item in dish(loaded, bodies) if item.name == "plate")
    assert plate.ok


def test_flat_plate_over_the_slot_does_not_count() -> None:
    loaded = scenario.load("dish_rack")
    bodies = _bodies()
    bodies["deep_plate"] = {"pos": [0.230, -0.162, 0.090], "xmat": list(FLAT)}
    plate = next(item for item in dish(loaded, bodies) if item.name == "plate")
    assert not plate.ok


def test_utensil_inside_the_caddy_counts() -> None:
    loaded = scenario.load("dish_rack")
    bodies = _bodies()
    bodies["spoon"] = {"pos": [0.280, -0.050, 0.050], "xmat": list(FLAT)}
    spoon = next(item for item in dish(loaded, bodies) if item.name == "spoon")
    assert spoon.ok
    fork = next(item for item in dish(loaded, bodies) if item.name == "fork")
    assert not fork.ok
