from hackathon import scenario
from hackathon.check import sorting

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
