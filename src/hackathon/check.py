"""Judge a sorting scenario from simulator ground truth: each block inside the pad named after it."""

import json
from dataclasses import dataclass

from hackathon import scenario as scenarios
from hackathon.service import objects_file

PAD_SUFFIX = "_pad"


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


def report() -> tuple[bool, list[str]]:
    """Whether every block sits in its pad, and one line per block, from the running stack."""
    try:
        record = json.loads(objects_file().read_text())
    except FileNotFoundError as error:
        raise RuntimeError(
            "no simulator ground truth, is a sim stack running? (hk up)"
        ) from error
    loaded = scenarios.load(record["scenario"])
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
