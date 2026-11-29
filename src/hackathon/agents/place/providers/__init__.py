"""Pluggable slot and pick providers for the place stage."""

from hackathon.agents.place.providers.pick import held_from, stub_hold_item
from hackathon.agents.place.providers.slots import slots_from, slots_from_truth

__all__ = [
    "held_from",
    "slots_from",
    "slots_from_truth",
    "stub_hold_item",
]
