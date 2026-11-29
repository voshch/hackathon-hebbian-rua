"""Teammate adapter hooks. Fill these in when switching off stubs.

Used only when --slots-from=teammate or --pick-from=teammate.
"""

from __future__ import annotations

from hackathon.agents.place.types import HeldItem, SlotPose


def slots_from_teammate(scenario: str) -> list[SlotPose]:
    """Call your teammate's slot module and map into SlotPose list.

    Replace the body of this function. Do not change the signature place uses.
    """
    raise NotImplementedError(
        "slots_from_teammate: wire your teammate's slot recognizer here "
        f"(scenario={scenario!r})"
    )


def held_item_from_teammate(scenario: str, item_id: str | None = None) -> HeldItem:
    """Call your teammate's pick module and map into a HeldItem.

    Replace the body of this function. Do not change the signature place uses.
    """
    raise NotImplementedError(
        "held_item_from_teammate: wire your teammate's pick result here "
        f"(scenario={scenario!r}, item_id={item_id!r})"
    )
