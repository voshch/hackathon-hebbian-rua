"""Shared object knowledge: how to find each object, pick it, and set it in each slot.

Entries are JSON files under kb/objects/ and kb/slots/. A solution keeps the RUA
action_sequence calls that worked, with poses in the frame of the thing it acted
on, so it replays wherever that thing is found next. Heights stay absolute.
"""

import json
import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class Look(BaseModel):
    """How to find a thing in a camera image."""

    description: str
    feature: str = Field(
        default="",
        description="a part whose direction from the center fixes the heading, "
        "empty when the thing looks the same from every side",
    )


class Anchor(BaseModel):
    """Tool xy in base-frame meters over a thing, and the thing's heading in degrees."""

    x: float
    y: float
    heading_degrees: float = 0.0

    def __str__(self) -> str:
        return (
            f"({self.x * 1000:.0f}, {self.y * 1000:.0f}) mm, "
            f"heading {self.heading_degrees:.0f} deg"
        )


class Solution(BaseModel):
    """One way that worked, its moves in the frame of the thing it acted on."""

    strategy: str
    when: str
    calls: list[dict[str, Any]]
    anchor: Anchor
    source: str
    recorded: str = Field(
        default_factory=lambda: datetime.now().isoformat("T", "seconds")
    )
    tries: int = 1
    successes: int = 1

    @property
    def score(self) -> float:
        return (self.successes + 1) / (self.tries + 2)

    @property
    def absolute(self) -> bool:
        """True when a joint goal ignores the anchor."""
        return "joints_degrees" in json.dumps(self.calls)


class ObjectEntry(BaseModel):
    name: str
    look: Look
    pick: list[Solution] = Field(default_factory=list)
    place: dict[str, list[Solution]] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class SlotEntry(BaseModel):
    name: str
    look: Look
    notes: list[str] = Field(default_factory=list)


def root() -> Path:
    override = os.environ.get("HACKATHON_KB")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "kb"


def key(name: str) -> str:
    """File name for a thing: lowercase words joined by underscores."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _path(kind: str, name: str) -> Path:
    return root() / kind / f"{key(name)}.json"


def _names(kind: str) -> list[str]:
    return sorted(path.stem for path in (root() / kind).glob("*.json"))


def objects() -> list[str]:
    return _names("objects")


def slots() -> list[str]:
    return _names("slots")


def load_object(name: str) -> ObjectEntry | None:
    path = _path("objects", name)
    return ObjectEntry.model_validate_json(path.read_text()) if path.is_file() else None


def load_slot(name: str) -> SlotEntry | None:
    path = _path("slots", name)
    return SlotEntry.model_validate_json(path.read_text()) if path.is_file() else None


def save(entry: ObjectEntry | SlotEntry) -> Path:
    path = _path("objects" if isinstance(entry, ObjectEntry) else "slots", entry.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(entry.model_dump_json(indent=2) + "\n")
    temporary.replace(path)
    return path


def ranked(solutions: list[Solution]) -> list[Solution]:
    """Best first, by successes over tries."""
    return sorted(solutions, key=lambda solution: solution.score, reverse=True)


def _wrap(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0


def _turn(x: float, y: float, degrees: float) -> tuple[float, float]:
    angle = math.radians(degrees)
    return (
        x * math.cos(angle) - y * math.sin(angle),
        x * math.sin(angle) + y * math.cos(angle),
    )


def _orientation(orientation: dict[str, Any], degrees: float) -> dict[str, Any]:
    if "quaternion" in orientation:
        x, y, z, w = orientation["quaternion"]
        half = math.radians(degrees) / 2
        s, c = math.sin(half), math.cos(half)
        return {
            "quaternion": [c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z]
        }
    approach = orientation["approach"]
    if approach == "forward":
        approach = [*_turn(1.0, 0.0, degrees), 0.0]
    elif isinstance(approach, list):
        approach = [*_turn(approach[0], approach[1], degrees), approach[2]]
    return {
        **orientation,
        "approach": approach,
        "jaw_yaw_degrees": _wrap(orientation["jaw_yaw_degrees"] + degrees),
    }


def _pose(pose: dict[str, Any], anchor: Anchor, into: bool) -> dict[str, Any]:
    px, py, pz = pose["position_mm"]
    ax, ay = anchor.x * 1000, anchor.y * 1000
    heading = anchor.heading_degrees
    if into:
        x, y = _turn(px - ax, py - ay, -heading)
        orientation = _orientation(pose["orientation"], -heading)
    else:
        x, y = _turn(px, py, heading)
        x, y = x + ax, y + ay
        orientation = _orientation(pose["orientation"], heading)
    return {
        **pose,
        "position_mm": [round(x, 1), round(y, 1), pz],
        "orientation": orientation,
    }


def _map(value: Any, anchor: Anchor, into: bool) -> Any:
    if isinstance(value, list):
        return [_map(item, anchor, into) for item in value]
    if not isinstance(value, dict):
        return value
    if "position_mm" in value and "orientation" in value:
        return _pose(value, anchor, into)
    return {name: _map(item, anchor, into) for name, item in value.items()}


def into_anchor(arguments: dict[str, Any], anchor: Anchor) -> dict[str, Any]:
    """Base-frame action_sequence arguments in the anchor's frame."""
    return _map(arguments, anchor, into=True)


def from_anchor(arguments: dict[str, Any], anchor: Anchor) -> dict[str, Any]:
    """Anchor-frame action_sequence arguments back in the base frame at anchor."""
    return _map(arguments, anchor, into=False)


def _solutions(
    title: str, solutions: list[Solution], anchor: Anchor | None
) -> list[str]:
    lines = []
    for number, solution in enumerate(ranked(solutions), 1):
        lines.append(
            f"{title} {number} ({solution.successes}/{solution.tries} worked, "
            f"{solution.source}): {solution.strategy} When: {solution.when}"
        )
        if anchor is not None:
            moves = [from_anchor(call, anchor) for call in solution.calls]
            lines.append(f"  action_sequence calls for here: {json.dumps(moves)}")
    return lines


def render(
    entry: ObjectEntry,
    anchor: Anchor | None = None,
    slot: str | None = None,
    slot_anchor: Anchor | None = None,
) -> str:
    """What the knowledge base knows about an object, for a model's context.

    With an anchor the recorded moves come out in the base frame for that spot.
    """
    look = entry.look
    lines = [f"The {entry.name}: {look.description}"]
    if look.feature:
        lines.append(f"Its heading points from its center to its {look.feature}.")
    if anchor is not None:
        lines.append(f"It was located at {anchor}.")
    lines.extend(_solutions("Pick", entry.pick, anchor))
    if entry.place:
        lines.append(f"It goes into: {', '.join(entry.place)}.")
    for name, solutions in entry.place.items():
        here = slot_anchor if name == slot else None
        lines.extend(_solutions(f"Place into {name}", solutions, here))
    lines.extend(f"Note: {note}" for note in entry.notes)
    return "\n".join(lines)
