"""Perception: Gemini lists whatever is on the table, Camera puts it in the robot frame.

Nothing here knows the task: objects get free-form labels, a footprint from their
bounding box and a height, so the planner can reason about any scene.
"""

import io
from dataclasses import dataclass

from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from hackathon.camera import Camera
from hackathon.gemini import Gemini

MIN_SIZE = 0.005

PROMPT = """\
A camera looks straight down at a table in front of a robot arm. List every
distinct object or marked region on the table that a task might refer to: things
the arm could pick up, and places things could be put (pads, mats, containers,
trays, racks, other objects). Ignore the robot itself. For scale, the robot
arm's base is about 10 cm wide and its gripper is about 5 cm wide. For each give:
- label: short and unique, such as "red block" or "blue pad"; number look-alikes
  ("red block 1", "red block 2").
- description: a few words on its shape and material (say "cube" when it is a cube).
- color: one lowercase basic color word.
- movable: true if a small two-finger gripper could pick it up and carry it;
  false for flat marks, fixtures and anything large or fixed.
- box: its tight bounding box [ymin, xmin, ymax, xmax], normalized to 0-1000.
- height_cm: its own height in centimeters (0 for flat marks).
- resting_on: the label of the listed object it sits on, or "" for the table."""


class Detection(BaseModel):
    label: str
    description: str
    color: str
    movable: bool
    box: list[int] = Field(min_length=4, max_length=4)
    height_cm: float
    resting_on: str


class Detections(BaseModel):
    objects: list[Detection]


@dataclass(frozen=True)
class SceneObject:
    """One thing on the table, in meters in the robot base frame (+x forward, +y left)."""

    label: str
    description: str
    color: str
    movable: bool
    x: float
    y: float
    size_x: float
    size_y: float
    height: float
    base: float = 0.0
    resting_on: str = ""

    @property
    def top(self) -> float:
        return self.base + self.height

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            abs(x - self.x) <= self.size_x / 2 + margin
            and abs(y - self.y) <= self.size_y / 2 + margin
        )

    def __str__(self) -> str:
        return f"{self.label} ({self.x:.3f}, {self.y:.3f})"


def bases(heights: dict[str, float], supports: dict[str, str]) -> dict[str, float]:
    """Height of the surface each object rests on, following resting_on chains.
    Unknown supports and cycles count as the table."""
    result: dict[str, float] = {}

    def base(label: str, seen: frozenset[str]) -> float:
        if label in result:
            return result[label]
        seen = seen | {label}
        support = supports.get(label, "")
        if support not in heights or support in seen:
            value = 0.0
        else:
            value = base(support, seen) + heights[support]
        result[label] = value
        return value

    for label in heights:
        base(label, frozenset())
    return result


def _unique(label: str, taken: set[str]) -> str:
    label = label.strip() or "object"
    candidate, number = label, 2
    while candidate in taken:
        candidate, number = f"{label} {number}", number + 1
    taken.add(candidate)
    return candidate


def _project_box(
    camera: Camera, box: list[int], size: tuple[int, int], z: float
) -> tuple[float, float, float, float]:
    width, height = size
    ymin, xmin, ymax, xmax = box

    def table(column: float, row: float) -> tuple[float, float]:
        return camera.table_point((column / 1000 * width, row / 1000 * height), size, z)

    x, y = table((xmin + xmax) / 2, (ymin + ymax) / 2)
    (x1, y1), (x2, y2) = table(xmin, ymin), table(xmax, ymax)
    return x, y, max(abs(x1 - x2), MIN_SIZE), max(abs(y1 - y2), MIN_SIZE)


def _is_cube(label: str, description: str) -> bool:
    return "cube" in label.lower() or "cube" in description.lower()


async def perceive(
    gemini: Gemini, jpeg: bytes, camera: Camera
) -> dict[str, SceneObject]:
    """Everything on the table in a top-camera JPEG frame, by label."""
    size = Image.open(io.BytesIO(jpeg)).size
    seen = await gemini.ask(
        [types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), PROMPT],
        Detections,
    )
    taken: set[str] = set()
    found = [(_unique(item.label, taken), item) for item in seen.objects]
    heights = {label: max(item.height_cm, 0.0) / 100 for label, item in found}
    supports = {label: item.resting_on.strip() for label, item in found}
    under = bases(heights, supports)

    # For cubes, the projected top-face width is far more accurate than a monocular height guess.
    for label, item in found:
        if _is_cube(label, item.description):
            _, _, sx, sy = _project_box(
                camera, item.box, size, under[label] + heights[label]
            )
            heights[label] = (sx + sy) / 2
    under = bases(heights, supports)

    objects = {}
    for label, item in found:
        top = under[label] + heights[label]
        x, y, size_x, size_y = _project_box(camera, item.box, size, top)
        objects[label] = SceneObject(
            label=label,
            description=item.description.strip(),
            color=item.color.strip().lower(),
            movable=item.movable,
            x=x,
            y=y,
            size_x=size_x,
            size_y=size_y,
            height=heights[label],
            base=under[label],
            resting_on=supports[label] if supports[label] in heights else "",
        )
    return objects
