"""Perception: Gemini points at blocks and pads, the camera locates them on the table."""

import io
from dataclasses import dataclass
from typing import Literal

from google.genai import types
from PIL import Image
from pydantic import BaseModel

from hackathon.camera import Camera
from hackathon.gemini import Gemini

BLOCK_TOP_METERS = 0.03

PROMPT = (
    "The image looks straight down at a table with a robot arm. Point to every small "
    "cube block and every flat square pad on the table, not the robot. For each, give "
    "a short unique label made of its color and kind (for example 'red block', 'red "
    "pad'), its kind, its color, and its center point as [y, x] normalized to 0-1000."
)


class SeenObject(BaseModel):
    label: str
    kind: Literal["block", "pad"]
    color: str
    point: list[int]


class Seen(BaseModel):
    objects: list[SeenObject]


@dataclass(frozen=True)
class TableObject:
    label: str
    kind: str
    color: str
    x: float
    y: float


async def perceive(
    gemini: Gemini, jpeg: bytes, camera: Camera
) -> dict[str, TableObject]:
    """Blocks and pads in the frame, located on the table."""
    size = Image.open(io.BytesIO(jpeg)).size
    seen = await gemini.ask(
        [types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), PROMPT], Seen
    )
    objects = {}
    for item in seen.objects:
        if len(item.point) != 2:
            continue
        y, x = item.point
        pixel = (x / 1000 * size[0], y / 1000 * size[1])
        height = BLOCK_TOP_METERS if item.kind == "block" else 0.0
        table_x, table_y = camera.table_point(pixel, size, height)
        objects[item.label] = TableObject(
            item.label, item.kind, item.color, table_x, table_y
        )
    return objects
