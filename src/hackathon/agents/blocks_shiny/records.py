"""Data passed between perceive, plan, and act for the block sort.

Stages share these records and nothing else. A detection describes the table.
A step is one robot action. Neither record tells the next stage what to do after it.

This is not named types.py: that name shadows the standard-library types module
when the sort script is run as a file.
"""

from dataclasses import dataclass
from typing import Literal

Action = Literal["pick", "place", "reset"]


@dataclass(frozen=True)
class Pixel:
    """Image position. x is across, y is down, both in pixels."""

    x: float
    y: float


@dataclass(frozen=True)
class WorldPoint:
    """Meters in the robot base frame."""

    x: float
    y: float
    z: float


@dataclass(frozen=True)
class CameraPose:
    """Top camera that produced a scene. Rotation is a row-major 3x3."""

    position: tuple[float, float, float]
    rotation: tuple[float, float, float, float, float, float, float, float, float]
    fovy_degrees: float
    width: int
    height: int


@dataclass(frozen=True)
class Detection:
    """One object Gemini pointed at. Color is how the sort matches a block to a pad."""

    name: str
    category: str
    pixel: Pixel
    world: WorldPoint
    confidence: float
    color: str = ""


@dataclass(frozen=True)
class Scene:
    """Perception output: the objects and the camera that saw them."""

    objects: tuple[Detection, ...]
    camera: CameraPose


@dataclass(frozen=True)
class Step:
    """One planned action. params are the grasp numbers act applies, in order."""

    action: Action
    target: str
    location: WorldPoint
    params: tuple[tuple[str, float | str], ...] = ()


@dataclass(frozen=True)
class StepResult:
    """What act reports. reason is empty when the step succeeded."""

    ok: bool
    reason: str
