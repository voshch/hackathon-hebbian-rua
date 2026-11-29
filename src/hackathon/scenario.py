"""Scenarios: what is on the table plus free-form metadata, one folder each."""

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_SCENARIO = "blocks"
SCENARIO_FILE = "scenario.toml"
SHAPE_SIZES = {"box": 3, "sphere": 1, "cylinder": 2}
OBJECT_KEYS = {"name", "shape", "size", "rgba", "pos", "fixed", "collide", "mass"}


@dataclass(frozen=True)
class SceneObject:
    """A primitive on the table. Sizes are full lengths in meters."""

    name: str
    shape: str
    size: tuple[float, ...]
    rgba: tuple[float, float, float, float] = (0.6, 0.6, 0.6, 1.0)
    pos: tuple[float, ...] = (0.25, 0.0)
    fixed: bool = False
    collide: bool = True
    mass: float = 0.02

    @property
    def height(self) -> float:
        return self.size[2] if self.shape == "box" else self.size[-1]


@dataclass(frozen=True)
class Scenario:
    """A scenario folder: objects, an optional MJCF file, and free-form metadata."""

    name: str
    directory: Path
    objects: tuple[SceneObject, ...]
    mjcf: Path | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    text: str = ""

    @property
    def description(self) -> str:
        return str(self.meta.get("description", ""))


def scenarios_root() -> Path:
    override = os.environ.get("HACKATHON_SCENARIOS")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "scenarios"


def available() -> list[str]:
    root = scenarios_root()
    return sorted(path.parent.name for path in root.glob(f"*/{SCENARIO_FILE}"))


def _object(entry: dict[str, Any], source: Path) -> SceneObject:
    unknown = set(entry) - OBJECT_KEYS
    if unknown:
        raise ValueError(
            f"{source}: object keys {sorted(unknown)} unknown, use {sorted(OBJECT_KEYS)}"
        )
    shape = entry.get("shape", "box")
    if shape not in SHAPE_SIZES:
        raise ValueError(
            f"{source}: shape {shape!r} unknown, use one of {sorted(SHAPE_SIZES)}"
        )
    size = tuple(float(value) for value in entry["size"])
    if len(size) != SHAPE_SIZES[shape]:
        raise ValueError(
            f"{source}: {shape} {entry['name']!r} needs {SHAPE_SIZES[shape]} size values "
            "(box: x y z, sphere: diameter, cylinder: diameter height)"
        )
    pos = tuple(float(value) for value in entry.get("pos", (0.25, 0.0)))
    if len(pos) not in (2, 3):
        raise ValueError(f"{source}: pos of {entry['name']!r} is x y, or x y z")
    return SceneObject(
        name=str(entry["name"]),
        shape=shape,
        size=size,
        rgba=tuple(float(value) for value in entry.get("rgba", (0.6, 0.6, 0.6, 1.0))),
        pos=pos,
        fixed=bool(entry.get("fixed", False)),
        collide=bool(entry.get("collide", True)),
        mass=float(entry.get("mass", 0.02)),
    )


def load(reference: str | Path = DEFAULT_SCENARIO) -> Scenario:
    """Load a scenario by name (a folder under scenarios/) or by path to a folder or toml."""
    path = Path(reference)
    if path.is_dir():
        path = path / SCENARIO_FILE
    elif path.suffix != ".toml":
        path = scenarios_root() / str(reference) / SCENARIO_FILE
    if not path.is_file():
        raise ValueError(
            f"no scenario {str(reference)!r}, available: {', '.join(available()) or 'none'} "
            f"(in {scenarios_root()})"
        )
    text = path.read_text()
    data = tomllib.loads(text)
    objects = tuple(_object(entry, path) for entry in data.pop("objects", []))
    names = [item.name for item in objects]
    if len(names) != len(set(names)):
        raise ValueError(f"{path}: object names must be unique, got {names}")
    mjcf = data.pop("mjcf", None)
    return Scenario(
        name=path.parent.name,
        directory=path.parent,
        objects=objects,
        mjcf=None if mjcf is None else path.parent / mjcf,
        meta=data,
        text=text,
    )
