"""Shared object knowledge: per object and task, the conditioning that made it work.

Entries are JSON files under kb/objects/. Conditioning is reasoning (what to grab,
where on the object, approach, grip, a checklist) and tool rest points relative
to where the jaws closed or opened. Nothing is stored in base-frame coordinates.
"""

import os
import re
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field


class Look(BaseModel):
    """How to find a thing in a camera image."""

    description: str


class RelativePose(BaseModel):
    """A tool rest point, relative to the grasp point and the table."""

    above_grasp_mm: float
    beside_grasp_mm: float
    above_table_mm: float
    gripper: float


class ReplayStep(BaseModel):
    """One taught line, run by the skills (no Gemini) or by Gemini with the conditioning."""

    line: str
    by: str


class Conditioning(BaseModel):
    """What worked for one task on one object, distilled from a one-shot run or a guided one."""

    task: str
    mode: str
    grab: str
    where: str
    approach: str
    grip: str
    checklist: list[str]
    pitfalls: list[str] = Field(default_factory=list)
    poses: list[RelativePose] = Field(default_factory=list)
    lines: list[str] = Field(default_factory=list)
    replay: list[ReplayStep] = Field(default_factory=list)
    source: str
    recorded: str = Field(
        default_factory=lambda: datetime.now().isoformat("T", "seconds")
    )
    kept: int = 1


class ObjectEntry(BaseModel):
    name: str
    look: Look
    tasks: dict[str, Conditioning] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


def root() -> Path:
    override = os.environ.get("HACKATHON_KB")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "kb"


def key(name: str) -> str:
    """File name for a thing: lowercase words joined by underscores."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def task_key(task: str, thing: str) -> str:
    """Key for a task on a thing, without the thing's own name: "pick up the fork" -> pick."""
    words = re.sub(rf"_((the|a|an)_)?{key(thing)}_", "_", f"_{key(task)}_")
    words = re.sub(r"^_pick_up_", "_pick_", words)
    return words.strip("_") or key(task)


def _path(name: str) -> Path:
    return root() / "objects" / f"{key(name)}.json"


def objects() -> list[str]:
    return sorted(path.stem for path in (root() / "objects").glob("*.json"))


def load_object(name: str) -> ObjectEntry | None:
    path = _path(name)
    if not path.is_file():
        return None
    entry = ObjectEntry.model_validate_json(path.read_text())
    entry.tasks = {
        task_key(task, entry.name): item for task, item in entry.tasks.items()
    }
    return entry


def save(entry: ObjectEntry) -> Path:
    path = _path(entry.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(entry.model_dump_json(indent=2) + "\n")
    temporary.replace(path)
    return path


def mentioned(text: str) -> list[ObjectEntry]:
    """Known objects whose name appears in text."""
    words = f"_{key(text)}_"
    return [
        entry
        for name in objects()
        if f"_{name}_" in words and (entry := load_object(name)) is not None
    ]


def find_task(text: str) -> tuple[ObjectEntry, str] | None:
    """The known object and task key a line asks for, e.g. "pick up the fork" -> (fork, pick)."""
    for entry in mentioned(text):
        wanted = task_key(text, entry.name)
        for name in entry.tasks:
            if wanted == name or wanted.startswith(f"{name}_"):
                return entry, name
    return None


def _pose(pose: RelativePose) -> str:
    return (
        f"{pose.above_grasp_mm:+.0f} mm above the grasp point, "
        f"{pose.beside_grasp_mm:.0f} mm beside it, {pose.above_table_mm:.0f} mm "
        f"above the table, gripper {pose.gripper:.2f}"
    )


def render_task(entry: ObjectEntry, conditioning: Conditioning) -> str:
    lines = [
        f"Learned conditioning for '{conditioning.task}' on the {entry.name} "
        f"({conditioning.mode}, kept {conditioning.kept}x):",
        f"- grab: {conditioning.grab}",
        f"- where: {conditioning.where}",
        f"- approach: {conditioning.approach}",
        f"- grip: {conditioning.grip}",
        "- checklist:",
        *(
            f"  {number}. {step}"
            for number, step in enumerate(conditioning.checklist, 1)
        ),
    ]
    lines.extend(f"- pitfall: {pitfall}" for pitfall in conditioning.pitfalls)
    if conditioning.poses:
        lines.append("- tool rest points that worked, in order:")
        lines.extend(f"  {_pose(pose)}" for pose in conditioning.poses)
    return "\n".join(lines)


def render(entry: ObjectEntry) -> str:
    """What the knowledge base knows about an object, for a model's context."""
    lines = [f"The {entry.name}: {entry.look.description}"]
    lines.extend(render_task(entry, item) for item in entry.tasks.values())
    lines.extend(f"Note: {note}" for note in entry.notes)
    return "\n".join(lines)
