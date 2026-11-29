"""Shared object knowledge: per object and task, the conditioning that made it work.

Entries are JSON files under kb/objects/. Conditioning is reasoning (what to grab,
where on the object, approach, grip, a checklist) and tool rest points relative
to where the jaws closed or opened. Nothing is stored in base-frame coordinates.
"""

import itertools
import os
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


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


class GripPoint(BaseModel):
    """A viable place to grip the object: located by hackathon.locate, then taken by skill lines."""

    id: str = Field(default="", description="short stable name, e.g. neck")
    part: str = Field(description="the place on the object to hover over")
    across: str = Field(description="what the jaws turn perpendicular to")
    opening: float
    steps: list[str] = Field(
        default_factory=list,
        description="skill lines after locating that override the general pick, empty for the general ones",
    )
    pitfalls: list[str] = Field(default_factory=list)
    target_image: str = Field(
        default="",
        description="wrist frame of the correct alignment, a file beside the object json",
    )
    kept: int = 1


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
    grips: list[GripPoint] = Field(default_factory=list)
    source: str
    recorded: str = Field(
        default_factory=lambda: datetime.now().isoformat("T", "seconds")
    )
    kept: int = 1


class Solution(BaseModel):
    """A v1 solution (before conditioning): action_sequence calls in an anchor frame, read from older entries."""

    model_config = ConfigDict(extra="allow")

    strategy: str = ""
    when: str = ""
    calls: list[dict[str, Any]] = Field(default_factory=list)
    anchor: dict[str, float] | None = None
    source: str = ""
    recorded: str = ""
    tries: int = 0
    successes: int = 0
    reference: str = ""
    grab: str = ""
    approach: str = ""
    grip: str = ""
    held: dict[str, Any] | None = None
    label: str | None = None

    @property
    def score(self) -> float:
        return (self.successes + 1) / (self.tries + 2)


class ObjectEntry(BaseModel):
    name: str
    look: Look
    tasks: dict[str, Conditioning] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    pick: list[Solution] = Field(default_factory=list)
    place: dict[str, list[Solution]] = Field(default_factory=dict)
    contacts: list[GripPoint] = Field(default_factory=list)
    default_contact: str = ""
    height_mm: float | None = None

    @model_validator(mode="before")
    @classmethod
    def _migrate(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw
        for migration in MIGRATIONS:
            raw = migration(raw)
        return raw


def _v1_poses(calls: list[dict[str, Any]]) -> list[dict[str, float]]:
    """Rest points of v1 anchor-frame calls, relative to where the jaws first closed."""
    points: list[tuple[list[float], float]] = []
    position: list[float] | None = None
    opening = 1.0
    for call in calls:
        for step in call.get("steps", []):
            goal = step.get("goal") or {}
            if "position_mm" in goal:
                position = list(goal["position_mm"])
            if "gripper_opening" in step:
                opening = float(step["gripper_opening"])
            if position is not None:
                points.append((position, opening))
    if not points:
        return []
    grasp = next(
        (
            point
            for before, point in itertools.pairwise(points)
            if point[1] <= 0.05 < before[1]
        ),
        points[-1],
    )[0]
    return [
        {
            "above_grasp_mm": round(where[2] - grasp[2], 1),
            "beside_grasp_mm": round(
                ((where[0] - grasp[0]) ** 2 + (where[1] - grasp[1]) ** 2) ** 0.5, 1
            ),
            "above_table_mm": round(where[2], 1),
            "gripper": round(gripper, 2),
        }
        for where, gripper in points
    ]


def _v1_task(task: str, solutions: list[dict[str, Any]]) -> dict[str, Any]:
    best = max(
        solutions,
        key=lambda item: (item.get("successes", 0) + 1) / (item.get("tries", 0) + 2),
    )
    return {
        "task": task,
        "mode": "v1",
        "grab": best.get("grab", ""),
        "where": best.get("reference", ""),
        "approach": best.get("approach", ""),
        "grip": best.get("grip", ""),
        "checklist": [item["strategy"] for item in solutions if item.get("strategy")],
        "pitfalls": [
            f"use when: {item['when']}" for item in solutions if item.get("when")
        ],
        "poses": _v1_poses(best.get("calls", [])),
        "source": best.get("source") or "v1",
        "recorded": best.get("recorded") or datetime.now().isoformat("T", "seconds"),
        "kept": max(best.get("successes", 0), 1),
    }


def _from_v1(raw: dict[str, Any]) -> dict[str, Any]:
    """v1 pick and place solution lists become task conditioning, the lists stay for older readers."""
    tasks = dict(raw.get("tasks") or {})
    if raw.get("pick") and "pick" not in tasks:
        tasks["pick"] = _v1_task("pick", raw["pick"])
    for slot, solutions in (raw.get("place") or {}).items():
        name = f"place_in_{key(slot)}"
        if solutions and name not in tasks:
            tasks[name] = _v1_task(f"place in {slot.replace('_', ' ')}", solutions)
    return {**raw, "tasks": tasks}


def _after(line: str, marker: str) -> str:
    _, found, rest = line.partition(marker)
    return rest.strip().rstrip(".") if found else ""


def _from_replay(raw: dict[str, Any]) -> dict[str, Any]:
    """Taught replay steps become a grip point: the part from the line moving over it, the skill lines after the last Gemini line."""
    tasks = {}
    for name, task in (raw.get("tasks") or {}).items():
        replay = task.get("replay") or []
        if replay and not task.get("grips"):
            gemini = [
                index for index, step in enumerate(replay) if step["by"] == "gemini"
            ]
            lines = [step["line"] for step in replay]
            after = replay[gemini[-1] + 1 :] if gemini else replay
            steps = [step["line"] for step in after if step["by"] == "skill"]
            part = next(
                (_after(line, " over ") for line in lines if " over " in line), ""
            )
            across = next(
                (
                    _after(line, "perpendicular to ")
                    for line in lines
                    if "perpendicular to " in line
                ),
                "",
            )
            opening = next(
                (
                    float(found[1]) / 100
                    for line in steps
                    if (found := re.search(r"open gripper to (\d+)", line))
                ),
                1.0,
            )
            task = {
                **task,
                "grips": [
                    {
                        "part": part or task.get("where", ""),
                        "across": across,
                        "opening": opening,
                        "steps": steps,
                        "kept": task.get("kept", 1),
                    }
                ],
            }
        tasks[name] = task
    return {**raw, "tasks": tasks}


FILLER = {"the", "a", "an", "part", "where", "of", "on", "at", "its", "side"}


def _grip_ids(raw: dict[str, Any]) -> dict[str, Any]:
    """Every grip point gets a short stable id, from its part when it has none."""
    tasks = {}
    for name, task in (raw.get("tasks") or {}).items():
        grips = []
        for number, grip in enumerate(task.get("grips") or [], 1):
            if not grip.get("id"):
                part = grip.get("part", "").lower()
                words = [word for word in key(part).split("_") if word not in FILLER]
                named = "neck" if "meets the metal" in part else "_".join(words[:2])
                grip = {**grip, "id": named or f"grip_{number}"}
            grips.append(grip)
        tasks[name] = {**task, "grips": grips} if grips else task
    return {**raw, "tasks": tasks}


def _contacts(raw: dict[str, Any]) -> dict[str, Any]:
    """Grip points kept under tasks become the object's contact points, the first one the default."""
    contacts = list(raw.get("contacts") or [])
    if not contacts:
        for task in (raw.get("tasks") or {}).values():
            contacts += [
                grip
                for grip in task.get("grips") or []
                if grip.get("id") not in {item.get("id") for item in contacts}
            ]
    default = raw.get("default_contact") or (
        contacts[0].get("id", "") if contacts else ""
    )
    return {**raw, "contacts": contacts, "default_contact": default}


def _task_keys(raw: dict[str, Any]) -> dict[str, Any]:
    """Task keys without the object's own name: "pick up the fork" and "pick" meet."""
    name = raw.get("name", "")
    tasks = {
        task_key(task, name): item for task, item in (raw.get("tasks") or {}).items()
    }
    return {**raw, "tasks": tasks}


MIGRATIONS: list[Callable[[dict[str, Any]], dict[str, Any]]] = [
    _from_v1,
    _from_replay,
    _grip_ids,
    _contacts,
    _task_keys,
]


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
    return ObjectEntry.model_validate_json(path.read_text())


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


def find_task(text: str) -> tuple[ObjectEntry, str, str] | None:
    """The known object, task key and contact point a line asks for: "pick up the fork at the neck" -> (fork, pick, neck)."""
    head, at, contact = text.partition(" at ")
    asked = head if at else text
    for entry in mentioned(asked):
        wanted = task_key(asked, entry.name)
        for name in entry.tasks:
            if wanted == name or wanted.startswith(f"{name}_"):
                return entry, name, contact.strip()
    return None


PICK_VERBS = {"pick", "grab", "take", "get", "grasp", "lift", "hold"}


def find_pick(text: str) -> tuple[ObjectEntry, str] | None:
    """A known object with contact points and the contact point a pick line asks for: "pick up the fork at the neck" -> (fork, neck)."""
    head, at, contact = text.partition(" at ")
    asked = head if at else text
    for entry in mentioned(asked):
        wanted = task_key(asked, entry.name)
        verb = wanted.split("_")[0]
        if entry.contacts and verb in PICK_VERBS:
            return entry, contact.strip()
    return None


PLACE = re.compile(r"^\s*(?:place|put|drop)\s+(.+?)\s+(?:in|into|inside)\s+(.+)$", re.I)


def find_place(text: str) -> tuple[ObjectEntry, str] | None:
    """The slot with an opening and the contact point a place line asks for: "place the fork in the purple-rimmed cup" -> (purple_rimmed_cup, "")."""
    match = PLACE.match(text)
    if match is None:
        return None
    slot, _, contact = match[2].partition(" at ")
    openings = [
        entry
        for name in objects()
        if (entry := load_object(name)) is not None
        and any(item.id == "opening" for item in entry.contacts)
    ]
    named = [entry for entry in mentioned(slot) if entry in openings]
    if not named:
        noun = key(slot).split("_")[-1]
        named = [entry for entry in openings if entry.name.split("_")[-1] == noun]
    if not named:
        return None
    return max(named, key=lambda entry: len(entry.name)), contact.strip()


def contact_for(entry: ObjectEntry, contact: str = "") -> GripPoint | None:
    """The contact point a name asks for, by id or by the words of its part; the object's default without one."""
    if not contact:
        return next(
            (item for item in entry.contacts if item.id == entry.default_contact),
            max(entry.contacts, key=lambda item: item.kept, default=None),
        )
    words = [word for word in key(contact).split("_") if word not in FILLER]
    for item in entry.contacts:
        if item.id == "_".join(words) or item.id in words:
            return item
    for item in entry.contacts:
        if words and all(word in key(item.part).split("_") for word in words):
            return item
    return None


def grip_for(conditioning: Conditioning, contact: str = "") -> GripPoint | None:
    """The grip point a contact point names, by id or by the words of its part; the best one without a contact point."""
    if not contact:
        return best_grip(conditioning)
    words = [word for word in key(contact).split("_") if word not in FILLER]
    for grip in conditioning.grips:
        if grip.id == "_".join(words) or grip.id in words:
            return grip
    for grip in conditioning.grips:
        if words and all(word in key(grip.part).split("_") for word in words):
            return grip
    return None


def best_grip(conditioning: Conditioning, grip_id: str = "") -> GripPoint | None:
    """The grip point with this id, else the one that worked most often."""
    if grip_id:
        return next((grip for grip in conditioning.grips if grip.id == grip_id), None)
    return max(conditioning.grips, key=lambda grip: grip.kept, default=None)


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
    for grip in conditioning.grips:
        lines.append(
            f"- grip point {grip.id} (worked {grip.kept}x): {grip.part}, jaws across "
            f"{grip.across}, then: {'; '.join(grip.steps)}"
        )
    if conditioning.poses:
        lines.append("- tool rest points that worked, in order:")
        lines.extend(f"  {_pose(pose)}" for pose in conditioning.poses)
    return "\n".join(lines)


def render(entry: ObjectEntry) -> str:
    """What the knowledge base knows about an object, for a model's context."""
    lines = [f"The {entry.name}: {entry.look.description}"]
    for item in entry.contacts:
        default = " (default)" if item.id == entry.default_contact else ""
        lines.append(
            f"Contact point {item.id}{default}: {item.part}, jaws across {item.across}, "
            f"open to {item.opening:.2f}, worked {item.kept}x"
            + "".join(f". Pitfall: {pitfall}" for pitfall in item.pitfalls)
        )
    lines.extend(render_task(entry, item) for item in entry.tasks.values())
    lines.extend(f"Note: {note}" for note in entry.notes)
    return "\n".join(lines)
