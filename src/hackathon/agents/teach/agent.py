"""Teach by doing: keep what worked as conditioning per object and task, from one shot or guided steps."""

import asyncio
import json
import time
import tomllib
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from google.genai import types
from hebbian_rua.client.contract.station_api import (
    ActionSequenceCompleted,
    ProgramRejected,
)
from pydantic import BaseModel

from hackathon import kb, locate, skills
from hackathon.agent import Context
from hackathon.agents.simple.agent import Simple
from hackathon.agents.teach import record
from hackathon.agents.teach.look import Wrist
from hackathon.rehearse import ARM
from hackathon.settings import data_directory

HELP = """\
pick up the fork [at the neck]
                   a known object and task with grip points: locate the named (else
                   the best) grip
                   point (hackathon.locate), then its skill lines compiled into one
                   action sequence, no Gemini; any failure hands the task to Gemini
                   with the conditioning. Any other line goes the usual skills,
                   reach or Gemini path, with the conditioning of objects it names
/keep              it worked in one shot: distill the last instruction into
                   conditioning for its object and task
/keep TASK         it worked step by step: distill every step since the last /keep
                   or /drop into conditioning and a grip point (where to locate,
                   what to cross, the skill lines after), e.g. /keep pick up the fork
/drop              forget the steps so far and start over
/show [OBJECT]     the knowledge base, or one object
The arm is recorded the whole time: every rest point of the tool and gripper."""

HELD_OPENING = 0.03
LIVE = {"contact"}
GRIP = Path(__file__).with_name("grip.toml")
PICK = Path(__file__).with_name("pick.toml")


def pick_steps(contact: kb.GripPoint) -> list[str]:
    """The contact point's own steps when it has them, else the general pick from pick.toml."""
    if contact.steps:
        return contact.steps
    general = tomllib.loads(PICK.read_text())["steps"]
    return [line.format(opening=round(contact.opening * 100)) for line in general]


GRIPPER_JOINT = 5


def _closes(skill: skills.Skill | None) -> bool:
    if skill is None:
        return False
    if skill.name == "gripper":
        return skill.value <= 0.05
    return skill.name == "gripper_step" and skill.value < 0


TRANSCRIPT_LINES = 40
TRANSCRIPT_CHARACTERS = 300


class Distilled(BaseModel):
    object: str
    task: str
    look: str
    grab: str
    where: str
    approach: str
    grip: str
    part: str
    part_id: str
    across: str
    checklist: list[str]
    pitfalls: list[str]


class Teach(Simple):
    """Gemini with RUA's tools, plus /keep to turn a run that worked into conditioning in the shared knowledge base."""

    def __init__(self, context: Context) -> None:
        super().__init__(context)
        self._wrist = Wrist(context)
        self._recorder = record.Recorder(context.station)
        self._recorder.start()
        self._typed: list[str] = []
        self._typed_keys: list[int] = []
        self._since = datetime.now()
        self._mark = 0
        self._key_mark = 0
        self._line_mark = 0
        self._line_key = 0
        self._commands: dict[str, Callable[[str], Awaitable[None]]] = {
            "help": self._do_help,
            "keep": self._do_keep,
            "drop": self._do_drop,
            "show": self._do_show,
        }
        print("teach: /help lists the commands", flush=True)

    async def solve(self, task: str) -> None:
        if task.startswith("/"):
            word, _, rest = task[1:].partition(" ")
            handler = self._commands.get(word)
            if handler is None:
                print(f"no command /{word}\n{HELP}", flush=True)
                return
            try:
                await handler(rest.strip())
            except RuntimeError as error:
                print(f"/{word}: {error}", flush=True)
            return
        picking = kb.find_pick(task)
        if picking is not None:
            await self._pick(task, *picking)
            return
        self._typed.append(task)
        self._typed_keys.append(len(self._recorder.keys))
        self._line_mark = len(self._transcript())
        self._line_key = len(self._recorder.keys)
        await self._gemini(task, kb.mentioned(task))

    async def _gemini(
        self, task: str, found: list[kb.ObjectEntry], low: bool = False
    ) -> bool:
        """The line through Gemini, with the conditioning of found objects. True when Gemini called finish."""
        robot, _, config = await self._connect()
        if low and not found:
            config.thinking_config = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.LOW
            )
        elif found:
            names = ", ".join(entry.name for entry in found)
            print(f"conditioning from the knowledge base: {names}", flush=True)
            task = "\n\n".join(
                [
                    *(kb.render(entry) for entry in found),
                    "This conditioning already worked here: follow it, adapt only "
                    "where the scene differs, do not explore.",
                    f"Instruction: {task}",
                ]
            )
            config.thinking_config = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.LOW
            )
        else:
            config.thinking_config = None
        await super().solve(task)
        return robot.finish_reason is not None

    async def _instruct(self, line: str) -> bool:
        return await self._gemini(line, [], low=True)

    async def _take(self, lines: list[str]) -> tuple[str, str]:
        """The pick lines: compiled action sequences, closed-loop skills run live between them. Why not, empty when the jaws hold, and where a missed grab left the jaws: low at the object, high after the lift."""
        station = self.context.station
        key = "real" if self.context.scenario is None else "sim"
        chunks: list[tuple[bool, list[str]]] = []
        for line in lines:
            skill = skills.match(line)
            live = (skill is not None and skill.name in LIVE) or _closes(skill)
            if live or not chunks or chunks[-1][0]:
                chunks.append((live, [line]))
            else:
                chunks[-1][1].append(line)
        for live, chunk in chunks:
            if live:
                skill = skills.match(chunk[0])
                assert skill is not None
                print(f"live: {chunk[0]}", flush=True)
                if not await skills.run(skill, station, self.context.lease):
                    return f"'{chunk[0]}' did not complete", ""
                if _closes(skill) and (reason := await self._hold()):
                    return reason, "low"
                continue
            try:
                request = await skills.sequence(chunk, station, key)
            except ValueError as error:
                return f"the grip lines do not plan: {error}", ""
            outcome = await station.compile_action_sequence(request)
            if isinstance(outcome, ProgramRejected):
                rejected = "; ".join(item.detail for item in outcome.diagnostics)
                return f"the station rejects the grip lines: {rejected}", ""
            print(
                f"compiled {len(request.steps)} steps: {'; '.join(chunk)}", flush=True
            )
            record_ = await self.context.lease.arm(ARM).run_action_sequence(
                [step.arms[ARM] for step in request.steps]
            )
            if not isinstance(record_.phase, ActionSequenceCompleted):
                return f"the grip sequence stopped: {record_.phase}", ""
        opening = (await station.arm(ARM).state()).gripper_opening or 0.0
        if any("close" in line for line in lines) and opening < HELD_OPENING:
            return f"the jaws closed on nothing ({opening:.2f})", "high"
        return "", ""

    async def _hold(self) -> str:
        """Wait until a close holds: the opening steady and, when the station reports it, the gripper effort up. Empty when it holds."""
        hold = tomllib.loads(GRIP.read_text())["hold"]
        arm = self.context.station.arm(ARM)
        openings: list[float] = []
        since: float | None = None
        start = time.monotonic()
        while time.monotonic() - start < hold["timeout_seconds"]:
            state = await arm.state()
            opening = state.gripper_opening or 0.0
            openings.append(opening)
            efforts = state.measured_joint_efforts
            effort = efforts[GRIPPER_JOINT] if len(efforts) > GRIPPER_JOINT else None
            recent = openings[-hold["steady_samples"] :]
            steady = (
                len(recent) == hold["steady_samples"]
                and max(recent) - min(recent) < hold["steady_opening"]
            )
            strong = (
                effort is None
                or not hold["min_effort_percent"]
                or abs(effort) >= hold["min_effort_percent"]
            )
            now = time.monotonic()
            if steady and strong:
                since = since or now
                if now - since >= hold["hold_seconds"]:
                    shown = "n/a" if effort is None else f"{effort:.0f}"
                    print(f"grip holding at {opening:.2f}, effort {shown}", flush=True)
                    return ""
            else:
                since = None
            await asyncio.sleep(1 / hold["rate_hz"])
        print("grip did not tighten", flush=True)
        return "the grip did not tighten"

    async def _pick(self, task: str, entry: kb.ObjectEntry, contact: str) -> None:
        """The general pick: locate over the contact point, then the pick steps."""
        name = entry.name.replace("_", " ")
        grip = kb.contact_for(entry, contact)
        if grip is None:
            known = ", ".join(f"{item.id} ({item.part})" for item in entry.contacts)
            print(
                f"no contact point '{contact}' on the {name}, known: {known}. Which "
                f"one? e.g. pick up the {name} at {entry.contacts[0].id}",
                flush=True,
            )
            return
        lines = pick_steps(grip)
        pick = tomllib.loads(PICK.read_text())
        approach = float(pick["approach_mm"])
        print(
            f"picking up the {name} at {grip.id} ({grip.part}): locate, then "
            f"{'; '.join(lines)}",
            flush=True,
        )
        station, lease = self.context.station, self.context.lease
        reason = await locate.locate(
            entry,
            grip,
            station,
            lease,
            self._instruct,
            self.context.gemini,
            approach,
            pick["align_tries"],
        )
        grabs = 0
        while not reason:
            grabs += 1
            reason, missed = await self._take(lines)
            if not reason or not missed or grabs >= pick["grab_tries"]:
                break
            print(
                f"grab try {grabs}/{pick['grab_tries']}: {reason}, back up and "
                "re-aligning",
                flush=True,
            )
            for line in ["close gripper fully"] + (
                [f"up {approach:.0f}mm"] if missed == "low" else []
            ):
                skill = skills.match(line)
                if skill is None or not await skills.run(skill, station, lease):
                    reason = f"could not '{line}' after the missed grab"
                    break
            else:
                reason = await locate.align(
                    entry,
                    grip,
                    station,
                    lease,
                    self._instruct,
                    self.context.gemini,
                    approach,
                    pick["align_tries"],
                )
        if reason:
            print(f"{reason}, Gemini finishes the task", flush=True)
            await self._gemini(
                f"{task}. Locating {grip.part} and taking it with the pick steps "
                f"failed: {reason}. Finish the task from here.",
                [entry],
            )
            return
        grip.kept += 1
        if "pick" in entry.tasks:
            entry.tasks["pick"].kept += 1
        kb.save(entry)
        print(
            f"done without Gemini after locating, contact point {grip.id} kept "
            f"{grip.kept}x",
            flush=True,
        )

    def _transcript(self) -> list[dict[str, Any]]:
        path = self.context.record / "transcript.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def _typed_lines(self) -> list[str]:
        """Lines typed at the prompt since the last /keep or /drop, slash commands left out."""
        path = data_directory() / "agents" / "history"
        if not path.is_file():
            return []
        lines: list[str] = []
        stamp: datetime | None = None
        for raw in path.read_text().splitlines():
            if raw.startswith("# "):
                try:
                    stamp = datetime.fromisoformat(raw[2:].strip())
                except ValueError:
                    stamp = None
            elif raw.startswith("+") and stamp is not None and stamp >= self._since:
                line = raw[1:].strip()
                if line and not line.startswith("/"):
                    lines.append(line)
        return lines

    def _restart(self) -> None:
        self._typed = []
        self._typed_keys = []
        self._since = datetime.now()
        self._mark = len(self._transcript())
        self._key_mark = len(self._recorder.keys)

    async def _do_help(self, _: str) -> None:
        print(HELP, flush=True)

    async def _do_drop(self, _: str) -> None:
        self._restart()
        print("dropped the steps so far, recording on", flush=True)

    async def _distill(
        self,
        guided: bool,
        task: str,
        typed: list[str],
        calls: list[dict[str, Any]],
        poses: list[kb.RelativePose],
    ) -> Distilled:
        jpeg = await self._wrist.frame(save="keep")
        lines = [
            f"{entry['tool']} {json.dumps(entry['arguments'])} -> "
            f"{'error' if entry['is_error'] else 'ok'} "
            f"{json.dumps(entry['result'])}"[:TRANSCRIPT_CHARACTERS]
            for entry in calls[-TRANSCRIPT_LINES:]
        ]
        rests = [
            f"{pose.above_grasp_mm:+.0f} mm above the grasp point, "
            f"{pose.beside_grasp_mm:.0f} mm beside it, {pose.above_table_mm:.0f} mm "
            f"above the table, gripper {pose.gripper:.2f}"
            for pose in poses
        ]
        how = (
            "A teacher guided a robot arm step by step"
            if guided
            else "Gemini drove a robot arm in one go"
        )
        prompt = (
            f"{how}, and it worked. Task: {task or 'name it from the instruction'}.\n"
            "Lines the teacher typed that reached Gemini (gripper and jog lines run "
            "by fast skills are missing here, the rest points show them):\n"
            + "\n".join(typed or ["none"])
            + "\nRobot tool calls and outcomes:\n"
            + "\n".join(lines or ["none"])
            + "\nTool rest points, merged into one hover, one descent to the grasp "
            "height that held, a full close and the lift, relative to that grasp:\n"
            + "\n".join(rests or ["none"])
            + "\nThe image is the wrist camera now. Write conditioning so the next run "
            "of this task on this object goes straight through without exploring. "
            "Describe things only relative to the object and the table, never as "
            "base-frame or absolute x, y coordinates. object: the object's short "
            "name, e.g. fork. task: a short verb phrase, e.g. pick up. look: how the "
            "object looks (color, shape, size, material). grab: which part the jaws "
            "hold. where: where on the object that is. approach: from which side and "
            "direction, jaw orientation relative to the object, any tilt. grip: how "
            "wide to open and how hard to close. checklist: ordered short imperative "
            "steps with relative numbers (mm above the grasp point and the table, "
            "gripper opening): one positioning over the grasp spot, one descent to "
            "the grasp height that held, a full close, the lift; fold retries and "
            "small corrections into those steps instead of listing them. pitfalls: "
            "what went wrong or nearly did, e.g. a grasp height that held poorly. part: "
            "the place on the object to hover over before descending, phrased like "
            "'the part where the handle meets the metal'. part_id: a one or two word "
            "lowercase name for that part, e.g. neck, rim, handle. across: what the "
            "jaws turn "
            "perpendicular to, e.g. 'the handle'."
        )
        response = await self.context.gemini.generate(
            [types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), prompt],
            types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=Distilled,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.LOW
                ),
            ),
        )
        if not isinstance(response.parsed, Distilled):
            raise RuntimeError(f"Gemini returned no conditioning: {response.text}")
        return response.parsed

    async def _do_keep(self, task: str) -> None:
        await self._recorder.flush()
        guided = bool(task)
        if guided:
            typed = self._typed
            calls = self._transcript()[self._mark :]
            keys = self._recorder.keys[self._key_mark :]
        else:
            if not self._typed:
                raise RuntimeError("no instruction yet, type one, or /keep TASK")
            typed = self._typed[-1:]
            calls = self._transcript()[self._line_mark :]
            keys = self._recorder.keys[self._line_key :]
        if not keys:
            raise RuntimeError("the arm has not moved since the last /keep or /drop")
        poses = record.relative(keys)
        lines = (self._typed_lines() or list(self._typed)) if guided else []
        steps = record.skill_steps(poses) if guided else []
        distilled = await self._distill(guided, task, typed, calls, poses)
        name = kb.key(distilled.object)
        entry = kb.load_object(name) or kb.ObjectEntry(
            name=name, look=kb.Look(description=distilled.look)
        )
        task_name = kb.task_key(task or distilled.task, name).replace("_", " ")
        previous = entry.tasks.get(kb.key(task_name))
        grips: list[kb.GripPoint] = []
        if steps:
            same = [
                item
                for item in entry.contacts
                if item.id == kb.key(distilled.part_id)
                or item.part.lower() == distilled.part.lower()
            ]
            contact = kb.GripPoint(
                id=kb.key(distilled.part_id),
                part=distilled.part,
                across=distilled.across,
                opening=max(pose.gripper for pose in poses),
                pitfalls=distilled.pitfalls,
                kept=same[0].kept + 1 if same else 1,
            )
            if steps != pick_steps(contact):
                contact.steps = steps
            entry.contacts = [item for item in entry.contacts if item not in same]
            entry.contacts.append(contact)
            entry.default_contact = entry.default_contact or contact.id
        conditioning = kb.Conditioning(
            task=task_name,
            mode="guided" if guided else "one-shot",
            grab=distilled.grab,
            where=distilled.where,
            approach=distilled.approach,
            grip=distilled.grip,
            checklist=distilled.checklist,
            pitfalls=distilled.pitfalls,
            poses=poses,
            lines=lines,
            grips=grips,
            source=self.context.scenario.name if self.context.scenario else "real",
            kept=previous.kept + 1 if previous else 1,
        )
        entry.tasks[kb.key(task_name)] = conditioning
        path = kb.save(entry)
        self._restart()
        print(f"kept to {path}\n{kb.render_task(entry, conditioning)}", flush=True)

    async def _do_show(self, name: str) -> None:
        if name:
            entry = kb.load_object(name)
            if entry is None:
                raise RuntimeError(
                    f"no object {name}, known: {', '.join(kb.objects())}"
                )
            print(kb.render(entry), flush=True)
            return
        print(f"knowledge base {kb.root()}", flush=True)
        for key in kb.objects():
            entry = kb.load_object(key)
            if entry is not None:
                print(
                    f"  {key}: {', '.join(entry.tasks) or 'no tasks yet'}", flush=True
                )
