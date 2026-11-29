"""Teach by doing: keep what worked as conditioning per object and task, from one shot or guided steps."""

import importlib
import json
import re
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any

from google.genai import types
from pydantic import BaseModel

from hackathon import kb, locate
from hackathon.agent import Context
from hackathon.agents.simple.agent import Simple
from hackathon.agents.teach import record, runner
from hackathon.agents.teach.look import Wrist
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

TURN = re.compile(
    r"^\s*turn (?:the )?(?:jaws|gripper) (?:across|perpendicular to) (.+?)(?: at (.+))?\s*$",
    re.I,
)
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

    async def _scene(self) -> dict[str, object]:
        """Teach must not run dish-rack observe poses (over_tray etc.).

        Those joints slam a held utensil into the table and trip effort limits.
        """
        print(
            "teach: scene_graph skipped (dish-rack camera tour disabled while teaching)",
            flush=True,
        )
        return {
            "graph": (
                "scene_graph is disabled in teach; it would move to dish-rack "
                "poses. Use the live cameras and action_sequence / reach instead."
            ),
            "facts": [],
            "next_move": None,
            "skipped": True,
        }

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
        turning = TURN.match(task)
        if turning is not None and (found := kb.mentioned(turning[1])):
            importlib.reload(locate)
            importlib.reload(runner)
            await runner.turn_across(self, found[0], turning[2] or "")
            return
        placing = kb.find_place(task)
        if placing is not None:
            await self._place(task, *placing)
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

    async def _place(self, task: str, entry: kb.ObjectEntry, contact: str) -> None:
        importlib.reload(locate)
        importlib.reload(runner)
        await runner.place(self, task, entry, contact)

    async def _pick(self, task: str, entry: kb.ObjectEntry, contact: str) -> None:
        importlib.reload(locate)
        importlib.reload(runner)
        await runner.pick(self, task, entry, contact)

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
            if steps != runner.pick_steps(contact):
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
