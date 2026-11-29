"""Teach by doing: keep what worked as conditioning per object and task, from one shot or guided steps."""

import json
from collections.abc import Awaitable, Callable
from typing import Any

from google.genai import types
from pydantic import BaseModel

from hackathon import kb
from hackathon.agent import Context
from hackathon.agents.simple.agent import Simple
from hackathon.agents.teach import record
from hackathon.agents.teach.look import Wrist

HELP = """\
pick up the fork   any line goes to the usual skills, reach or Gemini path; known
                   objects named in it bring their learned conditioning along
/keep              it worked in one shot: distill the last instruction into
                   conditioning for its object and task
/keep TASK         it worked step by step: distill every step since the last /keep
                   or /drop into a checklist for TASK, e.g. /keep pick up the fork
/drop              forget the steps so far and start over
/show [OBJECT]     the knowledge base, or one object
The arm is recorded the whole time: every rest point of the tool and gripper."""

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
        self._typed.append(task)
        self._line_mark = len(self._transcript())
        self._line_key = len(self._recorder.keys)
        found = kb.mentioned(task)
        _, _, config = await self._connect()
        if found:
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

    def _transcript(self) -> list[dict[str, Any]]:
        path = self.context.record / "transcript.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def _restart(self) -> None:
        self._typed = []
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
            "what went wrong or nearly did, e.g. a grasp height that held poorly."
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
        distilled = await self._distill(guided, task, typed, calls, poses)
        name = kb.key(distilled.object)
        entry = kb.load_object(name) or kb.ObjectEntry(
            name=name, look=kb.Look(description=distilled.look)
        )
        task_name = kb.task_key(task or distilled.task, name).replace("_", " ")
        previous = entry.tasks.get(kb.key(task_name))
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
