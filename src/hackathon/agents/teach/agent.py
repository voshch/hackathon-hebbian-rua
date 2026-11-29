"""Teach the shared object knowledge base by prompts, then replay and score what it holds."""

import json
from collections.abc import Awaitable, Callable
from typing import Any

from google.genai import types
from hebbian_rua import RobotTools
from hebbian_rua.client.llm.types import RobotToolCall
from pydantic import BaseModel

from hackathon import kb
from hackathon.agent import Context
from hackathon.agents.simple.agent import Simple, outcome
from hackathon.agents.teach.look import Wrist
from hackathon.rehearse import ARM

HELP = """\
/object NAME [DEG]  select an object, anchored at the tool now, start recording
                    (hover over the object first, DEG is its heading, default 0)
/slot NAME [DEG]    select a slot for the held object, anchored at the tool now
/look TEXT          describe the selected object or slot for the camera
/feature TEXT       part that fixes its heading (handle, head), "-" for none
/mark               restart recording from now
/steps              show the moves recorded since /object, /slot or /mark
/save pick [NOTE]   keep the recorded moves as a way to pick the object
/save place [NOTE]  keep them as a way to set the object into the slot
/try pick [N] [DEG] replay pick solution N (best first) anchored at the tool now
/try place [N] [DEG] same for placing into the selected slot
/good, /bad         score the last /try
/forget             drop the last saved solution
/show [NAME]        the knowledge base, or one object
Any other line goes to Gemini with RUA's robot tools and what the base knows."""

HELD_OPENING = 0.03


def _name_heading(rest: str) -> tuple[str, float]:
    words = rest.split()
    if len(words) > 1:
        try:
            return " ".join(words[:-1]), float(words[-1])
        except ValueError:
            pass
    return rest, 0.0


class Draft(BaseModel):
    strategy: str
    when: str


class Teach(Simple):
    """Record pick and place solutions per object into the shared knowledge base."""

    def __init__(self, context: Context) -> None:
        super().__init__(context)
        self._wrist = Wrist(context)
        self._tools: RobotTools | None = None
        self._object: kb.ObjectEntry | None = None
        self._anchor: kb.Anchor | None = None
        self._slot: kb.SlotEntry | None = None
        self._slot_anchor: kb.Anchor | None = None
        self._selected: kb.ObjectEntry | kb.SlotEntry | None = None
        self._mark = 0
        self._news: list[str] = []
        self._tried: kb.Solution | None = None
        self._saved: tuple[list[kb.Solution], kb.Solution] | None = None
        self._commands: dict[str, Callable[[str], Awaitable[None]]] = {
            "help": self._do_help,
            "object": self._do_object,
            "slot": self._do_slot,
            "look": self._do_look,
            "feature": self._do_feature,
            "mark": self._do_mark,
            "steps": self._do_steps,
            "save": self._do_save,
            "try": self._do_try,
            "good": self._do_good,
            "bad": self._do_bad,
            "forget": self._do_forget,
            "show": self._do_show,
        }
        print("teach: /help lists the commands", flush=True)

    async def solve(self, task: str) -> None:
        if not task.startswith("/"):
            if self._news:
                task = "\n".join([*self._news, "", f"Instruction: {task}"])
                self._news = []
            await super().solve(task)
            return
        word, _, rest = task[1:].partition(" ")
        handler = self._commands.get(word)
        if handler is None:
            print(f"no command /{word}\n{HELP}", flush=True)
            return
        try:
            await handler(rest.strip())
        except RuntimeError as error:
            print(f"/{word}: {error}", flush=True)

    def _transcript(self) -> list[dict[str, Any]]:
        path = self.context.record / "transcript.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def _recorded(self) -> list[dict[str, Any]]:
        return [
            entry
            for entry in self._transcript()[self._mark :]
            if entry["tool"] == "action_sequence" and not entry["is_error"]
        ]

    def _restart(self) -> None:
        self._mark = len(self._transcript())

    def _need_object(self) -> kb.ObjectEntry:
        if self._object is None:
            raise RuntimeError("select an object first with /object NAME")
        return self._object

    def _need_slot(self) -> kb.SlotEntry:
        if self._slot is None:
            raise RuntimeError("select a slot first with /slot NAME")
        return self._slot

    async def _first_look(self, name: str) -> kb.Look:
        jpeg = await self._wrist.frame()
        print(f"new in the knowledge base: {name}, asking Gemini to describe it")
        return await self.context.gemini.ask(
            [
                types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
                f"This image is from a camera on a robot's wrist looking down at a "
                f"table. Describe the {name} so a later look can find it among other "
                "things: color, shape, size, material, in one or two sentences. "
                "feature: the part whose direction from the middle shows which way it "
                "points (a handle, a head), or empty when it looks the same from every "
                "side.",
            ],
            kb.Look,
        )

    async def _do_help(self, _: str) -> None:
        print(HELP, flush=True)

    async def _do_object(self, rest: str) -> None:
        name, heading = _name_heading(rest)
        if not name:
            raise RuntimeError("usage: /object NAME")
        entry = kb.load_object(name)
        if entry is None:
            entry = kb.ObjectEntry(name=kb.key(name), look=await self._first_look(name))
            kb.save(entry)
        self._object = self._selected = entry
        self._slot = self._slot_anchor = None
        print(f"{entry.name}: {entry.look.description}", flush=True)
        self._anchor = await self._wrist.here(heading)
        await self._wrist.frame(save=f"object-{entry.name}")
        print(f"anchored the {entry.name} at {self._anchor}", flush=True)
        self._restart()
        self._news.append(kb.render(entry, self._anchor))
        self._summary(entry)

    async def _do_slot(self, rest: str) -> None:
        name, heading = _name_heading(rest)
        if not name:
            raise RuntimeError("usage: /slot NAME")
        entry = kb.load_slot(name)
        if entry is None:
            entry = kb.SlotEntry(name=kb.key(name), look=await self._first_look(name))
            kb.save(entry)
        self._slot = self._selected = entry
        print(f"{entry.name}: {entry.look.description}", flush=True)
        self._slot_anchor = await self._wrist.here(heading)
        await self._wrist.frame(save=f"slot-{entry.name}")
        print(f"anchored {entry.name} at {self._slot_anchor}", flush=True)
        self._restart()
        news = [f"The slot {entry.name}: {entry.look.description}"]
        news.append(f"It was located at {self._slot_anchor}.")
        if self._object is not None:
            news.append(kb.render(self._object, None, entry.name, self._slot_anchor))
        self._news.extend(news)

    async def _do_look(self, text: str) -> None:
        if self._selected is None or not text:
            raise RuntimeError("usage: /look TEXT, after /object or /slot")
        self._selected.look.description = text
        kb.save(self._selected)
        print(f"{self._selected.name}: {text}", flush=True)

    async def _do_feature(self, text: str) -> None:
        if self._selected is None or not text:
            raise RuntimeError(
                "usage: /feature TEXT or /feature -, after /object or /slot"
            )
        self._selected.look.feature = "" if text == "-" else text
        kb.save(self._selected)
        print(f"{self._selected.name} heading: {self._selected.look.feature or 'none'}")

    async def _do_mark(self, _: str) -> None:
        self._restart()
        print("recording from here", flush=True)

    async def _do_steps(self, _: str) -> None:
        recorded = self._recorded()
        if not recorded:
            print("nothing recorded yet", flush=True)
        for number, entry in enumerate(recorded, 1):
            print(f"{number}. {json.dumps(entry['arguments'])}", flush=True)

    async def _draft(self, what: str, note: str) -> Draft:
        lines = []
        for entry in self._transcript()[self._mark :]:
            result = json.dumps(entry["result"])[:400]
            status = "error" if entry["is_error"] else "ok"
            lines.append(
                f"{entry['tool']} {json.dumps(entry['arguments'])} -> {status} {result}"
            )
        jpeg = await self._wrist.frame(save=f"saved-{kb.key(what)}")
        return await self.context.gemini.ask(
            [
                types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
                f"A robot arm was taught to {what}. These are the robot tool calls "
                "since teaching started, with their outcomes:\n"
                + "\n".join(lines)
                + f"\nThe teacher's note: {note or 'none'}\n"
                "The image is the wrist camera now. strategy: the reusable idea in two "
                "sentences, in terms of the object (which part, from which side, "
                "approach, tilt, gripper opening, order of moves). when: the "
                "situation and constraints this solution suits, from the note and "
                "the calls.",
            ],
            Draft,
        )

    async def _do_save(self, rest: str) -> None:
        kind, _, note = rest.partition(" ")
        entry = self._need_object()
        if kind == "pick":
            anchor, solutions, what = (
                self._anchor,
                entry.pick,
                f"pick up the {entry.name}",
            )
        elif kind == "place":
            slot = self._need_slot()
            anchor = self._slot_anchor
            solutions = entry.place.setdefault(slot.name, [])
            what = f"set the {entry.name} into {slot.name}"
        else:
            raise RuntimeError("usage: /save pick|place [NOTE]")
        if anchor is None:
            raise RuntimeError("nothing anchored, /object or /slot first")
        recorded = self._recorded()
        if not recorded:
            raise RuntimeError("no completed action_sequence since the mark")
        draft = await self._draft(what, note)
        solution = kb.Solution(
            strategy=draft.strategy,
            when=draft.when,
            calls=[kb.into_anchor(item["arguments"], anchor) for item in recorded],
            anchor=anchor,
            source=self.context.scenario.name if self.context.scenario else "real",
        )
        solutions.append(solution)
        if note:
            entry.notes.append(note)
        path = kb.save(entry)
        self._saved = (solutions, solution)
        print(
            f"saved {kind} {len(solutions)} with {len(recorded)} moves to {path}\n"
            f"strategy: {solution.strategy}\nwhen: {solution.when}",
            flush=True,
        )

    async def _do_forget(self, _: str) -> None:
        if self._saved is None or self._object is None:
            raise RuntimeError("nothing saved in this session")
        solutions, solution = self._saved
        solutions.remove(solution)
        kb.save(self._object)
        self._saved = None
        print("dropped the last saved solution", flush=True)

    async def _do_try(self, rest: str) -> None:
        kind, *numbers = rest.split()
        entry = self._need_object()
        if kind == "pick":
            name, solutions = entry.name, entry.pick
        elif kind == "place":
            slot = self._need_slot()
            name, solutions = slot.name, entry.place.get(slot.name, [])
        else:
            raise RuntimeError("usage: /try pick|place [N]")
        ranked = kb.ranked(solutions)
        index = int(numbers[0]) - 1 if numbers else 0
        heading = float(numbers[1]) if len(numbers) > 1 else 0.0
        if not 0 <= index < len(ranked):
            raise RuntimeError(f"{len(ranked)} {kind} solutions for {entry.name}")
        solution = ranked[index]
        anchor = await self._wrist.here(heading)
        print(f"{name} at {anchor}, replaying: {solution.strategy}", flush=True)
        report = await self._replay(solution, anchor)
        self._tried = solution
        state = await self.context.station.arm(ARM).state()
        opening = state.gripper_opening or 0.0
        await self._wrist.frame(save=f"tried-{kind}-{kb.key(entry.name)}")
        verdict = "something in the jaws" if opening > HELD_OPENING else "jaws empty"
        print(f"{report}, gripper {opening:.2f} ({verdict}), /good or /bad", flush=True)
        self._news.append(
            f"The knowledge base replayed {kind} solution {index + 1} for the "
            f"{entry.name} at {anchor}: {report}."
        )

    async def _replay(self, solution: kb.Solution, anchor: kb.Anchor) -> str:
        if self._tools is None:
            self._tools = RobotTools(self.context.station, self.context.lease, ARM)
        for number, call in enumerate(solution.calls, 1):
            arguments = kb.from_anchor(call, anchor)
            result = await self._tools.execute_one(
                RobotToolCall(f"kb-{number}", "action_sequence", arguments)
            )
            for line in outcome(result) or [""]:
                print(f"  move {number}: {line}", flush=True)
            if result.is_error:
                return f"move {number} of {len(solution.calls)} failed"
        return f"all {len(solution.calls)} moves ran"

    async def _score(self, worked: bool) -> None:
        if self._tried is None or self._object is None:
            raise RuntimeError("nothing tried yet, /try first")
        self._tried.tries += 1
        self._tried.successes += worked
        kb.save(self._object)
        tried = self._tried
        self._tried = None
        print(f"{tried.successes}/{tried.tries} worked", flush=True)

    async def _do_good(self, _: str) -> None:
        await self._score(True)

    async def _do_bad(self, _: str) -> None:
        await self._score(False)

    def _summary(self, entry: kb.ObjectEntry) -> None:
        places = ", ".join(
            f"{slot} {len(solutions)}" for slot, solutions in entry.place.items()
        )
        print(
            f"{len(entry.pick)} pick solutions, place: {places or 'none'}", flush=True
        )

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
                print(f"  {key}: ", end="")
                self._summary(entry)
        print(f"  slots: {', '.join(kb.slots()) or 'none'}", flush=True)
