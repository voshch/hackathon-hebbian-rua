"""The sorting agent as one state machine: each phase handler returns the next phase."""

import asyncio
import json
import math
import time
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path

from hackathon.agent import Agent, Context
from hackathon.agents.blocks_vova.perceive import TableObject, perceive
from hackathon.agents.blocks_vova.plan import Move, plan
from hackathon.camera import Camera
from hackathon.grasp import Motion
from hackathon.rehearse import ARM

CAMERA = "sim_top"
RETRIES_PER_MOVE = 2
PLACED_RADIUS_METERS = 0.03
GRASP_METERS = 0.018
RELEASE_METERS = 0.025


class Phase(StrEnum):
    PERCEIVE = "perceive"
    PLAN = "plan"
    PICK = "pick"
    PLACE = "place"
    VERIFY = "verify"
    DONE = "done"
    FAILED = "failed"


TERMINAL = {Phase.DONE, Phase.FAILED}


@dataclass
class RunState:
    task: str
    phase: Phase = Phase.PERCEIVE
    objects: dict[str, TableObject] = field(default_factory=dict)
    moves: list[Move] = field(default_factory=list)
    index: int = 0
    retries: dict[str, int] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)

    def note(self, text: str, phase: Phase | None = None) -> None:
        tag = phase or self.phase
        self.events.append(f"{tag}: {text}")
        print(f"[{tag}] {text}", flush=True)

    def clock(self, phase: Phase, started: float) -> float:
        now = time.monotonic()
        self.seconds[phase] = self.seconds.get(phase, 0.0) + now - started
        return now

    def summary(self) -> str:
        """Outcome and time per phase."""
        outcome = self.phase if self.phase in TERMINAL else f"stopped in {self.phase}"
        seconds = ", ".join(f"{phase} {s:.0f} s" for phase, s in self.seconds.items())
        return f"{outcome}, {seconds}"

    def save(self, path: Path) -> None:
        record = asdict(self)
        record["moves"] = [move.model_dump() for move in self.moves]
        path.write_text(json.dumps(record, indent=2, default=str))


class BlocksVova(Agent):
    """Perceive and plan with Gemini, scripted pick and place, verify each move."""

    cameras = (CAMERA,)

    def __init__(self, context: Context) -> None:
        super().__init__(context)
        if context.scenario is None:
            raise RuntimeError(
                "blocks_vova needs the simulator's top camera, the real one has no "
                "calibration yet"
            )
        self._camera = Camera.simulated(context.scenario)
        self._motion = Motion(context.station, context.lease.arm(ARM))
        self._gemini = context.gemini
        self._frames = 0
        self._pending: tuple[Move, asyncio.Task[dict[str, TableObject]]] | None = None

    async def solve(self, task: str) -> None:
        state = RunState(task)
        handlers = {
            Phase.PERCEIVE: self.perceive,
            Phase.PLAN: self.plan,
            Phase.PICK: self.pick,
            Phase.PLACE: self.place,
            Phase.VERIFY: self.verify,
        }
        path = self.context.record / "state.json"
        started = time.monotonic()
        try:
            while state.phase not in TERMINAL:
                phase = state.phase
                state.phase = await handlers[phase](state)
                started = state.clock(phase, started)
                state.save(path)
        except Exception as error:
            state.note(f"stopped: {error!r}")
            raise
        finally:
            self.cancel()
            if state.phase not in TERMINAL:
                state.clock(state.phase, started)
            state.save(path)
            print(state.summary(), flush=True)

    async def _frame(self, state: RunState) -> bytes:
        if failure := await self._motion.clear():
            state.note(failure)
        jpeg = (await self.context.station.camera_jpeg(CAMERA)).jpeg
        self._frames += 1
        (self.context.record / f"{self._frames:02d}-{state.phase}.jpg").write_bytes(
            jpeg
        )
        return jpeg

    async def _look(self, state: RunState) -> dict[str, TableObject]:
        return await perceive(self._gemini, await self._frame(state), self._camera)

    def _judge(self, state: RunState, move: Move, seen: dict[str, TableObject]) -> bool:
        """Record where a moved block landed. False when the run has to stop."""
        state.objects.update({k: o for k, o in seen.items() if o.kind == "block"})
        block = seen.get(move.pick)
        pad = state.objects[move.place]
        if block is None:
            state.note(f"{move.pick} not seen", Phase.VERIFY)
            return False
        distance = math.dist((block.x, block.y), (pad.x, pad.y))
        if distance <= PLACED_RADIUS_METERS:
            state.note(
                f"{move.pick} on {move.place}, {distance * 1000:.0f} mm off center",
                Phase.VERIFY,
            )
            return True
        retries = state.retries.get(move.pick, 0) + 1
        state.retries[move.pick] = retries
        where = f"{move.pick} {distance * 1000:.0f} mm from {move.place}"
        if retries > RETRIES_PER_MOVE:
            state.note(f"{where}, out of retries", Phase.VERIFY)
            return False
        state.note(f"{where}, retry {retries} of {RETRIES_PER_MOVE}", Phase.VERIFY)
        state.moves.append(move)
        return True

    async def _settle(self, state: RunState) -> bool:
        """Judge the verify running in the background, if any."""
        if self._pending is None:
            return True
        move, looking = self._pending
        self._pending = None
        return self._judge(state, move, await looking)

    def cancel(self) -> None:
        if self._pending is not None:
            self._pending[1].cancel()
            self._pending = None

    def _next(self, state: RunState) -> Phase:
        return Phase.PICK if state.index < len(state.moves) else Phase.VERIFY

    async def perceive(self, state: RunState) -> Phase:
        state.objects = await self._look(state)
        state.note(
            ", ".join(
                f"{o.label} ({o.x:.3f}, {o.y:.3f})" for o in state.objects.values()
            )
            or "nothing seen"
        )
        blocks = [o for o in state.objects.values() if o.kind == "block"]
        return Phase.PLAN if blocks else Phase.FAILED

    async def plan(self, state: RunState) -> Phase:
        state.moves = await plan(self._gemini, state.task, state.objects)
        state.note(
            ", ".join(f"{m.pick} -> {m.place}" for m in state.moves) or "no moves"
        )
        return Phase.PICK if state.moves else Phase.DONE

    async def pick(self, state: RunState) -> Phase:
        move = state.moves[state.index]
        block = state.objects[move.pick]
        holding, detail = await self._motion.pick(block.x, block.y, GRASP_METERS)
        state.note(f"{block.label} at ({block.x:.3f}, {block.y:.3f}): {detail}")
        if holding:
            return Phase.PLACE
        if not await self._settle(state):
            return Phase.FAILED
        state.index += 1
        if not self._judge(state, move, await self._look(state)):
            return Phase.FAILED
        return self._next(state)

    async def place(self, state: RunState) -> Phase:
        move = state.moves[state.index]
        pad = state.objects[move.place]
        detail = await self._motion.place(pad.x, pad.y, RELEASE_METERS)
        state.note(f"{pad.label} at ({pad.x:.3f}, {pad.y:.3f}): {detail}")
        if not await self._settle(state):
            return Phase.FAILED
        frame = await self._frame(state)
        looking = asyncio.create_task(perceive(self._gemini, frame, self._camera))
        self._pending = (move, looking)
        state.index += 1
        return self._next(state)

    async def verify(self, state: RunState) -> Phase:
        if not await self._settle(state):
            return Phase.FAILED
        return Phase.PICK if state.index < len(state.moves) else Phase.DONE
