"""Orchestrator that pans to scan in IDLE, then drives Teach in RUNNING."""

import asyncio
import math
import time
from enum import Enum, auto

from google.genai import types
from pydantic import BaseModel, Field

from hackathon import kb
from hackathon.agent import Context
from hackathon.agents.teach.agent import Teach
from hackathon.grasp import Motion
from hackathon.rehearse import ARM

HELD_OPENING = 0.02
SCAN_INTERVAL_SECONDS = 10.0
SCAN_PAN_OFFSETS = (-0.5, 0.0, 0.5)  # radians: right, center, left (adjust sign/range as needed)
SETTLE_SECONDS = 0.4


SCAN_BASE_ANGLES_DEG = (0.0, 60.0, -60.0)
SCAN_ELBOW_OFFSET_DEG = -20.0


class State(Enum):
    IDLE = auto()
    RUNNING = auto()


class Detection(BaseModel):
    found: bool
    object_name: str = Field(
        default="",
        description="Short name of the dish/utensil on the table, matching a known KB object if possible",
    )
    slot_name: str = Field(
        default="dish rack",
        description="Where to place it (e.g. 'dish rack' or 'utensil caddy')",
    )


class DishRacker(Teach):
    """IDLE (pan left/right to scan at fixed interval) <-> RUNNING (prompt Teach, /keep or /drop)."""

    cameras: tuple[str, ...] = ()

    def __init__(self, context: Context) -> None:
        super().__init__(context)
        self.state = State.IDLE
        self.target: Detection | None = None
        self._motion = Motion(context.station, context.lease.arm(ARM))

    async def solve(self, task: str) -> None:
        print("[RACKER] Starting orchestrator loop. Ctrl-C to stop.", flush=True)
        while True:
            if self.state == State.IDLE:
                await self._step_idle()
            elif self.state == State.RUNNING:
                await self._step_running()

    # --- STATE: IDLE (PAN & SCAN) ---

    async def _pan_and_capture(self) -> list[tuple[str, bytes]]:
        """Lift the elbow slightly for a wider view, then pan only the base joint."""
        await self._motion.clear()
        leased_arm = self.context.lease.arm(ARM)
        base_joints = list((await self.context.station.arm(ARM).state()).measured_joints)

        # Apply the elbow lift once and hold it for the entire sweep
        scan_joints = list(base_joints)
        scan_joints[2] = base_joints[2] + math.radians(SCAN_ELBOW_OFFSET_DEG)

        frames: list[tuple[str, bytes]] = []
        for deg in SCAN_BASE_ANGLES_DEG:
            target = list(scan_joints)
            target[0] = base_joints[0] + math.radians(deg)
            await leased_arm.move_to_joints(target, max_joint_speed=0.8)
            await asyncio.sleep(SETTLE_SECONDS)
            jpeg = await self._wrist.frame()
            frames.append((f"base_{deg:+.0f}_deg", jpeg))

        # Return to rest pose
        await leased_arm.move_to_joints(base_joints, max_joint_speed=0.8)
        return frames

    async def _step_idle(self) -> None:
        started = time.monotonic()
        print("[IDLE] Panning to scan surroundings...", flush=True)
        frames = await self._pan_and_capture()
        known_objects = ", ".join(kb.objects()) or "none"

        parts: list[types.Part | str] = []
        for label, jpeg in frames:
            parts.append(f"View: {label}")
            parts.append(types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"))
        parts.append(
            "These are wrist-camera views from panning left, center, and right over the table. "
            "Ignore items already inside the dish rack or utensil caddy. "
            f"Known objects in KB: [{known_objects}]. "
            "If there is a dish, plate, cup, or utensil still on the table to rack, "
            "set found=True, give its object_name (preferring a matching KB name), "
            "and the target slot_name (e.g. 'dish rack' or 'utensil caddy'). "
            "Otherwise set found=False."
        )

        detection = await self.context.gemini.ask(parts, Detection)

        if detection.found:
            print(
                f"[IDLE -> RUNNING] Target: {detection.object_name} -> {detection.slot_name}",
                flush=True,
            )
            self.target = detection
            self.state = State.RUNNING
        else:
            elapsed = time.monotonic() - started
            wait = max(0.0, SCAN_INTERVAL_SECONDS - elapsed)
            print(f"[IDLE] Nothing to rack. Next scan in {wait:.1f}s...", flush=True)
            await asyncio.sleep(wait)

    # --- STATE: RUNNING ---

    async def _step_running(self) -> None:
        assert self.target is not None
        item = self.target.object_name
        slot = self.target.slot_name

        # 1. PICK via Teach
        await self._fresh_turn()
        pick_cmd = f"pick up the {item}"
        already_known_pick = self._has_task(item, pick_cmd)

        print(f"[RUNNING] Prompting Teach: {pick_cmd!r}", flush=True)
        await super().solve(pick_cmd)

        if not await self._holding():
            await super().solve("/drop")
            self._report(f"FAILED pick: {item}")
            self.target = None
            self.state = State.IDLE
            return

        if not already_known_pick:
            print(f"[RUNNING] New pick succeeded -> /keep {pick_cmd}", flush=True)
            await super().solve(f"/keep {pick_cmd}")
            self._report(f"KEPT pick: {item}")
        else:
            await super().solve("/drop")

        # 2. PLACE via Teach
        await self._fresh_turn()
        place_cmd = f"place the {item} in the {slot} and release it"
        already_known_place = self._has_task(item, place_cmd)

        print(f"[RUNNING] Prompting Teach: {place_cmd!r}", flush=True)
        await super().solve(place_cmd)

        if not await self._holding():
            if not already_known_place:
                print(f"[RUNNING] New place succeeded -> /keep {place_cmd}", flush=True)
                await super().solve(f"/keep {place_cmd}")
                self._report(f"KEPT place: {item} -> {slot}")
            else:
                await super().solve("/drop")
            print(f"[RUNNING] Finished racking {item}.", flush=True)
        else:
            await super().solve("/drop")
            self._report(f"FAILED place: {item} -> {slot}")

        self.target = None
        self.state = State.IDLE

    # --- HELPERS ---

    async def _fresh_turn(self) -> None:
        """Reset Teach's recording mark and Simple's LLM chat history."""
        await super().solve("/drop")
        self._history.clear()
        self._latest_view = None
        self._revisions = {}

    def _has_task(self, object_name: str, task_text: str) -> bool:
        entry = kb.load_object(kb.key(object_name))
        if entry is None:
            return False
        tkey = kb.key(kb.task_key(task_text, entry.name).replace("_", " "))
        return tkey in entry.tasks

    async def _holding(self) -> bool:
        state = await self.context.station.arm(ARM).state()
        return (state.gripper_opening or 0.0) > HELD_OPENING

    def _report(self, message: str) -> None:
        print(f"[REPORT] {message}", flush=True)
        log = self.context.record / "self_taught.log"
        with log.open("a") as f:
            f.write(message + "\n")
