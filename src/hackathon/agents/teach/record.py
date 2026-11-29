"""Keyframes of a demonstration, whatever moves the arm: the tool pose and gripper each time the arm comes to rest."""

import asyncio
import itertools
import math
from dataclasses import dataclass
from typing import Any

from hebbian_rua import StationClient

from hackathon import kb
from hackathon.rehearse import ARM

PERIOD_SECONDS = 0.1
STILL_RADIANS = 0.004
GRIPPER_STEADY = 0.015
MOVED_MM = 3.0
TURNED_DEGREES = 3.0
GRIPPER_CHANGED = 0.05
PREGRASP_MM = 30.0


@dataclass(frozen=True)
class Key:
    position_mm: list[float]
    approach: list[float]
    jaw_yaw_degrees: float
    opening: float

    def moved(self, other: "Key") -> bool:
        distance = math.dist(self.position_mm, other.position_mm)
        turn = abs((self.jaw_yaw_degrees - other.jaw_yaw_degrees + 180) % 360 - 180)
        tilt = math.degrees(
            math.acos(
                max(
                    -1.0,
                    min(
                        1.0,
                        sum(
                            a * b
                            for a, b in zip(self.approach, other.approach, strict=True)
                        ),
                    ),
                )
            )
        )
        return distance > MOVED_MM or turn > TURNED_DEGREES or tilt > TURNED_DEGREES

    def goal(self) -> dict[str, Any]:
        return {
            "position_mm": [round(value, 1) for value in self.position_mm],
            "orientation": {
                "approach": [round(value, 4) for value in self.approach],
                "jaw_yaw_degrees": round(self.jaw_yaw_degrees, 1),
            },
        }


class Recorder:
    def __init__(self, station: StationClient) -> None:
        self._station = station
        self._task: asyncio.Task[None] | None = None
        self.keys: list[Key] = []
        self.error = ""

    def start(self) -> None:
        self.stop()
        self.keys = []
        self.error = ""
        self._task = asyncio.create_task(self._run())

    def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self._task = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def _sample(self) -> tuple[list[float], float, Any]:
        state = await self._station.arm(ARM).state()
        return list(state.measured_joints), state.gripper_opening or 0.0, state.tool

    async def _run(self) -> None:
        try:
            joints, opening, tool = await self._sample()
            moving = False
            while True:
                await asyncio.sleep(PERIOD_SECONDS)
                now_joints, now_opening, now_tool = await self._sample()
                arm = max(abs(a - b) for a, b in zip(now_joints, joints, strict=True))
                grip = abs(now_opening - opening)
                now_moving = arm > STILL_RADIANS or grip > GRIPPER_STEADY
                if now_moving and not moving and tool is not None:
                    self._settle(tool, opening)
                if moving and not now_moving and now_tool is not None:
                    self._settle(now_tool, now_opening)
                joints, opening, tool, moving = (
                    now_joints,
                    now_opening,
                    now_tool,
                    now_moving,
                )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.error = str(error)
            print(f"recorder stopped: {error}", flush=True)

    async def flush(self) -> None:
        """Keep where the arm is now as the last keyframe."""
        _, opening, tool = await self._sample()
        if tool is not None:
            self._settle(tool, opening)

    def _settle(self, tool: Any, opening: float) -> None:
        key = Key(
            [value * 1000 for value in tool.position],
            list(tool.orientation.approach),
            math.degrees(tool.orientation.jaw_yaw_radians),
            opening,
        )
        if self.keys:
            last = self.keys[-1]
            if (
                not key.moved(last)
                and abs(key.opening - last.opening) <= GRIPPER_CHANGED
            ):
                return
        self.keys.append(key)
        print(
            f"  [key {len(self.keys)}] tool ({key.position_mm[0]:.0f}, {key.position_mm[1]:.0f}, "
            f"{key.position_mm[2]:.0f}) mm, yaw {key.jaw_yaw_degrees:.0f}, gripper {opening:.2f}",
            flush=True,
        )


def _closes(previous: Key, key: Key) -> bool:
    return key.opening < previous.opening - GRIPPER_CHANGED


def _opens(previous: Key, key: Key) -> bool:
    return key.opening > previous.opening + GRIPPER_CHANGED


def relative(keys: list[Key]) -> list[kb.RelativePose]:
    """Rest points from the last one well above the grasp, relative to where the jaws first closed (else opened, else the last one)."""
    if not keys:
        return []
    pairs = list(itertools.pairwise(keys))
    point = next(
        (index + 1 for index, (a, b) in enumerate(pairs) if _closes(a, b)),
        next(
            (index + 1 for index, (a, b) in enumerate(pairs) if _opens(a, b)),
            len(keys) - 1,
        ),
    )
    grasp = keys[point]
    above = [
        i
        for i in range(point)
        if keys[i].position_mm[2] >= grasp.position_mm[2] + PREGRASP_MM
    ]
    start = above[-1] if above else 0
    return [
        kb.RelativePose(
            above_grasp_mm=round(key.position_mm[2] - grasp.position_mm[2], 1),
            beside_grasp_mm=round(
                math.dist(key.position_mm[:2], grasp.position_mm[:2]), 1
            ),
            above_table_mm=round(key.position_mm[2], 1),
            gripper=round(key.opening, 2),
        )
        for key in keys[start:]
    ]
