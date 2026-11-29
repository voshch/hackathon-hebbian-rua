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
PREGRASP_MM = 20.0
LIFT_MM = 10.0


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


def _holds(keys: list[Key], index: int) -> bool:
    """The close from keys[index] to keys[index + 1] came after an open and leads into a lift with the jaws still closed."""
    closed = keys[index + 1].opening
    if not any(key.opening > closed + GRIPPER_CHANGED for key in keys[: index + 1]):
        return False
    for key in keys[index + 2 :]:
        if key.opening > closed + GRIPPER_CHANGED:
            return False
        if key.position_mm[2] >= keys[index].position_mm[2] + LIFT_MM:
            return True
    return False


def held_close(keys: list[Key]) -> int | None:
    """Index of the keyframe the jaws closed from in the grasp that held, None without a close."""
    closes = [
        index for index, (a, b) in enumerate(itertools.pairwise(keys)) if _closes(a, b)
    ]
    held = [index for index in closes if _holds(keys, index)]
    return held[-1] if held else (closes[-1] if closes else None)


def gripper_step(opening: float) -> kb.ReplayStep:
    """An absolute gripper line for the opening reached: bare open and close are relative steps."""
    if opening <= GRIPPER_CHANGED:
        return kb.ReplayStep(line="close gripper fully", by="skill")
    return kb.ReplayStep(line=f"open gripper to {round(opening * 100)}%", by="skill")


def skill_steps(poses: list[kb.RelativePose]) -> list[kb.ReplayStep]:
    """The merged grasp as skill lines: open, one descent, a full close, the lift."""
    grasp = next(
        (
            index
            for index, pose in enumerate(poses)
            if pose.gripper == 0.0 and abs(pose.above_grasp_mm) < 1
        ),
        None,
    )
    if grasp is None or grasp == 0:
        return []
    lines = [gripper_step(poses[grasp - 1].gripper).line]
    if poses[0].above_grasp_mm >= 1:
        lines.append(f"down {round(poses[0].above_grasp_mm)}mm")
    lines.append("close gripper fully")
    if poses[-1].above_grasp_mm >= 1 and poses[-1] is not poses[grasp]:
        lines.append(f"up {round(poses[-1].above_grasp_mm)}mm")
    return [kb.ReplayStep(line=line, by="skill") for line in lines]


def _relative(key: Key, grasp: Key, opening: float) -> kb.RelativePose:
    return kb.RelativePose(
        above_grasp_mm=round(key.position_mm[2] - grasp.position_mm[2], 1),
        beside_grasp_mm=round(math.dist(key.position_mm[:2], grasp.position_mm[:2]), 1),
        above_table_mm=round(key.position_mm[2], 1),
        gripper=round(opening, 2),
    )


def relative(keys: list[Key]) -> list[kb.RelativePose]:
    """Rest points relative to the grasp that held, merged into one hover, one descent, a full close and the lift.

    The grasp that held is the last close after an open that leads into a lift with the jaws still closed, so a reset's close or a missed close is skipped. Without a close, the points run from the last one well above where the jaws opened, else the last one, unmerged.
    """
    if not keys:
        return []
    pairs = list(itertools.pairwise(keys))
    closes = [index for index, (a, b) in enumerate(pairs) if _closes(a, b)]
    if not closes:
        point = next(
            (index + 1 for index, (a, b) in enumerate(pairs) if _opens(a, b)),
            len(keys) - 1,
        )
        grasp = keys[point]
        above = [
            i
            for i in range(point)
            if keys[i].position_mm[2] >= grasp.position_mm[2] + PREGRASP_MM
        ]
        start = above[-1] if above else 0
        return [_relative(key, grasp, key.opening) for key in keys[start:]]
    close = held_close(keys)
    assert close is not None
    grasp = keys[close]
    before = keys[: close + 1]
    opening = max(key.opening for key in before)
    hovers = [
        key
        for key in before
        if key.position_mm[2] >= grasp.position_mm[2] + PREGRASP_MM
    ]
    poses = []
    if hovers:
        poses.append(_relative(hovers[-1], grasp, opening))
    poses.append(_relative(grasp, grasp, opening))
    poses.append(_relative(grasp, grasp, 0.0))
    after = keys[close + 2 :]
    if after:
        lift = max(after, key=lambda key: key.position_mm[2])
        poses.append(_relative(lift, grasp, 0.0))
    return poses
