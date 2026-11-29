"""Instructions from skills.toml that run on the lease at once, without Gemini."""

import asyncio
import math
import re
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    PoseDescription,
    PoseProjection,
    ProjectedPoseOutcome,
)
from hebbian_rua.client.station_client import Lease, StationClient

from hackathon.rehearse import ARM

KNOWLEDGE = Path(__file__).with_name("skills.toml")


@cache
def knowledge() -> dict:
    return tomllib.loads(KNOWLEDGE.read_text())


@dataclass(frozen=True)
class Skill:
    name: str
    delta: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _words(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?|[a-z]+", text.lower())


def _jog(words: list[str]) -> Skill | None:
    jog = knowledge()["jog"]
    directions, units, amounts = jog["directions"], jog["units"], jog["amounts"]
    picked: list[list[float]] = []
    size: float | None = None
    number: float | None = None
    for word in words:
        if word in directions:
            picked.append(directions[word])
        elif re.fullmatch(r"\d+(?:\.\d+)?", word):
            number = float(word)
        elif word in units and number is not None:
            size = number * units[word]
            number = None
        elif word in amounts:
            size = amounts[word]
        elif word not in jog["verbs"]:
            return None
    if not picked:
        return None
    if number is not None:
        size = number * units["cm"]
    millimeters = jog["default_mm"] if size is None else size
    total = [sum(axis) for axis in zip(*picked, strict=True)]
    norm = math.hypot(*total)
    if norm == 0:
        return None
    meters = millimeters / 1000 / norm
    return Skill("jog", (total[0] * meters, total[1] * meters, total[2] * meters))


def match(text: str) -> Skill | None:
    """The skill an instruction names, None when it needs the agent."""
    words = _words(text)
    if not words:
        return None
    phrase = " ".join(words)
    for skill in knowledge()["skills"]:
        if phrase in skill["phrases"]:
            return Skill(skill["name"])
    return _jog(words)


def _reset_orientation(x: float, y: float, yaw: float) -> GraspOrientation:
    tilt = math.radians(knowledge()["reset"]["tilt"])
    outward = math.atan2(y, x)
    return GraspOrientation(
        approach=ApproachDirection(
            [
                math.sin(tilt) * math.cos(outward),
                math.sin(tilt) * math.sin(outward),
                -math.cos(tilt),
            ]
        ),
        jaw_yaw_radians=math.radians(yaw),
    )


async def _reaches(
    station: StationClient, position: list[float], orientation: GraspOrientation
) -> bool:
    projection = await station.arm(ARM).preview_pose(position, orientation)
    return (
        isinstance(projection, PoseProjection)
        and isinstance(projection.outcome, ProjectedPoseOutcome)
        and projection.outcome.within_tolerance
    )


_reset_pose: tuple[list[float], GraspOrientation] | None = None


async def reset_pose(station: StationClient) -> tuple[list[float], GraspOrientation]:
    """The highest reachable tool point that looks down, tilted outward by `tilt`."""
    global _reset_pose
    if _reset_pose is not None:
        return _reset_pose
    reset = knowledge()["reset"]
    y = reset["y"]
    best: tuple[float, list[float], GraspOrientation] | None = None
    for x in reset["x"]:
        for yaw in reset["jaw_yaw"]:
            orientation = _reset_orientation(x, y, yaw)
            low, high = reset["z_low"], reset["z_high"]
            if not await _reaches(station, [x, y, low], orientation):
                continue
            if best is not None and not await _reaches(
                station, [x, y, best[0] + reset["z_resolution"]], orientation
            ):
                continue
            while high - low > reset["z_resolution"]:
                middle = (low + high) / 2
                if await _reaches(station, [x, y, middle], orientation):
                    low = middle
                else:
                    high = middle
            if best is None or low > best[0]:
                best = (low, [x, y, low], orientation)
    if best is None:
        raise RuntimeError("no reachable reset pose in skills.toml [reset]")
    _reset_pose = (best[1], best[2])
    return _reset_pose


def _turned(tool: PoseDescription, target: list[float]) -> GraspOrientation:
    turn = math.atan2(target[1], target[0]) - math.atan2(
        tool.position[1], tool.position[0]
    )
    x, y, z = tool.orientation.approach
    return GraspOrientation(
        approach=ApproachDirection(
            [
                x * math.cos(turn) - y * math.sin(turn),
                x * math.sin(turn) + y * math.cos(turn),
                z,
            ]
        ),
        jaw_yaw_radians=(tool.orientation.jaw_yaw_radians + turn) % math.tau,
    )


def _millimeters(position: list[float]) -> str:
    return "(" + ", ".join(f"{value * 1000:.0f}" for value in position) + ") mm"


async def run(skill: Skill, station: StationClient, lease: Lease) -> None:
    """Run one skill and print its outcome and where the tool ended."""
    arm = lease.arm(ARM)
    speed = knowledge()["speed"]
    target: list[float] | None = None
    if skill.name == "reset":
        position, orientation = await reset_pose(station)
        target = position
        result = await arm.move_to_pose(position, orientation, max_joint_speed=speed)
    elif skill.name == "rehome":
        result = await arm.rehome()
    elif skill.name in ("open", "close"):
        result = await arm.set_gripper(1.0 if skill.name == "open" else 0.0)
    elif skill.name == "jog":
        tool = (await station.arm(ARM).state()).tool
        if tool is None:
            raise RuntimeError("the arm has no tool pose, is it enabled?")
        target = [a + b for a, b in zip(tool.position, skill.delta, strict=True)]
        result = await arm.move_to_pose(
            target, _turned(tool, target), max_joint_speed=speed
        )
    else:
        result = None
    state = await station.arm(ARM).state()
    where = (
        "" if state.tool is None else f", tool at {_millimeters(state.tool.position)}"
    )
    if target is not None and state.tool is not None:
        short = math.dist(target, state.tool.position) * 1000
        if short > 3:
            where += f", {short:.0f} mm short of {_millimeters(target)}"
    if result is None:
        print(f"{skill.name}{where}", flush=True)
    else:
        detail = f" {result.detail}" if result.detail else ""
        print(f"{skill.name}: {result.outcome}{detail}{where}", flush=True)


async def _main() -> None:
    from hebbian_rua.client.contract.station_api import ArmMode

    from hackathon.rehearse import station_client, wait_for_station

    async with station_client() as station:
        await wait_for_station(station, 30.0)
        async with station.holding_lease("hk skills") as lease:
            if (await station.arm(ARM).state()).mode != ArmMode.holding:
                enabled = await station.arm(ARM).enable()
                if not enabled.completed:
                    raise SystemExit(f"could not enable the arm: {enabled.detail}")
            print("skills from skills.toml, one per line, Ctrl-D quits", flush=True)
            while True:
                try:
                    line = await asyncio.to_thread(input, "> ")
                except EOFError:
                    return
                skill = match(line)
                if skill is None:
                    print("no skill matches, that one needs hk solve", flush=True)
                    continue
                await run(skill, station, lease)


if __name__ == "__main__":
    asyncio.run(_main())
