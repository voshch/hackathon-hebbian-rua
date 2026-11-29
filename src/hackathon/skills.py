"""Instructions resolved without Gemini where possible: learned targets, skills.toml, then reach."""

import asyncio
import json
import math
import re
import time
import tomllib
from collections.abc import Awaitable, Callable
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

from hackathon import reach
from hackathon.rehearse import ARM

KNOWLEDGE = Path(__file__).with_name("skills.toml")
JOINTS = ("pan", "lift", "elbow", "wrist", "roll")
RELATIVE = {"jog", "joint", "gripper", "upright", "level"}


@cache
def knowledge() -> dict:
    return tomllib.loads(KNOWLEDGE.read_text())


@dataclass(frozen=True)
class Skill:
    name: str
    delta: tuple[float, float, float] = (0.0, 0.0, 0.0)
    value: float = 0.0
    joint: int = -1
    joints: tuple[float, ...] = ()


def _words(text: str) -> list[str]:
    return re.findall(r"[+-]?\d+(?:\.\d+)?|[a-z]+", text.lower())


def _number(word: str) -> float | None:
    return float(word) if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", word) else None


def _gripper(words: list[str]) -> Skill | None:
    gripper = knowledge()["gripper"]
    action: str | None = None
    opening: float | None = None
    for word in words:
        if word in gripper["open"]:
            action = "open"
        elif word in gripper["close"]:
            action = "close"
        elif (number := _number(word)) is not None:
            opening = number / 100 if abs(number) > 1 else number
        elif word in gripper["amounts"]:
            opening = gripper["amounts"][word]
        elif word not in gripper["words"]:
            return None
    named = any(word in ("gripper", "jaws", "jaw", "claw") for word in words)
    if action is None and not (named and opening is not None):
        return None
    if opening is None:
        opening = 0.0 if action == "close" else 1.0
    elif action == "close" and opening not in (0.0, 1.0):
        opening = 1.0 - opening
    return Skill("gripper", value=min(max(opening, 0.0), 1.0))


def _joint(words: list[str]) -> Skill | None:
    joints = knowledge()["joints"]
    index: int | None = None
    sign = 1.0
    size: float | None = None
    for position, word in enumerate(words):
        number = _number(word)
        if word in joints["names"]:
            index = joints["names"][word]
        elif number is not None and position and words[position - 1] == "joint":
            index = int(number) - 1
        elif number is not None:
            size = number
        elif word in joints["directions"]:
            sign = joints["directions"][word]
        elif word in joints["amounts"]:
            size = joints["amounts"][word]
        elif word not in joints["words"]:
            return None
    if sum(word in joints["directions"] for word in words) > 1:
        return None
    if index is None and any(word in joints["roll_verbs"] for word in words):
        if any(word in joints["effector"] for word in words):
            index = 3 if any(word in ("up", "down") for word in words) else 4
        elif any(word in ("left", "right") for word in words):
            index = 0
    if index is None or not 0 <= index <= 4:
        return None
    degrees = joints["default_degrees"][index] if size is None else size
    return Skill("joint", value=math.radians(sign * degrees), joint=index)


def _jog(words: list[str]) -> Skill | None:
    jog = knowledge()["jog"]
    directions, units, amounts = jog["directions"], jog["units"], jog["amounts"]
    picked: list[list[float]] = []
    size: float | None = None
    number: float | None = None
    for word in words:
        if word in directions:
            picked.append(directions[word])
        elif _number(word) is not None:
            number = abs(float(word))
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


def _attitude(words: list[str]) -> Skill | None:
    table = knowledge()["attitude"]
    found: str | None = None
    for word in words:
        if word in table["targets"]:
            target = table["targets"][word]
            if found not in (None, target):
                return None
            found = target
        elif word not in table["words"]:
            return None
    return None if found is None else Skill(found)


def _bare(words: list[str]) -> bool:
    """A lone direction with no amount, which names a target for reach instead of a jog."""
    jog = knowledge()["jog"]
    if any(word in jog["small"] for word in words):
        return False
    found = [word for word in words if word not in jog["verbs"]]
    return len(found) == 1 and found[0] in knowledge()["reach"]["bare"]


def match(text: str) -> Skill | None:
    """The skill an instruction names, None when it needs the agent."""
    words = _words(text)
    if not words or _bare(words):
        return None
    phrase = " ".join(words)
    for skill in knowledge()["skills"]:
        if phrase in skill["phrases"]:
            return Skill(skill["name"])
    return _attitude(words) or _gripper(words) or _joint(words) or _jog(words)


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


def _rotate(quaternion: list[float], vector: tuple[float, float, float]) -> list[float]:
    x, y, z, w = quaternion
    vx, vy, vz = vector
    tx = 2 * (y * vz - z * vy)
    ty = 2 * (z * vx - x * vz)
    tz = 2 * (x * vy - y * vx)
    return [
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    ]


def _flat(vector: list[float], axis: list[float]) -> list[float]:
    along = sum(a * b for a, b in zip(vector, axis, strict=True))
    flat = [a - along * b for a, b in zip(vector, axis, strict=True)]
    norm = math.hypot(*flat)
    return [value / norm for value in flat] if norm > 1e-6 else flat


def _upright_roll(tool: PoseDescription, joints: list[float]) -> float:
    """Wrist roll that turns the wrist camera's image upright, world up at the top."""
    approach = _rotate(tool.quaternion, (0.0, 0.0, 1.0))
    camera_up = _rotate(tool.quaternion, (0.0, 1.0, 0.0))
    if abs(approach[2]) > 0.95:
        outward = math.atan2(tool.position[1], tool.position[0])
        reference = [math.cos(outward), math.sin(outward), 0.0]
    else:
        reference = [0.0, 0.0, 1.0]
    have, want = _flat(camera_up, approach), _flat(reference, approach)
    cross = [
        have[1] * want[2] - have[2] * want[1],
        have[2] * want[0] - have[0] * want[2],
        have[0] * want[1] - have[1] * want[0],
    ]
    turn = math.atan2(
        sum(a * b for a, b in zip(approach, cross, strict=True)),
        sum(a * b for a, b in zip(have, want, strict=True)),
    )
    return (joints[4] - turn + math.pi) % math.tau - math.pi


def _level_flex(tool: PoseDescription, joints: list[float]) -> float:
    """Wrist flex that points the jaws horizontally, the pitch it removes."""
    approach = _rotate(tool.quaternion, (0.0, 0.0, 1.0))
    return joints[3] + math.asin(max(-1.0, min(1.0, approach[2])))


def _millimeters(position: list[float]) -> str:
    return "(" + ", ".join(f"{value * 1000:.0f}" for value in position) + ") mm"


async def run(skill: Skill, station: StationClient, lease: Lease) -> bool:
    """Run one skill, print its outcome and where the tool ended, True when it completed."""
    arm = lease.arm(ARM)
    speed = knowledge()["speed"]
    before = list((await station.arm(ARM).state()).measured_joints)
    target: list[float] | None = None
    if skill.name == "reset":
        position, orientation = await reset_pose(station)
        target = position
        result = await arm.move_to_pose(position, orientation, max_joint_speed=speed)
    elif skill.name in ("upright", "level"):
        state = await station.arm(ARM).state()
        if state.tool is None:
            raise RuntimeError("the arm has no tool pose, is it enabled?")
        joints = list(state.commanded_joints or state.measured_joints)
        if skill.name == "upright":
            joints[4] = _upright_roll(state.tool, joints)
        else:
            joints[3] = _level_flex(state.tool, joints)
        result = await arm.move_to_joints(joints, max_joint_speed=speed)
    elif skill.name == "learned":
        result = await arm.move_to_joints(list(skill.joints), max_joint_speed=speed)
    elif skill.name == "rehome":
        result = await arm.rehome()
    elif skill.name == "gripper":
        result = await arm.set_gripper(skill.value)
    elif skill.name == "joint":
        state = await station.arm(ARM).state()
        joints = list(state.commanded_joints or state.measured_joints)
        joints[skill.joint] += skill.value
        result = await arm.move_to_joints(joints, max_joint_speed=speed)
        limits = re.search(
            r"Joint (\d) target \S+ rad is outside \[(\S+), (\S+)\] rad",
            result.detail or "",
        )
        if not result.completed and limits:
            index, low, high = (
                int(limits[1]),
                float(limits[2]),
                float(limits[3].rstrip(",")),
            )
            wrapped = (joints[index] + math.pi) % math.tau - math.pi
            if index == 4 and low <= wrapped <= high:
                joints[index] = wrapped
                print(
                    f"  {JOINTS[index]} the other way round, to {math.degrees(wrapped):.0f} deg"
                )
            else:
                joints[index] = min(max(joints[index], low), high)
                print(
                    f"  {JOINTS[index]} limited to {math.degrees(joints[index]):.0f} deg"
                )
            result = await arm.move_to_joints(joints, max_joint_speed=speed)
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
    moved = [
        f"{name} {math.degrees(after - start):+.0f}"
        for name, start, after in zip(
            JOINTS, before, state.measured_joints, strict=True
        )
        if abs(math.degrees(after - start)) >= 0.5
    ]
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
    if moved:
        print(f"  joints moved (deg): {', '.join(moved)}", flush=True)
    if state.gripper_opening is not None and skill.name == "gripper":
        print(f"  gripper opening {state.gripper_opening:.2f}", flush=True)
    return result is not None and result.completed


def learned_path() -> Path:
    return reach.table_path().with_name("learned-2.json")


def _learned() -> dict[str, dict[str, dict]]:
    path = learned_path()
    return json.loads(path.read_text()) if path.is_file() else {}


def _store(data: dict[str, dict[str, dict]]) -> None:
    path = learned_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


def phrase(text: str) -> str:
    return " ".join(_words(text))


_last: tuple[str, str | None, str | None] | None = None
_recent: dict[str, str] = {}


def learn(
    key: str, text: str, joints: list[float], source: str, table: str | None = None
) -> None:
    """Remember the joint target a line resolved to, for this arm."""
    global _last
    data = _learned()
    data.setdefault(key, {})[phrase(text)] = {
        "joints": joints,
        "source": source,
        "at": time.strftime("%Y-%m-%d %H:%M"),
        "table": table,
    }
    _store(data)
    _last = (key, phrase(text), table)
    _recent[key] = phrase(text)
    print(f'learned "{phrase(text)}" for the {key} arm, `forget` drops it', flush=True)


def forget(key: str, words: list[str]) -> None:
    """Drop one learned line and its lookup table answer: the last one used, a named one, or all."""
    global _last
    data = _learned()
    entries = data.get(key, {})
    name = " ".join(words)
    tables: list[str] = []
    if name == "all":
        dropped = sorted(entries)
        entries.clear()
        tables = reach.forget(label=key)
    else:
        if not name and _last is not None and _last[0] == key:
            name = _last[1] or ""
            tables = reach.forget([_last[2]]) if _last[2] else []
        entry = entries.pop(name, None) if name else None
        dropped = [name] if entry is not None else []
        if entry is not None and entry.get("table"):
            tables += reach.forget([entry["table"]])
    _store(data)
    _last = None
    if _recent.get(key) in dropped or name == "all":
        _recent.pop(key, None)
    if dropped or tables:
        lines = ", ".join(f'"{line}"' for line in dropped) or "no learned line"
        print(
            f"forgot {lines} and {len(tables)} lookup table answer(s) ({key} arm)",
            flush=True,
        )
    else:
        known = ", ".join(f'"{line}"' for line in sorted(entries)) or "nothing"
        print(f"nothing to forget, learned for the {key} arm: {known}", flush=True)


def _reach_goal(words: list[str]) -> tuple[dict, bool] | None:
    """A reach goal for a line the parser understands, and whether it names a target."""
    table = knowledge()["reach"]
    extreme: str | None = None
    intense = False
    look = False
    looking = False
    for word in words:
        if looking and word == "down":
            look, looking = True, False
            continue
        if looking and (word == "straight" or word in table["words"]):
            continue
        looking = False
        if word in table["look"]:
            looking = True
        elif word in table["superlatives"]:
            found = table["superlatives"][word]
            intense = True
            if found:
                if extreme not in (None, found):
                    return None
                extreme = found
        elif word in table["directions"]:
            found = table["directions"][word]
            if extreme not in (None, found):
                return None
            extreme = found
        elif word in table["intense"]:
            intense = True
        elif word not in table["words"]:
            return None
    if extreme is not None and look and not intense:
        intense = True
    if extreme is not None and intense:
        orientation = "down" if look else table["natural"][extreme]
        return {"look": orientation, "extreme": extreme}, True
    if extreme is not None and _bare(words):
        bare = table["bare_goals"][extreme]
        goal = {"look": table["natural"][extreme], "extreme": extreme, **bare}
        return goal, not bare.get("here")
    if extreme is None and look:
        return {"look": "down"}, False
    return None


def _degrees(joints: list[float]) -> str:
    return "(" + ", ".join(f"{math.degrees(value):.1f}" for value in joints) + ") deg"


async def amend(key: str, words: list[str], station: StationClient) -> None:
    """Overwrite a learned line, the last one learned or replayed by default, with the pose now."""
    name = " ".join(words) or _recent.get(key)
    if not name:
        print(
            "nothing to amend yet: run a learned line first or name one, /amend LINE",
            flush=True,
        )
        return
    state = await station.arm(ARM).state()
    joints = list(state.commanded_joints or state.measured_joints)
    data = _learned()
    old = data.get(key, {}).get(name)
    if old is not None and old.get("table"):
        reach.forget([old["table"]])
    data.setdefault(key, {})[name] = {
        "joints": joints,
        "source": "amend",
        "at": time.strftime("%Y-%m-%d %H:%M"),
        "table": None,
    }
    _store(data)
    _recent[key] = name
    where = (
        "" if state.tool is None else f", tool at {_millimeters(state.tool.position)}"
    )
    if old is None:
        print(f'amended "{name}" ({key} arm): new entry', flush=True)
    else:
        print(
            f'amended "{name}" ({key} arm)\n  old: {_degrees(old["joints"])} from '
            f"{old['source']} at {old['at']}",
            flush=True,
        )
    print(f"  new: {_degrees(joints)}{where}", flush=True)


async def perform(
    task: str,
    station: StationClient,
    lease: Lease,
    key: str,
    solve: Callable[[str], Awaitable[bool]],
) -> bool:
    """Run a line through learned targets, skills, reach, then the agent. True when the agent ran."""
    global _last
    command = task.strip().split()
    if command and command[0] == "/amend":
        await amend(key, _words(" ".join(command[1:])), station)
        return False
    if task.lstrip().startswith("/"):
        await solve(task)
        return True
    words = _words(task)
    if words and words[0] in ("forget", "unlearn"):
        forget(key, words[1:])
        return False
    learned = _learned().get(key, {}).get(phrase(task))
    parsed_skill = match(task)
    if (
        learned is not None
        and parsed_skill is not None
        and parsed_skill.name in RELATIVE
    ):
        learned = None
    if learned is not None:
        print(
            f'[1 cache] "{phrase(task)}" learned from {learned["source"]} at '
            f"{learned['at']}, `forget` drops it",
            flush=True,
        )
        _last = (key, phrase(task), learned.get("table"))
        _recent[key] = phrase(task)
        await run(Skill("learned", joints=tuple(learned["joints"])), station, lease)
        return False
    skill = match(task)
    if skill is not None:
        print(f"[1 skill] {skill.name}", flush=True)
        completed = await run(skill, station, lease)
        if completed and skill.name == "reset":
            joints = list((await station.arm(ARM).state()).measured_joints)
            learn(key, task, joints, "reset skill")
        return False
    parsed = _reach_goal(words)
    if parsed is not None:
        goal, named = parsed
        here = goal.pop("here", [])
        if here:
            tool = (await station.arm(ARM).state()).tool
            if tool is None:
                raise RuntimeError("the arm has no tool pose, is it enabled?")
            for axis in here:
                goal[f"{axis}_mm"] = tool.position["xyz".index(axis)] * 1000
            if goal["extreme"] == "lowest":
                goal["floor_mm"] = min(50.0, tool.position[2] * 1000)
        reacher = reach.Reacher(station, lease, key)
        ok, summary = await reacher.reach(goal)
        tool = summary.get("achieved", {}).get("position_mm")
        where = (
            ""
            if tool is None
            else ", tool at " + _millimeters([v / 1000 for v in tool])
        )
        print(
            f"[2 ik] reach {json.dumps(goal)}: {summary.get('status')}, "
            f"{summary.get('solved_by', '')} {summary.get('solve_ms', '')} ms"
            f"{where} {summary.get('reason', '')}".rstrip(),
            flush=True,
        )
        if ok and reacher.last_key is not None:
            print(f"  lookup table key {reacher.last_key}", flush=True)
            _last = (key, None, reacher.last_key)
        if ok and named and reacher.last is not None:
            learn(key, task, list(reacher.last.joints), "reach", reacher.last_key)
        if ok or summary.get("status") != "unreachable":
            return False
        print("[3 gemini] reach found nothing, asking Gemini", flush=True)
    else:
        print("[3 gemini]", flush=True)
    if await solve(task):
        joints = list((await station.arm(ARM).state()).measured_joints)
        learn(key, task, joints, "gemini")
    return True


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
