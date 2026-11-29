"""Instructions resolved without Gemini where possible: learned targets, skills.toml, then reach."""

import asyncio
import json
import math
import re
import time
import tomllib
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from hebbian_rua.client.contract.station_api import (
    ActionSequenceGripper,
    ActionSequenceJointsMovement,
    ActionSequenceMove,
    ActionSequenceRequest,
    ActionSequenceStep,
    CommandRefused,
    GraspOrientation,
    PoseDescription,
    PoseProjection,
    ProgramCompiled,
    ProgramRejected,
    QuaternionOrientation,
    StationStreamJointsCommand,
)
from hebbian_rua.client.station_client import Lease, LeasedArm, StationClient
from hebbian_rua.client.station_types import CommandResult

from hackathon import reach

if TYPE_CHECKING:
    import numpy
from hackathon.rehearse import ARM

KNOWLEDGE = Path(__file__).with_name("skills.toml")
JOINTS = ("pan", "lift", "elbow", "wrist", "roll")
RELATIVE = {"jog", "joint", "gripper", "gripper_step", "upright", "level", "contact"}
NEVER_LEARNED = RELATIVE | {
    "reset",
    "save_reset",
    "roll_neutral",
    "joint_to",
    "look_down",
    "look_level",
}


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


NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "couple": 2,
    "few": 3,
}


def _numbers(words: list[str]) -> list[str]:
    """Number words as digits: two, twenty five, a or half a before a unit."""
    units = knowledge()["jog"]["units"]
    out: list[str] = []
    index = 0
    while index < len(words):
        word = words[index]
        if word in NUMBER_WORDS or word == "hundred":
            total = 0.0
            while index < len(words) and (
                words[index] in NUMBER_WORDS or words[index] in ("hundred", "and")
            ):
                if words[index] == "hundred":
                    total = max(total, 1) * 100
                elif words[index] != "and":
                    total += NUMBER_WORDS[words[index]]
                index += 1
            if index < len(words) and words[index] == "of":
                index += 1
            out.append(f"{total:g}")
            continue
        rest = words[index + 1 :]
        if word == "half" and rest[:1] == ["a"] and rest[1:2] and rest[1] in units:
            out.append("0.5")
            index += 2
            continue
        if word in ("a", "an") and rest[:1] and rest[0] in units:
            out.append("1")
            index += 1
            continue
        out.append(word)
        index += 1
    return out


def _number(word: str) -> float | None:
    return float(word) if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", word) else None


def _gripper(words: list[str]) -> Skill | None:
    gripper = knowledge()["gripper"]
    action: str | None = None
    opening: float | None = None
    amount: float | None = None
    step: float | None = None
    for word in words:
        if word in gripper["open"]:
            action = "open"
        elif word in gripper["close"]:
            action = "close"
        elif (number := _number(word)) is not None:
            opening = number / 100 if abs(number) > 1 else number
        elif word in gripper["amounts"]:
            amount = gripper["amounts"][word]
        elif word in gripper["steps"]:
            step = gripper["steps"][word]
        elif word not in gripper["words"]:
            return None
    named = any(word in ("gripper", "jaws", "jaw", "claw") for word in words)
    incremental = any(word in gripper["incremental"] for word in words)
    if (
        action is not None
        and opening is None
        and amount is None
        and (step is not None or incremental)
    ):
        size = gripper["step"] if step is None else step
        return Skill("gripper_step", value=size if action == "open" else -size)
    if action is None and not (named and (opening is not None or amount is not None)):
        return None
    if opening is None and amount is not None:
        opening = 1.0 - amount if action == "close" else amount
    if opening is None:
        opening = 0.0 if action == "close" else 1.0
    elif (
        action == "close"
        and opening not in (0.0, 1.0)
        and amount is None
        and "to" not in words
    ):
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


def _joint_to(words: list[str]) -> Skill | None:
    """An absolute joint angle: roll to 0 deg, set the lift to -20, pan to 0.5 rad."""
    if "to" not in words:
        return None
    joints = knowledge()["joints"]
    index: int | None = None
    value: float | None = None
    radians = False
    filler = {"set", "the", "to", "move", "turn", "rotate", "go", "please", "joint"}
    for position, word in enumerate(words):
        number = _number(word)
        if word in joints["names"]:
            index = joints["names"][word]
        elif number is not None and position and words[position - 1] == "joint":
            index = int(number) - 1
        elif number is not None:
            value = number
        elif word in ("rad", "rads", "radian", "radians"):
            radians = True
        elif word in ("deg", "degree", "degrees", "minus", "negative"):
            if word in ("minus", "negative") and value is None:
                filler.add("__negate__")
        elif word not in filler and word not in joints["effector"]:
            return None
    if index is None or value is None or not 0 <= index <= 4:
        return None
    if "__negate__" in filler:
        value = -abs(value)
    return Skill(
        "joint_to", value=value if radians else math.radians(value), joint=index
    )


_last_jog_mm: float | None = None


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
    if "more" in words and size is None:
        size = _last_jog_mm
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
    words = _numbers(_words(text))
    if not words or _bare(words):
        return None
    phrase = " ".join(words)
    for skill in knowledge()["skills"]:
        if phrase in skill["phrases"]:
            return Skill(skill["name"])
    return (
        _joint_to(words)
        or _attitude(words)
        or _gripper(words)
        or _joint(words)
        or _jog(words)
    )


def reset_joints() -> list[float]:
    """The recorded reset servo pose: camera top-down and upright, gripper closed."""
    return [float(value) for value in knowledge()["reset"]["joints"]]


def save_reset(joints: list[float]) -> None:
    """Record joints as the reset pose in skills.toml."""
    text = KNOWLEDGE.read_text()
    line = "joints = [" + ", ".join(f"{value:.4f}" for value in joints) + "]"
    start = text.index("[reset]\n")
    end = text.index("\n[", start + 1)
    section = re.sub(r"(?m)^joints = \[.*\]$", line, text[start:end])
    KNOWLEDGE.write_text(text[:start] + section + text[end:])
    knowledge.cache_clear()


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


async def _grip(
    arm: LeasedArm, station: StationClient, opening: float
) -> CommandResult:
    """Set the gripper, re-commanding slower when a close stops short on a false contact."""
    retry = knowledge()["gripper"]["retry"]
    result = await arm.set_gripper(opening)
    speed = retry["speed"]
    for _ in range(retry["times"]):
        now = (await station.arm(ARM).state()).gripper_opening
        if now is None or now - opening <= retry["slack"]:
            break
        print(
            f"  gripper stopped at {now:.2f}, closing again at {speed} rad/s",
            flush=True,
        )
        result = await arm.set_gripper(opening, max_joint_speed=speed)
        speed /= 2
    return result


def _center_mm(opening: float) -> float:
    """Jaw midpoint along the tool x axis for an opening, from the jaw tips of the model."""
    table = knowledge()["gripper"]["center_mm"]
    place = min(max(opening, 0.0), 1.0) * (len(table) - 1)
    low = min(int(place), len(table) - 2)
    return table[low] + (place - low) * (table[low + 1] - table[low])


async def _free(station: StationClient) -> None:
    """Clear a trip where the arm stands, without rehoming it."""
    arm = station.arm(ARM)
    state = await arm.state()
    cleared = await arm.clear_fault()
    if state.recovery_issue is not None:
        await arm.approve_recovery()
    enabled = await arm.enable()
    print(
        f"  cleared the trip: {cleared.outcome}, enable {enabled.outcome}", flush=True
    )


async def _contact(station: StationClient, lease: Lease) -> CommandResult | None:
    """Lower straight down until contact, streamed or stepped as contact.mode says."""
    if knowledge()["contact"]["mode"] == "stream":
        result = await _stream_contact(station, lease)
        if result is not None:
            return result
        print("  falling back to the stepped descent", flush=True)
    return await _step_contact(station, lease.arm(ARM))


async def _stream_contact(station: StationClient, lease: Lease) -> CommandResult | None:
    """Stream joint goals down a previewed vertical line and stop on lag, stall, effort or a trip, None when it cannot start."""
    table = knowledge()["contact"]
    stream = table["stream"]
    state = await station.arm(ARM).state()
    tool = state.tool
    if tool is None:
        raise RuntimeError("the arm has no tool pose, is it enabled?")
    x, y, start = tool.position
    offset = reach.gap_offset(state.gripper_opening)
    axis = reach.axis_x(list(tool.quaternion))
    print(
        f"  aiming the jaw gap, {abs(offset) * 1000:.0f} mm from the tip, streaming "
        f"down from ({(x + offset * axis[0]) * 1000:.0f}, "
        f"{(y + offset * axis[1]) * 1000:.0f}) mm",
        flush=True,
    )
    spacing = stream["column_mm"] / 1000
    count = int(table["travel_mm"] / stream["column_mm"]) + 1
    kinematics, joints = _model(state)
    column: list[list[float]] = [joints]
    floor = None
    for _ in range(count - 1):
        solved = _solve_held(kinematics, column[-1], (0.0, 0.0, -spacing), exact=True)
        if not solved.clear or solved.fraction < 0.9 or math.hypot(*solved.drift) > 1:
            floor = "the arm cannot go lower with the roll held"
            break
        if (
            max(abs(a - b) for a, b in zip(solved.joints, column[-1], strict=True))
            > stream["jump_rad"]
        ):
            floor = "the solver flips branch below here"
            break
        column.append(solved.joints)
    print(f"  roll held at {math.degrees(joints[4]):.0f} deg", flush=True)
    if len(column) < 2:
        print(f"  cannot stream down from here: {floor}", flush=True)
        return None
    bottom = start - spacing * (len(column) - 1)
    print(
        f"  previewed {len(column)} goals down to z={bottom * 1000:.0f} mm"
        + (f" ({floor})" if floor else ""),
        flush=True,
    )
    operation = uuid.uuid4()
    answer = await lease.send(
        ARM,
        StationStreamJointsCommand(
            joints=column[0], max_joint_speed=stream["joint_speed"]
        ),
        operation_id=operation,
    )
    if isinstance(answer, CommandRefused):
        print(
            f"  the stream was refused: {answer.reason.value}: {answer.detail}",
            flush=True,
        )
        return None
    rate = stream["speed_mm_s"] / 1000
    period = 1 / stream["rate_hz"]
    lag, stall_speed = stream["lag_mm"] / 1000, stream["stall_fraction"] * rate
    began = time.monotonic()
    sequence, why = 0, None
    baseline: list[list[float]] = []
    last_z, last_t, stalled_since = start, began, None
    try:
        while why is None:
            elapsed = time.monotonic() - began
            place = min(elapsed * rate / spacing, len(column) - 1)
            low = min(int(place), len(column) - 2)
            share = place - low
            goal = [
                a + share * (b - a)
                for a, b in zip(column[low], column[low + 1], strict=True)
            ]
            target = start - place * spacing
            sequence += 1
            sent = await lease.update_stream_goal(operation, sequence, goal)
            if isinstance(sent, CommandRefused):
                why = f"stream ended ({sent.reason.value})"
                break
            now = await station.arm(ARM).state()
            if now.active_trip is not None or now.mode.value == "faulted":
                why = f"tripped ({now.active_trip or now.fault})"
                break
            if now.tool is None:
                why = "no tool pose"
                break
            z, t = now.tool.position[2], time.monotonic()
            speed = (last_z - z) / max(t - last_t, 1e-3)
            last_z, last_t = z, t
            efforts = [now.measured_joint_efforts[i] for i in stream["effort_joints"]]
            if elapsed < stream["settle_s"]:
                baseline.append(efforts)
            elif z - target > lag:
                why = f"lag, {(z - target) * 1000:.0f} mm behind the goal"
            elif (
                baseline
                and stream["effort_jump"] > 0
                and any(
                    abs(e - sum(b[i] for b in baseline) / len(baseline))
                    > stream["effort_jump"]
                    for i, e in enumerate(efforts)
                )
            ):
                why = "effort jump " + ", ".join(
                    f"{e - sum(b[i] for b in baseline) / len(baseline):+.0f}"
                    for i, e in enumerate(efforts)
                )
            elif place < len(column) - 1 and speed < stall_speed:
                stalled_since = stalled_since or t
                if t - stalled_since >= stream["stall_s"]:
                    why = f"stall, {speed * 1000:.0f} mm/s"
            else:
                stalled_since = None
            if (
                why is None
                and place >= len(column) - 1
                and z - bottom <= table["slack_mm"] / 1000
            ):
                why = "end" if floor is None else "limit"
            await asyncio.sleep(max(0.0, period - (time.monotonic() - t)))
    finally:
        result = await station.arm(ARM).stop()
    end = (await station.arm(ARM).state()).tool
    z = end.position[2] if end is not None else last_z
    down = (start - z) * 1000
    if why == "end":
        print(
            f"  no contact after {down:.0f} mm down, at z={z * 1000:.0f} mm", flush=True
        )
    elif why == "limit":
        print(
            f"  no contact: {floor}, stopped at z={z * 1000:.0f} mm after "
            f"{down:.0f} mm down",
            flush=True,
        )
    else:
        print(
            f"  contact at z={z * 1000:.0f} mm after {down:.0f} mm down ({why})",
            flush=True,
        )
    return result


async def _step_contact(station: StationClient, arm: LeasedArm) -> CommandResult | None:
    """Lower straight down in small slow steps until a step stops short, then stop there."""
    table = knowledge()["contact"]
    tool = (await station.arm(ARM).state()).tool
    if tool is None:
        raise RuntimeError("the arm has no tool pose, is it enabled?")
    x, y, start = tool.position
    kinematics, held = _model(await station.arm(ARM).state())
    print(f"  roll held at {math.degrees(held[4]):.0f} deg", flush=True)
    offset = reach.gap_offset((await station.arm(ARM).state()).gripper_opening)
    axis = reach.axis_x(list(tool.quaternion))
    gap = (x + offset * axis[0], y + offset * axis[1])
    print(
        f"  aiming the jaw gap, {abs(offset) * 1000:.0f} mm from the tip, down from "
        f"({gap[0] * 1000:.0f}, {gap[1] * 1000:.0f}) mm",
        flush=True,
    )
    step, slack = table["step_mm"] / 1000, table["slack_mm"] / 1000
    travelled, result, why = 0.0, None, None
    while travelled + step <= table["travel_mm"] / 1000 + 1e-9:
        commanded = start - travelled - step
        solved = _solve_held(kinematics, held, (0.0, 0.0, -step), exact=True)
        if not solved.clear or solved.fraction < 0.9:
            why = "limit"
            break
        result = await arm.move_to_joints(solved.joints, max_joint_speed=table["speed"])
        if result.outcome == "rejected":
            why = "rejected"
            break
        if result.outcome == "tripped":
            why = "tripped"
            await _free(station)
            break
        now = (await station.arm(ARM).state()).tool
        short = now is not None and now.position[2] - commanded > slack
        if result.completed and result.was_limited and short:
            why = "limit"
            break
        if not result.completed or short:
            why = str(result.outcome)
            break
        travelled += step
        held = solved.joints
    end = (await station.arm(ARM).state()).tool
    z = end.position[2] if end is not None else start - travelled
    down = (start - z) * 1000
    if why == "rejected" and down < 1:
        print(
            f"  cannot go straight down from here: {result.detail}",
            flush=True,
        )
    elif why is None:
        print(
            f"  no contact after {down:.0f} mm down, at z={z * 1000:.0f} mm", flush=True
        )
    elif why == "limit":
        print(
            f"  no contact: the arm cannot go lower holding this orientation, stopped "
            f"at z={z * 1000:.0f} mm after {down:.0f} mm down",
            flush=True,
        )
    else:
        print(
            f"  contact at z={z * 1000:.0f} mm after {down:.0f} mm down ({why})",
            flush=True,
        )
    return result


def _center_plan(
    kinematics: "_Kinematics",
    joints: list[float],
    tool: PoseDescription,
    now: float,
    opening: float,
) -> tuple[list[float], str] | None:
    """Roll-locked joints that keep the jaw midpoint put for a new opening, with its note, or None."""
    shift = (_center_mm(now) - _center_mm(opening)) / 1000
    if abs(shift) < 0.001:
        return None
    axis = _rotate(tool.quaternion, (1.0, 0.0, 0.0))
    delta = [shift * value for value in axis]
    solved = _held(kinematics, joints, delta, exact=True)
    if solved is None:
        print("  cannot shift to keep the opening centered here, moving the jaw only")
        return None
    goal = [p + d for p, d in zip(tool.position, delta, strict=True)]
    off = math.dist(goal, solved.position) * 1000
    tail = f", {off:.0f} mm off center, as far as it reaches" if off >= 2 else ""
    if abs(solved.tilt) >= 1:
        tail += f", tilted the jaws {solved.tilt:+.0f} deg"
    note = (
        f"shifted {shift * 1000:+.0f} mm along the jaws to keep the opening "
        f"centered{tail}, roll held at {math.degrees(solved.joints[4]):.0f} deg"
    )
    return solved.joints, note


async def _centered(
    arm: LeasedArm, station: StationClient, opening: float
) -> CommandResult:
    """Set the gripper while shifting the tool so the jaw midpoint stays put."""
    state = await station.arm(ARM).state()
    tool, now = state.tool, state.gripper_opening
    if tool is None or now is None:
        return await _grip(arm, station, opening)
    kinematics, joints = _model(state)
    plan = _center_plan(kinematics, joints, tool, now, opening)
    if plan is None:
        return await _grip(arm, station, opening)
    target, note = plan
    await arm.run_action_sequence(
        [
            ActionSequenceMove(
                goal=ActionSequenceJointsMovement(joints=target),
                gripper_opening=opening,
            )
        ]
    )
    print(f"  {note}", flush=True)
    return await _grip(arm, station, opening)


class _Kinematics:
    """Tool pose for joint angles from the SO-101 model, calibrated to the station's tool frame."""

    def __init__(
        self, joints: list[float], position: list[float], quaternion: list[float]
    ) -> None:
        import mujoco
        import numpy

        from hackathon.sim.assets import so101_directory
        from hackathon.sim.scene import ARM_JOINTS, TOOL_OFFSET

        self._mujoco, self._numpy = mujoco, numpy
        self._model = mujoco.MjModel.from_xml_path(str(so101_directory() / "so101.xml"))
        self._data = mujoco.MjData(self._model)
        self._addresses = [self._model.joint(name).qposadr[0] for name in ARM_JOINTS]
        self._body = self._model.body("gripper").id
        self._offset = numpy.array(TOOL_OFFSET)
        body, site = self._frame(joints)
        self._turn = body.T @ self._matrix(quaternion)
        self._shift = numpy.array(position) - site

    def _matrix(self, quaternion: list[float]) -> "numpy.ndarray":
        x, y, z, w = quaternion
        matrix = self._numpy.zeros(9)
        self._mujoco.mju_quat2Mat(matrix, self._numpy.array([w, x, y, z]))
        return matrix.reshape(3, 3)

    def _frame(self, joints: list[float]) -> "tuple[numpy.ndarray, numpy.ndarray]":
        self._data.qpos[:] = 0
        for address, angle in zip(self._addresses, joints, strict=True):
            self._data.qpos[address] = angle
        self._mujoco.mj_kinematics(self._model, self._data)
        body = self._data.xmat[self._body].reshape(3, 3).copy()
        return body, self._data.xpos[self._body] + body @ self._offset

    def limits(self) -> list[tuple[float, float]]:
        from hackathon.sim.scene import ARM_JOINTS

        return [tuple(self._model.joint(name).range) for name in ARM_JOINTS]

    def collides(self, joints: list[float]) -> bool:
        """Whether the arm touches itself at these joints."""
        self._frame(joints)
        self._mujoco.mj_collision(self._model, self._data)
        return any(
            contact.dist < -0.001 for contact in self._data.contact[: self._data.ncon]
        )

    def lowest_body(self, joints: list[float]) -> float:
        """Height of the lowest moving body origin, in the station frame."""
        self._frame(joints)
        return float(min(self._data.xpos[2:, 2])) + float(self._shift[2])

    def pose(self, joints: list[float]) -> tuple[list[float], list[float]]:
        body, site = self._frame(joints)
        quaternion = self._numpy.zeros(4)
        self._mujoco.mju_mat2Quat(quaternion, (body @ self._turn).flatten())
        w, x, y, z = quaternion
        return list(site + self._shift), [x, y, z, w]


@dataclass
class _Held:
    """A roll-locked joint target for a tool move and what it gives up."""

    joints: list[float]
    position: list[float]
    fraction: float
    drift: list[float]
    tilt: float
    pan: float
    clear: bool

    def note(self) -> str:
        changes = [f"roll held at {math.degrees(self.joints[4]):.0f} deg"]
        if math.hypot(*self.drift) >= 1:
            changes.append(
                f"drifted ({self.drift[0]:+.0f}, {self.drift[1]:+.0f}, "
                f"{self.drift[2]:+.0f}) mm off the line"
            )
        if abs(self.tilt) >= 1:
            changes.append(f"tilted the jaws {self.tilt:+.0f} deg")
        if abs(self.pan) >= 1:
            changes.append(f"panned {self.pan:+.0f} deg")
        if self.fraction < 0.99:
            changes.append(
                f"only {max(self.fraction, 0.0):.0%} of the move is reachable"
            )
        return ", ".join(changes)


def _pitch(kinematics: _Kinematics, joints: list[float]) -> float:
    approach = reach.axis_z(kinematics.pose(joints)[1])
    return math.asin(max(-1.0, min(1.0, approach[2])))


def _solve_held(
    kinematics: _Kinematics,
    joints: list[float],
    delta: tuple[float, float, float] | list[float],
    exact: bool = False,
) -> _Held:
    """Joints that move the tool by delta with wrist roll locked, pan locked for vertical moves."""
    import numpy

    start = numpy.array(kinematics.pose(joints)[0])
    size = float(numpy.linalg.norm(delta))
    unit = numpy.array(delta) / size
    goal = start + numpy.array(delta)
    pitch = _pitch(kinematics, joints)
    free = [1, 2, 3] if math.hypot(delta[0], delta[1]) < 1e-4 else [0, 1, 2, 3]
    bounds = [
        (min(low, value), max(high, value))
        for (low, high), value in zip(kinematics.limits(), joints, strict=True)
    ]
    side = 1.0 if exact else 0.03
    tilt_weight = side * 0.0573 * (0.03 if exact else 1.0)

    def residual(candidate: list[float]) -> "numpy.ndarray":
        position, quaternion = kinematics.pose(candidate)
        error = numpy.array(position) - goal
        along = float(error @ unit)
        across = error - along * unit
        approach = reach.axis_z(quaternion)
        tilt = math.asin(max(-1.0, min(1.0, approach[2]))) - pitch
        return numpy.array([along, *(side * across), tilt_weight * tilt])

    current, error = list(joints), residual(joints)
    damping = 1e-6
    for _ in range(80):
        jacobian = numpy.zeros((len(error), len(free)))
        for column, index in enumerate(free):
            nudged = list(current)
            nudged[index] += 1e-5
            jacobian[:, column] = (residual(nudged) - error) / 1e-5
        step = -numpy.linalg.solve(
            jacobian.T @ jacobian + damping * numpy.eye(len(free)), jacobian.T @ error
        )
        trial = list(current)
        for column, index in enumerate(free):
            low, high = bounds[index]
            trial[index] = min(max(current[index] + float(step[column]), low), high)
        trial_error = residual(trial)
        if trial_error @ trial_error < error @ error:
            current, error = trial, trial_error
            damping = max(damping / 3, 1e-9)
            if float(numpy.max(numpy.abs(step))) < 1e-7:
                break
        else:
            damping *= 5
            if damping > 1e3:
                break
    position = kinematics.pose(current)[0]
    moved = numpy.array(position) - start
    fraction = float(moved @ unit) / size
    drift = (moved - fraction * size * unit) * 1000
    path = [
        [a + part * (b - a) for a, b in zip(joints, current, strict=True)]
        for part in (0.25, 0.5, 0.75, 1.0)
    ]
    clear = kinematics.lowest_body(current) >= 0.02 and not any(
        kinematics.collides(point) for point in path
    )
    return _Held(
        current,
        list(position),
        fraction,
        [float(value) for value in drift],
        math.degrees(_pitch(kinematics, current) - pitch),
        math.degrees(current[0] - joints[0]),
        clear,
    )


def _held(
    kinematics: _Kinematics,
    joints: list[float],
    delta: tuple[float, float, float] | list[float],
    exact: bool = False,
) -> _Held | None:
    """The roll-locked move, shortened until the arm stays clear of itself, or None."""
    for part in (1.0, 0.75, 0.5, 0.25):
        solved = _solve_held(
            kinematics, joints, [part * value for value in delta], exact
        )
        if solved.clear:
            solved.fraction *= part
            return solved
    return None


def _pitch_flex(
    kinematics: _Kinematics, joints: list[float], down: bool
) -> tuple[float, float]:
    """Wrist flex alone that points the jaws straight down, or level outward, and the deg it stays off."""
    position = kinematics.pose(joints)[0]
    outward = (position[0], position[1])
    low, high = kinematics.limits()[3]
    low, high = min(low, joints[3]), max(high, joints[3])
    best, best_off = joints[3], 180.0
    steps = int((high - low) / math.radians(0.25)) + 1
    for step in range(steps + 1):
        flex = low + (high - low) * step / steps
        candidate = [*joints[:3], flex, joints[4]]
        approach = reach.axis_z(kinematics.pose(candidate)[1])
        elevation = math.degrees(math.asin(max(-1.0, min(1.0, approach[2]))))
        if down:
            off = elevation + 90
        elif approach[0] * outward[0] + approach[1] * outward[1] > 0:
            off = abs(elevation)
        else:
            continue
        if off < best_off and not kinematics.collides(candidate):
            best, best_off = flex, off
    return best, best_off


def _model(state: object) -> tuple[_Kinematics, list[float]]:
    joints = list(state.commanded_joints or state.measured_joints)
    return _Kinematics(
        joints, list(state.tool.position), list(state.tool.quaternion)
    ), joints


@dataclass
class _Planned:
    """Where the arm will be after the steps planned so far."""

    tool: PoseDescription
    joints: list[float]
    opening: float


async def _settle(
    station: StationClient,
    kinematics: _Kinematics,
    joints: list[float] | None,
    position: list[float] | None = None,
    orientation: GraspOrientation | QuaternionOrientation | None = None,
) -> tuple[PoseDescription, list[float]]:
    """Predicted tool pose and joints after moving to joints, or to a pose."""
    if joints is not None:
        position, quaternion = kinematics.pose(joints)
        orientation = QuaternionOrientation(quaternion=quaternion)
    projection = await station.arm(ARM).preview_pose(position, orientation)
    if not reach._within(projection):
        reason = (
            projection.outcome.reason
            if isinstance(projection, PoseProjection)
            else projection
        )
        raise ValueError(f"a planned step is not reachable: {reason}")
    pose = projection.outcome.pose
    tool = PoseDescription.model_construct(
        position=list(pose.position),
        quaternion=list(pose.quaternion),
        orientation=pose.orientation,
    )
    return tool, list(joints if joints is not None else pose.joints)


async def sequence(
    lines: list[str], station: StationClient, key: str = "real"
) -> ActionSequenceRequest:
    """One RUA action sequence for skill lines, each step planned from where the last one ends."""
    state = await station.arm(ARM).state()
    if state.tool is None:
        raise ValueError("the arm has no tool pose, is it enabled?")
    joints = list(state.commanded_joints or state.measured_joints)
    kinematics = _Kinematics(
        joints, list(state.tool.position), list(state.tool.quaternion)
    )
    plan = _Planned(state.tool, joints, state.gripper_opening or 0.0)
    learned = _learned().get(key, {})
    steps: list[ActionSequenceStep] = []

    def add(action: ActionSequenceMove | ActionSequenceGripper) -> None:
        steps.append(ActionSequenceStep(arms={ARM: action}))

    for line in lines:
        words = _words(line)
        skill = match(line)
        entry = learned.get(phrase(line))
        reachable = _reach_goal(words)
        if reachable is not None and _azimuthal(reachable[0]):
            entry = None
        if entry is not None and not (
            skill is not None and skill.name in NEVER_LEARNED
        ):
            target = list(entry["joints"])
            add(ActionSequenceMove(goal=ActionSequenceJointsMovement(joints=target)))
            plan.tool, plan.joints = await _settle(station, kinematics, target)
            continue
        if skill is None:
            parsed = _reach_goal(words)
            if parsed is None:
                raise ValueError(f"no skill for {line!r}, it needs the agent")
            goal = dict(parsed[0])
            for axis in goal.pop("here", []):
                goal[f"{axis}_mm"] = plan.tool.position["xyz".index(axis)] * 1000
            if goal["extreme"] == "lowest" and "x_mm" in goal:
                goal["floor_mm"] = min(50.0, plan.tool.position[2] * 1000)
            solution = await reach.Reacher(station, None, key).solve(
                reach.Goal.parse(goal), plan.tool, plan.opening, plan.joints
            )
            if isinstance(solution, str):
                raise ValueError(f"{line!r}: {solution}")
            add(
                ActionSequenceMove(
                    goal=ActionSequenceJointsMovement(joints=solution.joints)
                )
            )
            plan.tool, plan.joints = await _settle(station, kinematics, solution.joints)
            continue
        if skill.name in ("gripper", "gripper_step"):
            opening = (
                skill.value
                if skill.name == "gripper"
                else min(max(plan.opening + skill.value, 0.0), 1.0)
            )
            centered = _center_plan(
                kinematics, plan.joints, plan.tool, plan.opening, opening
            )
            if centered is None:
                add(ActionSequenceGripper(gripper_opening=opening))
            else:
                target, note = centered
                print(f"  {line}: {note}", flush=True)
                add(
                    ActionSequenceMove(
                        goal=ActionSequenceJointsMovement(joints=target),
                        gripper_opening=opening,
                    )
                )
                plan.tool, plan.joints = await _settle(station, kinematics, target)
            plan.opening = opening
        elif skill.name == "jog":
            solved = _held(kinematics, plan.joints, skill.delta)
            if solved is None:
                raise ValueError(f"{line!r}: no part of that jog is reachable")
            print(f"  {line}: {solved.note()}", flush=True)
            add(
                ActionSequenceMove(
                    goal=ActionSequenceJointsMovement(joints=solved.joints)
                )
            )
            plan.tool, plan.joints = await _settle(station, kinematics, solved.joints)
        elif skill.name in ("joint", "upright", "level"):
            target = list(plan.joints)
            if skill.name == "joint":
                target[skill.joint] += skill.value
                if skill.joint == 4 and abs(target[4]) > math.pi:
                    target[4] = (target[4] + math.pi) % math.tau - math.pi
            elif skill.name == "upright":
                target[4] = _upright_roll(plan.tool, target)
            else:
                target[3] = _level_flex(plan.tool, target)
            add(ActionSequenceMove(goal=ActionSequenceJointsMovement(joints=target)))
            plan.tool, plan.joints = await _settle(station, kinematics, target)
        elif skill.name == "reset":
            target = reset_joints()
            add(
                ActionSequenceMove(
                    goal=ActionSequenceJointsMovement(joints=target),
                    gripper_opening=0.0,
                )
            )
            plan.tool, plan.joints = await _settle(station, kinematics, target)
            plan.opening = 0.0
        elif skill.name in ("look_down", "look_level"):
            target = list(plan.joints)
            target[3], off = _pitch_flex(
                kinematics, plan.joints, skill.name == "look_down"
            )
            if off >= 1:
                print(f"  {line}: pitch limited at {off:.0f} deg off", flush=True)
            add(ActionSequenceMove(goal=ActionSequenceJointsMovement(joints=target)))
            plan.tool, plan.joints = await _settle(station, kinematics, target)
        elif skill.name in ("joint_to", "roll_neutral"):
            target = list(plan.joints)
            if skill.name == "joint_to":
                target[skill.joint] = skill.value
            else:
                target[4] = reset_joints()[4]
            add(ActionSequenceMove(goal=ActionSequenceJointsMovement(joints=target)))
            plan.tool, plan.joints = await _settle(station, kinematics, target)
        else:
            raise ValueError(f"{line!r} ({skill.name}) cannot go into a sequence")
    return ActionSequenceRequest(steps=steps)


async def compile(
    lines: list[str], station: StationClient, key: str = "real"
) -> ProgramCompiled | str:
    """The compiled program for skill lines, or why the planner or the station rejects it."""
    try:
        request = await sequence(lines, station, key)
    except ValueError as error:
        return str(error)
    outcome = await station.compile_action_sequence(request)
    if isinstance(outcome, ProgramRejected):
        return "; ".join(
            f"step {item.step}: {item.detail}" if item.step is not None else item.detail
            for item in outcome.diagnostics
        )
    return outcome


async def run(skill: Skill, station: StationClient, lease: Lease) -> bool:
    """Run one skill, print its outcome and where the tool ended, True when it completed."""
    arm = lease.arm(ARM)
    speed = knowledge()["speed"]
    before = list((await station.arm(ARM).state()).measured_joints)
    target: list[float] | None = None
    if skill.name in ("look_down", "look_level"):
        state = await station.arm(ARM).state()
        kinematics, joints = _model(state)
        flex, off = _pitch_flex(kinematics, joints, skill.name == "look_down")
        print(
            f"  wrist flex {math.degrees(joints[3]):.0f} -> {math.degrees(flex):.0f} deg, "
            f"roll held at {math.degrees(joints[4]):.0f} deg"
            + (f", pitch limited at {off:.0f} deg off" if off >= 1 else ""),
            flush=True,
        )
        skill = Skill("joint", value=flex - joints[3], joint=3)
    if skill.name == "roll_neutral":
        skill = Skill("joint_to", value=reset_joints()[4], joint=4)
    if skill.name == "joint_to":
        state = await station.arm(ARM).state()
        current = list(state.commanded_joints or state.measured_joints)[skill.joint]
        print(
            f"  {JOINTS[skill.joint]} {math.degrees(current):.0f} -> "
            f"{math.degrees(skill.value):.0f} deg",
            flush=True,
        )
        skill = Skill("joint", value=skill.value - current, joint=skill.joint)
    if skill.name == "reset":
        joints = reset_joints()
        print(
            "  reset joints (deg): "
            + ", ".join(
                f"{name} {math.degrees(value):.0f}"
                for name, value in zip(JOINTS, joints, strict=True)
            )
            + ", gripper closed",
            flush=True,
        )
        await arm.run_action_sequence(
            [
                ActionSequenceMove(
                    goal=ActionSequenceJointsMovement(joints=joints),
                    gripper_opening=0.0,
                )
            ]
        )
        await _grip(arm, station, 0.0)
        result = await arm.move_to_joints(joints, max_joint_speed=speed)
    elif skill.name == "save_reset":
        joints = list((await station.arm(ARM).state()).measured_joints)
        save_reset(joints)
        print(
            "  saved as reset (deg): "
            + ", ".join(
                f"{name} {math.degrees(value):.0f}"
                for name, value in zip(JOINTS, joints, strict=True)
            )
            + ", gripper closed on reset",
            flush=True,
        )
        result = None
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
    elif skill.name == "contact":
        result = await _contact(station, lease)
    elif skill.name == "learned":
        result = await arm.move_to_joints(list(skill.joints), max_joint_speed=speed)
    elif skill.name == "rehome":
        result = await arm.rehome()
    elif skill.name == "gripper":
        result = await _centered(arm, station, skill.value)
    elif skill.name == "gripper_step":
        opening = (await station.arm(ARM).state()).gripper_opening or 0.0
        result = await _centered(
            arm, station, min(max(opening + skill.value, 0.0), 1.0)
        )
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
        global _last_jog_mm
        tool = (await station.arm(ARM).state()).tool
        if tool is None:
            raise RuntimeError("the arm has no tool pose, is it enabled?")
        _last_jog_mm = math.hypot(*skill.delta) * 1000
        start = list(tool.position)
        kinematics, joints = _model(await station.arm(ARM).state())
        solved = _held(kinematics, joints, skill.delta)
        if solved is None:
            print("  no part of that jog is reachable", flush=True)
            result = None
        else:
            target = solved.position
            print(f"  {solved.note()}", flush=True)
            result = await arm.move_to_joints(solved.joints, max_joint_speed=speed)
        after = (await station.arm(ARM).state()).tool
        if after is not None:
            moved = [(b - a) * 1000 for a, b in zip(start, after.position, strict=True)]
            print(
                f"  moved ({moved[0]:+.0f}, {moved[1]:+.0f}, {moved[2]:+.0f}) mm, "
                f"{math.hypot(*moved):.1f} of {_last_jog_mm:.1f} mm asked",
                flush=True,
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
    if state.gripper_opening is not None and skill.name in ("gripper", "gripper_step"):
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


def _azimuthal(goal: dict) -> bool:
    """A height extreme with x and y free, solved in the arm's current plane, so never learned."""
    return (
        goal.get("extreme") in ("highest", "lowest")
        and "x_mm" not in goal
        and "y_mm" not in goal
    )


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
    parsed_line = _reach_goal(words)
    if learned is not None and parsed_line is not None and _azimuthal(parsed_line[0]):
        learned = None
    parsed_skill = match(task)
    if (
        learned is not None
        and parsed_skill is not None
        and parsed_skill.name in NEVER_LEARNED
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
        await run(skill, station, lease)
        return False
    parsed = _reach_goal(words)
    if parsed is not None:
        goal, named = parsed
        named = named and not _azimuthal(goal)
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
        if summary.get("aimed"):
            print(f"  {summary['aimed']}", flush=True)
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
