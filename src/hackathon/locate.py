"""Target acquisition for any object: close the jaws for the camera, face it, move over a grip point, turn the jaws across the part, re-center."""

import math
import re
from base64 import b64decode
from collections.abc import Awaitable, Callable

from google.genai import types
from hebbian_rua.client.contract.station_api import (
    ObservationAnswer1,
    ObservationRequest,
)
from hebbian_rua.client.station_client import Lease, StationClient
from pydantic import BaseModel

from hackathon import kb, skills
from hackathon.gemini import Gemini
from hackathon.rehearse import ARM

GAP = "the gap between the jaws (the midpoint between both fingertips)"
NOT_JAW = "not the fixed jaw or any other part of the gripper"

PITFALLS = (
    f"Put {GAP} directly above the grip point, {NOT_JAW}.",
    "Keep the jaws fully closed while looking, so the wrist camera view stays aligned.",
    "Point the jaws straight down over the grip point before turning them.",
    "The part must run vertically in the wrist image, straight out from the seam "
    "between the jaws.",
    "Reach targets aim the jaw-gap center (point tip only for the fixed jaw tip), but a "
    "turn of the wrist can still shift the gap off the grip point: re-center after it.",
)

type Instruct = Callable[[str], Awaitable[bool]]


CLEARANCE_MM = 50.0
GOOD_GAP_MM = 15.0
GOOD_JAW_DEG = 25.0
ALIGN_TRIES = 4
SWEEP = {"step_deg": 15.0, "range_deg": 180.0, "refine": True}


class Check(BaseModel):
    over: bool
    across: bool
    jaw_off_degrees: float
    gap_off_mm: float
    gap_toward: str
    clearance_mm: float
    reason: str


class Pick(BaseModel):
    best: int
    perpendicular: bool
    reason: str


async def _frames(
    station: StationClient, lease: Lease, rolls: list[float]
) -> list[tuple[float, bytes]]:
    """Roll the wrist alone through each angle, holding the other joints, one wrist frame per stop."""
    arm = lease.arm(ARM)
    names = [name for name in await station.camera_names() if name.endswith("wrist")]
    frames = []
    for roll in rolls:
        state = await station.arm(ARM).state()
        joints = list(state.commanded_joints or state.measured_joints)
        joints[4] = roll
        await arm.move_to_joints(joints)
        answer = (
            await station.capture_observation(
                ObservationRequest(required_cameras=names[:1], optional_cameras=[])
            )
        ).root
        if isinstance(answer, ObservationAnswer1):
            frame = next(iter(answer.cameras.values()))
            frames.append((roll, b64decode(frame.jpeg_base64)))
    return frames


async def _compare(
    entry: kb.ObjectEntry,
    grip: kb.GripPoint,
    gemini: Gemini,
    frames: list[tuple[float, bytes]],
) -> Pick | None:
    """One Gemini call: which frame has the jaws most nearly across the part."""
    parts = _reference(grip)
    for index, (_, jpeg) in enumerate(frames):
        parts.append(f"Frame {index}:")
        parts.append(types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"))
    name = entry.name.replace("_", " ")
    parts.append(
        f"These are wrist camera frames of a robot gripper above the {name}, one per "
        "wrist roll angle. The two jaws stay fixed in the image, only the scene turns. "
        + ("best: the frame that matches the reference best. " if grip.target_image else "")
        + ("Without a clear match, " if grip.target_image else "")
        + f"best: the frame number where {grip.across} runs most nearly perpendicular to "
        "the line between the two jaw tips, so closing the jaws would pinch straight "
        f"across {grip.across}. perpendicular: whether that frame is within about 15 "
        "degrees of perpendicular. reason: what you judged by."
    )
    response = await gemini.generate(
        parts,
        types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Pick,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.LOW
            ),
        ),
    )
    if not isinstance(response.parsed, Pick) or not 0 <= response.parsed.best < len(
        frames
    ):
        return None
    return response.parsed


async def sweep(
    entry: kb.ObjectEntry,
    grip: kb.GripPoint,
    station: StationClient,
    lease: Lease,
    gemini: Gemini,
    config: dict[str, object] | None = None,
) -> str:
    """Turn the jaws across the part by sweeping the wrist roll and comparing the frames. Empty on a pass, else why not."""
    config = {**SWEEP, **(config or {})}
    step = math.radians(float(config["step_deg"]))
    span = math.radians(float(config["range_deg"]))
    if span <= 0:
        return ""
    state = await station.arm(ARM).state()
    start = (state.commanded_joints or state.measured_joints)[4]
    low, high = skills._model(state)[0].limits()[4]

    def inside(roll: float) -> float:
        for shift in (0.0, -math.pi, math.pi):
            if low <= roll + shift <= high:
                return roll + shift
        return min(max(roll, low), high)

    count = max(int(round(span / step)), 1)
    rolls = sorted(inside(start - span / 2 + index * step) for index in range(count))
    if abs(rolls[-1] - start) < abs(rolls[0] - start):
        rolls.reverse()
    frames = await _frames(station, lease, rolls)
    if not frames:
        return "no wrist frames during the sweep"
    pick = await _compare(entry, grip, gemini, frames)
    if pick is None:
        return "the sweep comparison gave no answer"
    best = frames[pick.best][0]
    print(
        f"[locate] swept {len(frames)} rolls, frame {pick.best} at "
        f"{math.degrees(best):.0f} deg is most across: {pick.reason}",
        flush=True,
    )
    if config["refine"]:
        near = [inside(best - step / 2), best, inside(best + step / 2)]
        frames = await _frames(station, lease, near)
        refined = await _compare(entry, grip, gemini, frames) if frames else None
        if refined is not None:
            pick, best = refined, frames[refined.best][0]
            print(
                f"[locate] refined to {math.degrees(best):.0f} deg: {pick.reason}",
                flush=True,
            )
    await _frames(station, lease, [best])
    return "" if pick.perpendicular else f"no roll put the jaws across: {pick.reason}"


REFERENCE = (
    "Reference: this is the correct alignment. The part runs straight up the image "
    "from the seam between the jaws."
)


def _reference(grip: kb.GripPoint) -> list[object]:
    """The contact's target wrist frame as leading prompt parts, empty without one."""
    if not grip.target_image:
        return []
    path = kb.root() / "objects" / grip.target_image
    mime = "image/png" if path.suffix == ".png" else "image/jpeg"
    return [REFERENCE, types.Part.from_bytes(data=path.read_bytes(), mime_type=mime)]


def _above(entry: kb.ObjectEntry, clearance_mm: float) -> str:
    return (
        f"the lowest part of the gripper at least {clearance_mm / 10:g} cm above the "
        f"top of the {entry.name.replace('_', ' ')}"
    )


def steps(
    entry: kb.ObjectEntry, grip: kb.GripPoint, clearance_mm: float = CLEARANCE_MM
) -> list[str]:
    """The template lines for this object and grip point, in order."""
    above = _above(entry, clearance_mm)
    return [
        f"turn to face the {entry.name.replace('_', ' ')}, {above}",
        f"hover with {GAP} directly above {grip.part}, {NOT_JAW}, {above}",
        f"turn the jaws perpendicular to {grip.across}, {above}",
        f"hover with {GAP} directly above {grip.part} again, {NOT_JAW}, {above}: "
        "the turn moved the jaws off it",
    ]


def conditioning(
    entry: kb.ObjectEntry, grip: kb.GripPoint, clearance_mm: float = CLEARANCE_MM
) -> str:
    """What Gemini needs while locating: the object, the grip point and every pitfall."""
    name = entry.name.replace("_", " ")
    clearance = (
        f"Keep {_above(entry, clearance_mm)} the whole time while locating, never "
        "lower: the descent comes later."
    )
    lines = [
        f"Locating the {name}: {entry.look.description}",
        f"Grip point: {grip.part}. The jaws go across {grip.across}.",
        *(f"Pitfall: {pitfall}" for pitfall in (clearance, *PITFALLS, *grip.pitfalls)),
        "Do only one instruction at a time, then call finish.",
    ]
    return "\n".join(lines)


async def _verify(
    entry: kb.ObjectEntry,
    grip: kb.GripPoint,
    station: StationClient,
    lease: Lease,
    gemini: Gemini,
    clearance_mm: float,
) -> str:
    names = [name for name in await station.camera_names() if name.endswith("wrist")]
    answer = (
        await station.capture_observation(
            ObservationRequest(required_cameras=names[:1], optional_cameras=[])
        )
    ).root
    if not isinstance(answer, ObservationAnswer1):
        return f"no observation to check against: {answer.status}"
    arm = next(item for item in answer.state.arms if item.arm == ARM)
    pose = ""
    if arm.tool is not None:
        z = arm.tool.position[2]
        pose = (
            f" The tool is {z * 1000:.0f} mm above the table, "
            f"{math.degrees(arm.tool.orientation.radians_from_down):.0f} deg from "
            f"pointing down, jaw yaw {math.degrees(arm.tool.orientation.jaw_yaw_radians):.0f} deg."
        )
    parts: list[object] = [
        *_reference(grip),
        *(
            types.Part.from_bytes(
                data=b64decode(frame.jpeg_base64), mime_type="image/jpeg"
            )
            for frame in answer.cameras.values()
        ),
    ]
    parts.append(
        ("The last image is the robot's wrist camera now; across means it matches "
         "the reference. " if grip.target_image else "")
        + f"This is the robot's wrist camera, taken with the arm state below.{pose} "
        f"The gap between the jaws (the midpoint between both fingertips) should be "
        f"straight above {grip.part} of the {entry.name.replace('_', ' ')}, with the "
        f"jaws across {grip.across}. Judge the gap center, not the fixed jaw or any "
        f"other part of the gripper. The {entry.name.replace('_', ' ')} must sit "
        "inside the gap between the two jaw tips, centered on the seam, not behind "
        "the jaws, not in front of them and not beside either jaw: anything else is "
        "not over. over: whether the gap center is above that "
        "point. across: whether the jaws are across it. jaw_off_degrees: how many "
        f"degrees the jaws are off perpendicular to {grip.across}. gap_off_mm: how "
        "far the gap center is from that point, in mm. gap_toward: which way it is "
        "off, named by a part of the object or the scene (e.g. toward the tines), "
        "empty when over. clearance_mm: your "
        "estimate of the gap in mm between the lowest part of the gripper and the "
        f"top of the {entry.name.replace('_', ' ')}. "
        "reason: what is off, empty when both hold."
    )
    response = await gemini.generate(
        parts,
        types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Check,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.LOW
            ),
        ),
    )
    if not isinstance(response.parsed, Check):
        return f"the check gave no answer: {response.text}"
    check = response.parsed
    gap = check.clearance_mm
    if entry.height_mm is not None and arm.tool is not None:
        gap = arm.tool.position[2] * 1000 - entry.height_mm
    if gap < clearance_mm:
        rise = math.ceil(clearance_mm - gap)
        up = skills.match(f"up {rise}mm")
        print(
            f"[locate] {gap:.0f} mm above the {entry.name.replace('_', ' ')}, raising "
            f"{rise} mm to keep {clearance_mm:.0f} mm",
            flush=True,
        )
        if up is None or not await skills.run(up, station, lease):
            return f"could not rise to {clearance_mm:.0f} mm above the object"
    if (check.over or check.gap_off_mm <= GOOD_GAP_MM) and (
        check.across or check.jaw_off_degrees <= GOOD_JAW_DEG
    ):
        return ""
    off = []
    if not check.across:
        off.append(f"jaws {check.jaw_off_degrees:.0f} deg off perpendicular")
    if not check.over:
        off.append(f"gap {check.gap_off_mm / 10:.1f} cm {check.gap_toward}".rstrip())
    if check.reason:
        off.append(check.reason)
    return ", ".join(off)


def kind(reason: str) -> str:
    """An error with its numbers blanked, so repeats of the same failure compare equal."""
    return re.sub(r"-?\d+(\.\d+)?", "#", reason)


async def align(
    entry: kb.ObjectEntry,
    grip: kb.GripPoint,
    station: StationClient,
    lease: Lease,
    instruct: Instruct,
    gemini: Gemini,
    clearance_mm: float = CLEARANCE_MM,
    tries: int = ALIGN_TRIES,
    context: str = "",
    turn: dict[str, object] | None = None,
) -> str:
    """Sweep the jaws across the part and re-center the gap, verifying each try and retrying with what was off. Empty on a pass, else what is still off."""
    lines = steps(entry, grip, clearance_mm)[3:]
    context = context or f"{conditioning(entry, grip, clearance_mm)}\n\n"
    reason = ""
    seen: set[str] = set()
    for attempt in range(1, tries + 1):
        if reason:
            if kind(reason) in seen:
                return f"repeated: {reason}"
            seen.add(kind(reason))
        print(
            f"[locate] align try {attempt}/{tries}"
            + (f": {reason}, re-turning" if reason else ""),
            flush=True,
        )
        found = f"The last check found: {reason}. Correct that. " if reason else ""
        if attempt == 1 or "perpendicular" in reason or "across" in reason:
            print(f"[locate] {steps(entry, grip, clearance_mm)[2]} (roll sweep)", flush=True)
            swept = await sweep(entry, grip, station, lease, gemini, turn)
            if swept:
                print(f"[locate] {swept}", flush=True)
        finished = True
        for line in lines:
            print(f"[locate] {line}", flush=True)
            finished = await instruct(f"{context}{found}Instruction: {line}")
            context = "Next locating step, same conditioning as above.\n"
            if not finished:
                break
        if not finished:
            reason = "Gemini did not finish the alignment"
            continue
        reason = await _verify(entry, grip, station, lease, gemini, clearance_mm)
        if not reason:
            print("[locate] aligned over the grip point", flush=True)
            return ""
    return f"still misaligned after {tries} tries: {reason}"


async def locate(
    entry: kb.ObjectEntry,
    grip: kb.GripPoint,
    station: StationClient,
    lease: Lease,
    instruct: Instruct,
    gemini: Gemini,
    clearance_mm: float = CLEARANCE_MM,
    tries: int = ALIGN_TRIES,
    turn: dict[str, object] | None = None,
) -> str:
    """Close the jaws, face the object, hover over the grip point, then the alignment loop. Empty when aligned, else why not.

    instruct runs one line through Gemini with the robot tools, True when Gemini called finish.
    """
    neutral = skills.match("roll to neutral")
    print("[locate] roll to neutral", flush=True)
    if neutral is None or not await skills.run(neutral, station, lease):
        return "the wrist did not roll to neutral"
    close = skills.match("close gripper fully")
    print("[locate] close gripper fully", flush=True)
    if close is None or not await skills.run(close, station, lease):
        return "the jaws did not close for the camera"
    context = f"{conditioning(entry, grip, clearance_mm)}\n\n"
    for line in steps(entry, grip, clearance_mm)[:2]:
        print(f"[locate] {line}", flush=True)
        if not await instruct(f"{context}Instruction: {line}"):
            return f"Gemini did not finish '{line}'"
        context = "Next locating step, same conditioning as above.\n"
    return await align(
        entry, grip, station, lease, instruct, gemini, clearance_mm, tries, context, turn
    )
