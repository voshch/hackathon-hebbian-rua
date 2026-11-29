"""Target acquisition for any object: close the jaws for the camera, face it, move over a grip point, turn the jaws across the part, re-center."""

import math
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
    "Turn the jaws across the part in one move, not in small steps.",
    "Reach targets aim the jaw-gap center (point tip only for the fixed jaw tip), but a "
    "turn of the wrist can still shift the gap off the grip point: re-center after it.",
)

type Instruct = Callable[[str], Awaitable[bool]]


class Check(BaseModel):
    over: bool
    across: bool
    reason: str


def steps(entry: kb.ObjectEntry, grip: kb.GripPoint) -> list[str]:
    """The template lines for this object and grip point, in order."""
    return [
        f"turn to face the {entry.name.replace('_', ' ')}",
        f"put {GAP} directly above {grip.part}, {NOT_JAW}",
        f"turn the jaws perpendicular to {grip.across}",
        f"put {GAP} directly above {grip.part} again, {NOT_JAW}: the turn moved "
        "the jaws off it",
    ]


def conditioning(entry: kb.ObjectEntry, grip: kb.GripPoint) -> str:
    """What Gemini needs while locating: the object, the grip point and every pitfall."""
    name = entry.name.replace("_", " ")
    lines = [
        f"Locating the {name}: {entry.look.description}",
        f"Grip point: {grip.part}. The jaws go across {grip.across}.",
        *(f"Pitfall: {pitfall}" for pitfall in (*PITFALLS, *grip.pitfalls)),
        "Do only one instruction at a time, then call finish.",
    ]
    return "\n".join(lines)


async def _verify(
    entry: kb.ObjectEntry,
    grip: kb.GripPoint,
    station: StationClient,
    gemini: Gemini,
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
        types.Part.from_bytes(data=b64decode(frame.jpeg_base64), mime_type="image/jpeg")
        for frame in answer.cameras.values()
    ]
    parts.append(
        f"This is the robot's wrist camera, taken with the arm state below.{pose} "
        f"The gap between the jaws (the midpoint between both fingertips) should be "
        f"straight above {grip.part} of the {entry.name.replace('_', ' ')}, with the "
        f"jaws across {grip.across}. Judge the gap center, not the fixed jaw or any "
        "other part of the gripper. over: whether the gap center is above that "
        "point. across: whether the jaws are across it. "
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
    if check.over and check.across:
        return ""
    return check.reason or "the gripper is not over the grip point and across it"


async def locate(
    entry: kb.ObjectEntry,
    grip: kb.GripPoint,
    station: StationClient,
    lease: Lease,
    instruct: Instruct,
    gemini: Gemini,
) -> str:
    """Put the tool over the grip point with the jaws across the part. Empty when there, else why not.

    instruct runs one line through Gemini with the robot tools, True when Gemini called finish.
    """
    close = skills.match("close gripper fully")
    print("[locate] close gripper fully", flush=True)
    if close is None or not await skills.run(close, station, lease):
        return "the jaws did not close for the camera"
    context = f"{conditioning(entry, grip)}\n\n"
    for line in steps(entry, grip):
        print(f"[locate] {line}", flush=True)
        if not await instruct(f"{context}Instruction: {line}"):
            return f"Gemini did not finish '{line}'"
        context = "Next locating step, same conditioning as above.\n"
    reason = await _verify(entry, grip, station, gemini)
    print(f"[locate] {reason or 'over the grip point'}", flush=True)
    return reason
