"""The general pick, reloaded by teach before every pick so step logic changes need no restart."""

import asyncio
import math
import re
import time
import tomllib
from base64 import b64decode
from pathlib import Path
from typing import Any

from google.genai import types
from hebbian_rua.client.contract.station_api import (
    ActionSequenceCompleted,
    ObservationAnswer1,
    ObservationRequest,
    ProgramRejected,
)
from pydantic import BaseModel

from hackathon import kb, locate, skills
from hackathon.rehearse import ARM

HELD_OPENING = 0.005
HELD_MAX = 0.5
LIVE = {"contact"}
GRIP = Path(__file__).with_name("grip.toml")
PICK = Path(__file__).with_name("pick.toml")
PLACE = Path(__file__).with_name("place.toml")
GRIPPER_JOINT = 5
JOG_LIMIT_MM = 15
CHECK = re.compile(
    r"^check (\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*(cm|mm) above", re.IGNORECASE
)


def _turn(config: dict[str, Any]) -> dict[str, Any]:
    """The roll sweep settings of a pick.toml or place.toml."""
    return {
        name: config[f"sweep_{name}"]
        for name in ("step_deg", "range_deg", "refine")
        if f"sweep_{name}" in config
    }


def pick_steps(contact: kb.GripPoint) -> list[str]:
    """The contact point's own steps when it has them, else the general pick from pick.toml."""
    if contact.steps:
        return contact.steps
    general = tomllib.loads(PICK.read_text())["steps"]
    return [line.format(opening=round(contact.opening * 100)) for line in general]


def _closes(skill: skills.Skill | None) -> bool:
    if skill is None:
        return False
    if skill.name == "gripper":
        return skill.value <= 0.05
    return skill.name == "gripper_step" and skill.value < 0


class Height(BaseModel):
    tips_above_mm: float
    reason: str


async def _tips_above(
    agent: Any, entry: kb.ObjectEntry, grip: kb.GripPoint
) -> float | None:
    station = agent.context.station
    names = await station.camera_names()
    wrist = [name for name in names if name.endswith("wrist")]
    answer = (
        await station.capture_observation(
            ObservationRequest(
                required_cameras=wrist[:1],
                optional_cameras=[name for name in names if name not in wrist[:1]],
            )
        )
    ).root
    if not isinstance(answer, ObservationAnswer1):
        print(f"check: no observation ({answer.status})", flush=True)
        return None
    name = entry.name.replace("_", " ")
    parts: list[object] = [
        types.Part.from_bytes(data=b64decode(frame.jpeg_base64), mime_type="image/jpeg")
        for frame in answer.cameras.values()
    ]
    parts.append(
        f"Robot cameras ({', '.join(answer.cameras)}). The open gripper is lowered "
        f"by the {name}, around {grip.part}. tips_above_mm: how high the jaw tips "
        f"are above the table (the surface the {name} rests on), in mm. reason: "
        "what you judged it by."
    )
    response = await agent.context.gemini.generate(
        parts,
        types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Height,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.LOW
            ),
        ),
    )
    if not isinstance(response.parsed, Height):
        print(f"check: no answer ({response.text})", flush=True)
        return None
    return response.parsed.tips_above_mm


async def check_height(
    agent: Any,
    line: str,
    check: re.Match[str],
    entry: kb.ObjectEntry,
    grip: kb.GripPoint,
) -> None:
    """Look at the jaw tips' height above the table, jog toward the band once, then go on."""
    scale = 10.0 if check[3].lower() == "cm" else 1.0
    low, high = float(check[1]) * scale, float(check[2]) * scale
    for attempt in (1, 2):
        above = await _tips_above(agent, entry, grip)
        if above is None:
            return
        print(
            f"check: jaw tips approx {above:.0f} mm above the table, want "
            f"{low:.0f}-{high:.0f} mm",
            flush=True,
        )
        if low <= above <= high or attempt == 2:
            return
        jog = max(-JOG_LIMIT_MM, min(JOG_LIMIT_MM, (low + high) / 2 - above))
        move = f"{'up' if jog > 0 else 'down'} {math.ceil(abs(jog))}mm"
        print(f"check: {move}", flush=True)
        skill = skills.match(move)
        if skill is None or not await skills.run(
            skill, agent.context.station, agent.context.lease
        ):
            print(f"check: '{move}' did not complete, grabbing here", flush=True)
            return


async def take(
    agent: Any, lines: list[str], entry: kb.ObjectEntry, grip: kb.GripPoint
) -> tuple[str, str]:
    """The pick lines: compiled action sequences, closed-loop skills run live between them. Why not, empty when the jaws hold, and where a missed grab left the jaws: low at the object, high after the lift."""
    station = agent.context.station
    key = "real" if agent.context.scenario is None else "sim"
    chunks: list[tuple[bool, list[str]]] = []
    for line in lines:
        skill = skills.match(line)
        live = (
            (skill is not None and skill.name in LIVE)
            or _closes(skill)
            or CHECK.match(line) is not None
        )
        if live or not chunks or chunks[-1][0]:
            chunks.append((live, [line]))
        else:
            chunks[-1][1].append(line)
    for live, chunk in chunks:
        if live and (check := CHECK.match(chunk[0])):
            await check_height(agent, chunk[0], check, entry, grip)
            continue
        if live:
            skill = skills.match(chunk[0])
            assert skill is not None
            print(f"live: {chunk[0]}", flush=True)
            if not await skills.run(skill, station, agent.context.lease):
                return f"'{chunk[0]}' did not complete", ""
            if _closes(skill) and (reason := await hold(agent, skill.value)):
                return reason, "low"
            continue
        try:
            request = await skills.sequence(chunk, station, key)
        except ValueError as error:
            return f"the grip lines do not plan: {error}", ""
        outcome = await station.compile_action_sequence(request)
        if isinstance(outcome, ProgramRejected):
            rejected = "; ".join(item.detail for item in outcome.diagnostics)
            return f"the station rejects the grip lines: {rejected}", ""
        print(f"compiled {len(request.steps)} steps: {'; '.join(chunk)}", flush=True)
        record_ = await agent.context.lease.arm(ARM).run_action_sequence(
            [step.arms[ARM] for step in request.steps]
        )
        if not isinstance(record_.phase, ActionSequenceCompleted):
            return f"the grip sequence stopped: {record_.phase}", ""
    opening = (await station.arm(ARM).state()).gripper_opening or 0.0
    if any("close" in line for line in lines) and opening < HELD_OPENING:
        return f"the jaws closed on nothing ({opening:.2f})", "high"
    return "", ""


async def hold(agent: Any, target: float) -> str:
    """Wait until a close holds: the opening steady and, when the station reports it, the gripper effort up. Empty when it holds."""
    hold = tomllib.loads(GRIP.read_text())["hold"]
    arm = agent.context.station.arm(ARM)
    openings: list[float] = []
    since: float | None = None
    start = time.monotonic()
    while time.monotonic() - start < hold["timeout_seconds"]:
        state = await arm.state()
        opening = state.gripper_opening or 0.0
        openings.append(opening)
        efforts = state.measured_joint_efforts
        effort = efforts[GRIPPER_JOINT] if len(efforts) > GRIPPER_JOINT else None
        recent = openings[-hold["steady_samples"] :]
        steady = (
            len(recent) == hold["steady_samples"]
            and max(recent) - min(recent) < hold["steady_opening"]
        )
        strong = (
            effort is None
            or not hold["min_effort_percent"]
            or abs(effort) >= hold["min_effort_percent"]
        )
        now = time.monotonic()
        if steady and strong:
            since = since or now
            if now - since >= hold["hold_seconds"]:
                shown = "n/a" if effort is None else f"{effort:.0f}"
                print(f"grip holding at {opening:.2f}, effort {shown}", flush=True)
                try:
                    async with asyncio.timeout(hold["recommand_seconds"]):
                        await agent.context.lease.arm(ARM).set_gripper(
                            target if target >= 0 else opening
                        )
                    print("close re-commanded, holding torque", flush=True)
                except TimeoutError:
                    print("close re-command still running, lifting", flush=True)
                return ""
        else:
            since = None
        await asyncio.sleep(1 / hold["rate_hz"])
    print("grip did not tighten", flush=True)
    return "the grip did not tighten"


RESTARTS = 2


async def restarted(attempt: Any, station: Any, lease: Any) -> str:
    """Run a task attempt, and on a failure reset and restart it, up to RESTARTS times. Empty on success, else the last failure."""
    reason = ""
    for run in range(RESTARTS + 1):
        reason = await attempt()
        if not reason or run == RESTARTS:
            return reason
        print(f"{reason}, resetting and restarting ({run + 1}/{RESTARTS})", flush=True)
        skill = skills.match("reset")
        if skill is None or not await skills.run(skill, station, lease):
            return f"{reason}, and the reset did not complete"
    return reason


async def pick(agent: Any, task: str, entry: kb.ObjectEntry, contact: str) -> None:
    """The general pick: locate over the contact point, then the pick steps."""
    name = entry.name.replace("_", " ")
    grip = kb.contact_for(entry, contact)
    if grip is None:
        known = ", ".join(f"{item.id} ({item.part})" for item in entry.contacts)
        print(
            f"no contact point '{contact}' on the {name}, known: {known}. Which "
            f"one? e.g. pick up the {name} at {entry.contacts[0].id}",
            flush=True,
        )
        return
    lines = pick_steps(grip)
    pick = tomllib.loads(PICK.read_text())
    approach = float(pick["approach_mm"])
    print(
        f"picking up the {name} at {grip.id} ({grip.part}): locate, then "
        f"{'; '.join(lines)}",
        flush=True,
    )
    station, lease = agent.context.station, agent.context.lease

    async def find() -> str:
        return await locate.locate(
            entry,
            grip,
            station,
            lease,
            agent._instruct,
            agent.context.gemini,
            approach,
            pick["align_tries"],
            _turn(pick),
        )

    async def attempt() -> str:
        reason = await find()
        if reason.startswith(("still misaligned", "repeated")):
            print(f"{reason}, close enough, going for the grab", flush=True)
            reason = ""
        grabs = 0
        seen: set[str] = set()
        while not reason:
            grabs += 1
            reason, missed = await take(agent, lines, entry, grip)
            if not reason or not missed or grabs >= pick["grab_tries"]:
                break
            if locate.kind(reason) in seen:
                return f"repeated: {reason}"
            seen.add(locate.kind(reason))
            print(
                f"grab try {grabs}/{pick['grab_tries']}: {reason}, back up and re-aligning",
                flush=True,
            )
            for line in ["close gripper fully"] + (
                [f"up {approach:.0f}mm"] if missed == "low" else []
            ):
                skill = skills.match(line)
                if skill is None or not await skills.run(skill, station, lease):
                    reason = f"could not '{line}' after the missed grab"
                    break
            else:
                reason = await locate.align(
                    entry,
                    grip,
                    station,
                    lease,
                    agent._instruct,
                    agent.context.gemini,
                    approach,
                    pick["align_tries"],
                    turn=_turn(pick),
                )
        return reason

    reason = await restarted(attempt, station, lease)
    if reason:
        print(f"{reason}, Gemini finishes the task", flush=True)
        await agent._gemini(
            f"{task}. Locating {grip.part} and taking it with the pick steps "
            f"failed: {reason}. Finish the task from here.",
            [entry],
        )
        return
    grip.kept += 1
    if "pick" in entry.tasks:
        entry.tasks["pick"].kept += 1
    kb.save(entry)
    print(
        f"done without Gemini after locating, contact point {grip.id} kept "
        f"{grip.kept}x",
        flush=True,
    )


async def place(agent: Any, task: str, entry: kb.ObjectEntry, contact: str) -> None:
    """The general place: only what the jaws hold, located over the slot's opening, then the place steps."""
    name = entry.name.replace("_", " ")
    station, lease = agent.context.station, agent.context.lease
    opening = (await station.arm(ARM).state()).gripper_opening or 0.0
    if not HELD_OPENING < opening < HELD_MAX:
        print(
            f"nothing held (gripper at {opening:.2f}), pick something up first",
            flush=True,
        )
        return
    slot = kb.contact_for(entry, contact or "opening")
    if slot is None:
        known = ", ".join(item.id for item in entry.contacts)
        print(f"no contact point '{contact}' on the {name}, known: {known}", flush=True)
        return
    config = tomllib.loads(PLACE.read_text())
    lines = config["steps"]
    print(
        f"placing into the {name} at {slot.id} ({slot.part}): locate, then "
        f"{'; '.join(lines)}",
        flush=True,
    )
    async def find() -> str:
        return await locate.locate(
            entry,
            slot,
            station,
            lease,
            agent._instruct,
            agent.context.gemini,
            float(config["approach_mm"]),
            config["align_tries"],
            {"range_deg": 0},
        )

    reason = await restarted(find, station, lease)
    if reason:
        print(f"{reason}, stopping with the object still held", flush=True)
        return
    for line in lines:
        skill = skills.match(line)
        if skill is None or not await skills.run(skill, station, lease):
            print(f"'{line}' did not complete, stopping", flush=True)
            return
    print(f"placed in the {name}", flush=True)


async def turn_across(agent: Any, entry: kb.ObjectEntry, contact: str) -> None:
    """Sweep the jaws across an object's contact point where the arm is, then re-center the gap over it."""
    name = entry.name.replace("_", " ")
    grip = kb.contact_for(entry, contact)
    if grip is None:
        print(f"no contact point '{contact}' on the {name}", flush=True)
        return
    station, lease = agent.context.station, agent.context.lease
    reason = await locate.sweep(
        entry,
        grip,
        station,
        lease,
        agent.context.gemini,
        _turn(tomllib.loads(PICK.read_text())),
    )
    if reason:
        print(f"[turn] {reason}", flush=True)
    line = locate.steps(entry, grip)[3]
    print(f"[turn] {line}", flush=True)
    await agent._instruct(f"{locate.conditioning(entry, grip)}\n\nInstruction: {line}")
