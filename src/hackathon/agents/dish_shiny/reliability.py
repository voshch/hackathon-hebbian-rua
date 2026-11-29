"""Ten fresh trials of each dish, with a new tray pose each time.

This measures the current pipeline. It does not change a grasp, a height, or a
reach limit. A point is drawn uniformly from x 0.18-0.34 m, y 0.02-0.30 m, flat
on the tray, with a yaw from -180 to 180 degrees. The seed is fixed.

Perceive counts as success when Gemini, not the fallback, is within 3 cm and,
for cutlery, within 20 degrees. The plate look reports no angle, so the plate
is judged on position only. Plan, grasp, and place then use that perceived
pose. Check reads the simulator after the motion.
"""

import argparse
import asyncio
import json
import math
import os
import random
import re
import signal
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.station_types import DEFAULT_SERVER

from hackathon.agents.dish_shiny.act import grasp_handle, jaw_yaw, place_utensil
from hackathon.agents.dish_shiny.config import (
    CUTLERY_THICKNESS,
    REACH_MARGIN_METERS,
    REACH_MAX_METERS,
    REACH_MIN_METERS,
)
from hackathon.agents.dish_shiny.dish_rack import (
    SLOT,
    EffortLimit,
    Item,
    look,
    pinch,
    put,
    recover,
)
from hackathon.agents.dish_shiny.perceive import Utensil, angle_error, scene_truth
from hackathon.agents.dish_shiny.perceive import look as see_cutlery
from hackathon.agents.dish_shiny.plan import build
from hackathon.check import dish
from hackathon.scenario import load as load_scenario
from hackathon.service import objects_file, run_directory, switch_scenario

TRIALS = 10
SEED = 26
POS_OK = 0.03
YAW_OK = 20.0
X_RANGE = (0.18, 0.34)
Y_RANGE = (0.02, 0.30)
KINDS = ("spoon", "fork", "teaspoon", "knife", "chopstick", "plate")
BODIES = {
    "spoon": "spoon",
    "fork": "fork",
    "teaspoon": "teaspoon",
    "knife": "knife",
    "chopstick": "chopstick",
    "plate": "deep_plate",
}
DISHES = Path("scenarios/dish_rack/dishes.xml")
PLATE_DEFAULT = (0.210, 0.020)


@dataclass
class Trial:
    kind: str
    index: int
    x: float
    y: float
    yaw: float
    perceive: str
    plan: str
    grasp: str
    place: str
    check: str


def _pose(text: str, body: str, x: float, y: float, yaw: float) -> str:
    pattern = re.compile(rf'(<body name="{body}" )pos="[^"]*"(?: euler="[^"]*")?')
    replacement = rf'\1pos="{x:.3f} {y:.3f} 0.008" euler="0 0 {yaw:.1f}"'
    updated, count = pattern.subn(replacement, text, count=1)
    if count != 1:
        raise RuntimeError(f"could not place {body} in dishes.xml")
    return updated


def _sample(rng: random.Random, in_reach: bool = True) -> tuple[float, float, float]:
    """A tray pose. By default only poses the arm can reach are drawn.

    Otherwise about half the box lies past the reach limit, the plan stage skips
    those, and the table reads as a grasp failure when it is a sampling choice.
    The rng is consumed the same way whichever kinds run, so seeds still line up.
    """
    low = REACH_MIN_METERS + REACH_MARGIN_METERS
    high = REACH_MAX_METERS - REACH_MARGIN_METERS
    for _ in range(10_000):
        x = rng.uniform(*X_RANGE)
        y = rng.uniform(*Y_RANGE)
        yaw = rng.uniform(-180.0, 180.0)
        if not in_reach or low <= math.hypot(x, y) <= high:
            return x, y, yaw
    raise RuntimeError("no tray pose inside the reach band")


def _perceive_cutlery(
    seen: Utensil, truth: tuple[float, float, float, float]
) -> tuple[str, Utensil]:
    true_x, true_y, _, true_yaw = truth
    distance = math.hypot(seen.x - true_x, seen.y - true_y)
    degrees = angle_error(
        seen.yaw_degrees, true_yaw, symmetric=seen.kind == "chopstick"
    )
    if seen.source != "gemini":
        return "not in the picture", seen
    reasons = []
    if distance > POS_OK:
        reasons.append(f"position {distance:.3f} m")
    if abs(degrees) > YAW_OK:
        reasons.append(f"orientation {degrees:.0f} deg")
    if reasons:
        return ", ".join(reasons), seen
    return "ok", seen


def _perceive_plate(item: Item, x: float, y: float) -> tuple[str, float, float]:
    distance = math.hypot(item.x - x, item.y - y)
    used_default = (
        math.hypot(item.x - PLATE_DEFAULT[0], item.y - PLATE_DEFAULT[1]) < 0.001
        and distance > POS_OK
    )
    if used_default:
        return "used the default pose", item.x, item.y
    if distance > POS_OK:
        return f"position {distance:.3f} m", item.x, item.y
    return "ok", item.x, item.y


def _planned(kind: str, utensils: list[Utensil], plate: Item | None) -> tuple[str, str]:
    steps, skipped = build(utensils, plate)
    miss = next((item for item in skipped if item.target == kind), None)
    if miss is not None:
        return miss.reason, ""
    if not any(step.target == kind and step.action == "pick" for step in steps):
        return "no pick was planned", ""
    return "ok", ""


async def _act_cutlery(arm: object, item: Utensil, attempt: int = 0) -> tuple[str, str]:
    grasped = await grasp_handle(
        arm,
        item.x,
        item.y,
        item.z,
        CUTLERY_THICKNESS[item.kind],
        item.yaw_degrees,
        attempt,
    )
    if not grasped.ok:
        return "grasp", grasped.reason or "not_held"
    yaw = jaw_yaw(item.yaw_degrees)
    placed = await place_utensil(arm, yaw)
    if not placed.ok:
        return "place", placed.reason or "missed"
    return "ok", ""


async def _act_plate(
    arm: object, station: StationClient, arm_name: str, item: Item
) -> tuple[str, str]:
    pinched = await pinch(arm, station, arm, arm_name, item)
    if pinched.outcome != "held" or pinched.orientation is None:
        return "grasp", pinched.outcome
    await put(arm, item, pinched.orientation, station, arm, arm_name)
    return "ok", ""


async def _attempt(
    kind: str,
    utensil: Utensil | None,
    plate: Item | None,
    server: str,
    media: str,
    arm_name: str,
    index: int,
) -> tuple[str, str, str]:
    """Run the pick and place, one retry included. Returns grasp, place, check."""
    last = ("grasp", "not attempted")
    async with (
        StationClient(server, media_server=media) as station,
        station.holding_lease(f"{kind} trial {index}") as lease,
    ):
        mover = lease.arm(arm_name)
        arm = station.arm(arm_name)
        await recover(station, mover, arm_name)
        if (await arm.state()).mode != ArmMode.holding:
            enabled = await arm.enable()
            if not enabled.completed:
                return "enable_failed", "not attempted", "not attempted"
        for attempt in range(2):
            try:
                if kind == "plate":
                    assert plate is not None
                    stage, reason = await _act_plate(mover, station, arm_name, plate)
                else:
                    assert utensil is not None
                    stage, reason = await _act_cutlery(mover, utensil, attempt)
            except EffortLimit as error:
                stage, reason = "grasp", f"effort_limit: {error}"
            if stage == "ok":
                checked, detail = _read_check(kind)
                return "ok", "ok", "ok" if checked else detail
            last = (stage, reason or stage)
            if attempt == 0:
                print(f"  retry {kind}: {last[0]} {last[1]}", flush=True)
                await recover(station, mover, arm_name, stuck=True)
    grasp, place = ("ok", last[1]) if last[0] == "place" else (last[1], "not attempted")
    return grasp, place, "not attempted"


def _read_check(kind: str) -> tuple[bool, str]:
    time.sleep(2.0)
    record = json.loads(objects_file().read_text())
    name = "plate" if kind == "plate" else kind
    found = next(
        (
            item
            for item in dish(load_scenario("dish_rack"), record.get("bodies", {}))
            if item.name == name
        ),
        None,
    )
    if found is None:
        return False, "missing from the check"
    return found.ok, found.detail


def _fresh_scene() -> bool:
    """Reload dish_rack. A wedged simulator is killed, including the station it left behind."""
    if switch_scenario("dish_rack") == 0:
        return True
    try:
        pid = int((run_directory() / "pid").read_text())
        os.kill(pid, signal.SIGKILL)
        print(f"killed wedged stack {pid}", flush=True)
    except (OSError, ValueError):
        pass
    for pattern in ("rua serve", "hebbian-robot-use-media"):
        subprocess.run(["pkill", "-KILL", "-f", pattern], check=False)
    time.sleep(2)
    return switch_scenario("dish_rack") == 0


async def _one(
    kind: str,
    index: int,
    x: float,
    y: float,
    yaw: float,
    model: str,
    server: str,
    media: str,
    arm_name: str,
) -> Trial:
    blank = Trial(
        kind,
        index,
        x,
        y,
        yaw,
        "not attempted",
        "not attempted",
        "not attempted",
        "not attempted",
        "not attempted",
    )
    if not _fresh_scene():
        blank.perceive = "scene_reset_failed"
        return blank
    utensil: Utensil | None
    planned: Item | None
    try:
        async with StationClient(server, media_server=media) as station:
            if kind == "plate":
                items = await look(station, model)
                plate = next(item for item in items if item.kind == "plate")
                perceive, px, py = _perceive_plate(plate, x, y)
                planned = Item(
                    "deep plate", "plate", px, py, plate.radius, plate.height, *SLOT
                )
                plan_reason, _ = _planned("plate", [], planned)
                utensil = None
            else:
                seen = await see_cutlery(station, model)
                truth = scene_truth()[kind]
                item = next(piece for piece in seen if piece.kind == kind)
                perceive, utensil = _perceive_cutlery(item, truth)
                plan_reason, _ = _planned(kind, [utensil], None)
                planned = None
    except Exception as error:
        print(f"  perceive failed: {type(error).__name__}", flush=True)
        perceive = type(error).__name__
        if kind == "plate":
            planned = Item("deep plate", "plate", x, y, 0.055, 0.020, *SLOT)
            utensil = None
            plan_reason, _ = _planned("plate", [], planned)
        else:
            utensil = Utensil(kind, x, y, 0.008, yaw, "scene")
            planned = None
            plan_reason, _ = _planned(kind, [utensil], None)
    trial = Trial(
        kind,
        index,
        x,
        y,
        yaw,
        perceive,
        plan_reason,
        "not attempted",
        "not attempted",
        "not attempted",
    )
    if plan_reason != "ok":
        return trial
    try:
        grasp, place, checked = await _attempt(
            kind, utensil, planned, server, media, arm_name, index
        )
    except Exception as error:
        print(f"  motion failed: {type(error).__name__}", flush=True)
        grasp, place, checked = type(error).__name__, "not attempted", "not attempted"
    trial.grasp = grasp
    trial.place = place
    trial.check = checked
    return trial


def _summary(rows: list[Trial]) -> None:
    stages = ("perceive", "plan", "grasp", "place", "check")
    print("\nkind        perceive  plan  grasp  place  check", flush=True)
    ran = [kind for kind in KINDS if any(row.kind == kind for row in rows)]
    for kind in ran:
        mine = [row for row in rows if row.kind == kind]
        counts = []
        for stage in stages:
            ok = sum(1 for row in mine if getattr(row, stage) == "ok")
            counts.append(f"{ok}/{len(mine)}")
        print(
            f"{kind:10s}  {counts[0]:>8s}  {counts[1]:>4s}  {counts[2]:>5s}  {counts[3]:>5s}  {counts[4]:>5s}",
            flush=True,
        )
    print("\nfailure reasons", flush=True)
    for kind in ran:
        mine = [row for row in rows if row.kind == kind]
        print(f"{kind}:", flush=True)
        for stage in stages:
            reasons: dict[str, int] = {}
            for row in mine:
                reason = getattr(row, stage)
                if reason == "ok":
                    continue
                reasons[reason] = reasons.get(reason, 0) + 1
            if not reasons:
                print(f"  {stage}: none", flush=True)
                continue
            listed = ", ".join(
                f"{reason} x{count}" for reason, count in sorted(reasons.items())
            )
            print(f"  {stage}: {listed}", flush=True)


def main() -> None:
    load_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--model", default="gemini-4-carbon")
    parser.add_argument("--arm", default="arm")
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--media-server")
    parser.add_argument("--record", default="/tmp/dish-trials.jsonl")
    parser.add_argument(
        "--any-reach",
        dest="in_reach",
        action="store_false",
        help="sample the whole tray box, including poses past the reach limit",
    )
    parser.add_argument(
        "--kinds",
        default=",".join(KINDS),
        help="comma-separated subset; earlier kinds still consume the seed",
    )
    arguments = parser.parse_args()
    selected = tuple(
        part.strip() for part in arguments.kinds.split(",") if part.strip()
    )
    unknown = [kind for kind in selected if kind not in KINDS]
    if unknown:
        raise SystemExit(f"unknown kind: {', '.join(unknown)}")
    original = DISHES.read_text()
    rng = random.Random(arguments.seed)
    rows: list[Trial] = []
    record = Path(arguments.record)
    try:
        for kind in KINDS:
            if kind not in selected:
                for _ in range(arguments.trials):
                    _sample(rng, arguments.in_reach)
                continue
            for index in range(1, arguments.trials + 1):
                x, y, yaw = _sample(rng, arguments.in_reach)
                print(
                    f"\n{kind} {index}/{arguments.trials}: "
                    f"pose {x:.3f} {y:.3f} yaw {yaw:.0f}",
                    flush=True,
                )
                DISHES.write_text(_pose(original, BODIES[kind], x, y, yaw))
                trial = asyncio.run(
                    _one(
                        kind,
                        index,
                        x,
                        y,
                        yaw,
                        arguments.model,
                        arguments.server,
                        arguments.media_server,
                        arguments.arm,
                    )
                )
                rows.append(trial)
                print(
                    f"{kind} {index}: perceive {trial.perceive}; plan {trial.plan}; "
                    f"grasp {trial.grasp}; place {trial.place}; check {trial.check}",
                    flush=True,
                )
                with record.open("a") as handle:
                    handle.write(json.dumps(asdict(trial)) + "\n")
    finally:
        DISHES.write_text(original)
    _summary(rows)


if __name__ == "__main__":
    main()
