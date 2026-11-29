"""Stand the deep plate in the rack and set both bowls in the lower basket.

Gemini looks once at the top camera. The arm then pinches each rim and carries it.
The plate is set down at the near upper slot. The bowls go into the two lower bays.

    uv run python src/hackathon/agents/dish_shiny/dish_rack.py

The scene has to be dish_rack first: `hk scenario dish_rack`.
"""

import argparse
import asyncio
import io
import math
import os
import time
from dataclasses import dataclass

import mujoco
import numpy as np
from google import genai
from google.genai import types
from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    ArmMode,
    GraspOrientation,
    NamedApproach,
)
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.station_types import DEFAULT_SERVER
from PIL import Image
from pydantic import BaseModel

from hackathon.agents.dish_shiny.config import (
    BOWL_SIDE_MODE,
    REACH_MARGIN_METERS,
    REACH_MAX_METERS,
    REACH_MIN_METERS,
    SIDE_ANGLES,
)

# Near slot, between the first two tines. Bays are either side of the divider.
SLOT = (0.230, -0.162)
BAY_NEAR = (0.230, -0.166)
BAY_FAR = (0.230, -0.264)


@dataclass(frozen=True)
class PinchResult:
    """How a pinch ended. orientation is set only when the dish was held."""

    outcome: str
    orientation: GraspOrientation | None = None
    side_degrees: float = 90.0


@dataclass(frozen=True)
class Item:
    name: str
    kind: str
    x: float
    y: float
    radius: float
    height: float
    dest_x: float
    dest_y: float


# Starts from dishes.xml, used when the picture misses one.
DEFAULTS = (
    Item("deep plate", "plate", 0.210, 0.020, 0.055, 0.020, *SLOT),
    Item("shallow bowl", "bowl", 0.205, 0.140, 0.045, 0.033, *BAY_NEAR),
    Item("deep bowl", "bowl", 0.085, 0.166, 0.042, 0.053, *BAY_FAR),
)


class SeenObject(BaseModel):
    label: str
    kind: str
    point: list[float]


class Seen(BaseModel):
    objects: list[SeenObject]


DOWN = GraspOrientation(approach=NamedApproach.down, jaw_yaw_radians=math.pi / 2)
# The opening and lean that held the plate: jaw open, tipped 15 degrees at the lip.
GRIPPER_OPEN = 0.8
TILT_DEGREES = float(os.environ.get("DISH_TILT_DEGREES", "15"))


class EffortLimit(RuntimeError):
    """The arm hit an effort limit. Clearing it leaves the arm holding, so reload."""


def down(side_degrees: float = 90.0) -> GraspOrientation:
    """Straight down, jaws closing along the pinch direction. 90 is the +Y face."""
    yaw = (side_degrees + 180.0) % 360.0 - 180.0
    return GraspOrientation(
        approach=NamedApproach.down, jaw_yaw_radians=math.radians(yaw)
    )


def tilted(
    x: float, y: float, degrees: float = TILT_DEGREES, yaw: float = 90.0
) -> GraspOrientation:
    """Tip the head toward the remembered point. Steeper than this slides off it."""
    tilt = math.radians(degrees)
    outward = math.atan2(y, x)
    approach = ApproachDirection(
        [
            math.sin(tilt) * math.cos(outward),
            math.sin(tilt) * math.sin(outward),
            -math.cos(tilt),
        ]
    )
    wrapped = (yaw + 180.0) % 360.0 - 180.0
    return GraspOrientation(approach=approach, jaw_yaw_radians=math.radians(wrapped))


def rim_tool(
    x: float, y: float, item: Item, side_degrees: float = 90.0
) -> tuple[float, float, float]:
    """Tool 1 cm past the rim face at side_degrees, 6 mm under the rim top.

    side_degrees is the direction from the dish center out to the pinch point, so
    90 is the +Y face, which is the pinch that held the plate. The jaw yaw is the
    same angle. Closing under the rim top, not above it, is what held the plate.
    """
    top = 0.008 + item.height
    angle = math.radians(side_degrees)
    reach = item.radius + 0.010
    return x + reach * math.cos(angle), y + reach * math.sin(angle), top - 0.006


def remembered_tool(item: Item) -> tuple[float, float, float]:
    """The +Y face pinch at the dish's remembered position."""
    return rim_tool(item.x, item.y, item, 90.0)


def choose_side(item: Item, mode: str = BOWL_SIDE_MODE) -> float:
    """Which rim point to pinch. Only bowls move off the +Y face, and only in auto.

    The side must be reachable at the pick and again at the rack, because the
    dish stays in the jaws and is not turned on the way. Among the sides that fit
    the reach band with a margin, the one furthest from both limits wins, and the
    earlier side in SIDE_ANGLES wins a tie. With none, the +Y face is kept.
    """
    if item.kind != "bowl" or mode != "auto":
        return 90.0
    low = REACH_MIN_METERS + REACH_MARGIN_METERS
    high = REACH_MAX_METERS - REACH_MARGIN_METERS
    best: tuple[float, float] | None = None
    for angle in SIDE_ANGLES:
        spare = []
        for x, y in ((item.x, item.y), (item.dest_x, item.dest_y)):
            tx, ty, _ = rim_tool(x, y, item, angle)
            distance = math.hypot(tx, ty)
            spare.append(min(distance - low, high - distance))
        worst = min(spare)
        if worst < 0:
            continue
        if best is None or worst > best[0] + 1e-9:
            best = (worst, angle)
    return best[1] if best else 90.0


def table_point(
    jpeg: bytes, down: float, across: float, plane: float
) -> tuple[float, float]:
    """Gemini point [y, x] in 0..1000, through the fixed top camera, onto z=plane."""
    width, height = Image.open(io.BytesIO(jpeg)).size
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.array([np.sqrt(0.5), 0.0, 0.0, -np.sqrt(0.5)]))
    rotation = rotation.reshape(3, 3)
    camera_position = np.array([0.22, 0.0, 0.75])
    focal = (height / 2) / np.tan(np.radians(50.0) / 2)
    ray_camera = np.array(
        [
            (across / 1000 * width - width / 2) / focal,
            -(down / 1000 * height - height / 2) / focal,
            -1.0,
        ]
    )
    ray = rotation @ ray_camera
    point = camera_position + ((plane - camera_position[2]) / ray[2]) * ray
    return float(point[0]), float(point[1])


async def camera_jpeg(station: StationClient) -> bytes:
    last: Exception | None = None
    for _ in range(5):
        try:
            return (await station.camera_jpeg("sim_top")).jpeg
        except Exception as exc:
            last = exc
            print(f"top camera not ready: {exc}", flush=True)
            await asyncio.sleep(1)
    assert last is not None
    raise last


async def look(station: StationClient, model: str) -> list[Item]:
    """One short Gemini look. Missing dishes keep their scene positions."""
    jpeg = await camera_jpeg(station)
    print("asking Gemini...", flush=True)
    started = time.monotonic()
    prompt = (
        "The image looks straight down at a tray of dishes beside a black drying rack. "
        "Point to the white deep plate, the teal shallow bowl, and the coral "
        "deep bowl. "
        "Ignore cutlery, the mug, the cup, the lunchbox, and the rack. For each, give "
        "a short label, kind (plate or bowl), and its center as [y, x] from 0 to 1000."
    )
    client = genai.Client(http_options=types.HttpOptions(timeout=45_000))
    async with client.aio as session:
        response = await session.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=Seen,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.LOW
                ),
            ),
        )
    thoughts = 0
    if response.usage_metadata is not None:
        thoughts = response.usage_metadata.thoughts_token_count or 0
    print(
        f"Gemini replied in {time.monotonic() - started:.0f}s "
        f"(thinking tokens {thoughts})",
        flush=True,
    )
    seen = (
        response.parsed
        if isinstance(response.parsed, Seen)
        else Seen.model_validate_json(response.text or "")
    )
    found: dict[str, tuple[float, float]] = {}
    for item in seen.objects:
        if item.kind not in ("plate", "bowl") or len(item.point) != 2:
            continue
        label = item.label.lower()
        if "plate" in label:
            key = "deep plate"
        elif "shallow" in label:
            key = "shallow bowl"
        elif "deep" in label or "coral" in label:
            key = "deep bowl"
        else:
            continue
        plane = 0.02 if key == "deep plate" else 0.04
        found[key] = table_point(jpeg, item.point[0], item.point[1], plane)
        print(f"  saw {key} at {found[key][0]:.3f}, {found[key][1]:.3f}", flush=True)
    placed = []
    for item in DEFAULTS:
        point = found.get(item.name)
        if point is None:
            print(
                f"  no {item.name} in the picture, using the scene position",
                flush=True,
            )
            placed.append(item)
        else:
            placed.append(
                Item(
                    item.name,
                    item.kind,
                    point[0],
                    point[1],
                    item.radius,
                    item.height,
                    item.dest_x,
                    item.dest_y,
                )
            )
    return placed


def _effort_limit(result: object) -> bool:
    text = f"{getattr(result, 'outcome', '')} {getattr(result, 'detail', '')}"
    return "Effort limit" in text


def reload_dish_rack() -> int:
    """Restart the local stack on dish_rack. No local stack means nothing to reset."""
    from hackathon.service import running_pid, switch_scenario

    if running_pid() is None:
        print("no local stack to reset", flush=True)
        return 1
    return switch_scenario("dish_rack")


async def move(
    arm: object,
    x: float,
    y: float,
    z: float,
    orientation: GraspOrientation,
    station: StationClient,
    mover: object,
    arm_name: str,
) -> str:
    """Move. Returns 'ok' or 'missed'. An effort trip clears the arm and raises."""
    result = await arm.move_to_pose([x, y, z], orientation, max_joint_speed=0.8)
    print(f"move {x:.3f} {y:.3f} {z:.3f}: {result.outcome}", flush=True)
    if _effort_limit(result):
        await recover(station, mover, arm_name, stuck=True)
        detail = str(getattr(result, "detail", "")) or "Effort limit"
        raise EffortLimit(detail)
    return "ok" if result.completed else "missed"


async def recover(
    station: StationClient, mover: object, arm_name: str, *, stuck: bool = False
) -> None:
    """Clear a faulted arm, and a holding arm left stuck after an effort trip.

    A healthy holding arm is the ready state, so this leaves it alone. An effort
    trip often stays in holding with no fault, and clear_fault does not free it.
    """
    arm = station.arm(arm_name)
    state = await arm.state()
    stuck_holding = stuck and state.mode == ArmMode.holding
    faulted = state.mode == ArmMode.faulted or state.fault is not None
    if not stuck_holding and not faulted:
        return
    print(f"arm {state.mode}: {state.fault}", flush=True)
    cleared = await arm.clear_fault()
    print(f"clear fault: {cleared.outcome}", flush=True)
    if state.recovery_issue is not None:
        approved = await arm.approve_recovery()
        print(f"approve recovery: {approved.outcome}", flush=True)
    enabled = await arm.enable()
    print(f"enable: {enabled.outcome}", flush=True)
    if enabled.completed:
        rehomed = await mover.rehome(close_gripper=False)
        print(f"rehome: {rehomed.outcome}", flush=True)


async def close_on(
    arm: object, station: StationClient, mover: object, arm_name: str
) -> str:
    """Close slowly. Returns 'holding' or 'missed'. An effort trip raises."""
    closed = await arm.set_gripper(0.0, max_joint_speed=0.4)
    detail = str(getattr(closed, "detail", ""))
    print(f"close: {closed.outcome} {detail}", flush=True)
    if _effort_limit(closed):
        await recover(station, mover, arm_name, stuck=True)
        raise EffortLimit(detail or "Effort limit")
    if "holding" in detail:
        return "holding"
    return "missed"


async def pinch(
    arm: object, station: StationClient, mover: object, arm_name: str, item: Item
) -> PinchResult:
    """Save the dish, go there, then tilt toward that saved point and close."""
    side = choose_side(item)
    x, y, low = rim_tool(item.x, item.y, item, side)
    distance = math.hypot(x, y)
    if not REACH_MIN_METERS <= distance <= REACH_MAX_METERS:
        print(
            f"{item.name}: tool {distance:.3f} m from the base, outside reach, skipping",
            flush=True,
        )
        return PinchResult("unreachable", None, side)
    lean = tilted(x, y, yaw=side)
    print(
        f"remembered {item.name} at {item.x:.3f}, {item.y:.3f}, rim side {side:.0f}",
        flush=True,
    )
    await arm.set_gripper(GRIPPER_OPEN)
    if await move(arm, x, y, 0.08, down(side), station, mover, arm_name) != "ok":
        print(f"could not reach above {item.name}", flush=True)
        return PinchResult("unreachable")
    # Tilt in place. The lean uses the saved point, so the fingertip stays on it.
    if await move(arm, x, y, 0.08, lean, station, mover, arm_name) != "ok":
        print(f"could not tilt at {item.name}", flush=True)
        await recover(station, mover, arm_name)
        return PinchResult("tilt_failed")
    if await move(arm, x, y, low, lean, station, mover, arm_name) != "ok":
        print(f"tilt onto {item.name} tripped, leaving it", flush=True)
        await recover(station, mover, arm_name)
        return PinchResult("lower_failed")
    result = await close_on(arm, station, mover, arm_name)
    if result != "holding":
        print(f"{item.name} was not held, leaving it", flush=True)
        await arm.set_gripper(GRIPPER_OPEN)
        await move(arm, x, y, low + 0.05, lean, station, mover, arm_name)
        return PinchResult("missed")
    lifted = await move(arm, x, y, low + 0.06, lean, station, mover, arm_name)
    if lifted != "ok":
        return PinchResult("lift_failed", lean, side)
    return PinchResult("held", lean, side)


async def put(
    arm: object,
    item: Item,
    orientation: GraspOrientation,
    station: StationClient,
    mover: object,
    arm_name: str,
    side_degrees: float = 90.0,
) -> None:
    """Carry the dish to the rack and set it down, still held on the same rim side."""
    x, y, low = rim_tool(item.dest_x, item.dest_y, item, side_degrees)
    hover = 0.16 if item.kind == "plate" else low + 0.06
    drop = max(low, 0.10) if item.kind == "plate" else low
    print(f"placing {item.name}", flush=True)
    arrived = await move(arm, x, y, hover, orientation, station, mover, arm_name)
    if arrived != "ok":
        orientation = tilted(item.dest_x, item.dest_y, yaw=side_degrees)
        await move(arm, x, y, hover, orientation, station, mover, arm_name)
    await move(arm, x, y, drop, orientation, station, mover, arm_name)
    await arm.set_gripper(GRIPPER_OPEN)
    await move(arm, x, y, hover + 0.04, orientation, station, mover, arm_name)


async def rack(
    arm: object, station: StationClient, arm_name: str, items: list[Item]
) -> None:
    for item in items:
        pinched = await pinch(arm, station, arm, arm_name, item)
        if pinched.outcome != "held" or pinched.orientation is None:
            continue
        await put(
            arm,
            item,
            pinched.orientation,
            station,
            arm,
            arm_name,
            pinched.side_degrees,
        )
    await arm.rehome()


async def run_task(station: StationClient, model: str, arm_name: str) -> None:
    task = "Stand the deep plate in the rack and set both bowls in the basket."
    reset = False
    async with station.holding_lease(task) as lease:
        arm = station.arm(arm_name)
        mover = lease.arm(arm_name)
        try:
            await recover(station, mover, arm_name)
            if (await arm.state()).mode != ArmMode.holding:
                enabled = await arm.enable()
                if not enabled.completed:
                    raise SystemExit(f"Could not enable the arm: {enabled}")
            rehomed = await mover.rehome()
            print(f"rehome: {rehomed.outcome}", flush=True)
            items = await look(station, model)
            await rack(mover, station, arm_name, items)
        except EffortLimit as error:
            print(f"Effort limit: {error}", flush=True)
            reset = True
    if reset:
        print("Effort limit: resetting the dish_rack scenario", flush=True)
        code = reload_dish_rack()
        if code != 0:
            raise SystemExit(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemini-4-carbon")
    parser.add_argument("--arm", default="arm")
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--media-server")
    arguments = parser.parse_args()
    load_environment()

    async def main() -> None:
        async with StationClient(
            arguments.server, media_server=arguments.media_server
        ) as station:
            await run_task(station, arguments.model, arguments.arm)

    asyncio.run(main())
