"""Stand the deep plate in the rack and set both bowls in the lower basket.

Gemini looks once at the top camera. The arm then pinches each rim and carries it.
The plate is tipped into the near upper slot. The bowls go into the two lower bays.

    uv run python src/hackathon/agents/dish_shiny/dish_rack.py

The scene has to be dish_rack first: `hk scenario dish_rack`.
"""

import argparse
import asyncio
import io
import math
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
from hebbian_rua.client.station_client import DEFAULT_MEDIA_SERVER, DEFAULT_SERVER
from PIL import Image
from pydantic import BaseModel

# Near slot, between the first two tines. Bays are either side of the divider.
SLOT = (0.230, -0.162)
BAY_NEAR = (0.230, -0.166)
BAY_FAR = (0.230, -0.264)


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
    Item("deep bowl", "bowl", 0.208, 0.250, 0.042, 0.053, *BAY_FAR),
)


class SeenObject(BaseModel):
    label: str
    kind: str
    point: list[float]


class Seen(BaseModel):
    objects: list[SeenObject]


DOWN = GraspOrientation(approach=NamedApproach.down, jaw_yaw_degrees=90.0)


def tilted(x: float, y: float, degrees: float = 20.0) -> GraspOrientation:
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
    return GraspOrientation(approach=approach, jaw_yaw_degrees=90.0)


def remembered_tool(item: Item) -> tuple[float, float, float]:
    """Tool 1 cm past the +Y face, and a height that meets the rim without burying it.

    The wrist trips if the tool is driven down through the dish.
    """
    top = 0.008 + item.height
    low = max(0.034, top - 0.012)
    return item.x, item.y + item.radius + 0.010, low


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


async def move(
    arm: object, x: float, y: float, z: float, orientation: GraspOrientation
) -> bool:
    result = await arm.move_to_pose([x, y, z], orientation, max_joint_speed=0.8)
    print(f"move {x:.3f} {y:.3f} {z:.3f}: {result.outcome}", flush=True)
    return bool(result.completed)


async def recover(station: StationClient, mover: object, arm_name: str) -> None:
    """A hard pinch faults the arm. Clear it before the next move."""
    arm = station.arm(arm_name)
    state = await arm.state()
    if state.mode != ArmMode.faulted:
        return
    print(f"arm faulted: {state.fault}", flush=True)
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
    """Close slowly. Returns 'holding', 'missed', or 'faulted'."""
    closed = await arm.set_gripper(0.0, max_joint_speed=0.4)
    detail = str(getattr(closed, "detail", ""))
    print(f"close: {closed.outcome} {detail}", flush=True)
    if "holding" in detail:
        return "holding"
    if "Effort limit" in detail or "tripped" in detail.lower():
        await recover(station, mover, arm_name)
        return "faulted"
    return "missed"


async def pinch(
    arm: object, station: StationClient, mover: object, arm_name: str, item: Item
) -> GraspOrientation | None:
    """Save the dish, go there, then tilt toward that saved point and close."""
    x, y, low = remembered_tool(item)
    lean = tilted(x, y)
    print(
        f"remembered {item.name} at {item.x:.3f}, {item.y:.3f}",
        flush=True,
    )
    await arm.set_gripper(0.5)
    if not await move(arm, x, y, 0.08, DOWN):
        print(f"could not reach above {item.name}", flush=True)
        return None
    # Tilt in place. The lean uses the saved point, so the fingertip stays on it.
    if not await move(arm, x, y, 0.08, lean):
        print(f"could not tilt at {item.name}", flush=True)
        await recover(station, mover, arm_name)
        return None
    if not await move(arm, x, y, low, lean):
        print(f"tilt onto {item.name} tripped, leaving it", flush=True)
        await recover(station, mover, arm_name)
        return None
    result = await close_on(arm, station, mover, arm_name)
    if result != "holding":
        print(f"{item.name} was not held, leaving it", flush=True)
        if result != "faulted":
            await arm.set_gripper(0.5)
            await move(arm, x, y, low + 0.05, lean)
        return None
    await move(arm, x, y, low + 0.06, lean)
    return lean


async def put(arm: object, item: Item, orientation: GraspOrientation) -> None:
    """Carry to the rack. The plate gets a steep tilt so it can stand in the slot."""
    parked = Item(
        item.name,
        item.kind,
        item.dest_x,
        item.dest_y,
        item.radius,
        item.height,
        0.0,
        0.0,
    )
    x, y, low = remembered_tool(parked)
    hover = 0.16 if item.kind == "plate" else low + 0.06
    print(f"placing {item.name}", flush=True)
    if not await move(arm, x, y, hover, orientation):
        orientation = tilted(item.dest_x, item.dest_y)
        await move(arm, x, y, hover, orientation)
    if item.kind == "plate":
        upright = tilted(item.dest_x, item.dest_y, 70.0)
        if await move(arm, x, y, hover, upright):
            orientation = upright
        else:
            print("could not tip the plate, setting it on the upper deck", flush=True)
        await move(arm, x, y, max(low, 0.10), orientation)
    else:
        await move(arm, x, y, low, orientation)
    await arm.set_gripper(0.8)
    await move(arm, x, y, hover + 0.04, orientation)


async def rack(
    arm: object, station: StationClient, arm_name: str, items: list[Item]
) -> None:
    for item in items:
        orientation = await pinch(arm, station, arm, arm_name, item)
        if orientation is None:
            continue
        await put(arm, item, orientation)
    await arm.rehome()


async def run_task(station: StationClient, model: str, arm_name: str) -> None:
    task = "Stand the deep plate in the rack and set both bowls in the basket."
    async with station.holding_lease(task) as lease:
        arm = station.arm(arm_name)
        mover = lease.arm(arm_name)
        await recover(station, mover, arm_name)
        if (await arm.state()).mode != ArmMode.holding:
            enabled = await arm.enable()
            if not enabled.completed:
                raise SystemExit(f"Could not enable the arm: {enabled}")
        rehomed = await mover.rehome()
        print(f"rehome: {rehomed.outcome}", flush=True)
        items = await look(station, model)
        await rack(mover, station, arm_name, items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemini-4-carbon")
    parser.add_argument("--arm", default="follower")
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--media-server", default=DEFAULT_MEDIA_SERVER)
    arguments = parser.parse_args()
    load_environment()

    async def main() -> None:
        async with StationClient(
            arguments.server, media_server=arguments.media_server
        ) as station:
            await run_task(station, arguments.model, arguments.arm)

    asyncio.run(main())
