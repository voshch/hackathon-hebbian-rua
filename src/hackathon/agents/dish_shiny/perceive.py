"""Top-camera look for cutlery. No robot commands.

Gemini reports each utensil's type, handle position, and handle angle. A miss
keeps that utensil's scene pose. Either way the position and angle are compared
with the scene, which is the ground truth of a fresh dish_rack.
"""

import argparse
import asyncio
import io
import math
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel

from hackathon.scenario import load as load_scenario
from hackathon.sim.scene import TOP_CAMERA, build_spec

# Spoon first, then the harder pieces. The chopstick is one stick, so its angle
# is the same flipped end for end.
ORDER = ("spoon", "fork", "teaspoon", "knife", "chopstick")
SYMMETRIC = frozenset({"chopstick"})
HANDLE_PLANE_Z = 0.013
PROMPT = (
    "The image looks straight down at a tray. Point to the fork, the spoon, "
    "the teaspoon, the knife, and the chopstick. Ignore plates, bowls, cups, "
    "the mug, the lunchbox, and the rack. For each, kind is exactly one of "
    "fork, spoon, teaspoon, knife, chopstick. point is the middle of the handle "
    "as [y, x] from 0 to 1000. handle_degrees is the direction the head points "
    "in the image: 0 is the right edge, 90 is the top edge, from -180 to 180. "
    "For the chopstick, point along the stick toward either end."
)


class SeenUtensil(BaseModel):
    kind: str
    point: list[float]
    handle_degrees: float


class Seen(BaseModel):
    objects: list[SeenUtensil]


@dataclass(frozen=True)
class Utensil:
    """One piece to pick. source is gemini, or scene when the picture missed it."""

    kind: str
    x: float
    y: float
    z: float
    yaw_degrees: float
    source: str


def _wrap(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0


def angle_error(detected: float, truth: float, *, symmetric: bool) -> float:
    """Signed difference in degrees, wrapped to [-180, 180).

    A chopstick has no head, so the opposite direction counts as the same angle.
    """
    delta = _wrap(detected - truth)
    if not symmetric:
        return delta
    flipped = _wrap(delta + 180.0)
    return delta if abs(delta) <= abs(flipped) else flipped


def _kind(raw: str) -> str | None:
    text = raw.lower().replace(" ", "").replace("_", "")
    if "teaspoon" in text:
        return "teaspoon"
    if "chopstick" in text:
        return "chopstick"
    for name in ("fork", "knife", "spoon"):
        if name in text:
            return name
    return None


def _body_id(model: mujoco.MjModel, short: str) -> int:
    for index in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, index) or ""
        if name == short or name.endswith(f"/{short}"):
            return index
    raise KeyError(short)


def scene_truth(
    scenario: str = "dish_rack",
) -> dict[str, tuple[float, float, float, float]]:
    """Handle origin and yaw for each utensil, from the compiled scene.

    Yaw is the world angle of the mesh +X axis, which runs from the handle
    center toward the head. 0 points along +X, 90 along +Y.
    """
    model = build_spec(load_scenario(scenario)).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    found: dict[str, tuple[float, float, float, float]] = {}
    for kind in ORDER:
        body = data.body(_body_id(model, kind))
        rotation = np.array(body.xmat).reshape(3, 3)
        yaw = math.degrees(math.atan2(float(rotation[1, 0]), float(rotation[0, 0])))
        found[kind] = (
            float(body.xpos[0]),
            float(body.xpos[1]),
            float(body.xpos[2]),
            _wrap(yaw),
        )
    return found


def camera_from_model(
    scenario: str = "dish_rack",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Pose and field of view of the scenario's top camera."""
    model = build_spec(load_scenario(scenario)).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    view = data.cam(TOP_CAMERA)
    fovy = float(model.camera(TOP_CAMERA).fovy[0])
    return view.xpos.copy(), view.xmat.reshape(3, 3).copy(), fovy


def world_yaw(camera_rotation: np.ndarray, image_degrees: float) -> float:
    """Image angle to a world yaw. 0 in the image points at the right edge."""
    theta = math.radians(image_degrees)
    right = camera_rotation[:2, 0]
    up = camera_rotation[:2, 1]
    direction = math.cos(theta) * right + math.sin(theta) * up
    return _wrap(math.degrees(math.atan2(float(direction[1]), float(direction[0]))))


def _project(
    position: np.ndarray,
    rotation: np.ndarray,
    fovy: float,
    width: int,
    height: int,
    down: float,
    across: float,
    plane: float,
) -> tuple[float, float]:
    focal = (height / 2) / np.tan(np.radians(fovy) / 2)
    ray_camera = np.array(
        [
            (across / 1000 * width - width / 2) / focal,
            -(down / 1000 * height - height / 2) / focal,
            -1.0,
        ]
    )
    ray = rotation @ ray_camera
    point = position + ((plane - position[2]) / ray[2]) * ray
    return float(point[0]), float(point[1])


def locate(
    jpeg: bytes,
    seen: Seen,
    truth: dict[str, tuple[float, float, float, float]],
    scenario: str = "dish_rack",
) -> list[Utensil]:
    """Turn Gemini points into world poses, and fill any miss from the scene."""
    width, height = Image.open(io.BytesIO(jpeg)).size
    position, rotation, fovy = camera_from_model(scenario)
    found: dict[str, tuple[float, float, float]] = {}
    for item in seen.objects:
        kind = _kind(item.kind)
        if kind is None or kind in found or len(item.point) != 2 or kind not in truth:
            continue
        x, y = _project(
            position,
            rotation,
            fovy,
            width,
            height,
            item.point[0],
            item.point[1],
            HANDLE_PLANE_Z,
        )
        yaw = world_yaw(rotation, item.handle_degrees)
        found[kind] = (x, y, yaw)
        print(f"  saw {kind} at {x:.3f}, {y:.3f} yaw {yaw:.0f}", flush=True)
    placed: list[Utensil] = []
    for kind in ORDER:
        true_x, true_y, true_z, true_yaw = truth[kind]
        detected = found.get(kind)
        if detected is None:
            print(
                f"  no {kind} in the picture, using the scene pose "
                f"{true_x:.3f}, {true_y:.3f} yaw {true_yaw:.0f}",
                flush=True,
            )
            placed.append(Utensil(kind, true_x, true_y, true_z, true_yaw, "scene"))
            continue
        x, y, yaw = detected
        distance = math.hypot(x - true_x, y - true_y)
        degrees = angle_error(yaw, true_yaw, symmetric=kind in SYMMETRIC)
        print(
            f"  {kind} gemini vs scene: position {distance:.3f} m, "
            f"orientation {degrees:.0f} deg",
            flush=True,
        )
        placed.append(Utensil(kind, x, y, true_z, yaw, "gemini"))
    return placed


async def from_image(
    jpeg: bytes, model: str, scenario: str = "dish_rack"
) -> list[Utensil]:
    """Gemini points, then the model camera places each handle on the tray."""
    print("asking Gemini...", flush=True)
    started = time.monotonic()
    async with genai.Client(
        http_options=types.HttpOptions(timeout=45_000)
    ).aio as client:
        response = await client.models.generate_content(
            model=model,
            contents=[types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), PROMPT],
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
    return locate(jpeg, seen, scene_truth(scenario), scenario)


async def look(station: object, model: str) -> list[Utensil]:
    """One short Gemini look at the station's top camera."""
    jpeg = (await station.camera_jpeg("sim_top")).jpeg
    return await from_image(jpeg, model)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Perceive cutlery in one top-camera image."
    )
    parser.add_argument("--image")
    parser.add_argument("--model", default="gemini-4-carbon")
    parser.add_argument("--scenario", default="dish_rack")
    parser.add_argument(
        "--truth",
        action="store_true",
        help="print the scene poses and exit, without calling Gemini",
    )
    arguments = parser.parse_args()
    truth = scene_truth(arguments.scenario)
    if arguments.truth or not arguments.image:
        for kind, (x, y, z, yaw) in truth.items():
            print(f"{kind:10s} {x:.3f} {y:.3f} {z:.3f} yaw {yaw:.0f}")
        return
    jpeg = Path(arguments.image).read_bytes()
    utensils = asyncio.run(from_image(jpeg, arguments.model, arguments.scenario))
    for item in utensils:
        print(
            f"{item.kind:10s} {item.source:6s} {item.x:.3f} {item.y:.3f} "
            f"yaw {item.yaw_degrees:.0f}"
        )


if __name__ == "__main__":
    main()
