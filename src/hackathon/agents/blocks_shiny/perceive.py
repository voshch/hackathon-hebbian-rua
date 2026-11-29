"""Top-camera image to a scene description. No robot commands."""

import argparse
import asyncio
import io
import json
import time
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel

from hackathon.agents.blocks_shiny.records import (
    CameraPose,
    Detection,
    Pixel,
    Scene,
    WorldPoint,
)
from hackathon.scenario import load as load_scenario
from hackathon.sim.scene import TOP_CAMERA, build_spec

BLOCK_PLANE_Z = 0.03
PAD_PLANE_Z = 0.0
PROMPT = (
    "The image looks straight down at a table with a robot arm. Point to every small "
    "cube block and every flat square pad on the table, not the robot. For each, give "
    "a short label, its kind (block or pad), its color, and its center point as "
    "[y, x] normalized to 0-1000."
)


class SeenObject(BaseModel):
    label: str
    kind: str
    color: str
    point: list[int]


class Seen(BaseModel):
    objects: list[SeenObject]


def camera_from_model(
    scenario: str = "sort_pads",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Pose and field of view of the scenario's top camera, read from the model."""
    model = build_spec(load_scenario(scenario)).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    view = data.cam(TOP_CAMERA)
    fovy = float(model.camera(TOP_CAMERA).fovy[0])
    return view.xpos.copy(), view.xmat.reshape(3, 3).copy(), fovy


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


async def from_image(jpeg: bytes, model: str, scenario: str = "sort_pads") -> Scene:
    """Gemini points, then the model camera places each point on the table."""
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
        f"Gemini replied in {time.monotonic() - started:.0f}s (thinking tokens {thoughts})",
        flush=True,
    )
    seen = (
        response.parsed
        if isinstance(response.parsed, Seen)
        else Seen.model_validate_json(response.text or "")
    )
    width, height = Image.open(io.BytesIO(jpeg)).size
    position, rotation, fovy = camera_from_model(scenario)
    found: list[Detection] = []
    for item in seen.objects:
        if item.kind not in ("block", "pad") or len(item.point) != 2:
            continue
        down, across = item.point
        plane = BLOCK_PLANE_Z if item.kind == "block" else PAD_PLANE_Z
        x, y = _project(position, rotation, fovy, width, height, down, across, plane)
        found.append(
            Detection(
                name=item.label,
                category=item.kind,
                pixel=Pixel(x=across / 1000 * width, y=down / 1000 * height),
                world=WorldPoint(x, y, plane),
                confidence=1.0,
                color=item.color,
            )
        )
        print(f"  saw {item.color} {item.kind} at {x:.3f}, {y:.3f}", flush=True)
    pose = CameraPose(
        position=(float(position[0]), float(position[1]), float(position[2])),
        rotation=tuple(float(value) for value in rotation.reshape(9)),
        fovy_degrees=fovy,
        width=width,
        height=height,
    )
    return Scene(objects=tuple(found), camera=pose)


async def look(station: object, model: str) -> Scene:
    """One short Gemini look at the station's top camera."""
    jpeg = (await station.camera_jpeg("sim_top")).jpeg
    return await from_image(jpeg, model)


def main() -> None:
    parser = argparse.ArgumentParser(description="Perceive one saved top-camera image.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="gemini-4-carbon")
    parser.add_argument("--scenario", default="sort_pads")
    arguments = parser.parse_args()
    jpeg = Path(arguments.image).read_bytes()
    scene = asyncio.run(from_image(jpeg, arguments.model, arguments.scenario))
    print(json.dumps(asdict(scene), indent=2))


if __name__ == "__main__":
    main()
