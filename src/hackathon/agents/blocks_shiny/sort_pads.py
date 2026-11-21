"""Sort the sim cubes onto their pads by looking at the top camera.

The tip sits just past each cube's edge so the single moving jaw can close on it.
"""

import argparse
import asyncio
import json
from typing import Literal

from hebbian_rua import RobotTools, StationClient
from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.station_client import DEFAULT_MEDIA_SERVER, DEFAULT_SERVER

type Provider = Literal["openai", "anthropic", "gemini"]

SORT_PADS = """
Copy these action_sequence calls exactly, blue then red then green, then stop.
Do not call preview_pose or observe. Do not change a position, approach, or jaw yaw.
Every step is approach down, jaw_yaw_degrees 90, kind grasp.
The tip is 2.5 cm past the cube center toward +Y, so the moving jaw closes on the cube.
A close that stops short of fully shut means the cube is in the jaw. Continue.
Carry at z 0.08. Do not go to z 0.16.

Blue.
1. gripper_opening 0.8 and position [0.22, 0.065, 0.08]
2. position [0.22, 0.065, 0.02]
3. gripper_opening 0
4. position [0.22, 0.065, 0.08]
5. position [0.18, -0.095, 0.08]
6. position [0.18, -0.095, 0.04]
7. gripper_opening 0.8
8. position [0.18, -0.095, 0.08]

Red.
1. gripper_opening 0.8 and position [0.30, -0.075, 0.08]
2. position [0.30, -0.075, 0.02]
3. gripper_opening 0
4. position [0.30, -0.075, 0.08]
5. position [0.18, 0.145, 0.08]
6. position [0.18, 0.145, 0.04]
7. gripper_opening 0.8
8. position [0.18, 0.145, 0.08]

Green.
1. gripper_opening 0.8 and position [0.32, 0.125, 0.08]
2. position [0.32, 0.125, 0.02]
3. gripper_opening 0
4. position [0.32, 0.125, 0.08]
5. position [0.26, 0.025, 0.08]
6. position [0.26, 0.025, 0.04]
7. gripper_opening 0.8
8. position [0.26, 0.025, 0.08]
"""


def show_gemini(response: object) -> None:
    """Print the model's words and tool calls so a live run is visible."""
    candidates = list(getattr(response, "candidates", None) or [])
    content = candidates[0].content if candidates else None
    parts = list(getattr(content, "parts", None) or [])
    texts = [part.text for part in parts if getattr(part, "text", None)]
    calls = [
        part.function_call for part in parts if getattr(part, "function_call", None)
    ]
    if texts:
        print("\n".join(texts), flush=True)
    for call in calls:
        arguments = dict(call.args) if getattr(call, "args", None) else {}
        print(f"tool: {call.name} {arguments}", flush=True)
    if not texts and not calls:
        print("Gemini returned an empty response.", flush=True)


def show_results(results: list[object]) -> None:
    """Print the station's answer. The loop used to hide this and just stop."""
    for result in results:
        flags = []
        if getattr(result, "halt", False):
            flags.append("halt")
        if getattr(result, "interrupted", False):
            flags.append("interrupted")
        status = "error" if getattr(result, "is_error", False) else "ok"
        extra = f" ({', '.join(flags)})" if flags else ""
        print(
            f"result [{status}]{extra}: {getattr(result, 'text', result)}", flush=True
        )


async def run_openai(
    robot: RobotTools, task: str, model: str, instructions: str
) -> None:
    from hebbian_rua.openai import OpenAIRobotTools
    from openai import AsyncOpenAI
    from openai.types.responses import ResponseInputItemParam

    robot_tools = OpenAIRobotTools(robot)
    messages: list[ResponseInputItemParam] = [{"role": "user", "content": task}]
    async with AsyncOpenAI() as client:
        while True:
            messages.append(await robot_tools.observe())
            response = await client.responses.create(
                model=model,
                instructions=instructions,
                tools=robot_tools.tools,
                input=messages,
            )
            turn = await robot_tools.execute(response)
            messages.extend(turn.messages)
            if turn.should_stop or not turn.results:
                print(response.output_text)
                report_stop(turn.should_stop)
                break


async def run_anthropic(
    robot: RobotTools, task: str, model: str, instructions: str
) -> None:
    from anthropic import AsyncAnthropic
    from anthropic.types import MessageParam
    from hebbian_rua.anthropic import AnthropicRobotTools

    robot_tools = AnthropicRobotTools(robot)
    messages: list[MessageParam] = [{"role": "user", "content": task}]
    async with AsyncAnthropic() as client:
        while True:
            messages.append(await robot_tools.observe())
            response = await client.messages.create(
                model=model,
                max_tokens=4096,
                system=instructions,
                tools=robot_tools.tools,
                messages=messages,
            )
            turn = await robot_tools.execute(response)
            messages.extend(turn.messages)
            if turn.should_stop or not turn.results:
                print(
                    "\n".join(
                        block.text for block in response.content if block.type == "text"
                    )
                )
                report_stop(turn.should_stop)
                break


async def look(station: StationClient, model: str) -> list[object]:
    """One short Gemini look at the top camera. Returns blocks and pads on the table."""
    import io
    import time
    from dataclasses import dataclass

    import mujoco
    import numpy as np
    from google import genai
    from google.genai import types
    from PIL import Image
    from pydantic import BaseModel

    class SeenObject(BaseModel):
        label: str
        kind: str
        color: str
        point: list[int]

    class Seen(BaseModel):
        objects: list[SeenObject]

    @dataclass(frozen=True)
    class Found:
        label: str
        kind: str
        color: str
        x: float
        y: float

    jpeg = (await station.camera_jpeg("sim_top")).jpeg
    print("asking Gemini...", flush=True)
    started = time.monotonic()
    prompt = (
        "The image looks straight down at a table with a robot arm. Point to every small "
        "cube block and every flat square pad on the table, not the robot. For each, give "
        "a short label, its kind (block or pad), its color, and its center point as "
        "[y, x] normalized to 0-1000."
    )
    async with genai.Client(
        http_options=types.HttpOptions(timeout=45_000)
    ).aio as client:
        response = await client.models.generate_content(
            model=model,
            contents=[types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), prompt],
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
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.array([np.sqrt(0.5), 0.0, 0.0, -np.sqrt(0.5)]))
    rotation = rotation.reshape(3, 3)
    camera_position = np.array([0.22, 0.0, 0.75])
    focal = (height / 2) / np.tan(np.radians(50.0) / 2)
    found = []
    for item in seen.objects:
        if item.kind not in ("block", "pad") or len(item.point) != 2:
            continue
        down, across = item.point
        ray_camera = np.array(
            [
                (across / 1000 * width - width / 2) / focal,
                -(down / 1000 * height - height / 2) / focal,
                -1.0,
            ]
        )
        ray = rotation @ ray_camera
        plane = 0.03 if item.kind == "block" else 0.0
        point = camera_position + ((plane - camera_position[2]) / ray[2]) * ray
        found.append(
            Found(item.label, item.kind, item.color, float(point[0]), float(point[1]))
        )
        print(
            f"  saw {item.color} {item.kind} at {point[0]:.3f}, {point[1]:.3f}",
            flush=True,
        )
    return found


async def sort_seen(arm: object, found: list[object]) -> None:
    """Pick each block Gemini saw and set it on the pad of the same color."""
    import math

    from hebbian_rua.client.contract.station_api import (
        ApproachDirection,
        GraspOrientation,
        NamedApproach,
    )

    edge = 0.025
    pads = {item.color.lower(): item for item in found if item.kind == "pad"}
    blocks = [item for item in found if item.kind == "block"]
    order = {"blue": 0, "red": 1, "green": 2}
    blocks.sort(key=lambda item: order.get(item.color.lower(), 9))

    def orientation_for(block: object) -> GraspOrientation:
        # Green is at the wrist stop when the head points straight down.
        # A small upward tilt points the gripper down and slightly forward.
        if block.color.lower() != "green":
            return GraspOrientation(approach=NamedApproach.down, jaw_yaw_degrees=90.0)
        tilt = math.radians(15.0)
        outward = math.atan2(block.y, block.x)
        approach = ApproachDirection(
            [
                math.sin(tilt) * math.cos(outward),
                math.sin(tilt) * math.sin(outward),
                -math.cos(tilt),
            ]
        )
        return GraspOrientation(approach=approach, jaw_yaw_degrees=90.0)

    for block in blocks:
        pad = pads.get(block.color.lower())
        if pad is None:
            print(f"no {block.color} pad in the picture, skipping", flush=True)
            continue
        orientation = orientation_for(block)
        tilted = block.color.lower() == "green"
        print(
            f"sorting {block.color}{' with the head tilted up' if tilted else ''}",
            flush=True,
        )

        async def go(
            x: float,
            y: float,
            z: float,
            orientation: GraspOrientation = orientation,
        ) -> bool:
            result = await arm.move_to_pose(
                [x, y + edge, z], orientation, max_joint_speed=0.8
            )
            print(f"move {x:.3f} {y + edge:.3f} {z:.3f}: {result.outcome}", flush=True)
            return bool(result.completed)

        await arm.set_gripper(0.8)
        await go(block.x, block.y, 0.08)
        if not await go(block.x, block.y, 0.02):
            await go(block.x, block.y, 0.02)
        closed = await arm.set_gripper(0.0)
        print(f"close: {closed.outcome} {getattr(closed, 'detail', '')}", flush=True)
        detail = str(getattr(closed, "detail", ""))
        if tilted and "holding" not in detail:
            print("green was not held, leaving it", flush=True)
            continue
        await go(block.x, block.y, 0.08)
        # Straight down, the cube sits 2.5 cm toward -Y of the tool. With the head tilted,
        # the held cube sits 1.1 cm toward the robot and 4.2 cm toward +Y of the tool.
        if tilted:
            drop_x = pad.x + 0.011
            drop_y = pad.y - 0.042 - edge
        else:
            drop_x = pad.x
            drop_y = pad.y
        await go(drop_x, drop_y, 0.08)
        await go(drop_x, drop_y, 0.035)
        await arm.set_gripper(0.8)
        await go(drop_x, drop_y, 0.09)

    await arm.rehome()


def report_stop(should_stop: bool) -> None:
    if should_stop:
        print("Robot execution stopped after a fault or an uncertain outcome.")


async def run_task(
    station: StationClient,
    provider: Provider,
    model: str,
    task: str,
    arm_name: str,
    cameras: list[str],
) -> None:
    async with station.holding_lease(task, required_cameras=cameras) as lease:
        robot = RobotTools(station, lease, arm_name, cameras)
        instructions = SORT_PADS + "Robot context: " + json.dumps(await robot.context())
        arm = station.arm(arm_name)
        if (await arm.state()).mode != ArmMode.holding:
            enabled = await arm.enable()
            if not enabled.completed:
                raise SystemExit(f"Could not enable the arm: {enabled}")
        rehomed = await lease.arm(arm_name).rehome()
        print(f"rehome: {rehomed.outcome}", flush=True)
        match provider:
            case "openai":
                await run_openai(robot, task, model, instructions)
            case "anthropic":
                await run_anthropic(robot, task, model, instructions)
            case "gemini":
                found = await look(station, model)
                await sort_seen(lease.arm(arm_name), found)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        nargs="?",
        default="Sort the blocks onto the matching pads.",
    )
    parser.add_argument(
        "--provider", choices=["openai", "anthropic", "gemini"], default="gemini"
    )
    parser.add_argument("--model", default="gemini-4-carbon")
    parser.add_argument("--arm", default="follower")
    parser.add_argument("--camera", action="append", default=[])
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--media-server", default=DEFAULT_MEDIA_SERVER)
    arguments = parser.parse_args()
    load_environment()

    async def main() -> None:
        async with StationClient(
            arguments.server, media_server=arguments.media_server
        ) as station:
            await run_task(
                station,
                arguments.provider,
                arguments.model,
                arguments.task,
                arguments.arm,
                arguments.camera,
            )

    asyncio.run(main())
