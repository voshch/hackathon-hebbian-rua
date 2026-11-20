"""Sort the sim cubes onto their pads with one Gemini call per block.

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


async def run_gemini(
    robot: RobotTools, task: str, model: str, instructions: str
) -> None:
    from google import genai
    from google.genai import types
    from hebbian_rua.gemini import GeminiRobotTools

    robot_tools = GeminiRobotTools(robot)
    messages = [types.Content(role="user", parts=[types.Part.from_text(text=task)])]
    configuration = types.GenerateContentConfig(
        system_instruction=instructions,
        tools=robot_tools.tools,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    async with genai.Client().aio as client:
        uncertain_outcomes = 0
        while True:
            print("asking Gemini...", flush=True)
            messages.append(await robot_tools.observe())
            try:
                response = await client.models.generate_content(
                    model=model,
                    config=configuration,
                    contents=messages,
                )
            except Exception as error:
                print(f"Gemini API error: {error}", flush=True)
                raise
            show_gemini(response)
            turn = await robot_tools.execute(response)
            messages.extend(turn.messages)
            show_results(turn.results)
            if not turn.results:
                break
            if any(getattr(result, "halt", False) for result in turn.results):
                print("Arm faulted. Stopping.", flush=True)
                break
            if any(getattr(result, "interrupted", False) for result in turn.results):
                uncertain_outcomes += 1
                if uncertain_outcomes >= 3:
                    print("Stopping after repeated uncertain outcomes.", flush=True)
                    break
                print(
                    "Uncertain outcome. Gemini will see it and can retry.", flush=True
                )
                continue
            uncertain_outcomes = 0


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
                await run_gemini(robot, task, model, instructions)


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
