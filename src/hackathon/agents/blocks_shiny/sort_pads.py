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
from hebbian_rua.client.station_types import DEFAULT_SERVER

type Provider = Literal["openai", "anthropic", "gemini"]

SORT_PADS = """
Copy these action_sequence calls exactly, blue then red then green, then stop.
Do not call preview_pose or observe. Do not change a position, approach, or jaw yaw.
Every step is approach down, jaw_yaw_degrees 90, kind grasp.
The tip is 2.5 cm past the cube center toward +Y, so the moving jaw closes on the cube.
A close that stops short of fully shut means the cube is in the jaw. Continue.
Carry at z 80 mm. Do not go to z 160 mm.

Blue.
1. gripper_opening 0.8 and position_mm [220, 65, 80]
2. position_mm [220, 65, 20]
3. gripper_opening 0
4. position_mm [220, 65, 80]
5. position_mm [180, -95, 80]
6. position_mm [180, -95, 40]
7. gripper_opening 0.8
8. position_mm [180, -95, 80]

Red.
1. gripper_opening 0.8 and position_mm [300, -75, 80]
2. position_mm [300, -75, 20]
3. gripper_opening 0
4. position_mm [300, -75, 80]
5. position_mm [180, 145, 80]
6. position_mm [180, 145, 40]
7. gripper_opening 0.8
8. position_mm [180, 145, 80]

Green.
1. gripper_opening 0.8 and position_mm [320, 125, 80]
2. position_mm [320, 125, 20]
3. gripper_opening 0
4. position_mm [320, 125, 80]
5. position_mm [260, 25, 80]
6. position_mm [260, 25, 40]
7. gripper_opening 0.8
8. position_mm [260, 25, 80]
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
    from hebbian_rua.client.llm.openai import OpenAIRobotTools
    from openai import AsyncOpenAI
    from openai.types.responses import ResponseInputItemParam

    robot_tools = OpenAIRobotTools(robot)
    messages: list[ResponseInputItemParam] = [{"role": "user", "content": task}]
    async with AsyncOpenAI() as client:
        while True:
            observation = await robot_tools.observe()
            messages.append(observation.message)
            response = await client.responses.create(
                model=model,
                instructions=instructions,
                tools=robot_tools.tools,
                input=messages,
            )
            turn = await robot_tools.execute(
                response, expected_revisions=observation.revisions
            )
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
    from hebbian_rua.client.llm.anthropic import AnthropicRobotTools

    robot_tools = AnthropicRobotTools(robot)
    messages: list[MessageParam] = [{"role": "user", "content": task}]
    async with AsyncAnthropic() as client:
        while True:
            observation = await robot_tools.observe()
            messages.append(observation.message)
            response = await client.messages.create(
                model=model,
                max_tokens=4096,
                system=instructions,
                tools=robot_tools.tools,
                messages=messages,
            )
            turn = await robot_tools.execute(
                response, expected_revisions=observation.revisions
            )
            messages.extend(turn.messages)
            if turn.should_stop or not turn.results:
                print(
                    "\n".join(
                        block.text for block in response.content if block.type == "text"
                    )
                )
                report_stop(turn.should_stop)
                break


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
                from hackathon.agents.blocks_shiny.pipeline import run

                await run(station, lease.arm(arm_name), model)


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
    parser.add_argument("--arm", default="arm")
    parser.add_argument("--camera", action="append", default=[])
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--media-server")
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
