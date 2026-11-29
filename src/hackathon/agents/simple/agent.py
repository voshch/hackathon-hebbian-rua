"""Gemini drives the arm through RUA's robot tools, one instruction at a time."""

import json
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence

from google.genai import types
from hebbian_rua import RobotTools, RobotToolSpec
from hebbian_rua.client.llm.gemini import GeminiRobotTools
from hebbian_rua.client.llm.robot_tools import CallWrapper
from hebbian_rua.client.llm.types import RobotToolCall, RobotToolResult

from hackathon import reach
from hackathon.agent import Agent, Context
from hackathon.observe import observe
from hackathon.rehearse import ARM
from hackathon.scene_graph import SceneGraph, dish_rack_places
from hackathon.spinner import activity
from hackathon.watch import teed

TURNS_PER_INSTRUCTION = 20
OUTCOME_KEYS = ("status", "state", "outcome", "detail", "reason", "advice", "error")
SKIPPED_KEYS = {"jaw_yaw_ranges", "requested"}

INSTRUCTIONS = (
    "Operate the single configured SO-101 using Cartesian targets and gripper "
    "actions. In the base frame, +X is forward from the arm, +Y is left, and +Z is "
    "up. Camera image directions depend on camera pose. The user gives instructions "
    "one at a time and may refer to earlier ones. Choose the next useful action; use "
    "preview for a specific feasibility question. Fresh observations follow action "
    "batches automatically. After a limited or incomplete action, read its summary "
    "before replanning: a limited target's pose_limited.advice gives the shortfall, "
    "where the arm went and an alternative to try; a stopped_short move's completion "
    "detail gives how far short it stopped and where the tool rests, usually against "
    "the table or an object (compare with surface_guard). Check the images, then aim "
    "the next target where it can be reached; do not repeat it. Leave inverse "
    "kinematics to reach: whenever the goal is an intent such as looking down, going "
    "as high or as far as possible, or hovering straight above a point, call reach "
    "instead of guessing targets with action_sequence. A completed reach is final: "
    "do not re-check it with preview_pose. For tidying the table into the rack, "
    "call scene_graph to learn what is where: items on the tray or table with base-"
    "frame positions in metres, the rack's slots, baskets and caddy and what is in "
    "them, the lean a plate must have in each slot, and a suggested next move; it "
    "keeps what it learned across instructions. When the instruction "
    "is done, impossible or unclear, call finish alone with a short outcome for the "
    "user. Robot context: "
)

FINISH = RobotToolSpec(
    name="finish",
    description=(
        "End the current instruction and report its outcome. Call alone. Set remember "
        "true only when the instruction named an absolute arm pose that ends the same "
        "from any start (fully up, look over the rack) and the arm now holds it; "
        "false for relative moves, gripper actions and object-dependent tasks."
    ),
    parameters_schema={
        "type": "object",
        "properties": {"reason": {"type": "string"}, "remember": {"type": "boolean"}},
        "required": ["reason"],
        "additionalProperties": False,
    },
)


SCENE = RobotToolSpec(
    name="scene_graph",
    description=(
        "Look at the scene from the saved wrist-camera poses (the arm moves and comes "
        "back home, about 10 s) and update the scene graph. Returns every item with "
        "its base-frame position in metres and where it is, each rack slot, basket "
        "and caddy with what it holds, how a plate must lean in each slot, the items "
        "not yet in place, and a suggested next move. Call alone."
    ),
    parameters_schema={
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    },
)

# The thin plates standing in dish_rack_lean; on the real rack real_rack's are used.
SIM_PLATE = (0.140, 0.008)

SOLO = {FINISH.name, reach.SPEC.name, SCENE.name}
SCENE_COMMANDS = ("/scene", "/observe")  # typed in hk solve -i: look, no Gemini turn


class FinishingRobotTools(RobotTools):
    """RUA's robot tools plus finish, which ends an instruction, our reach, and the
    scene graph."""

    finish_reason: str | None = None
    finish_remember = False
    reacher: reach.Reacher
    scene: Callable[[], Awaitable[dict[str, object]]]

    @property
    def tools(self) -> list[RobotToolSpec]:
        return [*super().tools, reach.SPEC, SCENE, FINISH]

    async def execute(
        self,
        calls: Sequence[RobotToolCall],
        wrap: CallWrapper | None = None,
        *,
        expected_revision: int | None = None,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> list[RobotToolResult]:
        if not any(call.name in SOLO for call in calls):
            return await super().execute(
                calls,
                wrap,
                expected_revision=expected_revision,
                expected_revisions=expected_revisions,
            )
        arguments = calls[0].arguments
        if len(calls) == 1 and calls[0].name == reach.SPEC.name:
            ok, data = await self.reacher.reach(
                arguments if isinstance(arguments, dict) else {}
            )
            return [RobotToolResult(calls[0], json.dumps(data), not ok, data=data)]
        if len(calls) == 1 and calls[0].name == SCENE.name:
            data = await self.scene()
            return [RobotToolResult(calls[0], json.dumps(data), False, data=data)]
        if len(calls) != 1 or not (
            isinstance(arguments, dict) and isinstance(arguments.get("reason"), str)
        ):
            error = (
                "Call finish, reach or scene_graph alone, this batch was not executed."
            )
            return [
                RobotToolResult(call, error, is_error=True, data=error)
                for call in calls
            ]
        self.finish_reason = arguments["reason"]
        self.finish_remember = arguments.get("remember") is True
        finished = {"finished": True}
        return [RobotToolResult(calls[0], json.dumps(finished), False, data=finished)]


def _outcomes(value: object, label: str = "") -> Iterator[tuple[str, int, str]]:
    if isinstance(value, list):
        for item in value:
            yield from _outcomes(item, label)
    elif isinstance(value, dict):
        label = value["label"] if isinstance(value.get("label"), str) else label
        for key, item in value.items():
            if key in SKIPPED_KEYS:
                continue
            if key in OUTCOME_KEYS and isinstance(item, str):
                yield label, OUTCOME_KEYS.index(key), item
            elif key == "achieved" and isinstance(item, dict) and "position_mm" in item:
                x, y, z = item["position_mm"]
                yield (
                    label,
                    len(OUTCOME_KEYS),
                    f"tool at ({x:.0f}, {y:.0f}, {z:.0f}) mm",
                )
            else:
                yield from _outcomes(item, label)


def outcome(result: RobotToolResult) -> list[str]:
    """Status words, reasons and where the tool ended, one line per labeled part."""
    data = result.model_data
    if isinstance(data, str):
        return [data]
    parts: dict[str, list[tuple[int, str]]] = {}
    for label, rank, text in _outcomes(data):
        found = parts.setdefault(label, [])
        if all(text != seen for _, seen in found):
            found.append((rank, text))
    return [
        f"{label}: " * bool(label) + ", ".join(text for _, text in sorted(found))
        for label, found in parts.items()
    ]


def _without_images(content: types.Content) -> types.Content:
    parts = [part for part in content.parts or [] if part.inline_data is None]
    return types.Content(role=content.role, parts=parts)


class Simple(Agent):
    """Pass each instruction to Gemini with RUA's robot tools and run its calls."""

    def __init__(self, context: Context) -> None:
        super().__init__(context)
        self._session: (
            tuple[FinishingRobotTools, GeminiRobotTools, types.GenerateContentConfig]
            | None
        ) = None
        self._history: list[types.Content] = []
        self._latest_view: int | None = None
        self._revisions: Mapping[str, int] = {}
        scenario = context.scenario
        self._sim_rack = scenario is not None and scenario.name.startswith("dish_rack")
        # One graph for the whole session: it remembers across instructions. The real
        # rack's places are found by the first look.
        self._graph = SceneGraph(dish_rack_places(scenario) if self._sim_rack else [])  # type: ignore[arg-type]
        self._looks = 0

    async def _connect(
        self,
    ) -> tuple[FinishingRobotTools, GeminiRobotTools, types.GenerateContentConfig]:
        if self._session is None:
            cameras = await self.context.station.camera_names()
            robot = FinishingRobotTools(
                self.context.station, self.context.lease, ARM, cameras
            )
            label = "real" if self.context.scenario is None else "sim"
            robot.reacher = reach.Reacher(
                self.context.station, self.context.lease, label
            )
            robot.reacher.prewarm()
            robot.scene = self._scene
            tools = GeminiRobotTools(robot)
            config = types.GenerateContentConfig(
                system_instruction=INSTRUCTIONS + json.dumps(await robot.context()),
                tools=tools.tools,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    disable=True
                ),
            )
            print(f"cameras: {', '.join(cameras) or 'none'}", flush=True)
            self._session = (robot, tools, config)
        return self._session

    async def _scene(self) -> dict[str, object]:
        """The scene_graph tool: one observe from the saved poses, then the graph."""
        self._looks += 1
        await observe(
            self.context,
            self._graph,
            self._looks,
            plate=SIM_PLATE if self._sim_rack else None,
        )
        move = self._graph.next_move()
        return {
            "graph": self._graph.describe(),
            "facts": [" ".join(fact) for fact in self._graph.relations()],
            "next_move": None
            if move is None
            else {"item": str(move[0]), "place": move[1].name},
        }

    async def _scene_command(self) -> None:
        """`/scene` in `hk solve -i`: look and print the graph without asking Gemini
        what to do, and leave the result in the conversation for the next line."""
        data = await self._scene()
        print(data["graph"], flush=True)
        print(f"next move: {data['next_move']}", flush=True)
        text = "Scene graph from /scene, just now:\n" + json.dumps(data)
        self._history.append(
            types.Content(role="user", parts=[types.Part.from_text(text=text)])
        )

    async def _observe(self, tools: GeminiRobotTools) -> None:
        if self._latest_view is not None:
            latest = self._history[self._latest_view]
            self._history[self._latest_view] = _without_images(latest)
        with activity("reading the cameras"):
            view = await tools.observe()
        self._latest_view = len(self._history)
        self._history.append(view.message)
        self._revisions = view.revisions

    def _show(self, task: str, results: list[RobotToolResult]) -> None:
        with (self.context.record / "transcript.jsonl").open("a") as transcript:
            for result in results:
                entry = {
                    "task": task,
                    "tool": result.call.name,
                    "arguments": result.call.arguments,
                    "is_error": result.is_error,
                    "result": result.model_data,
                }
                transcript.write(json.dumps(entry) + "\n")
        for result in results:
            status = "error" if result.is_error else "ok"
            print(f"{result.call.name} {json.dumps(result.call.arguments)}")
            for line in outcome(result) or [""]:
                print(f"  {status}: {line}" if line else f"  {status}", flush=True)

    async def solve(self, task: str) -> None:
        with teed(self.context.record / "output.log"):  # what hk watch shows
            await self._solve(task)

    async def _solve(self, task: str) -> None:
        if task.strip() in SCENE_COMMANDS:
            await self._scene_command()
            return
        robot, tools, config = await self._connect()
        robot.finish_reason = None
        robot.finish_remember = False
        self._history.append(
            types.Content(role="user", parts=[types.Part.from_text(text=task)])
        )
        observe = True
        for _ in range(TURNS_PER_INSTRUCTION):
            if observe:
                await self._observe(tools)
            response = await self.context.gemini.generate(self._history, config)
            calls = [call.name or "a tool" for call in response.function_calls or []]
            with activity(f"running {', '.join(calls)}"):
                turn = await tools.execute(response, expected_revisions=self._revisions)
            self._history.extend(turn.messages)
            self._revisions = turn.observed_revisions or self._revisions
            self._show(task, turn.results)
            if robot.finish_reason is not None:
                print(f"finished: {robot.finish_reason}", flush=True)
                self.remember = robot.finish_remember
                return
            if not turn.results:
                print(response.text or "Gemini stopped without a word", flush=True)
                return
            if turn.should_stop:
                print("stopped after a fault or an uncertain outcome", flush=True)
                return
            observe = any(result.call.name != "observe" for result in turn.results)
        print(f"out of turns after {TURNS_PER_INSTRUCTION}", flush=True)
