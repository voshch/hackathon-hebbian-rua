"""Goal poses Gemini hands to us: RUA's batched IK previews search the free coordinates, a lookup table keeps the answers."""

import asyncio
import itertools
import json
import math
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    PosePreviewCandidate,
    PoseProjection,
    PreviewPose,
    PreviewProjected,
    ProjectedPoseOutcome,
    QuaternionOrientation,
)
from hebbian_rua.client.llm.types import RobotToolSpec
from hebbian_rua.client.station_client import Lease, StationClient

from hackathon.rehearse import ARM

RANGES = {"x": (0.04, 0.42), "y": (-0.30, 0.30), "z": (0.0, 0.48)}
GRID = {"x": 7, "y": 5, "z": 7}
SAMPLES = 12
REFINE_SAMPLES = 8
REFINE_ROUNDS = 2
REFINED_COLUMNS = 3
TIE_METERS = 0.003
CENTER = (0.22, 0.0)
YAW_MARGIN = math.radians(5)
AXES = "xyz"
EXTREMES = {
    "highest": ("z", 1),
    "lowest": ("z", -1),
    "farthest_forward": ("x", 1),
    "nearest_back": ("x", -1),
    "farthest_left": ("y", 1),
    "farthest_right": ("y", -1),
}
OVERVIEW = {"look": "down", "extreme": "highest"}

SPEC = RobotToolSpec(
    name="reach",
    description=(
        "Move the tool to a goal pose our IK solver works out, in milliseconds. Call "
        "alone. Prefer it over guessing Cartesian targets whenever the goal is an "
        "intent (look down, as high or far as possible, straight above a point). Give "
        "only the coordinates you need, in mm in the base frame. With extreme, the "
        "solver pushes that coordinate as far as the arm reaches (leave it out) and "
        "searches the other omitted ones. Without extreme, omitted coordinates keep the "
        "tool's current value. look down points the jaws straight down, tilt_deg leans "
        "them outward from the base, keep holds the current orientation. Omit "
        "jaw_yaw_deg to let the solver pick a reachable yaw near the current one. "
        'Example: as high as possible looking straight down is {"look": "down", '
        '"extreme": "highest"}; straight down 50 mm above (250, 0) is {"look": '
        '"down", "x_mm": 250, "y_mm": 0, "z_mm": 50}.'
    ),
    parameters_schema={
        "type": "object",
        "properties": {
            "look": {"type": "string", "enum": ["down", "keep"]},
            "extreme": {"type": "string", "enum": list(EXTREMES)},
            "x_mm": {"type": "number"},
            "y_mm": {"type": "number"},
            "z_mm": {"type": "number"},
            "tilt_deg": {"type": "number"},
            "jaw_yaw_deg": {"type": "number"},
        },
        "required": ["look"],
        "additionalProperties": False,
    },
)


def table_path() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "hackathon" / "reach.json"


@dataclass(frozen=True)
class Goal:
    look: str
    fixed: tuple[tuple[str, float], ...]
    extreme: str | None = None
    tilt: float = 0.0
    yaw: float | None = None

    @classmethod
    def parse(cls, arguments: dict) -> "Goal":
        unknown = set(arguments) - set(SPEC.parameters_schema["properties"])
        if unknown:
            raise ValueError(f"unknown arguments {sorted(unknown)}")
        look = arguments.get("look", "down")
        if look not in ("down", "keep"):
            raise ValueError("look is down or keep")
        extreme = arguments.get("extreme")
        if extreme is not None and extreme not in EXTREMES:
            raise ValueError(f"extreme is one of {list(EXTREMES)}")
        fixed = tuple(
            (axis, float(arguments[f"{axis}_mm"]) / 1000)
            for axis in AXES
            if arguments.get(f"{axis}_mm") is not None
        )
        if extreme is not None and EXTREMES[extreme][0] in dict(fixed):
            raise ValueError(f"leave {EXTREMES[extreme][0]}_mm out for {extreme}")
        yaw = arguments.get("jaw_yaw_deg")
        return cls(
            look,
            fixed,
            extreme,
            float(arguments.get("tilt_deg") or 0.0),
            None if yaw is None else math.radians(float(yaw)) % math.tau,
        )

    def key(self, label: str) -> str:
        return json.dumps(
            [
                label,
                self.look,
                self.extreme,
                [(axis, round(value * 1000)) for axis, value in self.fixed],
                round(self.tilt, 1),
                None if self.yaw is None else round(math.degrees(self.yaw), 1),
            ]
        )


@dataclass(frozen=True)
class Solution:
    position: list[float]
    orientation: GraspOrientation | QuaternionOrientation
    joints: list[float]
    how: str
    milliseconds: float
    previews: int


def _down(position: list[float], tilt: float, yaw: float) -> GraspOrientation:
    if tilt:
        outward = math.atan2(position[1], position[0])
        lean = math.sin(math.radians(tilt))
        approach = [
            lean * math.cos(outward),
            lean * math.sin(outward),
            -math.cos(math.radians(tilt)),
        ]
    else:
        approach = [0.0, 0.0, -1.0]
    return GraspOrientation(
        approach=ApproachDirection(approach), jaw_yaw_radians=yaw % math.tau
    )


def _circular(a: float, b: float) -> float:
    return abs((a - b + math.pi) % math.tau - math.pi)


def _pick_yaw(projection: PoseProjection, preferred: float) -> float | None:
    """The reachable jaw yaw nearest the preferred one, None when no yaw works."""
    best: tuple[float, float] | None = None
    for span in projection.jaw_yaw_ranges or []:
        if not span.reachable:
            continue
        low, high = span.from_radians, span.to_radians
        if high - low > 2 * YAW_MARGIN:
            low, high = low + YAW_MARGIN, high - YAW_MARGIN
        if _circular(preferred, (low + high) / 2) <= (high - low) / 2:
            candidate = preferred
        else:
            candidate = min((low, high), key=lambda end: _circular(preferred, end))
        distance = _circular(preferred, candidate)
        if best is None or distance < best[0]:
            best = (distance, candidate)
    return None if best is None else best[1] % math.tau


def _within(projection: PoseProjection | None) -> bool:
    return (
        projection is not None
        and isinstance(projection.outcome, ProjectedPoseOutcome)
        and projection.outcome.within_tolerance
    )


class Reacher:
    """Solves reach goals for one station and moves the arm there under the lease."""

    def __init__(self, station: StationClient, lease: Lease | None, label: str) -> None:
        self._station = station
        self._lease = lease
        self._label = label
        self._previews = 0
        path = table_path()
        self._table: dict[str, dict] = (
            json.loads(path.read_text()) if path.is_file() else {}
        )
        self._warm: asyncio.Task | None = None
        self.last: Solution | None = None

    def prewarm(self) -> None:
        """Solve the overview goal in the background so its first reach is instant."""
        self._warm = asyncio.create_task(self.solve(Goal.parse(OVERVIEW)))

    async def _preview(
        self, poses: list[tuple[list[float], GraspOrientation | QuaternionOrientation]]
    ) -> list[PoseProjection | None]:
        if not poses:
            return []
        response = await self._station.arm(ARM).preview_poses(
            [
                PosePreviewCandidate(
                    id=str(uuid.uuid4()),
                    pose=PreviewPose(position=position, orientation=orientation),
                )
                for position, orientation in poses
            ]
        )
        self._previews += len(poses)
        return [
            result.answer.projection
            if isinstance(result.answer, PreviewProjected)
            else None
            for result in response.results
        ]

    def _orientation(
        self, goal: Goal, position: list[float], yaw: float, quaternion: list[float]
    ) -> GraspOrientation | QuaternionOrientation:
        if goal.look == "keep":
            return QuaternionOrientation(quaternion=quaternion)
        return _down(position, goal.tilt, yaw)

    async def _reachable(
        self,
        goal: Goal,
        positions: list[list[float]],
        yaw: float,
        quaternion: list[float],
    ) -> list[float | None]:
        """Per position, the jaw yaw that reaches it (any number for keep), or None."""
        projections = await self._preview(
            [
                (position, self._orientation(goal, position, yaw, quaternion))
                for position in positions
            ]
        )
        answers: list[float | None] = [
            yaw if _within(projection) else None for projection in projections
        ]
        if goal.look != "down" or goal.yaw is not None:
            return answers
        alternatives: dict[int, list[float]] = {}
        for i, projection in enumerate(projections):
            if answers[i] is not None or projection is None:
                continue
            outward = math.atan2(positions[i][1], positions[i][0])
            options = [_pick_yaw(projection, yaw)] + [
                outward + turn * math.pi / 2 for turn in (0, 2, 1, 3)
            ]
            tried = [yaw]
            for option in options:
                if option is None:
                    continue
                option %= math.tau
                if all(_circular(option, seen) > math.radians(1) for seen in tried):
                    tried.append(option)
            alternatives[i] = tried[1:]
        for attempt in range(5):
            retries = [
                (i, options[attempt])
                for i, options in alternatives.items()
                if answers[i] is None and attempt < len(options)
            ]
            if not retries:
                break
            second = await self._preview(
                [
                    (
                        positions[i],
                        self._orientation(goal, positions[i], other, quaternion),
                    )
                    for i, other in retries
                ]
            )
            for (i, other), projection in zip(retries, second, strict=True):
                if _within(projection):
                    answers[i] = other
        return answers

    async def _search(
        self, goal: Goal, current: list[float], yaw: float, quaternion: list[float]
    ) -> list[tuple[list[float], float]]:
        """Reachable (position, yaw) candidates, best first."""
        fixed = dict(goal.fixed)
        if goal.extreme is None:
            position = [fixed.get(axis, current[i]) for i, axis in enumerate(AXES)]
            [answer] = await self._reachable(goal, [position], yaw, quaternion)
            return [] if answer is None else [(position, answer)]
        axis, sign = EXTREMES[goal.extreme]
        index = AXES.index(axis)
        grids = [
            [fixed[other]]
            if other in fixed
            else [
                RANGES[other][0]
                + (RANGES[other][1] - RANGES[other][0]) * step / (GRID[other] - 1)
                for step in range(GRID[other])
            ]
            for other in AXES
            if other != axis
        ]
        low, high = RANGES[axis]
        spacing = (high - low) / (SAMPLES - 1)
        values = [low + spacing * step for step in range(SAMPLES)]
        if sign < 0:
            values.reverse()

        def place(column: tuple[float, ...], value: float) -> list[float]:
            others = iter(column)
            return [value if i == index else next(others) for i in range(3)]

        columns = list(itertools.product(*grids))
        points = [(column, value) for column in columns for value in values]
        answers = await self._reachable(
            goal, [place(column, value) for column, value in points], yaw, quaternion
        )
        best: dict[tuple[float, ...], tuple[float, float]] = {}
        for (column, value), answer in zip(points, answers, strict=True):
            if answer is not None:
                best[column] = (value, answer)
        ranked = sorted(best, key=lambda column: -sign * best[column][0])
        refined = ranked[:REFINED_COLUMNS]
        step = spacing
        for _ in range(REFINE_ROUNDS):
            trials = []
            for column in refined:
                value = best[column][0]
                limit = high if sign > 0 else low
                reach = min(step, abs(limit - value))
                trials += [
                    (column, value + sign * reach * k / (REFINE_SAMPLES + 1))
                    for k in range(1, REFINE_SAMPLES + 1)
                ]
            answers = await self._reachable(
                goal,
                [place(column, value) for column, value in trials],
                yaw,
                quaternion,
            )
            for (column, value), answer in zip(trials, answers, strict=True):
                if answer is not None and sign * value > sign * best[column][0]:
                    best[column] = (value, answer)
            step /= REFINE_SAMPLES + 1
        ranked = sorted(best, key=lambda column: -sign * best[column][0])
        if not ranked:
            return []
        top = sign * best[ranked[0]][0]

        def distance(column: tuple[float, ...]) -> float:
            point = place(column, best[column][0])
            return math.dist(point, [*CENTER, point[2]])

        near_top = [c for c in ranked if top - sign * best[c][0] <= TIE_METERS]
        rest = [c for c in ranked if c not in near_top]
        ordered = sorted(near_top, key=distance) + rest
        return [(place(c, best[c][0]), best[c][1]) for c in ordered]

    async def solve(self, goal: Goal) -> Solution | str:
        """The verified pose for a goal, or why there is none."""
        started = time.perf_counter()
        self._previews = 0
        tool = (await self._station.arm(ARM).state()).tool
        if tool is None:
            return "the arm has no tool pose, is it enabled?"
        current = list(tool.position)
        yaw = goal.yaw if goal.yaw is not None else tool.orientation.jaw_yaw_radians
        key = goal.key(self._label)
        cached = self._table.get(key) if goal.extreme is not None else None
        if cached is not None:
            orientation = self._orientation(
                goal, cached["position"], cached["yaw"], list(tool.quaternion)
            )
            [projection] = await self._preview([(cached["position"], orientation)])
            if _within(projection):
                return Solution(
                    cached["position"],
                    orientation,
                    projection.outcome.pose.joints,
                    "lookup table",
                    (time.perf_counter() - started) * 1000,
                    self._previews,
                )
        candidates = await self._search(goal, current, yaw, list(tool.quaternion))
        for position, chosen in candidates[:5]:
            orientation = self._orientation(
                goal, position, chosen, list(tool.quaternion)
            )
            [projection] = await self._preview([(position, orientation)])
            if not _within(projection):
                continue
            if goal.extreme is not None:
                self._table[key] = {"position": position, "yaw": chosen}
                path = table_path()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(self._table, indent=1))
            return Solution(
                position,
                orientation,
                projection.outcome.pose.joints,
                "search" if goal.extreme is not None else "preview",
                (time.perf_counter() - started) * 1000,
                self._previews,
            )
        return (
            "no reachable pose meets that goal; relax a coordinate or the orientation"
        )

    async def reach(self, arguments: dict) -> tuple[bool, dict]:
        """Solve and move; ok flag and the summary Gemini reads."""
        if self._warm is not None:
            await asyncio.gather(self._warm, return_exceptions=True)
            self._warm = None
        try:
            goal = Goal.parse(arguments)
        except (TypeError, ValueError) as error:
            return False, {"status": "invalid", "reason": str(error)}
        self.last = None
        solution = await self.solve(goal)
        if isinstance(solution, str):
            return False, {"status": "unreachable", "reason": solution}
        self.last = solution
        summary = {
            "solved_by": solution.how,
            "solve_ms": round(solution.milliseconds),
            "previews": solution.previews,
            "target_mm": [round(value * 1000) for value in solution.position],
        }
        if isinstance(solution.orientation, GraspOrientation):
            summary["jaw_yaw_deg"] = round(
                math.degrees(solution.orientation.jaw_yaw_radians)
            )
        if goal.extreme is not None:
            summary["note"] = (
                f"this is the {goal.extreme.replace('_', ' ')} pose the arm reaches for "
                "this goal, searched over the workspace; do not re-verify it"
            )
        if self._lease is None:
            return True, {"status": "solved", **summary}
        result = await self._lease.arm(ARM).move_to_pose(
            solution.position, solution.orientation
        )
        tool = (await self._station.arm(ARM).state()).tool
        summary["status"] = str(result.outcome)
        if result.detail:
            summary["detail"] = result.detail
        if tool is not None:
            summary["achieved"] = {
                "position_mm": [value * 1000 for value in tool.position]
            }
        return result.completed, summary
