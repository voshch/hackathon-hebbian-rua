"""Goal poses Gemini hands to us: RUA's batched IK previews search the free coordinates, a lookup table keeps the answers."""

import asyncio
import dataclasses
import itertools
import json
import re
import math
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    PoseDescription,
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

RANGES = {"x": (0.03, 0.42), "y": (-0.30, 0.30), "z": (0.05, 0.60)}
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
        "them outward from the base, up points them at the ceiling, out points them "
        "horizontally away from the base, keep holds the current orientation. Omit "
        "jaw_yaw_deg to let the solver pick a reachable yaw near the current one. "
        "floor_mm is the lowest tool height the search may use. Positions name the "
        "center of the jaw gap, so 'directly above' puts the gap over the spot; "
        "point tip aims the fixed jaw tip instead. "
        'Example: as high as possible looking straight down is {"look": "down", '
        '"extreme": "highest"}; straight down 50 mm above (250, 0) is {"look": '
        '"down", "x_mm": 250, "y_mm": 0, "z_mm": 50}.'
    ),
    parameters_schema={
        "type": "object",
        "properties": {
            "look": {"type": "string", "enum": ["down", "up", "out", "keep"]},
            "extreme": {"type": "string", "enum": list(EXTREMES)},
            "x_mm": {"type": "number"},
            "y_mm": {"type": "number"},
            "z_mm": {"type": "number"},
            "tilt_deg": {"type": "number"},
            "jaw_yaw_deg": {"type": "number"},
            "floor_mm": {"type": "number"},
            "point": {"type": "string", "enum": ["gap", "tip"]},
        },
        "required": ["look"],
        "additionalProperties": False,
    },
)


def table_path() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "hackathon" / "reach-3.json"


def forget(keys: list[str] | None = None, label: str | None = None) -> list[str]:
    """Drop lookup table entries by key, or every entry of one arm label."""
    path = table_path()
    table = json.loads(path.read_text()) if path.is_file() else {}
    doomed = [
        key
        for key in table
        if (keys is not None and key in keys)
        or (label is not None and json.loads(key)[0] == label)
    ]
    for key in doomed:
        del table[key]
    if doomed:
        path.write_text(json.dumps(table, indent=1))
    return doomed


@dataclass(frozen=True)
class Goal:
    look: str
    fixed: tuple[tuple[str, float], ...]
    extreme: str | None = None
    tilt: float = 0.0
    yaw: float | None = None
    floor: float | None = None
    point: str = "gap"
    azimuth: float | None = None

    @classmethod
    def parse(cls, arguments: dict) -> "Goal":
        unknown = set(arguments) - set(SPEC.parameters_schema["properties"])
        if unknown:
            raise ValueError(f"unknown arguments {sorted(unknown)}")
        look = arguments.get("look", "down")
        if look not in ("down", "up", "out", "keep"):
            raise ValueError("look is down, up, out or keep")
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
        point = arguments.get("point", "gap")
        if point not in ("gap", "tip"):
            raise ValueError("point is gap or tip")
        return cls(
            look,
            fixed,
            extreme,
            float(arguments.get("tilt_deg") or 0.0),
            None if yaw is None else math.radians(float(yaw)) % math.tau,
            None
            if arguments.get("floor_mm") is None
            else float(arguments["floor_mm"]) / 1000,
            point,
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
                None if self.floor is None else round(self.floor * 1000),
                self.point,
                None
                if self.azimuth is None
                else round(math.degrees(self.azimuth) / 2) * 2,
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
    aimed_mm: float = 0.0


def gap_offset(opening: float | None) -> float:
    """Meters from the fixed jaw tip to the jaw gap center along the tool x axis."""
    from hackathon.skills import _center_mm

    return _center_mm(opening or 0.0) / 1000


def axis_x(quaternion: list[float]) -> list[float]:
    x, y, z, w = quaternion
    return [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)]


def axis_z(quaternion: list[float]) -> list[float]:
    x, y, z, w = quaternion
    return [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]


def _plane(goal: Goal, tool: PoseDescription, joints: list[float]) -> Solution | None:
    """Height extreme with pan and roll held, solved on the SO-101 model in joint space."""
    from hackathon.skills import _Kinematics

    kinematics = _Kinematics(joints, list(tool.position), list(tool.quaternion))
    margin = math.radians(3)
    limits = [(low + margin, high - margin) for low, high in kinematics.limits()]
    pan, roll = joints[0], joints[4]
    azimuth = math.atan2(tool.position[1], tool.position[0])
    target = {
        "down": (0.0, 0.0, -1.0),
        "up": (0.0, 0.0, 1.0),
        "out": (math.cos(azimuth), math.sin(azimuth), 0.0),
    }.get(goal.look)

    def alignment(total: float) -> float:
        _, quaternion = kinematics.pose([pan, 0.0, 0.0, total, roll])
        return sum(a * b for a, b in zip(axis_z(quaternion), target, strict=True))

    if target is None:
        total = joints[1] + joints[2] + joints[3]
    else:
        coarse = max(
            (math.radians(degree) for degree in range(-360, 360)), key=alignment
        )
        total = max(
            (coarse + math.radians(step / 10) for step in range(-10, 11)),
            key=alignment,
        )
    floor = goal.floor if goal.floor is not None else RANGES["z"][0]
    sign = 1.0 if goal.extreme == "highest" else -1.0

    def best(
        lifts: list[float], elbows: list[float]
    ) -> tuple[float, list[float]] | None:
        found = None
        for lift in lifts:
            for elbow in elbows:
                for turn in (-math.tau, 0.0, math.tau):
                    flex = total + turn - lift - elbow
                    candidate = [pan, lift, elbow, flex, roll]
                    if not all(
                        low <= value <= high
                        for value, (low, high) in zip(
                            candidate[1:4], limits[1:4], strict=True
                        )
                    ):
                        continue
                    height = kinematics.pose(candidate)[0][2]
                    if height < floor or kinematics.lowest_body(candidate) < 0.02:
                        continue
                    if found is not None and sign * height <= sign * found[0]:
                        continue
                    path = [
                        [
                            a + part * (b - a)
                            for a, b in zip(joints, candidate, strict=True)
                        ]
                        for part in (0.25, 0.5, 0.75, 1.0)
                    ]
                    if any(kinematics.collides(point) for point in path):
                        continue
                    found = (height, candidate)
        return found

    def span(index: int, count: int) -> list[float]:
        low, high = limits[index]
        return [low + (high - low) * step / (count - 1) for step in range(count)]

    found = best(span(1, 61), span(2, 61))
    if found is None:
        return None
    step = (limits[1][1] - limits[1][0]) / 60
    for _ in range(2):
        _, around = found
        lifts = [around[1] + step * k / 4 for k in range(-4, 5)]
        elbows = [around[2] + step * k / 4 for k in range(-4, 5)]
        found = best(lifts, elbows) or found
        step /= 4
    _, chosen = found
    position, quaternion = kinematics.pose(chosen)
    return Solution(
        position, QuaternionOrientation(quaternion=quaternion), chosen, "plane", 0.0, 0
    )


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


def _span(goal: "Goal", axis: str) -> tuple[float, float]:
    low, high = RANGES[axis]
    if axis == "z" and goal.floor is not None:
        low = goal.floor
    return low, high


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


NEAR_MM, NEAR_DEG = 5.0, 5.0


def _within(projection: PoseProjection | None) -> bool:
    if projection is None or not isinstance(projection.outcome, ProjectedPoseOutcome):
        return False
    if projection.outcome.within_tolerance:
        return True
    near = re.search(
        r"([\d.]+) mm and ([\d.]+) degrees from the target", projection.outcome.reason or ""
    )
    return near is not None and float(near[1]) <= NEAR_MM and float(near[2]) <= NEAR_DEG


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
        self.last_key: str | None = None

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
        if goal.look == "up":
            return GraspOrientation(
                approach=ApproachDirection([0.0, 0.0, 1.0]),
                jaw_yaw_radians=yaw % math.tau,
            )
        if goal.look == "out":
            outward = math.atan2(position[1], position[0])
            return GraspOrientation(
                approach=ApproachDirection([math.cos(outward), math.sin(outward), 0.0]),
                jaw_yaw_radians=yaw % math.tau,
            )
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
        if goal.look == "keep" or goal.yaw is not None:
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
        if axis == "z" and goal.azimuth is not None:
            low_x, high_x = RANGES["x"]
            radii = [low_x + (high_x - low_x) * step / 13 for step in range(14)]
            grids = [
                [radius * math.cos(goal.azimuth) for radius in radii],
                [radius * math.sin(goal.azimuth) for radius in radii],
            ]
            in_plane = True
        else:
            in_plane = False
        grids = (
            grids
            if in_plane
            else [
                [fixed[other]]
                if other in fixed
                else [
                    _span(goal, other)[0]
                    + (_span(goal, other)[1] - _span(goal, other)[0])
                    * step
                    / (GRID[other] - 1)
                    for step in range(GRID[other])
                ]
                for other in AXES
                if other != axis
            ]
        )
        low, high = _span(goal, axis)
        spacing = (high - low) / (SAMPLES - 1)
        values = [low + spacing * step for step in range(SAMPLES)]
        if sign < 0:
            values.reverse()

        def place(column: tuple[float, ...], value: float) -> list[float]:
            others = iter(column)
            return [value if i == index else next(others) for i in range(3)]

        columns = (
            list(zip(*grids, strict=True))
            if in_plane
            else list(itertools.product(*grids))
        )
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

    async def _aim(
        self,
        position: list[float],
        orientation: GraspOrientation | QuaternionOrientation,
        projection: PoseProjection,
        offset: float,
    ) -> tuple[list[float], PoseProjection] | None:
        """The tool point that puts the jaw gap center at position, verified."""
        if not offset:
            return position, projection
        axis = axis_x(projection.outcome.pose.quaternion)
        shifted = [p - offset * a for p, a in zip(position, axis, strict=True)]
        [moved] = await self._preview([(shifted, orientation)])
        return (shifted, moved) if _within(moved) else None

    async def solve(
        self,
        goal: Goal,
        tool: PoseDescription | None = None,
        opening: float | None = None,
        joints: list[float] | None = None,
    ) -> Solution | str:
        """The verified pose for a goal from the tool pose now, or a given one, or why there is none."""
        started = time.perf_counter()
        self._previews = 0
        if tool is None:
            state = await self._station.arm(ARM).state()
            tool = state.tool
            opening = state.gripper_opening if opening is None else opening
            joints = list(state.commanded_joints or state.measured_joints)
        if tool is None:
            return "the arm has no tool pose, is it enabled?"
        current = list(tool.position)
        yaw = goal.yaw if goal.yaw is not None else tool.orientation.jaw_yaw_radians
        fixed_axes = dict(goal.fixed)
        if (
            goal.extreme in ("highest", "lowest")
            and "x" not in fixed_axes
            and "y" not in fixed_axes
        ):
            if joints is not None and goal.yaw is None and not goal.tilt:
                planed = await asyncio.to_thread(_plane, goal, tool, joints)
                if planed is not None:
                    return dataclasses.replace(
                        planed, milliseconds=(time.perf_counter() - started) * 1000
                    )
            goal = dataclasses.replace(
                goal, azimuth=math.atan2(tool.position[1], tool.position[0])
            )
        offset = gap_offset(opening) if goal.point == "gap" else 0.0
        key = goal.key(self._label)
        if offset:
            key = json.dumps([*json.loads(key), round(opening or 0.0, 1)])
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
                    offset * 1000,
                )
        candidates = await self._search(goal, current, yaw, list(tool.quaternion))
        fixed = dict(goal.fixed)
        if not candidates and goal.extreme is None and "z" not in fixed:
            low, high = _span(goal, "z")
            x, y = fixed.get("x", current[0]), fixed.get("y", current[1])
            column = [
                [x, y, low + (high - low) * step / (2 * SAMPLES)]
                for step in range(2 * SAMPLES + 1)
            ]
            answers = await self._reachable(goal, column, yaw, list(tool.quaternion))
            candidates = [
                (point, answer)
                for point, answer in sorted(
                    zip(column, answers, strict=True),
                    key=lambda pair: abs(pair[0][2] - current[2]),
                )
                if answer is not None
            ]
            if not candidates and goal.look != "keep" and not fixed:
                return await self.solve(
                    Goal(goal.look, (), "highest", goal.tilt, goal.yaw, goal.floor)
                )
        tried = [
            (
                position,
                chosen,
                self._orientation(goal, position, chosen, list(tool.quaternion)),
            )
            for position, chosen in candidates[:5]
        ]
        projections = await self._preview(
            [(position, orientation) for position, _, orientation in tried]
        )
        for (position, chosen, orientation), projection in zip(
            tried, projections, strict=True
        ):
            if not _within(projection):
                continue
            aimed = await self._aim(position, orientation, projection, offset)
            if aimed is None:
                continue
            position, projection = aimed
            if goal.extreme is not None:
                path = table_path()
                if path.is_file():
                    self._table = {**json.loads(path.read_text()), **self._table}
                self._table[key] = {"position": position, "yaw": chosen}
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(self._table, indent=1))
            return Solution(
                position,
                orientation,
                projection.outcome.pose.joints,
                "search" if goal.extreme is not None else "preview",
                (time.perf_counter() - started) * 1000,
                self._previews,
                offset * 1000,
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
        self.last_key = None
        solution = await self.solve(goal)
        if isinstance(solution, str):
            return False, {"status": "unreachable", "reason": solution}
        self.last = solution
        self.last_key = goal.key(self._label) if goal.extreme is not None else None
        summary = {
            "solved_by": solution.how,
            "solve_ms": round(solution.milliseconds),
            "previews": solution.previews,
            "target_mm": [round(value * 1000) for value in solution.position],
        }
        if solution.aimed_mm:
            summary["aimed"] = (
                f"aiming the jaw gap, {abs(solution.aimed_mm):.0f} mm from the tip"
            )
        if isinstance(solution.orientation, GraspOrientation):
            summary["jaw_yaw_deg"] = round(
                math.degrees(solution.orientation.jaw_yaw_radians)
            )
        if solution.how == "plane":
            summary["note"] = (
                f"this is the {goal.extreme.replace('_', ' ')} pose in the arm's current "
                "plane, base pan held; do not re-verify it"
            )
        elif goal.extreme is not None:
            summary["note"] = (
                f"this is the {goal.extreme.replace('_', ' ')} pose the arm reaches for "
                "this goal, searched over the workspace; do not re-verify it"
            )
        if self._lease is None:
            return True, {"status": "solved", **summary}
        if solution.how == "plane":
            result = await self._lease.arm(ARM).move_to_joints(solution.joints)
        else:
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
