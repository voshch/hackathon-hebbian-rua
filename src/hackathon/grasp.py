"""SO-101 grasp geometry and scripted pick and place through the RUA lease API."""

import math
from dataclasses import dataclass

from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    NamedApproach,
    PoseProjection,
    ProjectedPoseOutcome,
)
from hebbian_rua.client.station_client import LeasedArm, StationClient

from hackathon.rehearse import ARM

ABOVE_METERS = 0.07
JAW_CENTER_METERS = 0.021
SPEED = 0.8
OPEN = 0.4
CLOSED = 0.0
HOLDING_OPENING = 0.03
YAWS = (90.0, -90.0, 0.0, 180.0)
TILTS = (0.0, 15.0)


@dataclass(frozen=True)
class Grasp:
    """Tool point and orientation that put the jaw center over a table point."""

    x: float
    y: float
    orientation: GraspOrientation

    @classmethod
    def centered_on(cls, x: float, y: float, yaw: float, tilt: float) -> "Grasp":
        """Jaws pointing down, tilted by tilt degrees away from the robot base."""
        if tilt:
            outward = math.atan2(y, x)
            lean = math.sin(math.radians(tilt))
            approach = ApproachDirection(
                [
                    lean * math.cos(outward),
                    lean * math.sin(outward),
                    -math.cos(math.radians(tilt)),
                ]
            )
        else:
            approach = NamedApproach.down
        return cls(
            x + JAW_CENTER_METERS * math.cos(math.radians(yaw)),
            y + JAW_CENTER_METERS * math.sin(math.radians(yaw)),
            GraspOrientation(approach=approach, jaw_yaw_radians=math.radians(yaw)),
        )


class Motion:
    def __init__(self, station: StationClient, arm: LeasedArm) -> None:
        self._station = station
        self._arm = arm

    async def _reachable(self, grasp: Grasp, low: float) -> bool:
        for z in (ABOVE_METERS, low):
            projection = await self._station.arm(ARM).preview_pose(
                [grasp.x, grasp.y, z], grasp.orientation
            )
            if not (
                isinstance(projection, PoseProjection)
                and isinstance(projection.outcome, ProjectedPoseOutcome)
                and projection.outcome.within_tolerance
            ):
                return False
        return True

    async def _grasp(self, x: float, y: float, low: float) -> Grasp:
        for tilt in TILTS:
            for yaw in YAWS:
                grasp = Grasp.centered_on(x, y, yaw, tilt)
                if await self._reachable(grasp, low):
                    return grasp
        raise RuntimeError(f"no reachable grasp at ({x:.3f}, {y:.3f})")

    async def _moves(self, grasp: Grasp, heights: tuple[float, ...]) -> str:
        for z in heights:
            result = await self._arm.move_to_pose(
                [grasp.x, grasp.y, z], grasp.orientation, max_joint_speed=SPEED
            )
            if not result.completed:
                return f"move to z={z:.3f}: {result.outcome} {result.detail}"
        return ""

    async def _abort(self, failure: str) -> tuple[bool, str]:
        await self._arm.set_gripper(OPEN)
        await self._arm.rehome()
        return False, failure

    async def clear(self) -> str:
        """Return to the rest pose, out of the top camera's view of the table."""
        result = await self._arm.rehome()
        return "" if result.completed else f"rehome: {result.outcome} {result.detail}"

    async def pick(self, x: float, y: float, height: float) -> tuple[bool, str]:
        """Grip the object at (x, y) with the tool point at height, lift. True when holding."""
        grasp = await self._grasp(x, y, height)
        await self._arm.set_gripper(OPEN)
        if failure := await self._moves(grasp, (ABOVE_METERS, height)):
            return await self._abort(failure)
        await self._arm.set_gripper(CLOSED)
        opening = (await self._station.arm(ARM).state()).gripper_opening or 0.0
        if opening < HOLDING_OPENING:
            return await self._abort("the jaws closed on nothing")
        if failure := await self._moves(grasp, (ABOVE_METERS,)):
            return await self._abort(failure)
        return (
            True,
            f"holding at yaw {math.degrees(grasp.orientation.jaw_yaw_radians):.0f}",
        )

    async def place(self, x: float, y: float, height: float) -> str:
        """Carry the held object over (x, y), lower the tool point to height, release, lift."""
        grasp = await self._grasp(x, y, height)
        failure = await self._moves(grasp, (ABOVE_METERS, height))
        await self._arm.set_gripper(OPEN)
        failure = failure or await self._moves(grasp, (ABOVE_METERS,))
        return (
            failure
            or f"released at yaw {math.degrees(grasp.orientation.jaw_yaw_radians):.0f}"
        )
