"""RUA connection: station client, lease, camera frames, pose previews, arm motion and homing."""

import math
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ArmMode,
    GraspOrientation,
    PosePreviewCandidate,
    PosePreviewCandidateResult,
    PreviewPose,
    PreviewProjected,
    PreviewRefused,
    ProjectedPoseOutcome,
    QuaternionOrientation,
)
from hebbian_rua.client.station_client import Lease, LeasedArm, WorldPositionMeters
from hebbian_rua.client.station_types import LeaseHeldElsewhere

from hackathon.agent import Context
from hackathon.rehearse import ARM, station_client, wait_for_station

CAMERA = "sim_top"
WRIST_ROLL = 4
SPEED = 1.5
RETREAT_LIFT = 0.06
MAX_RETREAT_Z = 0.14


@dataclass(frozen=True)
class PoseCheck:
    """Result of previewing one candidate pose through RUA."""

    error: float
    wrist_roll: float


def _error(answer: PosePreviewCandidateResult) -> float:
    """Meters the arm would end from the previewed pose; inf when refused."""
    if not isinstance(answer.answer, PreviewProjected):
        return math.inf
    outcome = answer.answer.projection.outcome
    if not isinstance(outcome, ProjectedPoseOutcome):
        return math.inf
    return 0.0 if outcome.within_tolerance else outcome.pose.position_error_meters


def _wrist_roll(answer: PosePreviewCandidateResult) -> float:
    """Radians the previewed pose turns the wrist roll; inf when refused."""
    if _error(answer) == math.inf:
        return math.inf
    return abs(answer.answer.projection.outcome.pose.joints[WRIST_ROLL])


class RuaConnection:
    """Thin RUA boundary: camera snapshots, pose previews, arm/gripper commands and homing."""

    def __init__(
        self,
        station: StationClient,
        lease: Lease,
        arm: str = ARM,
        camera: str = CAMERA,
        speed: float = SPEED,
    ) -> None:
        self.station = station
        self.lease = lease
        self.arm_name = arm
        self.camera = camera
        self.speed = speed
        self._arm = station.arm(arm)
        self._hand: LeasedArm = lease.arm(arm)
        self._home: list[float] | None = None

    @classmethod
    def from_context(
        cls,
        context: Context,
        arm: str = ARM,
        camera: str = CAMERA,
        speed: float = SPEED,
    ) -> "RuaConnection":
        """Wrap the connected station and held lease provided by `hk solve`."""
        return cls(
            context.station,
            context.lease,
            arm=arm,
            camera=camera,
            speed=speed,
        )

    @classmethod
    @asynccontextmanager
    async def connect(
        cls,
        holder: str = "blocks_ducanh",
        arm: str = ARM,
        camera: str = CAMERA,
        speed: float = SPEED,
        timeout_seconds: float = 60.0,
    ) -> AsyncIterator["RuaConnection"]:
        """Connect directly to a running RUA station, hold the lease, and enable the arm."""
        async with AsyncExitStack() as stack:
            station = await stack.enter_async_context(station_client())
            await wait_for_station(station, timeout_seconds)
            held = (await station.state()).lease
            try:
                lease = await stack.enter_async_context(
                    station.holding_lease(
                        holder,
                        take=held is not None and held.expires_in_seconds <= 0,
                        required_cameras=[camera],
                    )
                )
            except LeaseHeldElsewhere as error:
                raise RuntimeError(
                    f"{error}, wait for it to finish or stop it"
                ) from error
            arm_client = station.arm(arm)
            if (await arm_client.state()).mode != ArmMode.holding:
                enabled = await arm_client.enable()
                if not enabled.completed:
                    raise RuntimeError(f"could not enable the arm: {enabled.detail}")
            connection = cls(station, lease, arm=arm, camera=camera, speed=speed)
            await connection.record_home()
            yield connection

    async def camera_jpeg(self, camera: str | None = None) -> bytes:
        """Capture one JPEG frame from the station camera."""
        frame = await self.station.camera_jpeg(camera or self.camera)
        return frame.jpeg

    async def measured_joints(self) -> list[float]:
        """Current measured joint positions of the arm."""
        return list((await self._arm.state()).measured_joints)

    async def record_home(self) -> list[float]:
        """Save the arm's current joints as the home pose to return to between moves."""
        self._home = await self.measured_joints()
        return list(self._home)

    async def gripper_opening(self) -> float:
        """Current measured gripper opening (0.0 when unavailable)."""
        return (await self._arm.state()).gripper_opening or 0.0

    async def set_gripper(self, opening: float) -> None:
        """Command the gripper opening."""
        await self._hand.set_gripper(opening)

    async def preview_poses(
        self, poses: Sequence[tuple[list[float], GraspOrientation]]
    ) -> list[PoseCheck]:
        """Ask RUA to project candidate poses and return each pose's error and wrist roll."""
        candidates = [
            PosePreviewCandidate(
                id=str(uuid.uuid4()),
                pose=PreviewPose(position=position, orientation=orientation),
            )
            for position, orientation in poses
        ]
        answers = (await self._arm.preview_poses(candidates)).results
        return [PoseCheck(_error(answer), _wrist_roll(answer)) for answer in answers]

    async def move_to_pose(
        self, position: list[float], orientation: GraspOrientation, step: str
    ) -> None:
        """Move the tool to `position` and `orientation`, raising on incomplete moves."""
        moved = await self._hand.move_to_pose(
            position, orientation, max_joint_speed=self.speed
        )
        if not moved.completed:
            raise RuntimeError(f"{step}: {moved.outcome.value} {moved.detail or ''}")

    async def _ensure_holding(self) -> None:
        """Re-enable the arm if it tripped so recovery moves are accepted."""
        state = await self._arm.state()
        if state.mode == ArmMode.holding:
            return
        # ponytail: fine in sim; on the real SO-101 disable drops torque, so check
        # the arm rests on something before relying on this recovery there.
        await self._arm.disable()
        enabled = await self._arm.enable()
        if not enabled.completed:
            raise RuntimeError(f"re-enabling arm failed: {enabled.detail}")

    async def _lift_clear(self) -> None:
        """Lift the tool vertically off the table before homing so it doesn't drag objects."""
        tool = (await self._arm.state()).tool
        if tool is None or len(tool.position) != 3:
            return
        x, y, z = tool.position
        target = [x, y, min(z + RETREAT_LIFT, MAX_RETREAT_Z)]
        if target[2] <= z + 0.005:
            return
        preview = await self._arm.preview_pose(WorldPositionMeters(target))
        if isinstance(preview, PreviewRefused) or not isinstance(
            preview.outcome, ProjectedPoseOutcome
        ):
            return
        orientation = QuaternionOrientation(quaternion=preview.outcome.pose.quaternion)
        await self._hand.move_to_pose(
            WorldPositionMeters(target), orientation, max_joint_speed=self.speed
        )

    async def recover_and_go_home(
        self, open_gripper: float, home: list[float] | None = None
    ) -> None:
        """After a failed motion: clear any fault, open jaws, lift vertically, then go home."""
        await self._ensure_holding()
        await self.set_gripper(open_gripper)
        await self._lift_clear()
        await self.go_home(home)

    async def go_home(self, home: list[float] | None = None) -> None:
        """Close the jaws and return to `home`, re-enabling the arm if needed."""
        target = self._home if home is None else home
        if target is None:
            raise RuntimeError("home pose not recorded; call record_home() first")
        await self.set_gripper(0.0)
        moved = await self._hand.move_to_joints(target, max_joint_speed=self.speed)
        if moved.completed:
            return
        print(f"  going home failed ({moved.detail}), re-enabling the arm")
        await self._ensure_holding()
        await self._lift_clear()
        moved = await self._hand.move_to_joints(target, max_joint_speed=self.speed)
        if not moved.completed:
            raise RuntimeError(f"going home failed: {moved.detail}")
