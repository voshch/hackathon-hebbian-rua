"""Step-one checks against a running station: rehome, joint move, pose move, cameras."""

import asyncio
import os
from pathlib import Path

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ArmMode,
    PreviewRefused,
    ProjectedPoseOutcome,
    QuaternionOrientation,
)
from hebbian_rua.client.station_client import (
    JointSpeedRadiansPerSecond,
    WorldPositionMeters,
)
from hebbian_rua.client.station_types import DEFAULT_SERVER

ARM = "arm"
SPEED = JointSpeedRadiansPerSecond(1.0)
JOINT_TARGET = (0.3, -1.0, 1.0, 0.8, 0.0)


def station_client() -> StationClient:
    """Client for $HEBBIAN_STATION_URL, else the running stack, else the defaults."""
    from hackathon.service import ready_info

    info = ready_info() or {}
    url = os.environ.get("HEBBIAN_STATION_URL") or str(
        info.get("station", DEFAULT_SERVER)
    )
    media = info.get("media")
    if media is None:
        return StationClient(url)
    return StationClient(url, media_server=str(media))


READY_MODES = {ArmMode.disabled, ArmMode.holding, ArmMode.moving}


async def wait_for_station(station: StationClient, timeout_seconds: float) -> None:
    """Wait until the station answers and the arm reports feedback."""
    status = "the station did not answer"
    try:
        async with asyncio.timeout(timeout_seconds):
            while True:
                try:
                    await station.connect()
                    arm = await station.arm(ARM).state()
                except OSError:
                    await asyncio.sleep(0.5)
                    continue
                if arm.mode in READY_MODES:
                    return
                status = f"{arm.mode}: {arm.fault or arm.active_trip}"
                await asyncio.sleep(0.5)
    except TimeoutError:
        raise TimeoutError(
            f"arm {ARM} not ready after {timeout_seconds} s ({status})"
        ) from None


async def hello(
    target: tuple[float, float, float], snapshot_directory: Path | None
) -> None:
    async with station_client() as station:
        await wait_for_station(station, 60.0)
        arm = station.arm(ARM)
        async with station.holding_lease("hk hello") as lease:
            moving = lease.arm(ARM)
            if (await arm.state()).mode != ArmMode.holding:
                enabled = await arm.enable()
                if not enabled.completed:
                    raise SystemExit(f"enable failed: {enabled}")
            print("enabled", (await arm.state()).tool)
            joints = await moving.move_to_joints(
                list(JOINT_TARGET), max_joint_speed=SPEED
            )
            print("joints", joints.outcome, joints.detail)
            preview = await arm.preview_pose(WorldPositionMeters(list(target)))
            if isinstance(preview, PreviewRefused):
                raise SystemExit(f"preview refused: {preview.reason}: {preview.detail}")
            if not isinstance(preview.outcome, ProjectedPoseOutcome):
                raise SystemExit(f"preview unavailable: {preview.outcome}")
            orientation = QuaternionOrientation(
                quaternion=preview.outcome.pose.quaternion
            )
            moved = await moving.move_to_pose(
                WorldPositionMeters(list(target)), orientation, max_joint_speed=SPEED
            )
            print("pose", moved.outcome, moved.detail, (await arm.state()).tool)
            print("gripper", (await moving.set_gripper(1.0)).outcome)
            rehomed = await moving.rehome()
            print("rehome", rehomed.outcome, rehomed.detail)
            results = {"joints": joints, "pose": moved, "rehome": rehomed}
            if snapshot_directory is not None:
                await save_snapshots(station, snapshot_directory)
        failed = [name for name, result in results.items() if not result.completed]
        if failed:
            raise SystemExit(f"did not complete: {', '.join(failed)}")


async def save_snapshots(station: StationClient, directory: Path) -> list[Path]:
    await asyncio.to_thread(directory.mkdir, parents=True, exist_ok=True)
    saved = []
    for name in await station.camera_names():
        frame = await station.camera_jpeg(name)
        path = directory / f"{name}.jpg"
        await asyncio.to_thread(path.write_bytes, frame.jpeg)
        saved.append(path)
        print("snapshot", path)
    return saved


async def snapshot(directory: Path) -> None:
    async with station_client() as station:
        await wait_for_station(station, 60.0)
        if not await save_snapshots(station, directory):
            raise SystemExit("no camera is available")
