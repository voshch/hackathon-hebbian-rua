import asyncio
import math
import socket
import threading
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pytest
from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ArmMode,
    GraspOrientation,
    NamedApproach,
    PreviewRefused,
    ProjectedPoseOutcome,
    QuaternionOrientation,
)
from hebbian_rua.client.station_client import (
    JointSpeedRadiansPerSecond,
    WorldPositionMeters,
)

from hackathon.agents.blocks_ducanh.act import OPEN, jaw_direction
from hackathon.rehearse import wait_for_station
from hackathon.sim.scene import TOOL_SITE
from hackathon.sim.simulator import ARM, Simulator, serve
from hackathon.stack import short_work_directory, station

SPEED = JointSpeedRadiansPerSecond(1.0)
JPEG_MAGIC = b"\xff\xd8"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@dataclass
class Stack:
    url: str
    media_url: str
    simulator: Simulator


@pytest.fixture(scope="module")
def stack() -> Iterator[Stack]:
    work = short_work_directory()
    http_port, media_port = free_port(), free_port()
    simulator = Simulator()
    with station(work, http_port=http_port, media_port=media_port):
        thread = threading.Thread(target=serve, args=(work, simulator), daemon=True)
        thread.start()
        yield Stack(
            f"http://127.0.0.1:{http_port}",
            f"http://127.0.0.1:{media_port}",
            simulator,
        )
    thread.join(timeout=10)


async def connected_client(stack: Stack) -> StationClient:
    client = StationClient(stack.url, media_server=stack.media_url)
    await wait_for_station(client, 60.0)
    return client


def test_enable_joint_pose_gripper_rehome(stack: Stack) -> None:
    async def scenario() -> None:
        client = await connected_client(stack)
        try:
            arm = client.arm(ARM)
            async with client.holding_lease("round trip") as lease:
                moving = lease.arm(ARM)
                assert (await arm.enable()).completed
                joints = [0.3, -1.0, 1.0, 0.8, 0.0]
                moved = await moving.move_to_joints(joints, max_joint_speed=SPEED)
                assert moved.completed, moved.detail
                measured = (await arm.state()).measured_joints
                assert measured == pytest.approx(joints, abs=0.01)

                target = [0.22, 0.0, 0.10]
                preview = await arm.preview_pose(WorldPositionMeters(target))
                assert not isinstance(preview, PreviewRefused)
                assert isinstance(preview.outcome, ProjectedPoseOutcome)
                orientation = QuaternionOrientation(
                    quaternion=preview.outcome.pose.quaternion
                )
                posed = await moving.move_to_pose(
                    WorldPositionMeters(target), orientation, max_joint_speed=SPEED
                )
                assert posed.completed, posed.detail
                reported = np.array((await arm.state()).tool.position)
                with stack.simulator.lock:
                    simulated = stack.simulator.data.site(TOOL_SITE).xpos.copy()
                assert reported == pytest.approx(target, abs=0.005)
                assert simulated == pytest.approx(reported, abs=0.002)

                assert (await moving.set_gripper(1.0)).completed
                rehomed = await moving.rehome()
                assert rehomed.completed, rehomed.detail
        finally:
            await client.close()

    asyncio.run(scenario())


def test_jaw_direction_points_from_the_tool_to_the_moving_jaw(stack: Stack) -> None:
    async def scenario() -> None:
        client = await connected_client(stack)
        try:
            arm = client.arm(ARM)
            async with client.holding_lease("jaw direction") as lease:
                moving = lease.arm(ARM)
                if (await arm.state()).mode != ArmMode.holding:
                    assert (await arm.enable()).completed
                assert (await moving.set_gripper(OPEN)).completed
                for yaw in (0.0, 90.0):
                    orientation = GraspOrientation(
                        approach=NamedApproach.down, jaw_yaw_radians=math.radians(yaw)
                    )
                    moved = await moving.move_to_pose(
                        [0.22, 0.0, 0.08], orientation, max_joint_speed=SPEED
                    )
                    assert moved.completed, moved.detail
                    with stack.simulator.lock:
                        data = stack.simulator.data
                        offset = (
                            data.geom("moving_jaw_sph_tip1").xpos
                            - data.site(TOOL_SITE).xpos
                        )
                    horizontal = offset[:2] / np.linalg.norm(offset[:2])
                    assert horizontal == pytest.approx(
                        jaw_direction(orientation)[:2], abs=0.05
                    )
                assert (await moving.rehome()).completed
        finally:
            await client.close()

    asyncio.run(scenario())


def test_simulated_cameras_reach_the_station(stack: Stack) -> None:
    async def scenario() -> None:
        client = await connected_client(stack)
        try:
            names = await client.camera_names()
            assert {"sim_top", "sim_wrist"} <= set(names)
            for name in ("sim_top", "sim_wrist"):
                frame = await client.camera_jpeg(name)
                assert frame.jpeg.startswith(JPEG_MAGIC)
        finally:
            await client.close()

    asyncio.run(scenario())
