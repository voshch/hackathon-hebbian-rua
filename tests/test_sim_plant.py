import json
import math
import socket
import threading
from pathlib import Path

import pytest

from hackathon.sim.plant import PROTOCOL_VERSION, SimStep
from hackathon.sim.scene import ARM_JOINTS, GRIPPER_JOINT, REST_POSE
from hackathon.sim.simulator import ARM, Simulator, serve
from hackathon.stack import short_work_directory


@pytest.fixture
def work_directory() -> Path:
    return short_work_directory()


def fake_station(
    path: Path, steps: list[dict[str, object]], replies: list[dict]
) -> socket.socket:
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    listener.listen()

    def run() -> None:
        connection, _ = listener.accept()
        with connection, connection.makefile("rwb") as lines:
            replies.append(json.loads(lines.readline()))
            for step in steps:
                lines.write(json.dumps(step).encode() + b"\n")
                lines.flush()
                replies.append(json.loads(lines.readline()))

    threading.Thread(target=run, daemon=True).start()
    return listener


def test_hello_names_every_driven_joint_and_reports_rest(work_directory: Path) -> None:
    replies: list[dict] = []
    listener = fake_station(work_directory / f"{ARM}.plant.sock", [], replies)
    serve(work_directory, connect_seconds=5.0)
    listener.close()
    hello = replies[0]
    assert hello["protocol_version"] == PROTOCOL_VERSION
    assert hello["joint_names"] == [*ARM_JOINTS, GRIPPER_JOINT]
    assert hello["state"]["positions"] == pytest.approx(REST_POSE, abs=1e-6)
    assert len(hello["state"]["velocities"]) == len(ARM_JOINTS)
    assert len(hello["state"]["efforts"]) == len(ARM_JOINTS)


def smoothstep(fraction: float) -> float:
    fraction = min(1.0, fraction)
    return fraction * fraction * (3 - 2 * fraction)


def test_powered_steps_track_the_target(work_directory: Path) -> None:
    target = [0.3, -1.0, 1.0, 0.8, 0.0]
    count = 130
    steps = [
        {
            "positions": [
                rest + (goal - rest) * smoothstep((k + 1) / 100)
                for rest, goal in zip(REST_POSE, target, strict=True)
            ],
            "gripper_angle": 0.8 * smoothstep((k + 1) / 25),
            "seconds": 0.02,
            "powered": True,
        }
        for k in range(count)
    ]
    replies: list[dict] = []
    listener = fake_station(work_directory / f"{ARM}.plant.sock", steps, replies)
    serve(work_directory, connect_seconds=5.0)
    listener.close()
    assert len(replies) == count + 1
    final = replies[-1]
    assert final["positions"] == pytest.approx(target, abs=0.01)
    assert final["gripper_angle"] == pytest.approx(0.8, abs=0.02)
    states = replies[1:]
    assert max(max(state["efforts"]) for state in states) < 80.0
    assert all(math.isfinite(v) for state in states for v in state["positions"])


def test_unpowered_steps_rest_where_the_arm_is() -> None:
    simulator = Simulator()
    state = simulator.state()
    for _ in range(50):
        state = simulator.advance(
            SimStep(
                positions=state.positions,
                gripper_angle=0.0,
                seconds=0.02,
                powered=False,
            )
        )
    assert state.positions == pytest.approx(REST_POSE, abs=0.02)


def test_closed_gripper_brings_the_jaw_tips_together() -> None:
    import mujoco
    import numpy as np

    simulator = Simulator()
    state = simulator.state()
    for _ in range(50):
        state = simulator.advance(
            SimStep(
                positions=state.positions, gripper_angle=0.0, seconds=0.02, powered=True
            )
        )
    model, data = simulator.model, simulator.data
    gap = mujoco.mj_geomDistance(
        model,
        data,
        model.geom("fixed_jaw_sph_tip1").id,
        model.geom("moving_jaw_sph_tip1").id,
        0.1,
        np.zeros(6),
    )
    assert gap < 0.005
    assert state.gripper_angle == pytest.approx(0.0, abs=0.02)
