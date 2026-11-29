import shutil
import socket
import subprocess
import time
from pathlib import Path

import mujoco

from hackathon import viewer
from hackathon.sim.render import RenderWorker
from hackathon.sim.rerun_scene import RerunConfig, RerunScene
from hackathon.sim.scene import CAMERAS
from hackathon.sim.simulator import RENDER_SIZE, Simulator


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_recording_holds_bodies_joints_cameras_and_scenario(tmp_path: Path) -> None:
    simulator = Simulator()
    renderer = RenderWorker(simulator.model, simulator.snapshot)
    record = tmp_path / "run.rrd"
    config = RerunConfig(
        grpc_port=free_port(), web_port=free_port(), record_path=record
    )
    scene = RerunScene(
        simulator.model,
        [f"sim_{name}" for name in CAMERAS],
        lambda name: renderer.jpeg(
            CAMERAS[name.removeprefix("sim_")], *RENDER_SIZE, preview=True
        ),
        lambda: simulator.data.time,
        config,
        simulator.scenario,
    )
    scene.start()
    for _ in range(20):
        mujoco.mj_step(simulator.model, simulator.data, nstep=10)
        scene.log_state(simulator.data)
    time.sleep(3.0)
    scene.close()
    renderer.close()
    viewer.stop()

    printed = subprocess.run(
        [shutil.which("rerun") or "rerun", "rrd", "print", str(record)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "/joints - data columns: [SeriesLines:names]" in printed
    assert "/joints - data columns: [Scalars:scalars]" in printed
    for camera in CAMERAS:
        assert f"/cameras/sim_{camera}" in printed
    assert "/world/gripper/" in printed
    assert "/world/red/red" in printed
    assert "/scenario" in printed
