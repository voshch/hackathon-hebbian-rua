"""Physical SO-101: the RUA station drives the arm, Rerun mirrors joints and cameras."""

import asyncio
import contextlib
import logging
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import mujoco
from hebbian_rua import StationClient

from hackathon.rehearse import ARM, wait_for_station
from hackathon.scenario import Scenario
from hackathon.sim.rerun_scene import RerunConfig, RerunScene
from hackathon.sim.scene import ARM_JOINTS, GRIPPER_JOINT, build_spec

log = logging.getLogger(__name__)

GRIPPER_OPEN_RADIANS = 1.5
POLL_SECONDS = 1 / 30
READY_SECONDS = 120.0
FRAME_TIMEOUT_SECONDS = 3.0
DESCRIPTION = (
    "Physical SO-101. Only the arm and table are drawn, objects are not modeled."
)
REAL_SCENARIO = Scenario(
    name="real",
    directory=Path(),
    objects=(),
    meta={"description": DESCRIPTION},
    text=f'description = "{DESCRIPTION}"\n',
)


def camera_name(spec: str) -> str:
    """SDK name of a `name=device` camera argument."""
    return spec.split("=", 1)[0]


def fetch_frame(media_url: str, name: str) -> bytes | None:
    try:
        with urllib.request.urlopen(
            f"{media_url}/cameras/{name}", timeout=FRAME_TIMEOUT_SECONDS
        ) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


async def watch(
    process: subprocess.Popen[bytes],
    station_url: str,
    media_url: str,
    cameras: list[str],
    rerun: RerunConfig | None,
    on_ready: Callable[[], None] | None,
) -> None:
    """Wait for the station, then mirror the arm to Rerun until the station exits."""
    async with StationClient(station_url, media_server=media_url) as client:
        exited = asyncio.ensure_future(asyncio.to_thread(process.wait))
        ready = asyncio.ensure_future(wait_for_station(client, READY_SECONDS))
        await asyncio.wait({exited, ready}, return_when=asyncio.FIRST_COMPLETED)
        if not ready.done():
            ready.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await ready
            raise RuntimeError(
                f"the station exited with code {process.returncode} before it was "
                "ready, see hk logs"
            )
        ready.result()
        if rerun is None:
            if on_ready is not None:
                on_ready()
            await asyncio.to_thread(process.wait)
            return
        await mirror(client, cameras, media_url, rerun, on_ready)


async def mirror(
    client: StationClient,
    cameras: list[str],
    media_url: str,
    config: RerunConfig,
    on_ready: Callable[[], None] | None,
) -> None:
    """Draw the arm and every station camera until the station goes away."""
    model = build_spec(REAL_SCENARIO).compile()
    data = mujoco.MjData(model)
    arm_qpos = [model.joint(name).qposadr[0] for name in ARM_JOINTS]
    gripper_qpos = model.joint(GRIPPER_JOINT).qposadr[0]
    started = time.monotonic()
    names = list(dict.fromkeys([*await client.camera_names(), *cameras]))
    scene = RerunScene(
        model,
        names,
        lambda name: fetch_frame(media_url, name),
        lambda: data.time,
        config,
        REAL_SCENARIO,
    )
    scene.start()
    try:
        print(f"Web on {config.web_url}", flush=True)
        if on_ready is not None:
            on_ready()
        arm = client.arm(ARM)
        while True:
            state = await arm.state()
            data.qpos[arm_qpos] = state.measured_joints
            if state.gripper_opening is not None:
                data.qpos[gripper_qpos] = state.gripper_opening * GRIPPER_OPEN_RADIANS
            data.time = time.monotonic() - started
            mujoco.mj_kinematics(model, data)
            scene.log_state(data)
            await asyncio.sleep(POLL_SECONDS)
    finally:
        scene.close()
