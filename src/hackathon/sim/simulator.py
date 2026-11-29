"""Serve the MuJoCo scene to a RUA station: plant socket, camera socket, Rerun."""

import json
import logging
import socket
import threading
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np

from hackathon.rehearse import ARM
from hackathon.scenario import Scenario
from hackathon.scenario import load as load_scenario
from hackathon.service import objects_file
from hackathon.sim.plant import PlantConnection, PlantDisconnected, SimState, SimStep
from hackathon.sim.render import RenderWorker
from hackathon.sim.rerun_scene import RerunConfig, RerunScene
from hackathon.sim.scene import (
    ARM_JOINTS,
    CAMERAS,
    GRIPPER_JOINT,
    GRIPPER_OFFSET,
    build_spec,
    rest_scene,
)

log = logging.getLogger(__name__)

CAMERA_SOCKET = "scene.camera.sock"
RENDER_SIZE = (640, 480)
PREVIEW_SIZE = (
    320,
    240,
)  # Rerun only: 4x fewer bytes to the gRPC buffer and the browser tab


OBJECTS_PERIOD_SECONDS = 0.5


def _free_bodies(simulator: "Simulator") -> dict[str, dict[str, list[float]]]:
    """Poses of the scenario's free bodies, such as the plate and the cutlery.

    The box objects stay in `objects`. These meshes are attached from the MJCF,
    so their body names carry the scenario prefix.
    """
    model = simulator.model
    data = simulator.data
    prefix = f"{simulator.scenario.name}/"
    found: dict[str, dict[str, list[float]]] = {}
    for index in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, index) or ""
        if not name.startswith(prefix):
            continue
        address = int(model.body_jntadr[index])
        if int(model.body_jntnum[index]) < 1 or address < 0:
            continue
        if int(model.jnt_type[address]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        body = data.body(index)
        found[name.removeprefix(prefix)] = {
            "pos": [float(value) for value in body.xpos],
            "xmat": [float(value) for value in body.xmat],
        }
    return found


def write_objects(simulator: "Simulator", path: Path) -> None:
    """Ground truth for checks: box positions, plus free-body poses."""
    positions = {
        item.name: [float(value) for value in simulator.data.body(item.name).xpos]
        for item in simulator.scenario.objects
    }
    record = {
        "scenario": simulator.scenario.name,
        "time": simulator.data.time,
        "objects": positions,
        "bodies": _free_bodies(simulator),
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record))
    temporary.replace(path)


class Simulator:
    """One SO-101 scene stepped by station commands."""

    def __init__(self, scenario: Scenario | None = None) -> None:
        self.scenario = scenario or load_scenario()
        self.model = build_spec(self.scenario).compile()
        self.data = mujoco.MjData(self.model)
        self.lock = threading.Lock()
        rest_scene(self.model, self.data)
        joints = (*ARM_JOINTS, GRIPPER_JOINT)
        self._qpos = np.array([self.model.joint(j).qposadr[0] for j in joints])
        self._qvel = np.array([self.model.joint(j).dofadr[0] for j in joints])
        self._actuators = np.array([self.model.actuator(j).id for j in joints])
        self._force_limit = self.model.actuator_forcerange[self._actuators, 1]

    def state(self) -> SimState:
        qpos = self.data.qpos[self._qpos]
        qvel = self.data.qvel[self._qvel]
        force = self.data.actuator_force[self._actuators]
        effort = 100.0 * np.abs(force) / self._force_limit
        return SimState(
            positions=[float(v) for v in qpos[:-1]],
            velocities=[float(v) for v in qvel[:-1]],
            efforts=[float(v) for v in effort[:-1]],
            gripper_angle=float(qpos[-1]) - GRIPPER_OFFSET,
        )

    def advance(self, step: SimStep) -> SimState:
        """Ramp actuator targets across the step's substeps, then measure.

        Unpowered steps keep the last powered targets, so the arm rests where it is.
        """
        substeps = max(1, round(step.seconds / self.model.opt.timestep))
        with self.lock:
            if not step.powered:
                mujoco.mj_step(self.model, self.data, nstep=substeps)
                return self.state()
            targets = [*step.positions]
            if step.gripper_angle is not None:
                targets.append(step.gripper_angle + GRIPPER_OFFSET)
            actuators = self._actuators[: len(targets)]
            start = self.data.ctrl[actuators].copy()
            goal = np.array(targets)
            for index in range(1, substeps + 1):
                self.data.ctrl[actuators] = start + (goal - start) * index / substeps
                mujoco.mj_step(self.model, self.data)
            return self.state()

    def snapshot(self) -> mujoco.MjData:
        with self.lock:
            return _copy(self.model, self.data)


def _copy(model: mujoco.MjModel, data: mujoco.MjData) -> mujoco.MjData:
    copy = mujoco.MjData(model)
    mujoco.mj_copyData(copy, model, data)
    return copy


class CameraServer:
    """Answer the station media companion's snapshot requests with JPEG frames."""

    def __init__(self, renderer: RenderWorker, path: Path) -> None:
        self._renderer = renderer
        self._path = path
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        path.unlink(missing_ok=True)
        self._listener.bind(str(path))
        self._listener.listen()
        self._thread = threading.Thread(target=self._serve, name="camera", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._listener.close()
        self._path.unlink(missing_ok=True)

    def _serve(self) -> None:
        while True:
            try:
                connection, _ = self._listener.accept()
            except OSError:
                return
            with connection:
                try:
                    self._answer(connection)
                except OSError as error:
                    log.warning("camera request failed: %s", error)

    def _answer(self, connection: socket.socket) -> None:
        lines = connection.makefile("rwb")
        request = json.loads(lines.readline() or b"{}")
        body = b""
        if request.get("list"):
            reply: dict[str, object] = {
                "names": list(CAMERAS),
                "available": list(CAMERAS),
            }
        elif (view := CAMERAS.get(request.get("camera", ""))) is not None:
            body = self._renderer.jpeg(view, *RENDER_SIZE)
            reply = {"bytes": len(body)}
        else:
            reply = {"error": f"unknown camera {request.get('camera')!r}"}
        lines.write(json.dumps(reply).encode() + b"\n" + body)
        lines.flush()


def serve(
    work_directory: Path,
    simulator: Simulator | None = None,
    *,
    connect_seconds: float = 60.0,
    rerun: RerunConfig | None = None,
    on_ready: Callable[[], None] | None = None,
) -> None:
    """Run the scene against a station until it disconnects.

    Connect the plant first so RUA's 30s simulator wait does not expire while
    EGL / Rerun camera workers are still starting.
    """
    simulator = simulator or Simulator()
    renderer: RenderWorker | None = None
    cameras: CameraServer | None = None
    scene = None
    previews: dict[str, RenderWorker] = {}
    try:
        with PlantConnection.connect(
            work_directory, ARM, timeout_seconds=connect_seconds
        ) as plant:
            plant.send_hello([*ARM_JOINTS, GRIPPER_JOINT], simulator.state())
            log.info("connected to %s", work_directory)
            print(f"Scenario {simulator.scenario.name}", flush=True)

            renderer = RenderWorker(simulator.model, simulator.snapshot)
            cameras = CameraServer(renderer, work_directory / CAMERA_SOCKET)
            cameras.start()
            if rerun is not None:
                previews = {
                    f"sim_{name}": RenderWorker(simulator.model, simulator.snapshot)
                    for name in CAMERAS
                }
                scene = RerunScene(
                    simulator.model,
                    list(previews),
                    lambda name: previews[name].jpeg(
                        CAMERAS[name.removeprefix("sim_")], *PREVIEW_SIZE, preview=True
                    ),
                    lambda: simulator.data.time,
                    rerun,
                    simulator.scenario,
                )
                scene.start()
                scene.log_state(simulator.data)
                print(f"Web on {rerun.web_url}", flush=True)
                if rerun.record_path is not None:
                    print(f"Recording to {rerun.record_path}", flush=True)

            write_objects(simulator, objects_file())
            objects_written = simulator.data.time
            if on_ready is not None:
                on_ready()
            while True:
                from hackathon.agents.place.hold_apply import apply_place_files

                # Hold the same lock as advance/snapshot so mj_copyData for
                # cameras never races place-hold edits (stack-in-use fatal).
                with simulator.lock:
                    apply_place_files(
                        simulator.model, simulator.data, simulator.scenario.name
                    )
                plant.send_state(simulator.advance(plant.read_step()))
                with simulator.lock:
                    apply_place_files(
                        simulator.model, simulator.data, simulator.scenario.name
                    )
                if scene is not None:
                    scene.log_state(simulator.data)
                if simulator.data.time - objects_written >= OBJECTS_PERIOD_SECONDS:
                    objects_written = simulator.data.time
                    write_objects(simulator, objects_file())
    except PlantDisconnected:
        log.info("station disconnected")
    finally:
        if scene is not None:
            scene.close()
        for preview in previews.values():
            preview.close()
        if cameras is not None:
            cameras.close()
        if renderer is not None:
            renderer.close()
