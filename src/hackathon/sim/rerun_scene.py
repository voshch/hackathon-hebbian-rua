"""Stream the scene to Rerun: geometry once, then body poses, joints and camera frames."""

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from hackathon import viewer
from hackathon.scenario import Scenario
from hackathon.settings import browse_host
from hackathon.sim.scene import ARM_JOINTS, GRIPPER_JOINT

log = logging.getLogger(__name__)

VISIBLE_GROUPS = (0, 1, 2)
POSE_PERIOD_SECONDS = 1 / 30
CAMERA_PERIOD_SECONDS = 0.1
TIMELINE = "sim_time"
FLUSH_SECONDS = 0.05
PLOT_SECONDS = 10.0
MOVED_METERS = 1e-5


@dataclass(frozen=True)
class RerunConfig:
    """Where the live viewer listens and where the recording goes."""

    bind: str = "127.0.0.1"
    grpc_port: int = 9876
    web_port: int = 9090
    record_path: Path | None = None

    @property
    def grpc_uri(self) -> str:
        return f"rerun+http://{browse_host(self.bind)}:{self.grpc_port}/proxy"

    @property
    def web_url(self) -> str:
        host = browse_host(self.bind)
        return f"http://{host}:{self.web_port}/?url={self.grpc_uri}"


def blueprint(cameras: list[str]) -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="world", name="scene"),
            rrb.Vertical(
                *(
                    rrb.Spatial2DView(origin=f"cameras/{name}", name=name)
                    for name in cameras
                ),
                rrb.Tabs(
                    rrb.TimeSeriesView(
                        origin="joints",
                        name="joints",
                        time_ranges=rrb.VisibleTimeRange(
                            TIMELINE,
                            start=rrb.TimeRangeBoundary.cursor_relative(
                                seconds=-PLOT_SECONDS
                            ),
                            end=rrb.TimeRangeBoundary.cursor_relative(),
                        ),
                    ),
                    rrb.TextDocumentView(origin="scenario", name="scenario"),
                ),
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )


def _vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    corners = vertices[faces]
    face_normals = np.cross(
        corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    )
    normals = np.zeros_like(vertices)
    for column in range(3):
        np.add.at(normals, faces[:, column], face_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.where(lengths > 0, lengths, 1.0)


def _xyzw(wxyz: np.ndarray) -> list[float]:
    return [float(wxyz[1]), float(wxyz[2]), float(wxyz[3]), float(wxyz[0])]


def _geom_color(model: mujoco.MjModel, geom: int) -> np.ndarray:
    material = model.geom_matid[geom]
    rgba = model.mat_rgba[material] if material >= 0 else model.geom_rgba[geom]
    return (np.clip(rgba, 0.0, 1.0) * 255).astype(np.uint8)


def _geom_archetype(model: mujoco.MjModel, geom: int) -> rr.AsComponents | None:
    kind = model.geom_type[geom]
    size = model.geom_size[geom]
    color = _geom_color(model, geom)
    match kind:
        case mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices = model.mesh_vert[start : start + count]
            first, faces = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
            triangles = model.mesh_face[first : first + faces]
            return rr.Mesh3D(
                vertex_positions=vertices,
                triangle_indices=triangles,
                vertex_normals=_vertex_normals(vertices, triangles),
                albedo_factor=color,
            )
        case mujoco.mjtGeom.mjGEOM_BOX:
            return rr.Boxes3D(half_sizes=[size], colors=[color], fill_mode="solid")
        case mujoco.mjtGeom.mjGEOM_PLANE:
            thickness = 0.002
            return rr.Boxes3D(
                half_sizes=[[size[0], size[1], thickness]],
                centers=[[0.0, 0.0, -thickness]],
                colors=[color],
                fill_mode="solid",
            )
        case mujoco.mjtGeom.mjGEOM_SPHERE:
            return rr.Ellipsoids3D(
                half_sizes=[[size[0]] * 3], colors=[color], fill_mode="solid"
            )
        case mujoco.mjtGeom.mjGEOM_CAPSULE | mujoco.mjtGeom.mjGEOM_CYLINDER:
            return rr.Capsules3D(
                lengths=[2 * size[1]],
                radii=[size[0]],
                translations=[[0.0, 0.0, -size[1]]],
                colors=[color],
                fill_mode="solid",
            )
    return None


class RerunScene:
    """Log the live scene to a Rerun gRPC server, and to a file when recording.

    Without a recording, poses and camera frames are static, so the viewer only
    holds the latest of each and stays fast however long the run is.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        cameras: list[str],
        frame: Callable[[str], bytes | None],
        snapshot_time: Callable[[], float],
        config: RerunConfig,
        scenario: Scenario,
    ) -> None:
        self._model = model
        self._camera_names = cameras
        self._frame = frame
        self._snapshot_time = snapshot_time
        self._config = config
        self._scenario = scenario
        self._history = config.record_path is not None
        self._bodies: list[tuple[int, str]] = []
        self._last_poses: dict[int, np.ndarray] = {}
        self._last_pose = -np.inf
        self._stop = threading.Event()
        self._cameras = [
            threading.Thread(
                target=self._log_camera, args=(name,), name=f"rerun-{name}", daemon=True
            )
            for name in cameras
        ]
        joints = (*ARM_JOINTS, GRIPPER_JOINT)
        self._joint_names = joints
        self._joint_qpos = np.array([model.joint(name).qposadr[0] for name in joints])

    def start(self) -> None:
        rr.set_global_data_recording(
            rr.RecordingStream(
                "hackathon",
                make_default=True,
                batcher_config=rr.ChunkBatcherConfig(flush_tick=FLUSH_SECONDS),
            )
        )
        viewer.ensure(self._config.bind, self._config.grpc_port, self._config.web_port)
        sinks: list[rr.GrpcSink | rr.FileSink] = [
            rr.GrpcSink(url=self._config.grpc_uri)
        ]
        if self._config.record_path is not None:
            self._config.record_path.parent.mkdir(parents=True, exist_ok=True)
            sinks.append(rr.FileSink(self._config.record_path))
        rr.set_sinks(*sinks)
        rr.send_blueprint(
            blueprint(self._camera_names), make_active=True, make_default=True
        )
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rr.log(
            "scenario",
            rr.TextDocument(
                f"# {self._scenario.name}\n\n```toml\n{self._scenario.text}```\n",
                media_type=rr.MediaType.MARKDOWN,
            ),
            static=True,
        )
        rr.log("joints", rr.SeriesLines(names=list(self._joint_names)), static=True)
        self._log_geometry()
        for thread in self._cameras:
            thread.start()

    def close(self) -> None:
        self._stop.set()
        rr.disconnect()

    def _log_geometry(self) -> None:
        model = self._model
        bodies: set[int] = set()
        for geom in range(model.ngeom):
            if model.geom_group[geom] not in VISIBLE_GROUPS:
                continue
            archetype = _geom_archetype(model, geom)
            if archetype is None:
                continue
            body = int(model.geom_bodyid[geom])
            name = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
                or f"geom_{geom}"
            )
            path = f"{self._body_path(body)}/{name}"
            rr.log(
                path,
                rr.Transform3D(
                    translation=model.geom_pos[geom],
                    quaternion=_xyzw(model.geom_quat[geom]),
                ),
                archetype,
                static=True,
            )
            bodies.add(body)
        self._bodies = [(body, self._body_path(body)) for body in sorted(bodies)]

    def _body_path(self, body: int) -> str:
        name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, body)
        return f"world/{name or f'body_{body}'}"

    def log_state(self, data: mujoco.MjData) -> None:
        """Log moved body poses and joint angles, at most every POSE_PERIOD_SECONDS."""
        if data.time - self._last_pose < POSE_PERIOD_SECONDS:
            return
        self._last_pose = data.time
        rr.set_time(TIMELINE, duration=data.time)
        for body, path in self._bodies:
            pose = np.concatenate((data.xpos[body], data.xmat[body]))
            last = self._last_poses.get(body)
            if last is not None and np.max(np.abs(pose - last)) < MOVED_METERS:
                continue
            self._last_poses[body] = pose
            rr.log(
                path,
                rr.Transform3D(
                    translation=data.xpos[body],
                    mat3x3=data.xmat[body].reshape(3, 3),
                ),
                static=not self._history,
            )
        rr.log("joints", rr.Scalars(data.qpos[self._joint_qpos]))

    def _log_camera(self, name: str) -> None:
        delay = 0.0
        while not self._stop.wait(delay):
            started = time.monotonic()
            rr.set_time(TIMELINE, duration=self._snapshot_time())
            try:
                jpeg = self._frame(name)
            except (TimeoutError, OSError) as error:
                log.warning("camera %s frame failed: %s", name, error)
                jpeg = None
            if jpeg is not None:
                rr.log(
                    f"cameras/{name}",
                    rr.EncodedImage(contents=jpeg, media_type="image/jpeg"),
                    static=not self._history,
                )
            delay = max(0.0, CAMERA_PERIOD_SECONDS - (time.monotonic() - started))
