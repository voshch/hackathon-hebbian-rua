"""Image points to table coordinates through a known camera: the fixed top camera, or
the wrist camera wherever the arm's joint angles put it."""

from dataclasses import dataclass

import mujoco
import numpy as np

from hackathon.scenario import Scenario
from hackathon.sim.scene import ARM_JOINTS, TOP_CAMERA, WRIST_CAMERA, build_spec


@dataclass(frozen=True)
class Camera:
    """A pinhole camera in world coordinates, MuJoCo convention: looks along -z, x right, y up."""

    position: np.ndarray
    rotation: np.ndarray
    fovy_degrees: float

    @classmethod
    def simulated(cls, scenario: Scenario, name: str = TOP_CAMERA) -> "Camera":
        model = build_spec(scenario).compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return cls._of(model, data, name)

    @classmethod
    def on_arm(
        cls, model: mujoco.MjModel, joints: list[float], name: str = WRIST_CAMERA
    ) -> "Camera":
        """The wrist camera where these arm joint angles (radians, ARM_JOINTS order)
        put it, by forward kinematics of the SO-101 model. On the real arm this holds
        as far as the model's camera mount matches the real one."""
        data = mujoco.MjData(model)
        for joint, angle in zip(ARM_JOINTS, joints, strict=False):
            data.qpos[model.joint(joint).qposadr[0]] = angle
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
        return cls._of(model, data, name)

    @classmethod
    def _of(cls, model: mujoco.MjModel, data: mujoco.MjData, name: str) -> "Camera":
        camera = model.camera(name)
        return cls(
            position=data.cam(name).xpos.copy(),
            rotation=data.cam(name).xmat.reshape(3, 3).copy(),
            fovy_degrees=float(camera.fovy[0]),
        )

    def pixels(self, points: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """Pixel (u, v) of each world point in an (n, 3) array, the inverse of table_point."""
        width, image_height = size
        focal = (image_height / 2) / np.tan(np.radians(self.fovy_degrees) / 2)
        local = (np.asarray(points, dtype=float) - self.position) @ self.rotation
        depth = -local[:, 2]
        return np.stack(
            (
                width / 2 + focal * local[:, 0] / depth,
                image_height / 2 - focal * local[:, 1] / depth,
            ),
            axis=1,
        )

    def table_point(
        self, pixel: tuple[float, float], size: tuple[int, int], height: float
    ) -> tuple[float, float]:
        """World x, y where the ray through pixel (u, v) meets the plane z = height."""
        width, image_height = size
        focal = (image_height / 2) / np.tan(np.radians(self.fovy_degrees) / 2)
        u, v = pixel
        ray_camera = np.array(
            [(u - width / 2) / focal, -(v - image_height / 2) / focal, -1.0]
        )
        ray = self.rotation @ ray_camera
        if abs(ray[2]) < 1e-9:
            raise ValueError("the camera ray runs parallel to the table")
        distance = (height - self.position[2]) / ray[2]
        point = self.position + distance * ray
        return float(point[0]), float(point[1])
