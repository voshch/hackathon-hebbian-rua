"""Image points to table coordinates through a fixed, known camera."""

from dataclasses import dataclass

import mujoco
import numpy as np

from hackathon.scenario import Scenario
from hackathon.sim.scene import TOP_CAMERA, build_spec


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
        camera = model.camera(name)
        return cls(
            position=data.cam(name).xpos.copy(),
            rotation=data.cam(name).xmat.reshape(3, 3).copy(),
            fovy_degrees=float(camera.fovy[0]),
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
