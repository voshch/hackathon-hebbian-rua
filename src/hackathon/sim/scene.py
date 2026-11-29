"""SO-101 on a tabletop with a scenario's objects and a fixed top-down camera."""

import mujoco
import numpy as np

from hackathon.scenario import Scenario, SceneObject
from hackathon.sim.assets import so101_directory

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_JOINT = "gripper"
TOP_CAMERA = "top"
WRIST_CAMERA = "wrist_cam"
CAMERAS = {"top": TOP_CAMERA, "wrist": WRIST_CAMERA}
TOOL_SITE = "tool"
TOOL_OFFSET = (-0.0079, -0.000218, -0.098128)
REST_POSE = (0.0, -1.74, 1.2, 1.3, -1.55)
GRIPPER_REST = 0.0
# Menagerie's gripper joint reads 0 rad with the jaw tips still 15 mm apart and
# only meets at its lower limit. RUA's "closed" (0) is mapped onto that limit, as
# on a calibrated arm, so a 12 mm cutlery handle is held rather than slipped.
GRIPPER_OFFSET = -0.174


def _geom_size(item: SceneObject) -> list[float]:
    match item.shape:
        case "box":
            return [value / 2 for value in item.size]
        case "sphere":
            return [item.size[0] / 2]
        case _:
            return [item.size[0] / 2, item.size[1] / 2]


GEOM_TYPES = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
}


def _add_object(world: mujoco.MjsBody, item: SceneObject) -> None:
    position = item.pos if len(item.pos) == 3 else (*item.pos, item.height / 2)
    body = world.add_body(name=item.name, pos=list(position))
    if not item.fixed:
        body.add_freejoint(name=item.name)
    geom = body.add_geom(
        name=item.name,
        type=GEOM_TYPES[item.shape],
        size=_geom_size(item),
        rgba=list(item.rgba),
        mass=item.mass,
        friction=[1.0, 0.03, 0.003],
        condim=4,
    )
    if not item.collide:
        geom.contype = 0
        geom.conaffinity = 0


def build_spec(scenario: Scenario) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(so101_directory() / "so101.xml"))
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    world = spec.worldbody
    world.add_light(pos=[0.2, 0.0, 1.5], dir=[0.0, 0.0, -1.0], diffuse=[0.6, 0.6, 0.6])
    world.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.6, 0.6, 0.05],
        rgba=[0.55, 0.45, 0.35, 1.0],
    )
    world.add_camera(
        name=TOP_CAMERA,
        pos=[0.22, 0.0, 0.75],
        quat=[np.sqrt(0.5), 0.0, 0.0, -np.sqrt(0.5)],
        fovy=50.0,
    )
    spec.body("gripper").add_site(name=TOOL_SITE, pos=list(TOOL_OFFSET), group=3)
    for item in scenario.objects:
        _add_object(world, item)
    if scenario.mjcf is not None:
        spec.attach(
            mujoco.MjSpec.from_file(str(scenario.mjcf)),
            prefix=f"{scenario.name}/",
            frame=world.add_frame(),
        )
    return spec


def rest_scene(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Put the arm at its rest pose with matching actuator targets."""
    for name, angle in zip(
        (*ARM_JOINTS, GRIPPER_JOINT),
        (*REST_POSE, GRIPPER_REST + GRIPPER_OFFSET),
        strict=True,
    ):
        data.qpos[model.joint(name).qposadr[0]] = angle
        data.ctrl[model.actuator(name).id] = angle
    mujoco.mj_forward(model, data)
