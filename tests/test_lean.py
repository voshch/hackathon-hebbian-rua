import mujoco
import numpy as np
import pytest
from test_scene_graph import (
    THIN_HALF,
    THIN_RADIUS,
    graph_of,
    stand_plate,
    thin_plate_rack,
)

from hackathon import scenario
from hackathon.camera import Camera
from hackathon.lean import as_item, fit
from hackathon.observe import load_poses
from hackathon.sim.scene import ARM_JOINTS, WRIST_CAMERA

SIZE = (640, 480)


def camera_boxes(
    model: mujoco.MjModel, data: mujoco.MjData, camera: str = "top"
) -> dict[str, tuple[int, int, int, int]]:
    """Each thin plate's visible pixel box in one of the robot's cameras."""
    with mujoco.Renderer(model, SIZE[1], SIZE[0]) as renderer:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=camera)
        segments = renderer.render()
    boxes = {}
    for name in ("thin_plate_a", "thin_plate_b"):
        body = model.body(f"dish_rack/{name}").id
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body]
        mask = np.isin(segments[:, :, 0], geoms) & (
            segments[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM
        )
        if mask.any():
            rows, columns = np.nonzero(mask)
            boxes[name] = (columns.min(), rows.min(), columns.max() + 1, rows.max() + 1)
    return boxes


def settled(
    plates: dict[str, tuple[int, float]],
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model, data = thin_plate_rack()
    mujoco.mj_forward(model, data)
    for name, (slot, tilt) in plates.items():
        stand_plate(model, data, name, slot, tilt)
        mujoco.mj_step(model, data, nstep=1500)
    return model, data


@pytest.mark.parametrize(("slot", "tilt"), [(1, 6.0), (2, -6.0)])
def test_the_top_camera_finds_the_slot_and_the_lean(slot: int, tilt: float) -> None:
    model, data = settled({"thin_plate_a": (slot, tilt)})
    truth = graph_of(model, data)
    plate = truth.items["thin_plate_a"]
    camera = Camera.simulated(scenario.load("dish_rack"))
    box = camera_boxes(model, data)["thin_plate_a"]
    seen = fit(
        camera,
        SIZE,
        box,
        truth.slots(),
        truth.slot_axis(),
        2 * THIN_RADIUS,
        2 * THIN_HALF,
    )
    assert seen.slot == truth.place_of(plate)
    assert seen.lean == pytest.approx(truth.lean(plate), abs=1.5)


@pytest.mark.parametrize(("slot", "tilt"), [(1, 6.0), (2, -6.0)])
def test_the_wrist_camera_at_the_front_pose_finds_the_slot_and_the_lean(
    slot: int, tilt: float
) -> None:
    model, data = settled({"thin_plate_a": (slot, tilt)})
    truth = graph_of(model, data)
    joints = dict(load_poses())["front"]
    for joint, angle in zip(ARM_JOINTS, joints, strict=True):
        data.qpos[model.joint(joint).qposadr[0]] = angle
    mujoco.mj_forward(model, data)
    box = camera_boxes(model, data, WRIST_CAMERA)["thin_plate_a"]
    seen = fit(
        Camera.on_arm(model, list(joints)),
        SIZE,
        box,
        truth.slots(),
        truth.slot_axis(),
        2 * THIN_RADIUS,
        2 * THIN_HALF,
    )
    plate = truth.items["thin_plate_a"]
    assert seen.slot == truth.place_of(plate)
    assert seen.lean == pytest.approx(truth.lean(plate), abs=1.5)


def test_a_plate_behind_another_needs_its_slot_from_memory() -> None:
    model, data = settled({"thin_plate_a": (1, 6.0), "thin_plate_b": (2, 6.0)})
    truth = graph_of(model, data)
    plate = truth.items["thin_plate_b"]
    camera = Camera.simulated(scenario.load("dish_rack"))
    box = camera_boxes(model, data)["thin_plate_b"]
    seen = fit(
        camera,
        SIZE,
        box,
        truth.slots(),
        truth.slot_axis(),
        2 * THIN_RADIUS,
        2 * THIN_HALF,
        slot=truth.place_of(plate),
    )
    assert seen.lean == pytest.approx(truth.lean(plate), abs=1.5)


def test_what_the_camera_sees_drives_the_graph() -> None:
    model, data = settled({"thin_plate_a": (1, 6.0)})
    truth = graph_of(model, data)
    camera = Camera.simulated(scenario.load("dish_rack"))
    box = camera_boxes(model, data)["thin_plate_a"]
    axis = truth.slot_axis()
    seen = fit(camera, SIZE, box, truth.slots(), axis, 2 * THIN_RADIUS, 2 * THIN_HALF)
    from hackathon.scene_graph import SceneGraph

    graph = SceneGraph(truth.places)
    graph.observe([as_item(seen, axis, 2 * THIN_RADIUS, 2 * THIN_HALF)])
    plate = next(iter(graph.items.values()))
    assert graph.place_of(plate).name == "rack.slot_1"
    assert graph.leans_toward(plate).name == "rack.slot_2"
    assert graph.overhang(plate) > 0.005
    assert graph.lean_needed(graph.place("rack.slot_2")) == 1
