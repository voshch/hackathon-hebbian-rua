import asyncio
import math
from types import SimpleNamespace

import numpy as np
import pytest

from hackathon import scenario
from hackathon.agents.blocks_ducanh.act import (
    MAX_GRIP_WIDTH,
    act,
    grasp_height,
    jaw_direction,
    jaw_span,
    orientations,
)
from hackathon.agents.blocks_ducanh.perceive import SceneObject, bases
from hackathon.agents.blocks_ducanh.plan import (
    MAX_RADIUS,
    MIN_RADIUS,
    Step,
    describe,
    free_spot,
    resolve,
)
from hackathon.agents.blocks_ducanh.rua import PoseCheck
from hackathon.camera import Camera
from hackathon.sim.simulator import Simulator

WIDTH, HEIGHT = 640, 480


def test_camera_inverts_the_sim_projection() -> None:
    loaded = scenario.load("sort_pads")
    simulator = Simulator(loaded)
    model, data = simulator.model, simulator.data
    camera = model.camera("top").id
    position, rotation = data.cam_xpos[camera], data.cam_xmat[camera].reshape(3, 3)
    half = math.tan(math.radians(model.cam_fovy[camera]) / 2)
    for item in loaded.objects:
        world = data.body(item.name).xpos + np.array([0.0, 0.0, item.height / 2])
        right, up, back = rotation.T @ (world - position)
        v = HEIGHT * (0.5 - up / -back / (2 * half))
        u = WIDTH * (0.5 + right / -back / (2 * half * WIDTH / HEIGHT))
        x, y = Camera.simulated(loaded).table_point((u, v), (WIDTH, HEIGHT), world[2])
        assert (x, y) == pytest.approx(world[:2], abs=1e-6)


def thing(
    label: str,
    x: float,
    y: float,
    *,
    movable: bool = True,
    size: tuple[float, float] = (0.03, 0.03),
    height: float = 0.03,
    base: float = 0.0,
    resting_on: str = "",
) -> SceneObject:
    return SceneObject(
        label, "", label.split()[0], movable, x, y, *size, height, base, resting_on
    )


def pad(color: str, x: float, y: float) -> SceneObject:
    return thing(f"{color} pad", x, y, movable=False, size=(0.06, 0.06), height=0.0)


def scene(*objects: SceneObject) -> dict[str, SceneObject]:
    return {o.label: o for o in objects}


def test_stacked_objects_rest_on_their_supports() -> None:
    heights = {"pad": 0.0, "low": 0.03, "high": 0.03, "loop a": 0.02, "loop b": 0.02}
    supports = {"low": "pad", "high": "low", "loop a": "loop b", "loop b": "loop a"}
    under = bases(heights, supports)
    assert under["pad"] == 0.0
    assert under["low"] == 0.0
    assert under["high"] == pytest.approx(0.03)
    assert min(under["loop a"], under["loop b"]) == 0.0


def test_a_step_onto_a_pad_releases_at_the_pad() -> None:
    objects = scene(pad("red", 0.18, 0.12), thing("red block", 0.3, -0.1))
    move = resolve(Step(pick="red block", place_on="red pad", x_cm=0, y_cm=0), objects)
    assert (move.x, move.y) == pytest.approx((0.18, 0.12))
    assert move.surface == 0.0


def test_stacking_sets_the_object_down_on_top() -> None:
    objects = scene(thing("red block", 0.3, -0.1), thing("blue block", 0.2, 0.05))
    move = resolve(
        Step(pick="red block", place_on="blue block", x_cm=0, y_cm=0), objects
    )
    assert move.surface == pytest.approx(0.03)


def test_free_space_is_clear_and_within_radial_reach() -> None:
    objects = scene(
        pad("red", 0.18, 0.12),
        pad("green", 0.26, 0.0),
        pad("blue", 0.18, -0.12),
        thing("red block", 0.26, 0.0),
    )
    x, y = free_spot(objects, objects["red block"])
    assert MIN_RADIUS <= math.hypot(x, y) <= MAX_RADIUS
    for other in ("red pad", "green pad", "blue pad"):
        assert math.dist((x, y), (objects[other].x, objects[other].y)) > 0.06
    move = resolve(Step(pick="red block", place_on="free", x_cm=0, y_cm=0), objects)
    assert move.surface == 0.0


def test_impossible_steps_are_rejected() -> None:
    objects = scene(
        pad("red", 0.18, 0.12),
        thing("blue block", 0.2, 0.0),
        thing("red block", 0.2, 0.0, base=0.03, resting_on="blue block"),
    )
    for pick, place in (
        ("green block", "red pad"),
        ("red pad", "red block"),
        ("red block", "purple pad"),
        ("red block", "red block"),
        ("blue block", "free"),
    ):
        with pytest.raises(ValueError):
            resolve(Step(pick=pick, place_on=place, x_cm=0, y_cm=0), objects)


def test_describe_lists_every_object() -> None:
    text = describe(scene(pad("red", 0.18, 0.12), thing("red block", 0.3, -0.1)))
    assert "red pad" in text and "not movable" in text and "red block" in text


def test_jaws_close_level_for_every_grasp_tried() -> None:
    for option in orientations(0.32, 0.1):
        assert np.linalg.norm(jaw_direction(option)) == pytest.approx(1.0)
        assert abs(jaw_direction(option)[2]) < 0.05


def test_long_objects_are_gripped_across_their_narrow_side() -> None:
    stick = thing("stick", 0.25, 0.0, size=(0.1, 0.02))
    fitting = [
        o for o in orientations(0.25, 0.0) if jaw_span(o, stick) <= MAX_GRIP_WIDTH
    ]
    assert fitting
    for option in fitting:
        assert jaw_span(option, stick) == pytest.approx(0.02, abs=0.005)


def test_grasp_height_follows_the_object() -> None:
    assert grasp_height(thing("cube", 0, 0)) == pytest.approx(0.015)
    stacked = thing("cube", 0, 0, base=0.03)
    assert grasp_height(stacked) == pytest.approx(0.045)
    tall = thing("mug", 0, 0, height=0.1)
    assert grasp_height(tall) == pytest.approx(0.07)


def test_unreachable_move_reports_no_state_change_and_skips_motion() -> None:
    called: list[str] = []

    async def preview_poses(poses: list[object]) -> list[PoseCheck]:
        return [PoseCheck(error=0.05, wrist_roll=0.0) for _ in poses]

    async def forbidden(*_args: object, **_kwargs: object) -> None:
        called.append("moved")

    rua = SimpleNamespace(
        preview_poses=preview_poses,
        set_gripper=forbidden,
        move_to_pose=forbidden,
        go_home=forbidden,
        recover_and_go_home=forbidden,
    )
    objects = scene(thing("red block", 0.22, 0.08), thing("blue block", 0.18, -0.09))
    move = resolve(
        Step(pick="red block", place_on="blue block", x_cm=0, y_cm=0), objects
    )
    result = asyncio.run(act(rua, move, objects))  # type: ignore[arg-type]
    assert not result.state_changed
    assert result.outcome.startswith("failed:")
    assert called == []


def test_agent_loads_cleanly() -> None:
    from hackathon.agent import load
    from hackathon.agents.blocks_ducanh.agent import BlocksDucanh

    assert load("blocks_ducanh") is BlocksDucanh
