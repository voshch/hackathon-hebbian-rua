import json
import math
from pathlib import Path

import mujoco
import pytest

from hackathon import scenario
from hackathon.scene_graph import (
    Item,
    SceneGraph,
    dish_rack_places,
    from_ground_truth,
    kind_of,
)
from hackathon.sim.scene import build_spec
from hackathon.sim.simulator import Simulator, write_objects


@pytest.fixture(scope="module")
def start(tmp_path_factory: pytest.TempPathFactory) -> SceneGraph:
    loaded = scenario.load("dish_rack")
    path = tmp_path_factory.mktemp("truth") / "objects.json"
    write_objects(Simulator(loaded), path)
    return from_ground_truth(loaded, json.loads(path.read_text()))


def test_kinds_and_cup_variants() -> None:
    assert kind_of("mug") == ("cup", "handle")
    assert kind_of("plastic_cup") == ("cup", "plain")
    assert kind_of("cup with handle") == ("cup", "handle")
    assert kind_of("cup without handle") == ("cup", "plain")
    assert kind_of("deep_plate") == ("dish", "")
    assert kind_of("teaspoon") == ("spoon", "tea")
    assert kind_of("chopsticks") == ("chopstick", "")
    assert kind_of("lunchbox") == ("other", "")


def test_rack_places_come_from_the_scene() -> None:
    places = {
        place.name: place for place in dish_rack_places(scenario.load("dish_rack"))
    }
    slots = [places[f"rack.slot_{n}"] for n in range(1, 5)]
    assert [round(slot.y, 3) for slot in slots] == [-0.162, -0.194, -0.226, -0.258]
    assert places["rack.caddy"].x == pytest.approx(0.280)
    assert places["rack.basket_near"].z_hi <= slots[0].z_lo + 0.01


def test_start_scene_has_everything_left_to_rack(start: SceneGraph) -> None:
    kinds = {item.id: item.kind for item in start.items.values()}
    assert kinds["mug"] == "cup" and kinds["deep_plate"] == "dish"
    assert start.items["mug"].variant == "handle"
    facts = start.relations()
    assert ("in", "fork", "tray") in facts
    assert ("in", "deep_bowl", "table") in facts
    unmet = [item.id for item in start.unmet()]
    assert "lunchbox" not in unmet
    assert unmet[0] == "fork"
    assert {"deep_plate", "mug", "plastic_cup", "chopstick"} <= set(unmet)


def test_moves_fill_places_up_to_capacity(start: SceneGraph) -> None:
    graph = SceneGraph.from_json(start.to_json())
    move = graph.next_move()
    assert move is not None
    item, place = move
    assert (item.id, place.name) == ("fork", "rack.caddy")
    graph.picked("fork")
    assert ("held_by", "fork", "gripper") in graph.relations()
    graph.placed("fork", place)
    assert graph.satisfied(graph.items["fork"])
    assert ("in", "fork", "rack.caddy") in graph.relations()

    graph.items["dish_2"] = Item("dish_2", "dish", 0.2, 0.1, 0.008)
    slot = graph.place("rack.slot_1")
    graph.placed("deep_plate", slot, upright=True)
    assert graph.satisfied(graph.items["deep_plate"])
    graph.placed("dish_2", slot, upright=False)
    assert not graph.satisfied(graph.items["dish_2"])


def test_a_covered_item_waits_and_failures_give_up() -> None:
    graph = SceneGraph(dish_rack_places(scenario.load("dish_rack")))
    graph.observe(
        [
            Item("", "fork", 0.30, 0.20, 0.008, yaw=90),
            Item("", "spoon", 0.30, 0.20, 0.02, yaw=0),
        ]
    )
    assert ("on_top_of", "spoon", "fork") in graph.relations()
    move = graph.next_move()
    assert move is not None and move[0].id == "spoon"
    graph.failed("spoon")
    graph.failed("spoon")
    assert graph.next_move() is None


def test_looks_keep_identities_and_remember_unseen_items(tmp_path: Path) -> None:
    graph = SceneGraph(dish_rack_places(scenario.load("dish_rack")))
    graph.observe(
        [
            Item("", "cup", 0.3, 0.1, 0.008, variant="handle"),
            Item("", "fork", 0.2, 0.2, 0.008),
        ]
    )
    graph.observe(
        [
            Item("", "cup", 0.31, 0.11, 0.008, variant="handle"),
            Item("", "spoon", 0.32, 0.25, 0.008),
        ]
    )
    assert set(graph.items) == {"cup_handle", "fork", "spoon"}
    assert graph.items["fork"].seen == 1 and graph.items["spoon"].seen == 2
    saved = tmp_path / "graph.json"
    saved.write_text(graph.to_json())
    again = SceneGraph.from_json(saved.read_text())
    assert again.relations() == graph.relations()
    assert "last seen look 1" in again.describe()


def test_the_start_scene_racks_all_but_the_cups(start: SceneGraph) -> None:
    graph = SceneGraph.from_json(start.to_json())
    moves = []
    while (move := graph.next_move()) is not None:
        item, place = move
        graph.picked(item.id)
        graph.placed(item.id, place, upright=item.kind == "dish")
        moves.append((item.id, place.name))
    assert [item.id for item in graph.unmet()] == ["mug", "plastic_cup"]
    assert len(moves) == 8
    assert ("deep_bowl", "rack.basket_near") in moves
    assert ("shallow_bowl", "rack.basket_far") in moves
    assert moves[-1] == ("deep_plate", "rack.slot_1")


def test_unreachable_items_are_marked_and_skipped(start: SceneGraph) -> None:
    graph = SceneGraph.from_json(start.to_json())
    far = {"fork", "spoon", "teaspoon", "knife", "chopstick"}
    move = graph.next_move(lambda item, place: "too far" if item.id in far else "")
    assert move is not None and move[0].id == "deep_bowl"
    assert graph.items["fork"].blocked == "too far"
    assert "blocked: too far" in graph.describe()


# Thin plates like the real wooden ones (140 x 8 mm) lean in a slot; the scene's
# 20 mm deep plate stands straight, so these are added to the model here.
THIN_RADIUS, THIN_HALF = 0.070, 0.004
SLOT_Y = {1: -0.162, 2: -0.194, 3: -0.226}


def thin_plate_rack() -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = build_spec(scenario.load("dish_rack"))
    for name in ("thin_plate_a", "thin_plate_b"):
        body = spec.worldbody.add_body(
            name=f"dish_rack/{name}",
            pos=[0.6, 0.6 if name.endswith("a") else 0.8, 0.05],
        )
        body.add_freejoint(name=name)
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[THIN_RADIUS, THIN_HALF, 0],
            mass=0.06,
        )
    model = spec.compile()
    return model, mujoco.MjData(model)


def stand_plate(
    model: mujoco.MjModel, data: mujoco.MjData, name: str, slot: int, tilt: float
) -> None:
    """Stand a plate in a slot, its top tipped `tilt` degrees toward the next slot."""
    phi = math.radians(90 + tilt)
    address = model.jnt_qposadr[model.body(f"dish_rack/{name}").jntadr[0]]
    data.qpos[address : address + 3] = [
        0.230,
        SLOT_Y[slot] - math.copysign(0.004, tilt),
        0.088 + THIN_RADIUS + 0.003,
    ]
    data.qpos[address + 3 : address + 7] = [math.cos(phi / 2), math.sin(phi / 2), 0, 0]


def touched(model: mujoco.MjModel, data: mujoco.MjData, a: str, b: str) -> bool:
    for contact in data.contact[: data.ncon]:
        bodies = {
            model.body(model.geom_bodyid[g]).name
            for g in (contact.geom1, contact.geom2)
        }
        if bodies == {f"dish_rack/{a}", f"dish_rack/{b}"}:
            return True
    return False


def graph_of(model: mujoco.MjModel, data: mujoco.MjData) -> SceneGraph:
    bodies = {}
    for index in range(model.nbody):
        name = model.body(index).name
        if name.startswith("dish_rack/") and model.body_jntnum[index]:
            body = data.body(index)
            bodies[name.removeprefix("dish_rack/")] = {
                "pos": list(body.xpos),
                "xmat": list(body.xmat),
            }
    graph = from_ground_truth(scenario.load("dish_rack"), {"bodies": bodies})
    for name in ("thin_plate_a", "thin_plate_b"):
        graph.items[name].length, graph.items[name].height = (
            2 * THIN_RADIUS,
            2 * THIN_HALF,
        )
    return graph


@pytest.mark.parametrize("second_tilt", [6.0, -6.0])
def test_a_leaning_plate_decides_how_the_next_one_must_go(second_tilt: float) -> None:
    model, data = thin_plate_rack()
    mujoco.mj_forward(model, data)
    stand_plate(model, data, "thin_plate_a", 1, 6.0)
    mujoco.mj_step(model, data, nstep=1500)
    graph = graph_of(model, data)
    plate = graph.items["thin_plate_a"]
    assert graph.place_of(plate).name == "rack.slot_1"
    assert 8 < graph.lean(plate) < 20
    assert graph.leans_toward(plate).name == "rack.slot_2"
    assert graph.overhang(plate) > 0.005
    assert graph.lean_needed(graph.place("rack.slot_2")) == 1
    assert ("needs_lean", "rack.slot_2", "toward the next slot") in graph.relations()

    stand_plate(model, data, "thin_plate_b", 2, second_tilt)
    hit = False
    for _ in range(300):
        mujoco.mj_step(model, data, nstep=5)
        hit = hit or touched(model, data, "thin_plate_a", "thin_plate_b")
    assert hit == (
        second_tilt < 0
    )  # against the advice, the second plate hits the first


def test_plates_leaning_into_each_other_clash_and_a_slot_between_them_is_blocked() -> (
    None
):
    graph = SceneGraph(dish_rack_places(scenario.load("dish_rack")))
    toward_next = (0.0, -math.sin(math.radians(12)), math.cos(math.radians(12)))
    toward_previous = (0.0, math.sin(math.radians(12)), math.cos(math.radians(12)))
    centre_z = 0.088 + 0.068
    graph.items["a"] = Item(
        "a",
        "dish",
        0.230,
        -0.174,
        centre_z,
        upright=True,
        length=0.14,
        height=0.008,
        top=toward_next,
    )
    graph.items["b"] = Item(
        "b",
        "dish",
        0.230,
        -0.182,
        centre_z,
        upright=True,
        length=0.14,
        height=0.008,
        top=toward_previous,
    )
    facts = graph.relations()
    assert ("clashes_with", "a", "b") in facts and ("clashes_with", "b", "a") in facts

    graph.items["b"] = Item(
        "b",
        "dish",
        0.230,
        -0.214,
        centre_z,
        upright=True,
        length=0.14,
        height=0.008,
        top=toward_previous,
    )
    assert graph.place_of(graph.items["b"]).name == "rack.slot_3"
    assert graph.lean_needed(graph.place("rack.slot_2")) is None
    assert not graph.free(graph.place("rack.slot_2"))
    assert (
        "blocked",
        "rack.slot_2",
        "dishes lean into it from both sides",
    ) in graph.relations()


def test_a_dropped_item_seen_elsewhere_keeps_its_id_and_attempts() -> None:
    graph = SceneGraph(dish_rack_places(scenario.load("dish_rack")))
    graph.observe(
        [Item("", "fork", 0.27, 0.10, 0.008), Item("", "fork", 0.20, 0.25, 0.008)]
    )
    graph.picked("fork")
    graph.failed("fork")  # dropped on the way, 13 cm from where it was
    graph.observe(
        [Item("", "fork", 0.32, -0.02, 0.008), Item("", "fork", 0.20, 0.25, 0.008)]
    )
    assert set(graph.items) == {"fork", "fork_2"}
    assert (graph.items["fork"].x, graph.items["fork"].attempts) == (0.32, 1)
    assert graph.items["fork_2"].attempts == 0


def test_a_failed_item_not_seen_again_is_not_retried_at_its_old_spot() -> None:
    graph = SceneGraph(dish_rack_places(scenario.load("dish_rack")))
    graph.observe([Item("", "fork", 0.27, 0.10, 0.008)])
    graph.picked("fork")
    graph.failed("fork")
    graph.observe([])
    assert graph.next_move() is None
    assert graph.items["fork"].blocked == "not seen since look 1"
