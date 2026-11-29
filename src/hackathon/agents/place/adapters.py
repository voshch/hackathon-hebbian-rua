"""Teammate adapter hooks. Slots come from the scene graph (hackathon.observe).

Used only when --slots-from=teammate or --pick-from=teammate.
"""

from __future__ import annotations

from hackathon.agents.place.types import HeldItem, SlotPose


def slots_from_teammate(scenario: str) -> list[SlotPose]:
    """Destinations from the camera: the scene graph the latest `hk observe` (or an
    agent calling `hackathon.observe.observe`) saved. A slot is occupied when the
    graph would not put a plate there: something stands in it, or plates lean into
    it from both sides."""
    from hackathon.observe import latest_graph

    return slot_poses(latest_graph())


# Graph place -> (slot_id, accepts) in the names place uses.
CADDY_KINDS = ["fork", "spoon", "teaspoon", "knife", "chopstick"]


def slot_poses(graph: object) -> list[SlotPose]:
    """The graph's rack places as SlotPoses, heights as the truth stub sets them:
    plate slots at mid-wire, caddy and bays 2 cm above their floor, grid_center 1 cm
    above the lower board, between the two bays."""
    from hackathon.scene_graph import SceneGraph

    assert isinstance(graph, SceneGraph)
    poses: list[SlotPose] = []
    bays = []
    for place in graph.places:
        floor = place.surface + 0.01  # places sit 1 cm under what they hold
        occupied = not graph.free(place)
        if place.group == "slot":
            number = int(place.name.rsplit("_", 1)[1])
            poses.append(
                SlotPose(
                    f"upper_slot_{number - 1}",
                    ["plate"],
                    place.x,
                    place.y,
                    floor + place.wall / 2,
                    0.0,
                    occupied,
                )
            )
        elif place.group == "caddy":
            poses.append(
                SlotPose(
                    "caddy", CADDY_KINDS, place.x, place.y, floor + 0.02, 0.0, occupied
                )
            )
        elif place.group == "basket":
            side = place.name.rsplit("_", 1)[1]
            poses.append(
                SlotPose(
                    f"bay_{side}",
                    ["bowl"],
                    place.x,
                    place.y,
                    floor + 0.02,
                    0.0,
                    occupied,
                )
            )
            bays.append((place, floor, occupied))
    if len(bays) == 2:
        (a, floor, a_full), (b, _, b_full) = bays
        poses.append(
            SlotPose(
                "grid_center",
                ["plate", "bowl", "cup", "mug"],
                (a.x + b.x) / 2,
                (a.y + b.y) / 2,
                floor + 0.01,
                0.0,
                a_full or b_full,
            )
        )
    return poses


def held_item_from_teammate(scenario: str, item_id: str | None = None) -> HeldItem:
    """Call your teammate's pick module and map into a HeldItem.

    Replace the body of this function. Do not change the signature place uses.
    """
    raise NotImplementedError(
        "held_item_from_teammate: wire your teammate's pick result here "
        f"(scenario={scenario!r}, item_id={item_id!r})"
    )
