"""Scene graph for the dish-rack task: items and designated places are nodes,
relations between them are computed from geometry, and the goal is the set of
relations that must hold when the task is done.

Perception fills items (kind, pose, size); code derives `in`, `on_top_of`,
`held_by` and slot occupancy, so the planner reasons over facts rather than raw
coordinates. The graph remembers what the camera cannot see right now: an item
in the gripper, or one set down where the rack hides it.
"""

import itertools
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from hackathon.scenario import Scenario

# Kinds we handle, and the aliases a detector or the scene uses for them.
KINDS = ("dish", "bowl", "cup", "fork", "spoon", "chopstick", "knife", "other")
CUTLERY = frozenset({"fork", "spoon", "chopstick", "knife"})
ALIASES = {
    "plate": ("dish", ""),
    "deep plate": ("dish", ""),
    "deep_plate": ("dish", ""),
    "shallow bowl": ("bowl", "shallow"),
    "shallow_bowl": ("bowl", "shallow"),
    "deep bowl": ("bowl", "deep"),
    "deep_bowl": ("bowl", "deep"),
    "mug": ("cup", "handle"),
    "plastic cup": ("cup", "plain"),
    "plastic_cup": ("cup", "plain"),
    "teaspoon": ("spoon", "tea"),
    "chopsticks": ("chopstick", ""),
}
# Where each kind belongs: a place group. Cups have no rule in the scenario yet.
DESTINATIONS = {
    "dish": "slot",
    "bowl": "basket",
    "cup": "basket",
    "fork": "caddy",
    "spoon": "caddy",
    "chopstick": "caddy",
    "knife": "caddy",
}
# A dish only counts as racked standing up in its slot.
UPRIGHT_KINDS = frozenset({"dish"})
# Picking order: small, low things first, so they are out of the way of the big
# ones. Cups go last: the scenario gives them no place, and the basket fits only
# the two bowls.
ORDER = ("fork", "spoon", "knife", "chopstick", "bowl", "dish", "cup")
# Footprints (length, width, height) in meters for a detector that gives none,
# measured from the dish_rack meshes (the sim stand-ins, not real kitchenware).
SIZES = {
    "dish": (0.110, 0.110, 0.020),
    "bowl": (0.090, 0.090, 0.050),
    "cup": (0.060, 0.070, 0.080),
    "fork": (0.100, 0.022, 0.010),
    "spoon": (0.090, 0.026, 0.010),
    "chopstick": (0.110, 0.010, 0.009),
    "knife": (0.100, 0.016, 0.010),
    "other": (0.090, 0.070, 0.035),
}
MATCH_METERS = 0.05
ABOVE_METERS = 0.004
MAX_ATTEMPTS = 2
UPRIGHT_NORMAL_Z = 0.5
# Below this a dish counts as standing straight.
MIN_LEAN_DEGREES = 2.0
# Meters from a dish body's origin to its centre along its normal, per scene body:
# the deep plate's origin is on its bottom face.
ORIGIN_TO_CENTRE = {"deep_plate": 0.010}
# True sizes of scene bodies SIZES does not fit: the thin wooden test plates.
BODY_SIZES = {"thin_plate": (0.140, 0.140, 0.008)}


def kind_of(name: str) -> tuple[str, str]:
    """(kind, variant) for a detector label or scene body name, such as "mug"."""
    text = name.strip().lower().replace("-", " ")
    for alias in sorted(ALIASES, key=len, reverse=True):
        if alias in text:
            return ALIASES[alias]
    if "cup" in text:
        plain = "handle" not in text or "no handle" in text or "without" in text
        return "cup", "plain" if plain else "handle"
    for kind in KINDS:
        if kind in text:
            return kind, ""
    return "other", ""


@dataclass
class Item:
    """One movable thing. x, y is its center, z the height of its lowest point,
    yaw the direction of its long axis in degrees, all in the robot base frame."""

    id: str
    kind: str
    x: float
    y: float
    z: float = 0.0
    yaw: float = 0.0
    variant: str = ""
    upright: bool = False
    length: float = 0.0
    width: float = 0.0
    height: float = 0.0
    seen: int = 0
    source: str = "camera"
    attempts: int = 0
    blocked: str = ""
    # For a dish: the unit vector in its plane pointing to its top rim, world frame.
    # Standing straight it is (0, 0, 1); leaning, it tips toward a neighbour slot.
    top: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        length, width, height = SIZES.get(self.kind, SIZES["other"])
        self.length = self.length or length
        self.width = self.width or width
        self.height = self.height or height

    def corners(self) -> list[tuple[float, float]]:
        """The footprint rectangle seen from above."""
        ux, uy = math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw))
        half_l, half_w = self.length / 2, self.width / 2
        return [
            (
                self.x + a * half_l * ux - b * half_w * uy,
                self.y + a * half_l * uy + b * half_w * ux,
            )
            for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))
        ]

    def __str__(self) -> str:
        variant = f" ({self.variant})" if self.variant else ""
        return f"{self.id}{variant} at ({self.x:.3f}, {self.y:.3f}, {self.z:.3f}) yaw {self.yaw:.0f}"


@dataclass(frozen=True)
class Place:
    """A designated region: the tray, a rack slot, a basket half, the caddy.
    An item is in it when its center lies inside and its low point in [z_lo, z_hi]."""

    name: str
    group: str
    x: float
    y: float
    size_x: float
    size_y: float
    z_lo: float
    z_hi: float
    capacity: int
    # A slot's wire height above its floor: a leaning dish rests on the wire's top.
    wall: float = 0.0

    @property
    def surface(self) -> float:
        """Height things are set down on."""
        return self.z_lo

    def holds(self, item: Item, margin: float = 0.005) -> bool:
        """A standing dish is held where its bottom edge is: a leaning plate's centre
        drifts over the next slot while its foot stays in its own."""
        x, y, z = item.x, item.y, item.z
        if item.top is not None:
            x, y, z = (
                v - item.length / 2 * t
                for v, t in zip((x, y, z), item.top, strict=True)
            )
        return (
            abs(x - self.x) <= self.size_x / 2 + margin
            and abs(y - self.y) <= self.size_y / 2 + margin
            and self.z_lo - margin <= z <= self.z_hi
        )


def _overlap(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> bool:
    """Separating-axis test for two convex footprints."""
    for polygon in (a, b):
        for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
            axis = (y1 - y2, x2 - x1)
            pa = [axis[0] * x + axis[1] * y for x, y in a]
            pb = [axis[0] * x + axis[1] * y for x, y in b]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


@dataclass
class SceneGraph:
    places: list[Place]
    items: dict[str, Item] = field(default_factory=dict)
    holding: str | None = None
    look: int = 0

    def place(self, name: str) -> Place:
        for place in self.places:
            if place.name == name:
                return place
        raise KeyError(f"no place {name!r}, have {[p.name for p in self.places]}")

    def place_of(self, item: Item) -> Place | None:
        """The most specific place holding the item: rack places before the tray."""
        if item.id == self.holding:
            return None
        inside = [place for place in self.places if place.holds(item)]
        inside.sort(key=lambda place: place.size_x * place.size_y)
        return inside[0] if inside else None

    def occupants(self, place: Place) -> list[Item]:
        return [item for item in self.items.values() if self.place_of(item) == place]

    def free(self, place: Place) -> bool:
        """Room left, and for a slot, no neighbours leaning into it from both sides."""
        if len(self.occupants(place)) >= place.capacity:
            return False
        return place.group != "slot" or self.lean_needed(place) is not None

    # Leaning dishes in the slots

    def slots(self) -> list[Place]:
        """The rack's slots in their order along the rack."""
        return [place for place in self.places if place.group == "slot"]

    def slot_axis(self) -> tuple[float, float] | None:
        """Unit direction from the first slot toward the next ones."""
        slots = self.slots()
        if len(slots) < 2:
            return None
        dx, dy = slots[1].x - slots[0].x, slots[1].y - slots[0].y
        length = math.hypot(dx, dy)
        return dx / length, dy / length

    def lean(self, item: Item) -> float:
        """Degrees a dish's top tips along the slot order: positive toward the next
        slot, negative toward the previous one, 0 standing straight or unknown."""
        axis = self.slot_axis()
        if item.top is None or axis is None:
            return 0.0
        along = item.top[0] * axis[0] + item.top[1] * axis[1]
        return math.degrees(math.atan2(along, item.top[2]))

    def leans_toward(self, item: Item) -> Place | None:
        """The neighbouring slot a dish in a slot leans toward, if it leans."""
        place, slots = self.place_of(item), self.slots()
        lean = self.lean(item)
        if place not in slots or abs(lean) < MIN_LEAN_DEGREES:
            return None
        index = slots.index(place) + (1 if lean > 0 else -1)
        return slots[index] if 0 <= index < len(slots) else None

    def overhang(self, item: Item) -> float:
        """Meters the dish's top rim reaches past the wire into the slot it leans
        toward (0 when it does not reach it)."""
        place, neighbour, axis = (
            self.place_of(item),
            self.leans_toward(item),
            self.slot_axis(),
        )
        if place is None or neighbour is None or axis is None:
            return 0.0
        side = 1.0 if self.lean(item) > 0 else -1.0
        lean = math.radians(abs(self.lean(item)))
        centre = side * ((item.x - place.x) * axis[0] + (item.y - place.y) * axis[1])
        rim = (
            centre + item.length / 2 * math.sin(lean) + item.height / 2 * math.cos(lean)
        )
        pitch = math.dist((place.x, place.y), (neighbour.x, neighbour.y))
        opening = abs(axis[0]) * neighbour.size_x + abs(axis[1]) * neighbour.size_y
        return max(0.0, rim - (pitch - opening / 2))

    def lean_needed(self, place: Place) -> int | None:
        """How a dish set into this slot has to lean: +1 toward the next slot, -1
        toward the previous one, 0 either way, None when neighbours lean into it
        from both sides. A dish going in against a neighbour's overhang hits its rim."""
        needed = 0
        for item in self.items.values():
            if self.leans_toward(item) != place or self.overhang(item) <= 0:
                continue
            direction = 1 if self.lean(item) > 0 else -1
            if needed and needed != direction:
                return None
            needed = direction
        return needed

    def covered(self, item: Item) -> list[Item]:
        """Items resting on top of this one, so they have to go first. Only items
        in the same place count: the caddy's contents are higher than a plate on
        the tray next to it, but not on it."""
        if item.id == self.holding:
            return []
        below = self.place_of(item)
        return [
            other
            for other in self.items.values()
            if other is not item
            and other.id != self.holding
            and other.z > item.z + ABOVE_METERS
            and self.place_of(other) == below
            and _overlap(other.corners(), item.corners())
        ]

    def satisfied(self, item: Item) -> bool:
        group = DESTINATIONS.get(item.kind)
        if group is None:
            return True
        place = self.place_of(item)
        upright_ok = item.upright or item.kind not in UPRIGHT_KINDS
        return place is not None and place.group == group and upright_ok

    def missing(self, item: Item) -> bool:
        """The camera saw the item before but not in the latest look: it was moved,
        taken, or is hidden. Its last place is kept; a later sighting there brings
        it back under the same id."""
        return item.source == "camera" and 0 < item.seen < self.look

    def unmet(self) -> list[Item]:
        """Items not yet where the goal wants them, in picking order."""
        rank = {kind: index for index, kind in enumerate(ORDER)}
        waiting = [item for item in self.items.values() if not self.satisfied(item)]
        return sorted(
            waiting, key=lambda item: (rank.get(item.kind, len(ORDER)), item.id)
        )

    def done(self) -> bool:
        return not self.unmet()

    def next_move(
        self, reach: Callable[[Item, Place], str] | None = None
    ) -> tuple[Item, Place] | None:
        """The item to move next and its free destination, or None when nothing can go.

        A held item comes first; otherwise the first unmet item that nothing rests on,
        that has not failed MAX_ATTEMPTS times, that the latest look saw (see
        `missing`), and whose destination has room.
        `reach` returns why the arm cannot do a move ("" when it can); such an item
        is marked blocked with that reason and skipped, and checked again next call.
        """
        candidates = self.unmet()
        if self.holding is not None:
            candidates = [item for item in candidates if item.id == self.holding]
        for item in candidates:
            item.blocked = ""
            if item.attempts >= MAX_ATTEMPTS or self.covered(item):
                continue
            if self.missing(item):
                item.blocked = f"not seen since look {item.seen}"
                continue
            group = DESTINATIONS[item.kind]
            for place in self.places:
                if place.group == group and self.free(place):
                    item.blocked = reach(item, place) if reach else ""
                    if not item.blocked:
                        return item, place
                    break
        return None

    def relations(self) -> list[tuple[str, str, str]]:
        """Facts as (relation, subject, object) triples."""
        facts = []
        for item in self.items.values():
            if item.id == self.holding:
                facts.append(("held_by", item.id, "gripper"))
                continue
            place = self.place_of(item)
            facts.append(("in", item.id, place.name if place else "table"))
            if self.missing(item):
                facts.append(("missing", item.id, f"not seen since look {item.seen}"))
            if item.kind in UPRIGHT_KINDS and item.upright:
                facts.append(("is", item.id, "upright"))
            facts.extend(
                ("on_top_of", other.id, item.id) for other in self.covered(item)
            )
            neighbour = self.leans_toward(item)
            if neighbour is not None:
                facts.append(
                    (
                        "leans_toward",
                        item.id,
                        f"{neighbour.name} ({self.lean(item):+.0f} deg)",
                    )
                )
                if (over := self.overhang(item)) > 0:
                    facts.append(
                        (
                            "overhangs",
                            item.id,
                            f"{neighbour.name} by {over * 1000:.0f} mm",
                        )
                    )
                    facts.extend(
                        ("clashes_with", item.id, other.id)
                        for other in self.occupants(neighbour)
                        if self.leans_toward(other) == self.place_of(item)
                    )
        for place in self.places:
            if place.group != "tray":
                count = len(self.occupants(place))
                facts.append(("holds", place.name, f"{count}/{place.capacity}"))
            if place.group == "slot" and len(self.occupants(place)) < place.capacity:
                needed = self.lean_needed(place)
                if needed is None:
                    facts.append(
                        ("blocked", place.name, "dishes lean into it from both sides")
                    )
                elif needed:
                    toward = "next" if needed > 0 else "previous"
                    facts.append(
                        ("needs_lean", place.name, f"toward the {toward} slot")
                    )
        return facts

    # Updates

    def observe(self, seen: list[Item]) -> None:
        """Merge one look. A sighting is a known item of the same kind and variant
        within MATCH_METERS; failing that, one of that kind this look did not see,
        anywhere (it was moved, for instance knocked or dropped by a failed pick),
        so it keeps its id and failed attempts; else a new item. Items the arm
        placed are never taken over this way, and a standing dish is never matched
        with a lying one. Unseen items stay, as `missing`."""
        self.look += 1
        claimed: set[str] = set()
        unmatched = []
        for sighting in seen:
            match = self._match(sighting, claimed, MATCH_METERS)
            if match is None:
                unmatched.append(sighting)
            else:
                self._take(sighting, match.id, match.attempts, claimed)
        for sighting in unmatched:
            match = self._match(sighting, claimed, math.inf, moved=True)
            if match is None:
                new = self._new_id(sighting.kind, sighting.variant)
                self._take(sighting, new, 0, claimed)
            else:
                self._take(sighting, match.id, match.attempts, claimed)

    def _match(
        self, sighting: Item, claimed: set[str], within: float, moved: bool = False
    ) -> Item | None:
        known = [
            item
            for item in self.items.values()
            if item.kind == sighting.kind
            and item.variant == sighting.variant
            and item.id not in claimed
            and item.id != self.holding
            and math.dist((item.x, item.y), (sighting.x, sighting.y)) <= within
            and (
                not moved
                or (item.source != "placed" and item.upright == sighting.upright)
            )
        ]
        return min(
            known,
            key=lambda item: math.dist((item.x, item.y), (sighting.x, sighting.y)),
            default=None,
        )

    def _take(
        self, sighting: Item, item_id: str, attempts: int, claimed: set[str]
    ) -> None:
        sighting.id, sighting.seen, sighting.attempts = item_id, self.look, attempts
        self.items[item_id] = sighting
        claimed.add(item_id)

    def _new_id(self, kind: str, variant: str) -> str:
        base = f"{kind}_{variant}" if variant else kind
        if base not in self.items:
            return base
        number = 2
        while f"{base}_{number}" in self.items:
            number += 1
        return f"{base}_{number}"

    def picked(self, item_id: str) -> None:
        self.holding = item_id
        self.items[item_id].source = "gripper"

    def placed(self, item_id: str, place: Place, upright: bool = False) -> None:
        """The item was set down in place; trust that until a look says otherwise."""
        item = self.items[item_id]
        item.x, item.y, item.z = place.x, place.y, place.surface
        item.upright = upright
        item.source = "placed"
        self.holding = None

    def failed(self, item_id: str) -> None:
        """A pick or place of the item failed; after MAX_ATTEMPTS it is skipped.
        Where it ended up is for the next look to say: until seen it is `missing`."""
        self.items[item_id].attempts += 1
        self.items[item_id].source = "camera"
        if self.holding == item_id:
            self.holding = None

    # Output

    def describe(self) -> str:
        """The graph as short text for a planner prompt or a log."""
        lines = [f"look {self.look}, holding {self.holding or 'nothing'}"]
        for item in self.items.values():
            stale = (
                "" if item.seen in (0, self.look) else f", last seen look {item.seen}"
            )
            blocked = f", blocked: {item.blocked}" if item.blocked else ""
            lines.append(f"item {item} [{item.source}{stale}{blocked}]")
        lines += [
            f"{relation}({subject}, {obj})"
            for relation, subject, obj in self.relations()
        ]
        unmet = [f"{item.id} -> {DESTINATIONS[item.kind]}" for item in self.unmet()]
        lines.append(f"goal unmet: {', '.join(unmet) or 'none'}")
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps(
            {
                "places": [asdict(place) for place in self.places],
                "items": [asdict(item) for item in self.items.values()],
                "holding": self.holding,
                "look": self.look,
                "relations": self.relations(),
            },
            indent=1,
        )

    @classmethod
    def from_json(cls, text: str) -> "SceneGraph":
        """A saved graph, or a hand-written places file for the real rack."""
        data = json.loads(text)
        return cls(
            places=[Place(**place) for place in data["places"]],
            items={item["id"]: Item(**item) for item in data.get("items", [])},
            holding=data.get("holding"),
            look=data.get("look", 0),
        )


# The dish_rack scene


def _box(scenario: Scenario, name: str) -> tuple[list[float], list[float]]:
    for item in scenario.objects:
        if item.name == name:
            position = (
                list(item.pos) if len(item.pos) == 3 else [*item.pos, item.height / 2]
            )
            return position, list(item.size)
    raise ValueError(f"scenario {scenario.name} has no {name}")


def dish_rack_places(scenario: Scenario) -> list[Place]:
    """Tray, upper-tier slots between the tines, the two basket halves and the
    caddy, measured from the scenario's rack boxes."""
    tray, tray_size = _box(scenario, "tray_floor")
    tray_top = tray[2] + tray_size[2] / 2
    places = [
        Place(
            "tray",
            "tray",
            tray[0],
            tray[1],
            tray_size[0],
            tray_size[1],
            tray_top - 0.01,
            tray_top + 0.06,
            99,
        )
    ]

    board, board_size = _box(scenario, "rack_upper_board")
    board_top = board[2] + board_size[2] / 2
    board_bottom = board[2] - board_size[2] / 2
    tines = sorted(
        (
            _box(scenario, item.name)
            for item in scenario.objects
            if item.name.startswith("rack_tine_")
        ),
        key=lambda tine: -tine[0][1],
    )
    for number, ((near, near_size), (far, far_size)) in enumerate(
        itertools.pairwise(tines), 1
    ):
        y_hi, y_lo = near[1] - near_size[1] / 2, far[1] + far_size[1] / 2
        places.append(
            Place(
                f"rack.slot_{number}",
                "slot",
                near[0],
                (y_hi + y_lo) / 2,
                near_size[0],
                y_hi - y_lo,
                board_top - 0.01,
                board_top + 0.2,
                1,
                min(near[2] + near_size[2] / 2, far[2] + far_size[2] / 2) - board_top,
            )
        )

    lower, lower_size = _box(scenario, "rack_lower_board")
    lower_top = lower[2] + lower_size[2] / 2
    split, _ = _box(scenario, "rack_bowl_split")
    y_near, y_far = lower[1] + lower_size[1] / 2, lower[1] - lower_size[1] / 2
    for name, (y_hi, y_lo) in (
        ("near", (y_near, split[1])),
        ("far", (split[1], y_far)),
    ):
        places.append(
            Place(
                f"rack.basket_{name}",
                "basket",
                lower[0],
                (y_hi + y_lo) / 2,
                lower_size[0],
                y_hi - y_lo,
                lower_top - 0.01,
                board_bottom,
                1,  # a half is 145 x 97 mm: one bowl (84-90 mm), not two
            )
        )

    floor, floor_size = _box(scenario, "rack_caddy_floor")
    front, front_size = _box(scenario, "rack_caddy_front")
    back, back_size = _box(scenario, "rack_caddy_back")
    near, near_size = _box(scenario, "rack_caddy_near")
    far, far_size = _box(scenario, "rack_caddy_far")
    x_lo, x_hi = front[0] + front_size[0] / 2, back[0] - back_size[0] / 2
    y_lo, y_hi = far[1] + far_size[1] / 2, near[1] - near_size[1] / 2
    floor_top = floor[2] + floor_size[2] / 2
    wall_top = near[2] + near_size[2] / 2
    places.append(
        Place(
            "rack.caddy",
            "caddy",
            (x_lo + x_hi) / 2,
            (y_lo + y_hi) / 2,
            x_hi - x_lo,
            y_hi - y_lo,
            floor_top - 0.002,
            wall_top,
            6,
        )
    )
    return places


def from_ground_truth(scenario: Scenario, record: dict[str, object]) -> SceneGraph:
    """The graph the simulator's own poses give (`objects.json`), for checks and tests.
    Mesh sizes are the rough SIZES, and an item's z is its body origin."""
    graph = SceneGraph(dish_rack_places(scenario), look=1)
    bodies: dict[str, dict[str, list[float]]] = record.get("bodies", {})  # type: ignore[assignment]
    for name, body in sorted(bodies.items()):
        kind, variant = kind_of(name)
        x, y, z = body["pos"]
        xmat = body["xmat"]
        top = None
        if kind == "dish":
            # Local +z is a dish's normal; its rim top is "up" within its own plane.
            normal = (xmat[2], xmat[5], xmat[8])
            offset = ORIGIN_TO_CENTRE.get(name, 0.0)
            x, y, z = (v + offset * n for v, n in zip((x, y, z), normal, strict=True))
            up = [(1.0 if i == 2 else 0.0) - normal[2] * normal[i] for i in range(3)]
            size = math.sqrt(sum(v * v for v in up))
            top = tuple(v / size for v in up) if size > 1e-6 else None
        graph.items[name] = Item(
            id=name,
            kind=kind,
            variant=variant,
            x=x,
            y=y,
            z=z,
            yaw=math.degrees(math.atan2(xmat[3], xmat[0])),
            upright=abs(xmat[8]) < UPRIGHT_NORMAL_Z,
            seen=1,
            source="simulator",
            top=top,  # type: ignore[arg-type]
        )
        for prefix, (length, width, height) in BODY_SIZES.items():
            if name.startswith(prefix):
                item = graph.items[name]
                item.length, item.width, item.height = length, width, height
    return graph
