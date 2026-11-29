"""Rack the table through the scene graph: look, choose, act, check, learn.

Each step starts with `hackathon.observe.observe()`, the same look `hk observe`
runs: the arm visits the saved camera poses, the wrist frames go to Gemini, and the
scene graph merges what they show into what it already knows. The graph names the
next item and its destination (which slot, and which lean the plate needs there).

The arm acts through the teach agent, as the racker branch does: "pick up the
fork", then "put the fork in the utensil caddy and release it", with the graph's
positions and needed lean given to Gemini as context. A pick or place that worked
and was not yet known is kept in the knowledge base (`/keep`), so the next one runs
from it; one that failed is dropped (`/drop`) and counts as a failed attempt in the
graph. Whether something is held: close the gripper fully and see whether RUA
reports the jaws stopped on it.

    hk solve rack_ducanh            rack forever, looking every 10 s when nothing is left
    hk solve rack_ducanh look       one look, its facts, and the simulator's truth
    hk solve rack_ducanh scripted   the scripted motions instead of teach (simulator)
    hk solve rack_ducanh steps=2    stop after two steps

Every step is written to the run record: the frames, the decision, the outcome, the
graph, and, on the simulator, the ground-truth judge (never used to decide).
"""

import asyncio
import json
import time
from pathlib import Path

from google.genai import types

from hackathon import kb, skills
from hackathon.agent import Context
from hackathon.agents.dish_shiny.dish_rack import (
    DEFAULTS,
    EffortLimit,
    choose_side,
    pinch,
    put,
    recover,
    rim_tool,
)
from hackathon.agents.dish_shiny.dish_rack import Item as Dish
from hackathon.agents.dish_shiny.plan import reach_reason
from hackathon.agents.rack_ducanh import cutlery
from hackathon.agents.teach.agent import Teach
from hackathon.observe import ON_TABLE_Z, observe
from hackathon.rehearse import ARM
from hackathon.scene_graph import (
    CUTLERY,
    Item,
    Place,
    SceneGraph,
    dish_rack_places,
    from_ground_truth,
)
from hackathon.watch import teed

MAX_STEPS = 16
SCAN_INTERVAL_SECONDS = 10.0  # watch mode: time between looks when nothing is left
CLOSE_SPEED = 0.4  # rad/s for the closing that checks whether something is held
# One wording per kind of destination: a kept place is filed under its words, so a
# fixed wording lets the next item of that kind reuse it. Where exactly goes to
# Gemini as context instead.
PUT = {
    "caddy": "put the {name} in the purple-rimmed cup",
    "slot": "put the {name} in the dish rack",
    "basket": "put the {name} in the drying spot",
}
# Diameter and thickness of plates that stand in the rack: the thin wooden plates
# (140 x 8 mm in dish_rack_lean); the real ones are in real_rack.
STANDING_PLATE = (0.140, 0.008)
SHAPES = {
    ("dish", ""): DEFAULTS[0],
    ("bowl", "shallow"): DEFAULTS[1],
    ("bowl", "deep"): DEFAULTS[2],
}


class RackDucanh(Teach):
    """Scene graph decides, teach acts and learns, a fresh look after every move."""

    model = "gemini-4-hydrogen"
    task = "rack"

    def __init__(self, context: Context) -> None:
        super().__init__(context)
        scenario = context.scenario
        self._sim = scenario is not None and scenario.name.startswith("dish_rack")
        # One graph per session: in hk solve -i it remembers across lines. On the
        # real rack the first look finds the rack and fills in its places.
        self._graph = SceneGraph(dish_rack_places(scenario) if self._sim else [])  # type: ignore[arg-type]
        self._steps = 0
        self._hand = context.lease.arm(ARM)
        self._scripted = "scripted" in context.args

    async def solve(self, task: str) -> None:
        if task.startswith("/"):  # teach's own commands: /keep, /drop, /show, /help
            await super().solve(task)
            return
        with teed(self.context.record / "output.log"):  # what hk watch shows
            await self._rack()

    async def _rack(self) -> None:
        context = self.context
        if self._scripted and not self._sim:
            raise RuntimeError("the scripted motions run on the dish_rack simulation")
        graph, hand = self._graph, self._hand
        log = context.record / "steps.jsonl"
        started = time.monotonic()
        if "look" in context.args:
            await self._look_only(graph, log)
            return
        watching = not any(arg.startswith("steps=") for arg in context.args)
        limit = next(
            (int(arg[6:]) for arg in context.args if arg.startswith("steps=")),
            MAX_STEPS,
        )
        last = self._steps + limit
        while watching or self._steps < last:
            self._steps += 1
            step = self._steps
            try:
                frame = await self._look(graph, step)
            except Exception as error:
                if not watching:
                    raise
                print(f"step {step}: look failed ({error})", flush=True)
                frame = None
            move = graph.next_move(
                self._reach if self._scripted else self._reach_anything
            )
            entry: dict[str, object] = {
                "step": step,
                "frame": frame,
                "graph": graph.describe(),
                "facts": graph.relations(),
                "unmet": [item.id for item in graph.unmet()],
                "move": None if move is None else [move[0].id, move[1].name],
                "blocked": {i.id: i.blocked for i in graph.items.values() if i.blocked},
            }
            if move is None and not self._scripted:
                print(f"step {step}: no rack move, picking the fork anyway", flush=True)
                try:
                    outcome = await self._fork_to_cup()
                except Exception as error:
                    if not watching:
                        raise
                    outcome = f"error: {error}"
                print(f"  {outcome}", flush=True)
                try:
                    await self._home(hand)
                except Exception as error:
                    if not watching:
                        raise
                    print(f"  cannot get home ({error}), looking again", flush=True)
                _append(log, entry | {"outcome": f"fork fallback: {outcome}"})
                if outcome == "ok":
                    continue
            if move is None:
                entry |= {
                    "outcome": "wait" if watching else "stop",
                    "truth": self._judge(),
                    "seconds": time.monotonic() - started,
                }
                _append(log, entry)
                left = ", ".join(entry["unmet"]) or "nothing"  # type: ignore[arg-type]
                if not watching:
                    print(
                        f"step {step}: nothing left to move (unmet: {left})", flush=True
                    )
                    return
                print(
                    f"step {step}: nothing to move (unmet: {left}), looking again in"
                    f" {SCAN_INTERVAL_SECONDS:.0f} s",
                    flush=True,
                )
                await asyncio.sleep(SCAN_INTERVAL_SECONDS)
                continue
            item, place = move
            print(f"step {step}: {item} -> {place.name}", flush=True)
            try:
                if self._scripted:
                    outcome = await self._act(graph, hand, item, place)
                else:
                    outcome = await self._act_taught(graph, item, place)
            except Exception as error:
                if not watching:
                    raise
                outcome = f"error: {error}"
            if outcome == "ok":
                graph.placed(item.id, place, upright=item.kind == "dish")
            else:
                graph.failed(item.id)
                if outcome == "effort_limit":
                    await recover(context.station, hand, ARM, stuck=True)
                await hand.set_gripper(0.8)
            print(f"  {outcome}", flush=True)
            try:
                await self._home(hand)
            except Exception as error:
                if not watching:
                    raise
                print(f"  cannot get home ({error}), looking again", flush=True)
            entry |= {
                "outcome": outcome,
                "attempts": graph.items[item.id].attempts,
                "truth": self._judge(),
                "seconds": time.monotonic() - started,
            }
            _append(log, entry)
        print(f"stopped after {limit} steps", flush=True)

    async def _act_taught(self, graph: SceneGraph, item: Item, place: Place) -> str:
        """Pick and place through teach, as the racker branch does; keep what worked
        and was new, drop what failed. Returns ok or why not."""
        name = spoken(item)
        pick = f"pick up the {name}"
        await self._fresh_turn(where_to(graph, item, place))
        known_pick = self._knows(name, pick)
        print(f"  teach: {pick!r}{' (known)' if known_pick else ''}", flush=True)
        await Teach.solve(self, pick)
        if not await self._holding():
            await Teach.solve(self, "/drop")
            return "nothing held after the pick"
        graph.picked(item.id)
        await Teach.solve(self, "/drop" if known_pick else f"/keep {pick}")

        put = PUT[place.group].format(name=name)
        await self._fresh_turn(where_to(graph, item, place, held=True))
        known_put = self._knows(name, put)
        print(f"  teach: {put!r}{' (known)' if known_put else ''}", flush=True)
        await Teach.solve(self, put)
        if await self._holding():
            await Teach.solve(self, "/drop")
            return "still holding after the place"
        await Teach.solve(self, "/drop" if known_put else f"/keep {put}")
        return "ok"

    async def _fork_to_cup(self) -> str:
        """Without a rack move, pick the fork and put it in the purple-rimmed cup through teach."""
        await self._fresh_turn("No rack move. Pick the fork and put it in the purple-rimmed cup.")
        await Teach.solve(self, "pick up the fork")
        if not await self._holding():
            await Teach.solve(self, "/drop")
            return "nothing held after the pick"
        await Teach.solve(self, "/drop")
        await Teach.solve(self, "put the fork in the purple-rimmed cup")
        held = await self._holding()
        await Teach.solve(self, "/drop")
        return "still holding after the place" if held else "ok"

    async def _fresh_turn(self, context: str) -> None:
        """Forget teach's steps and Gemini's chat so far, then give Gemini what the
        scene graph knows about this move."""
        await Teach.solve(self, "/drop")
        self._history.clear()
        self._latest_view = None
        self._revisions = {}
        self._history.append(
            types.Content(role="user", parts=[types.Part.from_text(text=context)])
        )

    def _knows(self, name: str, task: str) -> bool:
        """Whether the knowledge base already holds this task for this object."""
        entry = kb.load_object(kb.key(name))
        if entry is None:
            return False
        return kb.key(kb.task_key(task, entry.name).replace("_", " ")) in entry.tasks

    async def _holding(self) -> bool:
        """Something is held: closing the gripper fully, RUA reports the jaws stopped
        on it. The opening alone cannot tell held from half open: a release leaves
        the gripper at 0.4 with nothing in it (racker's check, and a first version of
        this one, read that as holding)."""
        closed = await self._hand.set_gripper(0.0, max_joint_speed=CLOSE_SPEED)
        return "holding" in str(getattr(closed, "detail", ""))

    def _reach_anything(self, item: Item, place: Place) -> str:
        """Why the arm cannot reach the item or its destination, "" when it can."""
        reasons = (
            reach_reason(item.x, item.y, "pick"),
            reach_reason(place.x, place.y, "set-down"),
        )
        return "; ".join(reason for reason in reasons if reason)

    async def _look_only(self, graph: SceneGraph, log: Path) -> None:
        """`hk solve rack_ducanh look`: one look, what the graph decides from it, and
        on the simulator the same facts from ground truth beside it. No motion."""
        frame = await self._look(graph, 1)
        rack = ("leans_toward", "overhangs", "clashes_with", "needs_lean", "blocked")
        seen = [f"{r}({s}, {o})" for r, s, o in graph.relations() if r in rack]
        print(
            "from the camera:\n  " + "\n  ".join(seen or ["no leaning plates"]),
            flush=True,
        )
        truth = self._truth_graph()
        known = [
            f"{r}({s}, {o})"
            for r, s, o in (truth.relations() if truth else [])
            if r in rack
        ]
        print(
            "simulator truth:\n  " + "\n  ".join(known or ["no leaning plates"]),
            flush=True,
        )
        _append(
            log,
            {
                "step": 1,
                "frame": frame,
                "graph": graph.describe(),
                "facts": graph.relations(),
                "move": None,
                "outcome": "look only",
                "truth": self._judge(),
            },
        )

    async def _look(self, graph: SceneGraph, step: int) -> str:
        """One observe from the saved poses; returns the last frame's name."""
        frames = await observe(
            self.context,
            graph,
            step,
            STANDING_PLATE if self._sim else None,
            home=lambda: self._home(self._hand),
        )
        return frames[-1]

    def _reach(self, item: Item, place: Place) -> str:
        """Why the arm cannot pick the item or set it down, "" when it can: the
        tool poses of dish_shiny's motions against its measured reach band."""
        if item.kind in CUTLERY:
            target = cutlery.grip(item.kind, item.x, item.y, item.yaw)
            reasons = (reach_reason(target.x, target.y, "pick"),)
        else:
            shape = SHAPES.get((item.kind, item.variant))
            if shape is None:
                return f"no motion for {item.kind} {item.variant}".strip()
            dish = Dish(
                shape.name,
                shape.kind,
                item.x,
                item.y,
                shape.radius,
                shape.height,
                place.x,
                place.y,
            )
            side = choose_side(dish)
            px, py, _ = rim_tool(dish.x, dish.y, dish, side)
            dx, dy, _ = rim_tool(place.x, place.y, dish, side)
            reasons = (reach_reason(px, py, "pick"), reach_reason(dx, dy, "set-down"))
        return "; ".join(reason for reason in reasons if reason)

    async def _act(
        self, graph: SceneGraph, hand: object, item: Item, place: Place
    ) -> str:
        """One pick and place: the cutlery motion, or dish_shiny's rim pinch for dishes. Returns ok or why not."""
        station = self.context.station
        try:
            if item.kind in CUTLERY:
                picked = await cutlery.pick(
                    hand, item.kind, item.x, item.y, ON_TABLE_Z, item.yaw
                )
                if picked != "ok":
                    return picked
                graph.picked(item.id)
                return await cutlery.stand_in_caddy(station, hand)
            shape = SHAPES.get((item.kind, item.variant))
            if shape is None:
                return f"no motion for {item.kind} {item.variant}".strip()
            dish = Dish(
                shape.name,
                shape.kind,
                item.x,
                item.y,
                shape.radius,
                shape.height,
                place.x,
                place.y,
            )
            pinched = await pinch(hand, station, hand, ARM, dish)
            if pinched.outcome != "held" or pinched.orientation is None:
                return pinched.outcome
            graph.picked(item.id)
            await put(
                hand,
                dish,
                pinched.orientation,
                station,
                hand,
                ARM,
                pinched.side_degrees,
            )
            return "ok"
        except EffortLimit:
            return "effort_limit"

    async def _home(self, hand: object) -> None:
        """Rehome, then the recorded reset pose: camera top-down with its image upright."""
        rehomed = await hand.rehome()
        if not rehomed.completed:
            await recover(self.context.station, hand, ARM, stuck=True)
            rehomed = await hand.rehome()
            if not rehomed.completed:
                raise RuntimeError(f"cannot get home: {rehomed.detail}")
        reset = skills.match("reset")
        if reset is None or not await skills.run(
            reset, self.context.station, self.context.lease
        ):
            print("  reset to the camera-upright pose did not complete", flush=True)

    def _truth_graph(self) -> SceneGraph | None:
        """The simulator's ground truth as a graph, for the record only."""
        from hackathon.service import objects_file

        if not self._sim:
            return None
        record = json.loads(objects_file().read_text())
        return from_ground_truth(self.context.scenario, record)  # type: ignore[arg-type]

    def _judge(self) -> dict[str, bool]:
        """Ground truth per body: is it where the goal wants it."""
        truth = self._truth_graph()
        if truth is None:
            return {}
        return {item.id: truth.satisfied(item) for item in truth.items.values()}


def _append(path: Path, entry: dict[str, object]) -> None:
    with path.open("a") as out:
        out.write(json.dumps(entry) + "\n")


def spoken(item: Item) -> str:
    """What to call the item to teach and Gemini (and the knowledge base's name)."""
    if item.kind == "dish":
        return "plate"
    if item.kind == "bowl":
        return f"{item.variant} bowl".strip()
    if item.kind == "cup":
        return "mug" if item.variant == "handle" else "cup"
    if item.kind == "spoon" and item.variant == "tea":
        return "teaspoon"
    return item.kind


def where_to(graph: SceneGraph, item: Item, place: Place, held: bool = False) -> str:
    """The scene graph's facts for one move, as context for Gemini: where the item
    is (or that it is already held), where it goes, for a plate slot the lean the
    plate must take, and for the caddy a release that reaches it."""
    where = (
        f"- the {spoken(item)} is already held in the gripper: do not go back to the"
        " tray or pick it up again, carry it"
        if held
        else f"- the {spoken(item)} to move is at ({item.x:.3f}, {item.y:.3f}),"
        f" heading {item.yaw:.0f} deg"
    )
    lines = [
        "Scene graph (positions in metres, robot base frame):",
        where,
        f"- it goes to {place.name} centred at ({place.x:.3f}, {place.y:.3f},"
        f" {place.surface + 0.01:.3f}), {place.size_x * 1000:.0f} x"
        f" {place.size_y * 1000:.0f} mm",
    ]
    needed = graph.lean_needed(place) if place.group == "slot" else 0
    if needed:
        side = "the next slot" if needed > 0 else "the previous slot"
        lines.append(
            f"- a plate in {place.name} must lean toward {side}: a plate beside it"
            " already leans into it"
        )
    if held and place.group == "caddy":
        x, y = place.x + cutlery.CADDY_AIM[0], place.y + cutlery.CADDY_AIM[1]
        lines.append(
            "- pointing straight down above the caddy is out of reach. A release that"
            " works: lift to z=130 mm where you are, tilt the jaws"
            f" {cutlery.CADDY_PITCH:.0f} deg forward there, carry it above"
            f" ({x * 1000:.0f}, {y * 1000:.0f}) mm at z=130 mm, lower to z="
            f"{cutlery.RELEASE_Z * 1000:.0f} mm, open the gripper to"
            f" {cutlery.OPEN}, then rise to z=130 mm"
        )
    others = [
        f"{fact[1]} {fact[2]}"
        for fact in graph.relations()
        if fact[0] in ("leans_toward", "overhangs") and fact[1] != item.id
    ]
    if others:
        lines.append("- plates already in the rack: " + "; ".join(others))
    return "\n".join(lines)
