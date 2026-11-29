"""Rack the dish_rack scene through the scene graph: look, choose, act, check, recover.

Each step starts with `hackathon.observe.observe()`, the same look `hk observe`
runs: the arm visits the saved camera poses, the wrist frames go to Gemini, and the
scene graph merges what they show (items on the tray, plates standing in the rack
with their lean) into what it already knows. Items set down in the rack are not
re-observed from above; the graph remembers where they went. The graph then names
the next item and its place, and the motion is dish_shiny's: the handle grasp and
caddy drop for cutlery, the rim pinch and set-down for the plate and bowls.

Every step is written to the run record: the frames, the decision, the outcome, the
graph, and, on the simulator, the ground-truth judge (never used to decide).
"""

import json
import time
from pathlib import Path

from hackathon.agent import Agent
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
# Diameter and thickness of plates that stand in the rack: the thin wooden plates
# (140 x 8 mm in dish_rack_lean); the real ones are in real_rack.
STANDING_PLATE = (0.140, 0.008)
SHAPES = {
    ("dish", ""): DEFAULTS[0],
    ("bowl", "shallow"): DEFAULTS[1],
    ("bowl", "deep"): DEFAULTS[2],
}


class RackDucanh(Agent):
    """Scene graph decides, dish_shiny's motions act, a fresh look after every move."""

    model = "gemini-4-hydrogen"

    async def solve(self, task: str) -> None:
        with teed(self.context.record / "output.log"):  # what hk watch shows
            await self._solve(task)

    async def _solve(self, task: str) -> None:
        context = self.context
        if context.scenario is None or not context.scenario.name.startswith(
            "dish_rack"
        ):
            raise RuntimeError(
                "rack_ducanh runs on the dish_rack simulation: hk scenario dish_rack"
            )
        # One graph per session: in hk solve -i it remembers across lines.
        if getattr(self, "_graph", None) is None:
            self._graph = SceneGraph(dish_rack_places(context.scenario))
            self._steps = 0
        graph = self._graph
        hand = context.lease.arm(ARM)
        self._hand = hand
        log = context.record / "steps.jsonl"
        started = time.monotonic()
        if "look" in context.args:
            await self._look_only(graph, log)
            return
        for step in range(self._steps + 1, self._steps + MAX_STEPS + 1):
            self._steps = step
            frame = await self._look(graph, step)
            move = graph.next_move(self._reach)
            entry: dict[str, object] = {
                "step": step,
                "frame": frame,
                "graph": graph.describe(),
                "facts": graph.relations(),
                "unmet": [item.id for item in graph.unmet()],
                "move": None if move is None else [move[0].id, move[1].name],
                "blocked": {i.id: i.blocked for i in graph.items.values() if i.blocked},
            }
            if move is None:
                entry |= {
                    "outcome": "stop",
                    "truth": self._judge(),
                    "seconds": time.monotonic() - started,
                }
                _append(log, entry)
                left = ", ".join(entry["unmet"]) or "nothing"  # type: ignore[arg-type]
                print(f"step {step}: nothing left to move (unmet: {left})", flush=True)
                return
            item, place = move
            print(f"step {step}: {item} -> {place.name}", flush=True)
            outcome = await self._act(graph, hand, item, place)
            if outcome == "ok":
                graph.placed(item.id, place, upright=item.kind == "dish")
            else:
                graph.failed(item.id)
                await recover(
                    context.station, hand, ARM, stuck=outcome == "effort_limit"
                )
                await hand.set_gripper(0.8)
            print(f"  {outcome}", flush=True)
            await self._home(hand)
            entry |= {
                "outcome": outcome,
                "attempts": graph.items[item.id].attempts,
                "truth": self._judge(),
                "seconds": time.monotonic() - started,
            }
            _append(log, entry)
        print(f"stopped after {MAX_STEPS} steps", flush=True)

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
        known = [f"{r}({s}, {o})" for r, s, o in truth.relations() if r in rack]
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
            STANDING_PLATE,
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
        rehomed = await hand.rehome()
        if rehomed.completed:
            return
        await recover(self.context.station, hand, ARM, stuck=True)
        rehomed = await hand.rehome()
        if not rehomed.completed:
            raise RuntimeError(f"cannot get home: {rehomed.detail}")

    def _truth_graph(self) -> SceneGraph:
        """The simulator's ground truth as a graph, for the record only."""
        from hackathon.service import objects_file

        record = json.loads(objects_file().read_text())
        return from_ground_truth(self.context.scenario, record)  # type: ignore[arg-type]

    def _judge(self) -> dict[str, bool]:
        """Ground truth per body: is it where the goal wants it."""
        truth = self._truth_graph()
        return {item.id: truth.satisfied(item) for item in truth.items.values()}


def _append(path: Path, entry: dict[str, object]) -> None:
    with path.open("a") as out:
        out.write(json.dumps(entry) + "\n")
