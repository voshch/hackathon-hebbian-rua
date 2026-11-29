"""`hk observe`: look from the saved camera poses and print the scene graph.

hk observe              visit the poses in observe_poses.toml, build the graph
hk observe save NAME    save the arm's current pose under NAME (replaces NAME)
hk observe poses        list the saved poses
"""

import json

from hackathon.agent import Agent
from hackathon.observe import load_poses, observe, save_pose
from hackathon.rehearse import ARM
from hackathon.scene_graph import SceneGraph, dish_rack_places
from hackathon.watch import teed

# The thin plates standing in dish_rack_lean; the real rack's come from real_rack.
SIM_PLATE = (0.140, 0.008)


class Observe(Agent):
    """Observe once and print what the graph holds; no picking."""

    model = "gemini-4-hydrogen"

    async def solve(self, task: str) -> None:
        with teed(self.context.record / "output.log"):  # what hk watch shows
            await self._solve(task)

    async def _solve(self, task: str) -> None:
        context = self.context
        args = context.args
        if args[:1] == ["poses"]:
            for name, joints in load_poses():
                print(f"{name}: {joints}")
            return
        if args[:1] == ["save"]:
            if len(args) < 2:
                raise RuntimeError("give the pose a name: hk observe save NAME")
            state = await context.station.arm(ARM).state()
            joints = list(state.measured_joints[:5])
            save_pose(args[1], joints, " ".join(args[2:]))
            print(f"saved {args[1]}: {[round(v, 4) for v in joints]}")
            return
        scenario = context.scenario
        sim_rack = scenario is not None and scenario.name.startswith("dish_rack")
        graph = SceneGraph(dish_rack_places(scenario) if sim_rack else [])  # type: ignore[arg-type]
        frames = await observe(context, graph, plate=SIM_PLATE if sim_rack else None)
        print(graph.describe())
        move = graph.next_move()
        print(f"next move: {None if move is None else (move[0].id, move[1].name)}")
        entry = {  # one step for hk watch's steps table and graph panel
            "step": 1,
            "frame": frames[-1] if frames else None,
            "graph": graph.describe(),
            "facts": graph.relations(),
            "move": None if move is None else [move[0].id, move[1].name],
            "outcome": "observed",
        }
        with (context.record / "steps.jsonl").open("a") as out:
            out.write(json.dumps(entry) + "\n")


AGENT = Observe
