"""A task-driven tabletop pick-and-place agent.

Each step runs a closed loop:
1. perceive (`perceive.py`): Gemini lists everything on the table, Camera puts it in
   the robot frame (only re-run when the arm actually moved);
2. plan (`plan.py`): Gemini reads the task, the image, the scene and what has been
   tried so far, and says whether the task is done, blocked, or what to move next;
3. act (`act.py`): one pick and place, sized to the object, then home;
all through the RUA connection (`rua.py`). Nothing is specific to one task.
"""

from hackathon.agent import Agent
from hackathon.agents.blocks_ducanh.act import act
from hackathon.agents.blocks_ducanh.perceive import SceneObject, perceive
from hackathon.agents.blocks_ducanh.plan import plan, resolve
from hackathon.agents.blocks_ducanh.rua import CAMERA, RuaConnection
from hackathon.camera import Camera

MAX_STEPS = 12


class BlocksDucanh(Agent):
    """Gemini perceives and plans from the task text, scripted pick and place acts, repeat."""

    model = "gemini-4-hydrogen"
    cameras = (CAMERA,)

    async def solve(self, task: str) -> None:
        """Work on the task one move at a time, up to MAX_STEPS iterations.

        Re-captures and re-perceives only when a move actually touched the table;
        rejected or unreachable plans re-plan immediately against the current scene.
        """
        context = self.context
        if context.scenario is None:
            raise RuntimeError(
                "blocks_ducanh needs the simulator's top camera pose, "
                "it has no calibration for a real camera"
            )
        camera = Camera.simulated(context.scenario)
        rua = RuaConnection.from_context(context)
        await rua.record_home()
        history: list[str] = []
        looks = 0
        jpeg = b""
        objects: dict[str, SceneObject] = {}
        need_look = True
        for _ in range(MAX_STEPS):
            if need_look:
                looks += 1
                jpeg = await rua.camera_jpeg()
                (context.record / f"{looks:02d}.jpg").write_bytes(jpeg)
                objects = await perceive(context.gemini, jpeg, camera)
                print(
                    f"look {looks}: " + ", ".join(map(str, objects.values())),
                    flush=True,
                )
                need_look = False
            decision = await plan(context.gemini, task, jpeg, objects, history)
            print(f"  plan ({decision.status}): {decision.reason}", flush=True)
            if decision.status != "continue":
                return
            if not decision.steps:
                print("the planner gave no step, stopping", flush=True)
                return
            step = decision.steps[0]
            try:
                move = resolve(step, objects)
            except ValueError as error:
                print(f"  rejected: {error}", flush=True)
                history.append(f"{step.pick} -> {step.place_on}: rejected, {error}")
                continue
            result = await act(rua, move, objects)
            history.append(f"{move}: {result.outcome}")
            need_look = result.state_changed
        print(f"not done after {MAX_STEPS} steps", flush=True)
