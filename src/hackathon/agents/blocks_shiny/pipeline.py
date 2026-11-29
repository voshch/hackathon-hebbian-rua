"""Wires perceive, plan, and act. The only module that knows about all three."""

from hackathon.agents.blocks_shiny.act import execute
from hackathon.agents.blocks_shiny.perceive import look
from hackathon.agents.blocks_shiny.plan import build
from hackathon.agents.blocks_shiny.records import Step


def _skip_place(steps: list[Step], index: int, target: str) -> bool:
    nxt = steps[index + 1] if index + 1 < len(steps) else None
    return nxt is not None and nxt.action == "place" and nxt.target == target


async def run(station: object, arm: object, model: str) -> None:
    """Look once, plan the sort, then carry out each step.

    A green pick that does not hold the cube skips that cube's place and continues
    with the next block. The low approach is retried once inside the pick.
    """
    scene = await look(station, model)
    steps = build(scene)
    index = 0
    while index < len(steps):
        step = steps[index]
        result = await execute(arm, step)
        if (
            step.action == "pick"
            and result.reason == "not_held"
            and _skip_place(steps, index, step.target)
        ):
            index += 2
            continue
        index += 1
