"""Planning: Gemini orders the pick and place moves over the perceived objects."""

from pydantic import BaseModel

from hackathon.agents.blocks_vova.perceive import TableObject
from hackathon.gemini import Gemini

PROMPT = (
    "Objects on the table, with their positions in meters (x forward from the robot, "
    "y to its left):\n{objects}\n\nTask: {task}\n\nList the pick and place moves that "
    "complete the task, in a sensible order, using the exact labels above. Pick only "
    "blocks. Place onto pads. Leave out blocks that are already where the task wants "
    "them."
)


class Move(BaseModel):
    pick: str
    place: str


class Plan(BaseModel):
    moves: list[Move]


async def plan(
    gemini: Gemini, task: str, objects: dict[str, TableObject]
) -> list[Move]:
    """Ordered moves over known labels."""
    listing = "\n".join(
        f"- {item.label} ({item.kind}) at x={item.x:.3f}, y={item.y:.3f}"
        for item in objects.values()
    )
    answer = await gemini.ask([PROMPT.format(objects=listing, task=task)], Plan)
    unknown = [
        label
        for move in answer.moves
        for label in (move.pick, move.place)
        if label not in objects
    ]
    if unknown:
        raise RuntimeError(f"the plan names objects that were not seen: {unknown}")
    return answer.moves
