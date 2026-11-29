"""Cutlery: grasp the handle across, then stand the utensil upright in the caddy.

The caddy opening is 31 x 25 mm, so a utensil carried flat cannot drop in. Tilting
the jaws from pointing down to pointing forward, with the jaws still closing level,
turns the held utensil upright; it is then lowered handle first and let go.

Numbers measured in the dish_rack simulation (see the run notes):
- the handle is 12 mm wide and 10 mm tall; the tool point (fixed jaw tip) 16 mm
  above the tray floor puts the jaws on it without the moving jaw scraping the tray;
- opening 0.4 (62 mm) clears a neighbour that 0.8 (96 mm) hits;
- over the caddy only jaws tilted 15 degrees down at heading -10 and jaw yaw 180
  reach without the arm folding into itself, 13 cm up; the utensil is let go 11 cm up.
"""

import math
from dataclasses import dataclass

from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    NamedApproach,
    QuaternionOrientation,
)
from hebbian_rua.client.station_client import LeasedArm, StationClient

from hackathon.rehearse import ARM

OPEN = 0.4
SPEED = 0.8
CLOSE_SPEED = 0.4
JAW_CENTER = 0.021
GRASP_ABOVE_TRAY = 0.010  # tool point this far above the handle's underside
HOVER = 0.06
CARRY_Z = 0.13
RELEASE_Z = 0.11
CADDY = (0.280, -0.050)
# The held handle sits this far from the tool point over the caddy (measured).
CADDY_AIM = (-0.003, 0.0)
CADDY_HEADING = -10.0
CADDY_PITCH = 15.0
CADDY_JAW_YAW = 180.0
# Grip a symmetric chopstick off-centre, so less of it hangs below the jaws.
OFF_CENTRE = {"chopstick": -0.025}


@dataclass(frozen=True)
class Grip:
    """Where the tool goes for a handle at (x, y) whose head points at head_yaw."""

    x: float
    y: float
    jaw_yaw: float


def grip(kind: str, x: float, y: float, head_yaw: float) -> Grip:
    """Jaws across the handle on the side that leaves the handle end hanging down
    at the caddy (jaw yaw = head yaw - 90), the jaw centre on the grasp point."""
    head = math.radians(head_yaw)
    along = OFF_CENTRE.get(kind, 0.0)
    gx, gy = x + along * math.cos(head), y + along * math.sin(head)
    jaw = head_yaw - 90.0
    return Grip(
        gx + JAW_CENTER * math.cos(math.radians(jaw)),
        gy + JAW_CENTER * math.sin(math.radians(jaw)),
        jaw,
    )


def caddy_orientation() -> GraspOrientation:
    heading, pitch = math.radians(CADDY_HEADING), math.radians(CADDY_PITCH)
    approach = [
        math.cos(pitch) * math.cos(heading),
        math.cos(pitch) * math.sin(heading),
        -math.sin(pitch),
    ]
    return GraspOrientation(
        approach=ApproachDirection(approach),
        jaw_yaw_radians=math.radians(CADDY_JAW_YAW),
    )


def caddy_tool() -> tuple[float, float]:
    return CADDY[0] + CADDY_AIM[0], CADDY[1] + CADDY_AIM[1]


def _down(jaw_yaw: float) -> GraspOrientation:
    wrapped = (jaw_yaw + 180.0) % 360.0 - 180.0
    return GraspOrientation(
        approach=NamedApproach.down, jaw_yaw_radians=math.radians(wrapped)
    )


def _tripped(result: object) -> bool:
    return (
        "Effort limit"
        in f"{getattr(result, 'outcome', '')} {getattr(result, 'detail', '')}"
    )


async def _move(hand: LeasedArm, position: list[float], orientation: object) -> str:
    result = await hand.move_to_pose(position, orientation, max_joint_speed=SPEED)
    if _tripped(result):
        return "effort_limit"
    return "ok" if result.completed else "unreachable"


async def _holding(hand: LeasedArm) -> str:
    closed = await hand.set_gripper(0.0, max_joint_speed=CLOSE_SPEED)
    if _tripped(closed):
        return "effort_limit"
    return "holding" if "holding" in str(getattr(closed, "detail", "")) else "missed"


async def pick(
    hand: LeasedArm, kind: str, x: float, y: float, under: float, head_yaw: float
) -> str:
    """Open, come down on the handle, close, lift, close again. "ok" when held."""
    target = grip(kind, x, y, head_yaw)
    down = _down(target.jaw_yaw)
    low = under + GRASP_ABOVE_TRAY
    await hand.set_gripper(OPEN)
    for z in (low + HOVER, low):
        if (moved := await _move(hand, [target.x, target.y, z], down)) != "ok":
            return moved
    if (held := await _holding(hand)) != "holding":
        await hand.set_gripper(OPEN)
        return "missed" if held == "missed" else held
    if (moved := await _move(hand, [target.x, target.y, low + HOVER], down)) != "ok":
        return moved
    held = await _holding(hand)
    return "ok" if held == "holding" else ("dropped" if held == "missed" else held)


async def stand_in_caddy(station: StationClient, hand: LeasedArm) -> str:
    """Lift, tilt the jaws forward in place, carry over the caddy, lower, let go."""
    tool = (await station.arm(ARM).state()).tool
    if tool is None:
        return "no tool pose"
    x, y, _ = tool.position
    held = QuaternionOrientation(quaternion=tool.quaternion)
    tilt = caddy_orientation()
    cx, cy = caddy_tool()
    for position, orientation in (
        ([x, y, CARRY_Z], held),
        ([x, y, CARRY_Z], tilt),
        ([cx, cy, CARRY_Z], tilt),
        ([cx, cy, RELEASE_Z], tilt),
    ):
        if (moved := await _move(hand, position, orientation)) != "ok":
            return moved
    await hand.set_gripper(OPEN)
    await _move(hand, [cx, cy, CARRY_Z], tilt)
    return "ok"
