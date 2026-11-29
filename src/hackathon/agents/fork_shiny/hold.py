"""Attach a utensil in the jaws only — no place / insert / put-down.

    uv run python -m hackathon.agents.fork_shiny.hold --kind fork
    uv run python -m hackathon.agents.fork_shiny.hold --kind spoon

Fork uses a sticky weld (visible in the jaws). Other kinds use hinge hang,
with the tool kept high enough that the handle clears the table.
"""

from __future__ import annotations

import argparse
import asyncio

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import GraspOrientation, NamedApproach
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.station_client import DEFAULT_MEDIA_SERVER, DEFAULT_SERVER

from hackathon.agents.dish_shiny.dish_rack import EffortLimit, move, recover
from hackathon.agents.fork_shiny.config import SCENARIO
from hackathon.agents.place.held_fork import hold_fork_vertical
from hackathon.agents.place.held_utensil import hold_utensil
from hackathon.agents.place.sim_hold import stop_hold
from hackathon.service import switch_scenario

# Tip-up hang needs tool above handle length (~13 cm) + margin.
CLEAR_Z = 0.22


async def _raise_for_clearance(station: StationClient, arm_name: str) -> None:
    async with station.holding_lease("raise held utensil") as lease:
        mover = lease.arm(arm_name)
        await recover(station, mover, arm_name, stuck=True)
        tool = (await station.arm(arm_name).state()).tool
        if tool is None or tool.position is None:
            return
        x, y, z = (float(v) for v in tool.position)
        if z >= CLEAR_Z - 0.01:
            return
        orientation = GraspOrientation(
            approach=NamedApproach.down, jaw_yaw_degrees=90.0
        )
        try:
            await move(
                mover, x, y, CLEAR_Z, orientation, station, mover, arm_name
            )
        except EffortLimit:
            await recover(station, mover, arm_name, stuck=True)
            print("warning: could not raise to clearance height", flush=True)


async def prepare_held(
    *,
    kind: str,
    held_mode: str,
    arm_name: str,
    scenario: str,
    server: str,
    media: str,
    reset_scene: bool,
) -> None:
    if reset_scene:
        stop_hold()
        if switch_scenario(scenario) != 0:
            raise SystemExit(f"could not switch to scenario {scenario}")
    async with StationClient(server, media_server=media) as station:
        if kind == "fork" and held_mode == "weld":
            held, mode = await hold_fork_vertical(
                station, arm_name, scenario=scenario
            )
            pinch_cm = 5.0
            tool = held.tool_at_grasp
        else:
            held, mode, spec = await hold_utensil(
                station,
                arm_name,
                kind,
                held_mode="hinge" if held_mode == "weld" else held_mode,
                scenario=scenario,
            )
            pinch_cm = spec.pinch_from_tip_m * 100.0
            tool = held.tool_at_grasp
            await _raise_for_clearance(station, arm_name)
            refreshed = (await station.arm(arm_name).state()).tool
            if refreshed is not None and refreshed.position is not None:
                from hackathon.agents.place.types import PoseXYZY

                tool = PoseXYZY(
                    float(refreshed.position[0]),
                    float(refreshed.position[1]),
                    float(refreshed.position[2]),
                    90.0,
                )
    print(
        f"ready: {kind} held ({mode}) for teach — do not pick/place scripts; "
        f"pinch_from_tip≈{pinch_cm:.1f} cm, "
        f"tool≈({tool.x:.3f},{tool.y:.3f},{tool.z:.3f}). "
        f"Next: hk solve -i teach",
        flush=True,
    )


def main() -> None:
    load_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", default="fork")
    parser.add_argument(
        "--held",
        choices=("weld", "hinge", "friction"),
        default="weld",
        help="fork defaults to weld (visible in jaws); hinge/friction for hang",
    )
    parser.add_argument("--arm", default="follower")
    parser.add_argument("--scenario", default=SCENARIO)
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--media-server", default=DEFAULT_MEDIA_SERVER)
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="do not switch_scenario before attaching",
    )
    args = parser.parse_args()
    asyncio.run(
        prepare_held(
            kind=args.kind,
            held_mode=args.held,
            arm_name=args.arm,
            scenario=args.scenario,
            server=args.server,
            media=args.media_server,
            reset_scene=not args.no_reset,
        )
    )


if __name__ == "__main__":
    main()
