"""Pinch one dish ten times, each from a fresh dish_rack scene.

The grasp stays as it is in dish_rack.py. The dish starts at its scene position,
so the count is the pinch itself. Gemini is not called. The default is the deep
plate. Bowls try the rim side chosen by DISH_BOWL_SIDE (fixed or auto).

    uv run python src/hackathon/agents/dish_shiny/plate_trials.py
    DISH_BOWL_SIDE=auto uv run python src/hackathon/agents/dish_shiny/plate_trials.py --item "deep bowl"
"""

import argparse
import asyncio
from collections import Counter

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.station_types import DEFAULT_SERVER

from hackathon.agents.dish_shiny.dish_rack import (
    DEFAULTS,
    EffortLimit,
    Item,
    pinch,
    recover,
)
from hackathon.service import switch_scenario

TRIALS = 10


def _item(name: str) -> Item:
    for item in DEFAULTS:
        if item.name == name:
            return item
    names = ", ".join(item.name for item in DEFAULTS)
    raise SystemExit(f"dish_rack has no {name!r}. Choose one of: {names}")


async def pick_once(
    server: str, media_server: str, arm_name: str, index: int, name: str
) -> str:
    """One pinch. Returns a short outcome name."""
    plate = _item(name)
    async with (
        StationClient(server, media_server=media_server) as station,
        station.holding_lease(f"{name} pick {index}") as lease,
    ):
        arm = station.arm(arm_name)
        mover = lease.arm(arm_name)
        await recover(station, mover, arm_name)
        if (await arm.state()).mode != ArmMode.holding:
            enabled = await arm.enable()
            if not enabled.completed:
                return "enable_failed"
        rehomed = await mover.rehome()
        if not rehomed.completed:
            return "rehome_failed"
        try:
            pinched = await pinch(mover, station, mover, arm_name, plate)
        except EffortLimit:
            return "effort_limit"
        return pinched.outcome


def _report(counts: Counter[str], requested: int, name: str) -> None:
    finished = sum(counts.values())
    held = counts["held"]
    print(f"{name} pick: {held}/{finished} held ({requested} requested)", flush=True)
    failures = [
        (name, count)
        for name, count in sorted(counts.items())
        if name != "held" and count
    ]
    if not failures:
        print("failure modes: none", flush=True)
        return
    print("failure modes:", flush=True)
    for name, count in failures:
        print(f"  {name} {count}", flush=True)


def main() -> None:
    load_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--item", default="deep plate")
    parser.add_argument("--arm", default="arm")
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--media-server")
    arguments = parser.parse_args()
    if arguments.trials < 1:
        raise SystemExit("--trials must be at least 1")
    _item(arguments.item)
    counts: Counter[str] = Counter()
    for index in range(1, arguments.trials + 1):
        print(f"trial {index}/{arguments.trials}: fresh dish_rack", flush=True)
        if switch_scenario("dish_rack") != 0:
            print(f"trial {index}: could not load dish_rack", flush=True)
            counts["scene_reset_failed"] += 1
            break
        outcome = asyncio.run(
            pick_once(
                arguments.server,
                arguments.media_server,
                arguments.arm,
                index,
                arguments.item,
            )
        )
        print(f"trial {index}: {outcome}", flush=True)
        counts[outcome] += 1
    _report(counts, arguments.trials, arguments.item)


if __name__ == "__main__":
    main()
