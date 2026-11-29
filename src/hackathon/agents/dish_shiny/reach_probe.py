"""Probe where the arm can put the tool straight down. No Gemini, no dishes.

Moves to a grid of points at a fixed low height with the jaws pointing down, and
records which ones complete. The result is the reachable region, so REACH_MIN_METERS
and REACH_MAX_METERS in config.py come from a measurement instead of from where
earlier grasps happened to land.

    uv run python src/hackathon/agents/dish_shiny/reach_probe.py
    uv run python src/hackathon/agents/dish_shiny/reach_probe.py --z 0.04 --step 0.02
"""

import argparse
import asyncio
import json
import math
from pathlib import Path

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.station_types import DEFAULT_SERVER

from hackathon.agents.dish_shiny.dish_rack import EffortLimit, down, recover


def _grid(step: float) -> list[tuple[float, float]]:
    points = []
    steps_x = round(0.42 / step)
    steps_y = round(0.70 / step)
    for i in range(1, steps_x + 1):
        for j in range(steps_y + 1):
            points.append((round(i * step, 4), round(-0.35 + j * step, 4)))
    return points


async def probe(arguments: argparse.Namespace) -> list[dict]:
    rows: list[dict] = []
    async with (
        StationClient(arguments.server, media_server=arguments.media_server) as station,
        station.holding_lease("reach probe") as lease,
    ):
        arm = station.arm(arguments.arm)
        mover = lease.arm(arguments.arm)
        await recover(station, mover, arguments.arm)
        if (await arm.state()).mode != ArmMode.holding:
            enabled = await arm.enable()
            if not enabled.completed:
                raise SystemExit(f"Could not enable the arm: {enabled}")
        await mover.rehome()
        orientation = down(90.0)
        for x, y in _grid(arguments.step):
            radius = math.hypot(x, y)
            if radius < arguments.min_radius or radius > arguments.max_radius:
                continue
            outcome = "ok"
            try:
                result = await mover.move_to_pose(
                    [x, y, arguments.z], orientation, max_joint_speed=0.8
                )
                if not result.completed:
                    outcome = "unreachable"
                text = (
                    f"{getattr(result, 'outcome', '')} {getattr(result, 'detail', '')}"
                )
                if "Effort limit" in text:
                    outcome = "effort_limit"
                    await recover(station, mover, arguments.arm, stuck=True)
            except EffortLimit:
                outcome = "effort_limit"
            rows.append(
                {"x": x, "y": y, "radius": round(radius, 4), "outcome": outcome}
            )
            print(f"{x:.3f} {y:+.3f} r {radius:.3f}: {outcome}", flush=True)
        await mover.rehome()
    return rows


def summarize(rows: list[dict]) -> None:
    good = [row["radius"] for row in rows if row["outcome"] == "ok"]
    if not good:
        print("nothing completed", flush=True)
        return
    print(f"\n{len(good)}/{len(rows)} points completed", flush=True)
    print(
        f"radius of completed points: {min(good):.3f} to {max(good):.3f} m", flush=True
    )
    bad_inside = [
        row
        for row in rows
        if row["outcome"] != "ok" and min(good) <= row["radius"] <= max(good)
    ]
    print(
        f"misses inside that band: {len(bad_inside)} (they mean it is not a clean ring)",
        flush=True,
    )
    print(
        f"set REACH_MIN_METERS about {min(good):.2f} and REACH_MAX_METERS about {max(good):.2f}",
        flush=True,
    )


def main() -> None:
    load_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z", type=float, default=0.04, help="tool height in metres")
    parser.add_argument("--step", type=float, default=0.03)
    parser.add_argument("--min-radius", type=float, default=0.08)
    parser.add_argument("--max-radius", type=float, default=0.42)
    parser.add_argument("--arm", default="arm")
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--media-server")
    parser.add_argument("--out", default="/tmp/reach.json")
    arguments = parser.parse_args()
    rows = asyncio.run(probe(arguments))
    Path(arguments.out).write_text(json.dumps(rows, indent=1))
    summarize(rows)


if __name__ == "__main__":
    main()
