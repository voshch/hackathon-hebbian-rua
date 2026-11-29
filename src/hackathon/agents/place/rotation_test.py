"""Tip a stub-held plate from down toward horizontal (place-stage only).

Uses --pick-from=stub so the plate is actually on the tool. Does not change
pick / perception / reach-limit code.

    uv run python -m hackathon.agents.place.rotation_test
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
)
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.station_client import DEFAULT_MEDIA_SERVER, DEFAULT_SERVER

from hackathon.agents.dish_shiny.dish_rack import EffortLimit, move, recover
from hackathon.agents.place.config import DEFAULT_SCENARIO, STUB_CARRY_YAW
from hackathon.agents.place.providers.pick import held_from
from hackathon.agents.place.sim_hold import stop_hold
from hackathon.service import objects_file, switch_scenario

STEPS_DEGREES = (15, 30, 45, 60, 75, 90)
PLATE_BODY = "plate"
TRUTH_WAIT = 0.6


def approach_from_down(
    degrees_from_down: float, side_degrees: float
) -> GraspOrientation:
    phi = math.radians(degrees_from_down)
    inward = math.radians(side_degrees + 180.0)
    approach = ApproachDirection(
        [
            math.sin(phi) * math.cos(inward),
            math.sin(phi) * math.sin(inward),
            -math.cos(phi),
        ]
    )
    yaw = (side_degrees + 180.0) % 360.0 - 180.0
    return GraspOrientation(approach=approach, jaw_yaw_degrees=yaw)


def plate_truth() -> dict[str, float] | None:
    path = objects_file()
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    body = record.get("bodies", {}).get(PLATE_BODY)
    if body is None:
        return None
    pos = body["pos"]
    xmat = body["xmat"]
    normal_z = float(xmat[8])
    tilt = math.degrees(math.asin(min(1.0, abs(normal_z))))
    return {
        "x": float(pos[0]),
        "y": float(pos[1]),
        "z": float(pos[2]),
        "normal_z": normal_z,
        "tilt_from_vertical_deg": tilt,
    }


async def wait_controller(server: str, media: str, seconds: int = 30) -> bool:
    for _ in range(seconds):
        async with StationClient(server, media_server=media) as station:
            try:
                async with station.holding_lease("controller check"):
                    return True
            except Exception as exc:
                response = getattr(exc, "response", None)
                if response is None or "controller is unavailable" not in response.text:
                    raise
        await asyncio.sleep(1)
    return False


async def run(server: str, media: str, arm_name: str, scenario: str) -> float | None:
    largest: float | None = None
    async with StationClient(server, media_server=media) as station:
        held = await held_from(
            "stub",
            station=station,
            arm_name=arm_name,
            scenario=scenario,
            kind="plate",
        )
        await asyncio.sleep(TRUTH_WAIT)
        before = plate_truth()
        print(f"stub held {held.item_id}; plate before rotate: {before}", flush=True)
        if before is None or before["z"] < 0.03:
            print("stub hold did not lift the plate; aborting", flush=True)
            stop_hold()
            return None

        # Rim point = current tool position (sticky hold keeps item_in_tool fixed).
        tool = held.tool_at_grasp
        hold_x, hold_y, hold_z = tool.x, tool.y, tool.z
        side = held.rim_side_degrees or STUB_CARRY_YAW
        largest = 0.0

        async with station.holding_lease("place rotation test") as lease:
            mover = lease.arm(arm_name)
            await recover(station, mover, arm_name)

            for degrees in STEPS_DEGREES:
                orientation = approach_from_down(degrees, side)
                effort = False
                completed = False
                print(f"\n--- rotate to {degrees:.0f} deg from down ---", flush=True)
                try:
                    outcome = await move(
                        mover,
                        hold_x,
                        hold_y,
                        hold_z,
                        orientation,
                        station,
                        mover,
                        arm_name,
                    )
                    completed = outcome == "ok"
                except EffortLimit as error:
                    effort = True
                    print(f"effort limit: {error}", flush=True)

                await asyncio.sleep(TRUTH_WAIT)
                truth = plate_truth()
                still_held = truth is not None and truth["z"] >= hold_z - 0.05
                tilt = None if truth is None else truth["tilt_from_vertical_deg"]
                print(
                    f"step {degrees:.0f}: completed={completed} "
                    f"effort_limit={effort} "
                    f"plate_tilt_from_vertical_deg="
                    f"{None if tilt is None else round(tilt, 1)} "
                    f"still_held={still_held}",
                    flush=True,
                )
                if truth is not None:
                    print(
                        f"  plate ({truth['x']:.3f},{truth['y']:.3f},"
                        f"{truth['z']:.3f}) normal_z={truth['normal_z']:.3f}",
                        flush=True,
                    )
                if completed and still_held and not effort:
                    largest = degrees
                else:
                    print(f"stopping; largest successful angle={largest}", flush=True)
                    break

        # Keep hold until summary; caller clears.
    return largest


def main() -> None:
    load_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO)
    parser.add_argument("--arm", default="follower")
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--media-server", default=DEFAULT_MEDIA_SERVER)
    parser.add_argument("--no-reset", action="store_true")
    arguments = parser.parse_args()

    async def _main() -> None:
        # Clear any leftover sticky-hold before (and after) the scene loads.
        stop_hold()
        if not arguments.no_reset:
            print(f"loading {arguments.scenario}", flush=True)
            if switch_scenario(arguments.scenario) != 0:
                raise SystemExit(f"could not load {arguments.scenario}")
            if not await wait_controller(arguments.server, arguments.media_server):
                raise SystemExit("controller did not come up")
        try:
            largest = await run(
                arguments.server,
                arguments.media_server,
                arguments.arm,
                arguments.scenario,
            )
        finally:
            stop_hold()

        print("\n=== place rotation test summary ===", flush=True)
        print(f"largest angle reached while holding plate: {largest}", flush=True)
        if largest is None:
            print("verdict: could not start (stub hold failed)", flush=True)
        elif largest >= 75:
            # within 15 deg of vertical (90)
            print(
                f"verdict: within 15 deg of vertical (reached {largest} deg)",
                flush=True,
            )
        else:
            print(
                f"verdict: NOT within 15 deg of vertical; max {largest} deg "
                "(choose a simpler plate placement before place skills)",
                flush=True,
            )

    asyncio.run(_main())


if __name__ == "__main__":
    main()
