"""Place-stage entry: load slots and a held item via pluggable providers.

    uv run python -m hackathon.agents.place.run --slots-from=truth --pick-from=stub

Does not run a place skill yet (step 4). Prints the contracts so you can verify
the stubs alone.
"""

from __future__ import annotations

import argparse
import asyncio

from hebbian_rua import StationClient
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.station_client import DEFAULT_MEDIA_SERVER, DEFAULT_SERVER

from hackathon.agents.place.config import DEFAULT_SCENARIO
from hackathon.agents.place.providers.pick import held_from
from hackathon.agents.place.providers.slots import slots_from
from hackathon.agents.place.sim_hold import stop_hold
from hackathon.service import switch_scenario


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


def main() -> None:
    load_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots-from", choices=("truth", "teammate"), default="truth")
    parser.add_argument("--pick-from", choices=("stub", "teammate"), default="stub")
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO)
    parser.add_argument("--kind", default="plate")
    parser.add_argument("--arm", default="follower")
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--media-server", default=DEFAULT_MEDIA_SERVER)
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Do not reload the scenario before stub pick",
    )
    arguments = parser.parse_args()

    stop_hold()
    if not arguments.no_reset:
        print(f"loading {arguments.scenario}", flush=True)
        if switch_scenario(arguments.scenario) != 0:
            raise SystemExit(f"could not load {arguments.scenario}")
        if not asyncio.run(
            wait_controller(arguments.server, arguments.media_server)
        ):
            raise SystemExit("controller did not come up")

    slots = slots_from(arguments.slots_from, arguments.scenario)
    print(f"slots_from={arguments.slots_from} count={len(slots)}", flush=True)
    for slot in slots:
        print(
            f"  {slot.slot_id}: accepts={slot.accepts} "
            f"pose=({slot.x:.3f},{slot.y:.3f},{slot.z:.3f},yaw={slot.yaw:.1f}) "
            f"occupied={slot.occupied}",
            flush=True,
        )

    async def _pick() -> None:
        async with StationClient(
            arguments.server, media_server=arguments.media_server
        ) as station:
            held = await held_from(
                arguments.pick_from,
                station=station,
                arm_name=arguments.arm,
                scenario=arguments.scenario,
                kind=arguments.kind,
            )
            print(
                f"pick_from={arguments.pick_from} held {held.item_id} "
                f"kind={held.kind} grasp={held.grasp_type}",
                flush=True,
            )
            print(
                f"  tool_at_grasp=({held.tool_at_grasp.x:.3f},"
                f"{held.tool_at_grasp.y:.3f},{held.tool_at_grasp.z:.3f},"
                f"yaw={held.tool_at_grasp.yaw:.1f})",
                flush=True,
            )
            print(
                f"  item_in_tool=({held.item_in_tool.x:.3f},"
                f"{held.item_in_tool.y:.3f},{held.item_in_tool.z:.3f},"
                f"yaw={held.item_in_tool.yaw:.1f})",
                flush=True,
            )
            # Leave the hold in place for a follow-on rotation test; clear on demand.
            if arguments.pick_from != "stub":
                stop_hold()

    asyncio.run(_pick())


if __name__ == "__main__":
    main()
