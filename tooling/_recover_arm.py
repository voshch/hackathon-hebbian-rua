"""Clear hold file, recover effort trip, enable, optionally raise tool."""

from __future__ import annotations

import asyncio
from pathlib import Path

from hebbian_rua.client.contract.station_api import GraspOrientation, NamedApproach

from hackathon.agents.dish_shiny.dish_rack import EffortLimit, move, recover
from hackathon.agents.place.sim_hold import stop_hold
from hackathon.rehearse import ARM, station_client


async def main() -> None:
    stop_hold()
    for name in ("place_hold.json", "place_teleport.json"):
        path = Path("/tmp/hk-1000") / name
        if path.is_file():
            path.unlink()
            print(f"removed {path}", flush=True)
    async with (
        station_client() as station,
        station.holding_lease("recover arm", take=True) as lease,
    ):
        mover = lease.arm(ARM)
        await recover(station, mover, ARM, stuck=True)
        enabled = await station.arm(ARM).enable()
        print(f"enable: {enabled.outcome} {enabled.detail}", flush=True)
        state = await station.arm(ARM).state()
        print(f"mode: {state.mode}", flush=True)
        if state.tool is not None:
            x, y, z = (float(v) for v in state.tool.position)
            print(f"tool: ({x:.3f}, {y:.3f}, {z:.3f})", flush=True)
            if z < 0.18:
                import math

                orientation = GraspOrientation(
                    approach=NamedApproach.down,
                    jaw_yaw_radians=math.radians(90.0),
                )
                try:
                    await move(mover, x, y, 0.22, orientation, station, mover, ARM)
                    print("raised tool to z=0.22", flush=True)
                except EffortLimit as error:
                    print(f"raise failed: {error}", flush=True)
                    await recover(station, mover, ARM, stuck=True)


if __name__ == "__main__":
    asyncio.run(main())
