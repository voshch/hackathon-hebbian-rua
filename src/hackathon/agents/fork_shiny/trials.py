"""Trials for insert_utensil_handle_first (hinge / friction).

    uv run python -m hackathon.agents.fork_shiny.trials --kind fork --held hinge --trials 5
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import signal
from collections import Counter

from hebbian_rua import StationClient
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.station_client import DEFAULT_MEDIA_SERVER, DEFAULT_SERVER

from hackathon.agents.dish_shiny.dish_rack import recover
from hackathon.agents.fork_shiny.config import COMPARTMENT, SCENARIO
from hackathon.agents.place.held_utensil import hold_utensil, read_swing
from hackathon.agents.place.sim_hold import stop_hold
from hackathon.agents.place.skills import get_skill, skill_for_kind
from hackathon.agents.place.skills.insert_utensil import slot_from_caddy
from hackathon.service import run_directory, switch_scenario

CONTROLLER_WAIT = 30


def _force_stop_stack() -> None:
    pid_path = run_directory() / "pid"
    try:
        pid = int(pid_path.read_text().strip())
    except (FileNotFoundError, ValueError):
        return
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)
    pid_path.unlink(missing_ok=True)
    os.system("pkill -9 -f 'hackathon up' >/dev/null 2>&1 || true")
    os.system("pkill -9 -f 'rua serve' >/dev/null 2>&1 || true")
    os.system(
        "fuser -k 8792/tcp 8781/tcp 9090/tcp 9876/tcp >/dev/null 2>&1 || true"
    )


async def wait_controller(server: str, media: str) -> bool:
    for _ in range(CONTROLLER_WAIT):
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


async def one_trial(
    server: str,
    media: str,
    arm_name: str,
    kind: str,
    held_mode: str,
) -> dict[str, object]:
    stop_hold()
    skill_name = skill_for_kind(kind)
    skill = get_skill(skill_name)
    slot = slot_from_caddy(COMPARTMENT)
    async with StationClient(server, media_server=media) as station:
        held, mode, _spec = await hold_utensil(
            station, arm_name, kind, held_mode=held_mode, scenario=SCENARIO
        )
        print(f"trial hold_mode={mode}", flush=True)
        async with station.holding_lease(f"place {kind}") as lease:
            mover = lease.arm(arm_name)
            await recover(station, mover, arm_name)
            result = await skill(
                lease.arm(arm_name),
                station,
                mover,
                arm_name,
                held,
                slot,
                COMPARTMENT,
            )
    stop_hold()
    _, max_swing = read_swing()
    # Parse swing_at_lower from detail if present.
    swing_at_lower = 0.0
    if "swing_at_lower_deg=" in result.detail:
        with contextlib.suppress(ValueError):
            swing_at_lower = float(
                result.detail.split("swing_at_lower_deg=")[1].split(";")[0]
            )
    if "max_swing_deg=" in result.detail:
        with contextlib.suppress(ValueError):
            max_swing = float(
                result.detail.split("max_swing_deg=")[1].split(";")[0]
            )
    print(
        f"trial ok={result.ok} reason={result.reason} "
        f"max_swing={max_swing:.1f} swing_at_lower={swing_at_lower:.1f} "
        f"detail={result.detail}",
        flush=True,
    )
    return {
        "ok": result.ok,
        "reason": "ok" if result.ok else result.reason,
        "max_swing": max_swing,
        "swing_at_lower": swing_at_lower,
        "mode": mode,
    }


def main() -> None:
    load_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", default="fork")
    parser.add_argument("--held", choices=("hinge", "friction"), default="hinge")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--arm", default="follower")
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--media-server", default=DEFAULT_MEDIA_SERVER)
    parser.add_argument("--no-reset", action="store_true")
    arguments = parser.parse_args()

    async def _run() -> None:
        counts: Counter[str] = Counter()
        swings: list[float] = []
        for index in range(1, arguments.trials + 1):
            print(
                f"\n=== {arguments.kind} {arguments.held} "
                f"trial {index}/{arguments.trials} ===",
                flush=True,
            )
            if not arguments.no_reset:
                stop_hold()
                _force_stop_stack()
                if switch_scenario(SCENARIO) != 0:
                    counts["scene_reset_failed"] += 1
                    break
                if not await wait_controller(arguments.server, arguments.media_server):
                    counts["scene_reset_failed"] += 1
                    break
            try:
                info = await one_trial(
                    arguments.server,
                    arguments.media_server,
                    arguments.arm,
                    arguments.kind,
                    arguments.held,
                )
                counts[str(info["reason"])] += 1
                swings.append(float(info["max_swing"]))
            except Exception as error:
                stop_hold()
                print(f"trial error: {error}", flush=True)
                counts["error"] += 1
        finished = sum(counts.values())
        max_swing = max(swings) if swings else 0.0
        print(
            f"\n{arguments.kind}/{arguments.held}: {counts['ok']}/{finished} ok "
            f"max_swing={max_swing:.1f}",
            flush=True,
        )
        for name, count in sorted(counts.items()):
            if name != "ok" and count:
                print(f"  fail {name}: {count}", flush=True)

    asyncio.run(_run())


if __name__ == "__main__":
    main()
