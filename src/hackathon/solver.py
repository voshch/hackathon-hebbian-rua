"""Harness for `hk solve`: each policy package exposes a Solver subclass as SOLVER."""

import asyncio
import importlib
import pkgutil
import signal
import time
from abc import ABC, abstractmethod
from collections.abc import Coroutine
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from google.genai import errors
from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.station_client import Lease
from hebbian_rua.client.station_types import LeaseHeldElsewhere

from hackathon import policy
from hackathon.gemini import Gemini
from hackathon.rehearse import ARM
from hackathon.scenario import Scenario
from hackathon.settings import data_directory
from hackathon.spinner import spinning

DEFAULT_MODEL = "gemini-4-carbon"


@dataclass
class Context:
    station: StationClient
    lease: Lease
    scenario: Scenario | None
    gemini: Gemini
    record: Path
    args: list[str]


class Solver(ABC):
    """A policy run by `hk solve <name>`, with the lease held and the arm enabled."""

    model = DEFAULT_MODEL
    cameras: tuple[str, ...] = ()

    def __init__(self, context: Context) -> None:
        self.context = context

    @abstractmethod
    async def solve(self, task: str) -> None:
        """Work on the task until done, failed or interrupted."""


def names() -> list[str]:
    """Policy packages under hackathon/policy, found without importing them."""
    return sorted(
        info.name
        for info in pkgutil.iter_modules(policy.__path__)
        if not info.name.startswith("_")
    )


def load(name: str) -> type[Solver]:
    if name not in names():
        raise ValueError(f"no policy {name!r}, available: {', '.join(names())}")
    module = importlib.import_module(f"{policy.__name__}.{name}")
    solver = vars(module).get("SOLVER")
    if not (isinstance(solver, type) and issubclass(solver, Solver)):
        raise ValueError(
            f"policy {name} has no SOLVER, set SOLVER = <its Solver subclass> in "
            f"hackathon/policy/{name}/__init__.py"
        )
    return solver


def summary(gemini: Gemini, seconds: float) -> str:
    tokens = ", ".join(f"{count} {kind}" for kind, count in gemini.tokens.items())
    cost = "" if gemini.cost() is None else f", ${gemini.cost():.4f}"
    return (
        f"{gemini.model}: {gemini.calls} calls ({tokens} tokens{cost}), {seconds:.0f} s"
    )


async def _run(
    solver: type[Solver],
    name: str,
    info: dict[str, object],
    scenario: Scenario | None,
    task: str,
    model: str | None,
    args: list[str],
) -> None:
    gemini = Gemini(model or solver.model)
    record = (
        data_directory() / "policy" / name / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    record.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    async with AsyncExitStack() as stack:
        station = await stack.enter_async_context(
            StationClient(str(info["station"]), media_server=str(info["media"]))
        )
        held = (await station.state()).lease
        try:
            lease = await stack.enter_async_context(
                station.holding_lease(
                    f"hk solve {name}",
                    take=held is not None and held.expires_in_seconds <= 0,
                    required_cameras=list(solver.cameras),
                )
            )
        except LeaseHeldElsewhere as error:
            raise RuntimeError(f"{error}, wait for it to finish or stop it") from error
        try:
            arm = station.arm(ARM)
            if (await arm.state()).mode != ArmMode.holding:
                enabled = await arm.enable()
                if not enabled.completed:
                    raise RuntimeError(f"could not enable the arm: {enabled.detail}")
            instance = solver(Context(station, lease, scenario, gemini, record, args))
            async with spinning():
                await instance.solve(task)
        except errors.APIError as error:
            raise RuntimeError(f"Gemini: {error.code} {error.message}") from error
        finally:
            line = summary(gemini, time.monotonic() - started)
            (record / "usage.txt").write_text(line + "\n")
            print(f"{line}\nrecord {record}", flush=True)
            await lease.arm(ARM).rehome()


async def _cancellable(work: Coroutine[None, None, None]) -> None:
    current = asyncio.current_task()
    if current is not None:
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, current.cancel)
    await work


def run(
    name: str,
    info: dict[str, object],
    scenario: Scenario | None,
    task: str,
    model: str | None,
    args: list[str],
) -> None:
    """Run one policy to its end on the stack described by info. SIGTERM stops it like Ctrl-C."""
    solver = load(name)
    try:
        asyncio.run(_cancellable(_run(solver, name, info, scenario, task, model, args)))
    except asyncio.CancelledError:
        raise SystemExit(143) from None
