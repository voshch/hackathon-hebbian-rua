"""Harness for `hk solve`: each agent package exposes an Agent subclass as AGENT."""

import asyncio
import importlib
import os
import pkgutil
import signal
import stat
import sys
import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Coroutine
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path

from google.genai import errors
from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.station_client import Lease
from hebbian_rua.client.station_types import LeaseHeldElsewhere

from hackathon import agents, skills
from hackathon.gemini import Gemini
from hackathon.rehearse import ARM
from hackathon.scenario import Scenario
from hackathon.settings import data_directory
from hackathon.spinner import spinning

DEFAULT_MODEL = "gemini-4-hydrogen"


@dataclass
class Context:
    station: StationClient
    lease: Lease
    scenario: Scenario | None
    gemini: Gemini
    record: Path
    args: list[str]


class Agent(ABC):
    """An agent run by `hk solve <name>`, with the lease held and the arm enabled."""

    model = DEFAULT_MODEL
    cameras: tuple[str, ...] = ()
    remember = False

    def __init__(self, context: Context) -> None:
        self.context = context

    @abstractmethod
    async def solve(self, task: str) -> None:
        """Work on the task until done, failed or interrupted."""


def names() -> list[str]:
    """Agent packages under hackathon/agents, found without importing them."""
    return sorted(
        info.name
        for info in pkgutil.iter_modules(agents.__path__)
        if not info.name.startswith("_")
    )


def load(name: str) -> type[Agent]:
    if name not in names():
        raise ValueError(f"no agent {name!r}, available: {', '.join(names())}")
    module = importlib.import_module(f"{agents.__name__}.{name}")
    agent = vars(module).get("AGENT")
    if not (isinstance(agent, type) and issubclass(agent, Agent)):
        raise ValueError(
            f"agent {name} has no AGENT, set AGENT = <its Agent subclass> in "
            f"hackathon/agents/{name}/__init__.py"
        )
    return agent


def summary(gemini: Gemini, seconds: float) -> str:
    tokens = ", ".join(f"{count} {kind}" for kind, count in gemini.tokens.items())
    cost = "" if gemini.cost() is None else f", ${gemini.cost():.4f}"
    return (
        f"{gemini.model}: {gemini.calls} calls ({tokens} tokens{cost}), {seconds:.0f} s"
    )


class Lines:
    """Lines from a file descriptor without blocking the event loop."""

    def __init__(self, fd: int) -> None:
        self._fd = fd
        self._regular = stat.S_ISREG(os.fstat(fd).st_mode)
        self._buffer = b""
        self._ended = False
        self._waiting: asyncio.Future[bool] | None = None

    def _fill(self) -> None:
        chunk = os.read(self._fd, 4096)
        self._buffer += chunk
        self._ended = not chunk

    def _ready(self, future: asyncio.Future[bool]) -> None:
        self._fill()
        if not future.done():
            future.set_result(True)

    def interrupt(self) -> None:
        """End a pending read as if the input had ended."""
        if self._waiting is not None and not self._waiting.done():
            self._waiting.set_result(False)

    async def read(self) -> str | None:
        """The next line without its newline, None at the end or after interrupt."""
        loop = asyncio.get_running_loop()
        while b"\n" not in self._buffer and not self._ended:
            if self._regular:
                self._fill()
                continue
            self._waiting = loop.create_future()
            loop.add_reader(self._fd, self._ready, self._waiting)
            try:
                if not await self._waiting:
                    return None
            finally:
                loop.remove_reader(self._fd)
                self._waiting = None
        if not self._buffer:
            return None
        line, _, self._buffer = self._buffer.partition(b"\n")
        return line.decode(errors="replace")


def _check() -> None:
    from hackathon.check import report

    try:
        done, lines = report()
    except RuntimeError:
        return
    print("\n".join([*lines, "solved" if done else "not solved"]), flush=True)


class Prompt:
    """Tasks typed at a terminal, with line editing and a history kept in data/."""

    def __init__(self, default: str) -> None:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.formatted_text import FormattedText
        from prompt_toolkit.history import FileHistory

        path = data_directory() / "agents" / "history"
        path.parent.mkdir(parents=True, exist_ok=True)
        self._session: PromptSession[str] = PromptSession(history=FileHistory(path))
        self._placeholder = FormattedText([("ansibrightblack", default)])

    async def read(self) -> str | None:
        """The next line, None after Ctrl-C or Ctrl-D."""
        try:
            return await self._session.prompt_async(
                "> ", placeholder=self._placeholder, handle_sigint=False
            )
        except (KeyboardInterrupt, EOFError):
            return None

    def interrupt(self) -> None:
        """Nothing to end, the prompt reads Ctrl-C as a key."""


class Piped:
    """Tasks piped into stdin, echoed after the prompt."""

    def __init__(self) -> None:
        self._lines = Lines(sys.stdin.fileno())

    async def read(self) -> str | None:
        print("> ", end="", flush=True)
        line = await self._lines.read()
        print("" if line is None else line, flush=True)
        return line

    def interrupt(self) -> None:
        self._lines.interrupt()


async def _solve(instance: Agent, task: str) -> bool:
    """Run the agent on a line, True when it reports a named target worth remembering."""
    instance.remember = False
    await instance.solve(task)
    return instance.remember


async def _converse(
    instance: Agent, lease: Lease, default: str, simulated: bool
) -> None:
    """Run each line from stdin as a task until Ctrl-D, or Ctrl-C at the prompt."""
    hint = f"Enter alone runs: {default}\n" if default else ""
    print(
        f"{hint}Ctrl-C stops the running instruction, Ctrl-D or Ctrl-C at the prompt "
        "quits",
        flush=True,
    )
    source = Prompt(default) if sys.stdin.isatty() else Piped()
    running: asyncio.Task[None] | None = None

    def interrupt() -> None:
        if running is not None and not running.done():
            running.cancel()
        else:
            source.interrupt()

    loop = asyncio.get_running_loop()
    previous = signal.getsignal(signal.SIGINT)
    loop.add_signal_handler(signal.SIGINT, interrupt)
    try:
        while True:
            line = await source.read()
            if line is None:
                return
            task = line.strip() or default
            if not task:
                continue
            running = asyncio.create_task(
                skills.perform(
                    task,
                    instance.context.station,
                    lease,
                    "sim" if simulated else "real",
                    partial(_solve, instance),
                )
            )
            try:
                async with spinning():
                    await asyncio.wait([running])
            except asyncio.CancelledError:
                running.cancel()
                raise
            if running.cancelled():
                print("interrupted", flush=True)
                await lease.stop_arm(ARM)
            elif isinstance(error := running.exception(), errors.APIError):
                print(f"Gemini: {error.code} {error.message}", flush=True)
            elif error is not None:
                traceback.print_exception(error)
            agent_ran = (
                running.cancelled()
                or running.exception() is not None
                or running.result()
            )
            if simulated and agent_ran:
                _check()
    finally:
        loop.remove_signal_handler(signal.SIGINT)
        signal.signal(signal.SIGINT, previous)


async def _run(
    agent: type[Agent],
    name: str,
    info: dict[str, object],
    scenario: Scenario | None,
    task: str,
    model: str | None,
    args: list[str],
    interactive: bool,
) -> None:
    gemini = Gemini(model or agent.model)
    record = (
        data_directory() / "agents" / name / datetime.now().strftime("%Y%m%d-%H%M%S")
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
                    required_cameras=list(agent.cameras),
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
            instance = agent(Context(station, lease, scenario, gemini, record, args))
            if interactive:
                await _converse(instance, lease, task, scenario is not None)
            else:
                async with spinning():
                    await skills.perform(
                        task,
                        station,
                        lease,
                        "real" if scenario is None else "sim",
                        partial(_solve, instance),
                    )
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
    interactive: bool = False,
) -> None:
    """Run one agent to its end, or each stdin line when interactive. SIGTERM stops it like Ctrl-C."""
    agent = load(name)
    try:
        asyncio.run(
            _cancellable(
                _run(agent, name, info, scenario, task, model, args, interactive)
            )
        )
    except asyncio.CancelledError:
        raise SystemExit(143) from None
