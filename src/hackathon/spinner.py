"""A terminal spinner under the output of a running agent, naming what it waits on."""

import asyncio
import logging
import sys
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any, TextIO

FRAMES = "|/-\\"
TICK_SECONDS = 0.1
CLEAR = "\r\033[K"


class _Line:
    def __init__(self, terminal: TextIO) -> None:
        self.terminal = terminal
        self.shown = False
        self.at_start = True

    def clear(self) -> None:
        if self.shown:
            self.terminal.write(CLEAR)
            self.terminal.flush()
            self.shown = False


class _Guarded:
    """A stream that clears the spinner before every write."""

    def __init__(self, stream: TextIO, line: _Line) -> None:
        self._stream = stream
        self._line = line

    def write(self, text: str) -> int:
        self._line.clear()
        written = self._stream.write(text)
        if text:
            self._line.at_start = text.endswith("\n")
        return written

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


_activities: list[tuple[str, float]] = []


@contextmanager
def activity(label: str) -> Iterator[None]:
    """Name what the spinner shows while the block runs, with its own clock."""
    entry = (label, time.monotonic())
    _activities.append(entry)
    try:
        yield
    finally:
        _activities.remove(entry)


async def _spin(line: _Line) -> None:
    frame = 0
    started = time.monotonic()
    while True:
        await asyncio.sleep(TICK_SECONDS)
        if not line.at_start:
            continue
        label, since = _activities[-1] if _activities else ("working", started)
        line.terminal.write(
            f"{CLEAR}{FRAMES[frame % len(FRAMES)]} {label} "
            f"{time.monotonic() - since:.0f} s"
        )
        line.terminal.flush()
        line.shown = True
        frame += 1


@asynccontextmanager
async def spinning() -> AsyncIterator[None]:
    """Show the spinner on a terminal stdout until the block ends, else do nothing."""
    if not sys.stdout.isatty():
        yield
        return
    stdout, stderr = sys.stdout, sys.stderr
    line = _Line(stdout)
    guarded = {stdout: _Guarded(stdout, line), stderr: _Guarded(stderr, line)}
    handlers = {
        handler: handler.stream
        for handler in logging.getLogger().handlers
        if isinstance(handler, logging.StreamHandler) and handler.stream in guarded
    }
    sys.stdout, sys.stderr = guarded[stdout], guarded[stderr]
    for handler, stream in handlers.items():
        handler.setStream(guarded[stream])
    spinner = asyncio.create_task(_spin(line))
    try:
        yield
    finally:
        spinner.cancel()
        sys.stdout, sys.stderr = stdout, stderr
        for handler, stream in handlers.items():
            handler.setStream(stream)
        line.clear()
