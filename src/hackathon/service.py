"""The stack as a background service: one per user, tracked in a run directory."""

import contextlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

READY_SECONDS = 300.0
STOP_SECONDS = 40.0
TERM_SECONDS = 20.0
POLL_SECONDS = 0.2
TAIL_LINES = 20


def run_directory() -> Path:
    override = os.environ.get("HK_RUN_DIRECTORY")
    if override:
        directory = Path(override)
    elif os.environ.get("XDG_RUNTIME_DIR"):
        directory = Path(os.environ["XDG_RUNTIME_DIR"]) / "hk"
    else:
        directory = Path(f"/tmp/hk-{os.getuid()}")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _pid_file() -> Path:
    return run_directory() / "pid"


def _args_file() -> Path:
    return run_directory() / "args.json"


def _ready_file() -> Path:
    return run_directory() / "ready.json"


def log_file() -> Path:
    return run_directory() / "stack.log"


def objects_file() -> Path:
    return run_directory() / "objects.json"


def _command_line(pid: int) -> str:
    result = subprocess.run(
        ["ps", "-o", "command=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip()


def _is_stack(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    command = _command_line(pid)
    return "--foreground" in command and ("hk" in command or "hackathon" in command)


def running_pid() -> int | None:
    """PID of the live stack, or None. Clears records a dead stack left behind."""
    try:
        pid = int(_pid_file().read_text())
    except (FileNotFoundError, ValueError):
        return None
    if _is_stack(pid):
        return pid
    _pid_file().unlink(missing_ok=True)
    _ready_file().unlink(missing_ok=True)
    return None


def saved_arguments() -> list[str]:
    try:
        return list(json.loads(_args_file().read_text()))
    except (FileNotFoundError, ValueError):
        return []


def ready_info() -> dict[str, object] | None:
    try:
        return json.loads(_ready_file().read_text())
    except (FileNotFoundError, ValueError):
        return None


def mark_ready(info: dict[str, object]) -> None:
    temporary = _ready_file().with_suffix(".tmp")
    temporary.write_text(json.dumps(info))
    temporary.replace(_ready_file())


@contextlib.contextmanager
def registered(arguments: list[str]) -> Iterator[None]:
    """Record this process as the stack for as long as it runs."""
    pid = os.getpid()
    other = running_pid()
    if other is not None and other != pid:
        raise SystemExit(f"hk: a stack is already running (pid {other}), see hk status")
    _ready_file().unlink(missing_ok=True)
    _args_file().write_text(json.dumps(arguments))
    _pid_file().write_text(str(pid))
    try:
        yield
    finally:
        with contextlib.suppress(FileNotFoundError, ValueError):
            if int(_pid_file().read_text()) == pid:
                _pid_file().unlink()
                _ready_file().unlink(missing_ok=True)


def tail(lines: int = TAIL_LINES) -> str:
    try:
        return "\n".join(log_file().read_text(errors="replace").splitlines()[-lines:])
    except FileNotFoundError:
        return ""


def describe(info: dict[str, object]) -> list[str]:
    lines = [f"Scenario {info['scenario']} ({info['mode']})"]
    if info.get("web"):
        lines.append(f"Web on {info['web']}")
    if info.get("record"):
        lines.append(f"Recording to {info['record']}")
    lines.append(f"Station {info['station']}, media {info['media']}")
    return lines


def start(arguments: list[str]) -> int:
    """Start the stack in the background and wait until it is ready."""
    pid = running_pid()
    if pid is not None:
        if arguments:
            print(
                f"hk: a stack is already running (pid {pid}) with "
                f"{shlex.join(saved_arguments()) or 'defaults'}. "
                f"to change it: hk restart {shlex.join(arguments)}",
                file=sys.stderr,
            )
            return 1
        print(f"already running (pid {pid})")
        info = ready_info()
        print("\n".join(describe(info)) if info else "still starting, see hk logs -f")
        return 0
    _ready_file().unlink(missing_ok=True)
    command = [sys.executable, "-m", "hackathon", "up", "--foreground", *arguments]
    with log_file().open("w") as log:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
    print(f"starting the stack, log {log_file()}", flush=True)
    deadline = time.monotonic() + READY_SECONDS
    try:
        while time.monotonic() < deadline:
            info = ready_info()
            if info is not None:
                print("\n".join(describe(info)))
                return 0
            if process.poll() is not None:
                print(
                    f"hk: the stack exited with code {process.returncode}:\n{tail()}",
                    file=sys.stderr,
                )
                return 1
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        print("\nthe stack keeps starting in the background, hk down cancels it")
        return 130
    print(
        f"hk: not ready after {READY_SECONDS:.0f} s, still starting. "
        "hk logs -f shows progress, hk down cancels it",
        file=sys.stderr,
    )
    return 1


def _wait_gone(pid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not _is_stack(pid):
            return True
        time.sleep(POLL_SECONDS)
    return not _is_stack(pid)


def down() -> int:
    """Stop the stack and the Rerun viewer."""
    from hackathon import viewer

    code = stop()
    viewer.stop()
    return code


def stop() -> int:
    """Ctrl-C the stack, then SIGTERM it if it does not exit. The viewer keeps running."""
    pid = running_pid()
    if pid is None:
        print("no stack running")
        return 0
    print(f"stopping the stack (pid {pid})", flush=True)
    os.kill(pid, signal.SIGINT)
    if not _wait_gone(pid, STOP_SECONDS):
        print(f"no exit after {STOP_SECONDS:.0f} s, sending SIGTERM", flush=True)
        os.kill(pid, signal.SIGTERM)
        if not _wait_gone(pid, TERM_SECONDS):
            print(
                f"hk: pid {pid} still runs: {_command_line(pid)}\n"
                f"kill it with: kill -KILL {pid}",
                file=sys.stderr,
            )
            return 1
    running_pid()
    print("stopped")
    return 0


def restart(arguments: list[str]) -> int:
    arguments = arguments or saved_arguments()
    code = stop()
    return code or start(arguments)


def without_scenario(arguments: list[str]) -> list[str]:
    kept: list[str] = []
    skip = False
    for argument in arguments:
        if skip:
            skip = False
        elif argument == "--scenario":
            skip = True
        elif not argument.startswith("--scenario="):
            kept.append(argument)
    return kept


def switch_scenario(name: str) -> int:
    arguments = [*without_scenario(saved_arguments()), "--scenario", name]
    # Drop sticky place-hold welds so a restarted scene does not boot jammed
    # against the table (enable then fails with Effort limit).
    with contextlib.suppress(Exception):
        from hackathon.agents.place.sim_hold import stop_hold

        stop_hold()
    for leftover in (
        run_directory() / "place_hold.json",
        run_directory() / "place_teleport.json",
    ):
        with contextlib.suppress(OSError):
            leftover.unlink(missing_ok=True)
    if running_pid() is None:
        return start(arguments)
    return restart(arguments)


def status() -> int:
    pid = running_pid()
    if pid is None:
        print("no stack running")
        if log_file().exists():
            print(f"last log {log_file()}")
        return 3
    started = _pid_file().stat().st_mtime
    print(f"running, pid {pid}, up {int(time.time() - started)} s")
    print(f"arguments {shlex.join(saved_arguments()) or '(defaults)'}")
    info = ready_info()
    if info is None:
        print("still starting, see hk logs -f")
        return 0
    print("\n".join(describe(info)))
    print(f"arm {_arm_status(str(info['station']), str(info['media']))}")
    from hackathon import viewer

    viewer_pid = viewer.running_pid()
    if viewer_pid is not None:
        print(f"viewer pid {viewer_pid}, log {viewer.log_file()}")
    print(f"log {log_file()}")
    return 0


def _arm_status(station: str, media: str) -> str:
    import asyncio

    from hebbian_rua import StationClient

    from hackathon.rehearse import ARM

    async def query() -> str:
        async with asyncio.timeout(3.0):
            async with StationClient(station, media_server=media) as client:
                state = await client.arm(ARM).state()
                return f"{state.mode.value}: {state.fault or state.active_trip}"

    try:
        return asyncio.run(query())
    except (OSError, TimeoutError) as error:
        return f"unknown ({type(error).__name__}: {error})"
