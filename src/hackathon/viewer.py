"""Rerun gRPC server and web viewer in their own process, so a browser tab outlives stack restarts."""

import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from hackathon.service import run_directory

MEMORY_LIMIT = "1GiB"
READY_SECONDS = 15.0
STOP_SECONDS = 10.0
POLL_SECONDS = 0.1


def _pid_file() -> Path:
    return run_directory() / "viewer.pid"


def log_file() -> Path:
    return run_directory() / "viewer.log"


def _listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            return True
    except OSError:
        return False


def _executable() -> str:
    return shutil.which("rerun") or str(Path(sys.executable).parent / "rerun")


def running_pid() -> int | None:
    try:
        pid = int(_pid_file().read_text())
        os.kill(pid, 0)
    except (FileNotFoundError, ValueError, ProcessLookupError):
        return None
    command = subprocess.run(
        ["ps", "-o", "command=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return pid if "--serve-web" in command else None


def ensure(bind: str, grpc_port: int, web_port: int) -> None:
    """Start the viewer unless something already serves gRPC on that port."""
    if _listening(grpc_port):
        return
    command = [
        _executable(),
        "--serve-web",
        "--bind",
        bind,
        "--port",
        str(grpc_port),
        "--web-viewer-port",
        str(web_port),
        "--server-memory-limit",
        MEMORY_LIMIT,
        "--hide-welcome-screen",
        "--expect-data-soon",
    ]
    launched = subprocess.run(
        [
            "sh",
            "-c",
            'log=$1; shift; "$@" </dev/null >"$log" 2>&1 & echo $!',
            "sh",
            str(log_file()),
            *command,
        ],
        capture_output=True,
        text=True,
        check=True,
        start_new_session=True,
    )
    pid = int(launched.stdout)
    _pid_file().write_text(str(pid))
    deadline = time.monotonic() + READY_SECONDS
    while not _listening(grpc_port):
        if running_pid() is None or time.monotonic() > deadline:
            raise RuntimeError(
                f"the Rerun viewer did not start: {log_file().read_text()[-2000:]}"
            )
        time.sleep(POLL_SECONDS)


def stop() -> None:
    pid = running_pid()
    if pid is None:
        return
    os.killpg(os.getpgid(pid), signal.SIGTERM)
    deadline = time.monotonic() + STOP_SECONDS
    while running_pid() is not None and time.monotonic() < deadline:
        time.sleep(POLL_SECONDS)
    if running_pid() is None:
        _pid_file().unlink(missing_ok=True)
        print("stopped the viewer")
    else:
        print(
            f"hk: the viewer (pid {pid}) still runs, kill -KILL {pid}", file=sys.stderr
        )
