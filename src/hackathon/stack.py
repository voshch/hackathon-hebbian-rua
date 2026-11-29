"""Run a RUA station with the MuJoCo simulator, or on a physical arm, as one process tree."""

import asyncio
import logging
import os
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from hackathon.rehearse import ARM
from hackathon.scenario import Scenario
from hackathon.settings import data_directory
from hackathon.sim.rerun_scene import RerunConfig
from hackathon.sim.simulator import Simulator, serve

log = logging.getLogger(__name__)

DEFAULT_PROFILE = "so101-sim-only-no-real-arm"
STOP_GRACE_SECONDS = 15.0
STARTUP_POLL_SECONDS = 0.1


def rua_executable() -> str:
    found = shutil.which("rua")
    if found is None:
        raise SystemExit("rua is not on PATH, run inside `uv run` or the dev container")
    return found


def short_work_directory() -> Path:
    """A fresh directory under /tmp, short enough for Unix socket paths."""
    return Path(tempfile.mkdtemp(prefix="rua-", dir="/tmp"))


@contextmanager
def station(
    work_directory: Path | None,
    *,
    profile: str = DEFAULT_PROFILE,
    bind: str = "127.0.0.1",
    http_port: int = 8792,
    media_port: int = 8781,
    extra: tuple[str, ...] = (),
) -> Iterator[subprocess.Popen[bytes]]:
    """`rua serve`, stopped with SIGINT on exit. A work directory means a simulated arm."""
    command = [
        rua_executable(),
        "serve",
        "--profile",
        profile,
        "--local-only-no-remote-cameras",
    ]
    if work_directory is not None:
        command += ["--work-directory", str(work_directory)]
    command += [
        "--http-address",
        f"{bind}:{http_port}",
        "--media-address",
        f"{bind}:{media_port}",
        "--trace-directory",
        str(data_directory() / "traces"),
        *extra,
    ]
    log.info("starting %s", " ".join(command))
    process = subprocess.Popen(command, start_new_session=True)
    try:
        yield process
    finally:
        stop(process)


def stop(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=STOP_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        log.warning(
            "station ignored SIGINT for %.0f s, terminating", STOP_GRACE_SECONDS
        )
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=STOP_GRACE_SECONDS)


def _interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def run_stack(
    *,
    profile: str = DEFAULT_PROFILE,
    bind: str = "127.0.0.1",
    http_port: int = 8792,
    media_port: int = 8781,
    work_directory: Path | None = None,
    rerun: RerunConfig | None = None,
    scenario: Scenario | None = None,
    on_ready: Callable[[], None] | None = None,
) -> int:
    """Start a station on a fresh work directory, then serve the scene to it."""
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, _interrupt)
    work = work_directory or short_work_directory()
    work.mkdir(parents=True, exist_ok=True)
    with station(
        work, profile=profile, bind=bind, http_port=http_port, media_port=media_port
    ) as process:
        try:
            plant_socket = work / f"{ARM}.plant.sock"
            while not plant_socket.exists():
                if process.poll() is not None:
                    log.error(
                        "the station exited with code %s before opening %s",
                        process.returncode,
                        plant_socket,
                    )
                    return 1
                time.sleep(STARTUP_POLL_SECONDS)
            serve(work, Simulator(scenario), rerun=rerun, on_ready=on_ready)
        except KeyboardInterrupt:
            log.info("interrupted")
            return 0
    log.error("the station stopped")
    return 1


def _profile_argument(profile: str) -> str:
    return str(Path(profile).expanduser()) if profile.startswith("~") else profile


def run_real(
    *,
    profile: str,
    cameras: tuple[str, ...] = (),
    simulate: bool = False,
    bind: str = "127.0.0.1",
    http_port: int = 8792,
    media_port: int = 8781,
    rerun: RerunConfig | None = None,
    on_ready: Callable[[], None] | None = None,
) -> int:
    """Start a station on the physical arm, and mirror it to Rerun when configured."""
    from hackathon.real import camera_name, watch

    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, _interrupt)
    extra = tuple(argument for spec in cameras for argument in ("--camera", spec))
    if simulate:
        extra += ("--no-physics-stand-in",)
    with station(
        None,
        profile=_profile_argument(profile),
        bind=bind,
        http_port=http_port,
        media_port=media_port,
        extra=extra,
    ) as process:
        try:
            asyncio.run(
                watch(
                    process,
                    f"http://127.0.0.1:{http_port}",
                    f"http://127.0.0.1:{media_port}",
                    [camera_name(spec) for spec in cameras],
                    rerun,
                    on_ready,
                )
            )
        except KeyboardInterrupt:
            log.info("interrupted")
            return 0
    log.error("the station stopped")
    return 1
