import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from hackathon.service import without_scenario

TIMEOUT_SECONDS = 180


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def hk_env(tmp_path: Path) -> dict[str, str]:
    return {
        **os.environ,
        "HK_RUN_DIRECTORY": str(tmp_path),
        "HACKATHON_HTTP_PORT": str(free_port()),
        "HACKATHON_MEDIA_PORT": str(free_port()),
        "HACKATHON_RERUN": "0",
        "HACKATHON_BIND": "127.0.0.1",
        "HEBBIAN_STATION_URL": "",
    }


def hk(env: dict[str, str], *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "hackathon", *arguments],
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )


def test_up_status_scenario_restart_down(hk_env: dict[str, str]) -> None:
    up = hk(hk_env, "up")
    assert up.returncode == 0, up.stderr
    try:
        assert "Scenario blocks (sim)" in up.stdout
        again = hk(hk_env, "up")
        assert again.returncode == 0
        assert "already running" in again.stdout
        conflicting = hk(hk_env, "up", "--scenario", "sort_pads")
        assert conflicting.returncode == 1
        assert "hk restart --scenario sort_pads" in conflicting.stderr
        status = hk(hk_env, "status")
        assert status.returncode == 0
        assert "arm disabled" in status.stdout
        switched = hk(hk_env, "scenario", "sort_pads")
        assert switched.returncode == 0, switched.stderr
        assert "Scenario sort_pads (sim)" in switched.stdout
        assert "* sort_pads" in hk(hk_env, "scenario").stdout
        restarted = hk(hk_env, "restart")
        assert "Scenario sort_pads (sim)" in restarted.stdout
    finally:
        stopped = hk(hk_env, "down")
    assert stopped.returncode == 0
    assert "stopped" in stopped.stdout
    assert hk(hk_env, "status").returncode == 3


def test_station_that_dies_at_startup_fails_up_with_its_error(
    hk_env: dict[str, str],
) -> None:
    up = hk(hk_env, "up", "--profile", "does-not-exist")
    assert up.returncode == 1
    assert "Cannot read the profile" in up.stderr
    assert hk(hk_env, "status").returncode == 3


def test_scenario_switch_drops_both_flag_spellings() -> None:
    arguments = ["--record", "--scenario", "a", "--scenario=b", "--real"]
    assert without_scenario(arguments) == ["--record", "--real"]
