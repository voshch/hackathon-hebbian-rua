"""pytest for insert_utensil_handle_first (simdemo)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("simdemo")

from simdemo.constants import CADDY_COMPARTMENTS, SLOT_MARGIN_MM  # noqa: E402
from simdemo.sim import SimStation  # noqa: E402
from simdemo.skills_insert_utensil import insert_utensil_handle_first  # noqa: E402


@pytest.fixture
def station() -> SimStation:
    s = SimStation()
    assert s.grasp_fork().ok
    return s


@pytest.mark.parametrize("compartment", list(range(1, CADDY_COMPARTMENTS + 1)))
def test_every_compartment_succeeds(station: SimStation, compartment: int) -> None:
    result = insert_utensil_handle_first(station, compartment)
    assert result.ok, result.reason
    assert station.fork.handle_down
    assert station.fork.compartment == compartment
    assert not station.fork.held


def test_invalid_compartment_fails(station: SimStation) -> None:
    result = insert_utensil_handle_first(station, 0)
    assert not result.ok
    assert "compartment" in result.reason.lower() or "range" in result.reason.lower()

    result = insert_utensil_handle_first(station, CADDY_COMPARTMENTS + 1)
    assert not result.ok


def test_no_utensil_held_fails() -> None:
    station = SimStation()
    assert not station.fork.held
    result = insert_utensil_handle_first(station, 1)
    assert not result.ok
    assert "held" in result.reason.lower()


def test_slot_misaligned_beyond_margin_collides(station: SimStation) -> None:
    caddy = station.caddy
    sx, sy = caddy.slot_xy(1)
    # Park above slot then shift past margin before the clearance check.
    station.arm.move_to(sx, sy, 200.0, fork=station.fork)
    station.arm.set_tilt(90.0, fork=station.fork)
    offset = (SLOT_MARGIN_MM + 5.0, 0.0)
    clear = station.arm.check_slot_clearance(
        caddy, 1, station.fork, xy_offset=offset
    )
    assert not clear.ok
    assert "collision" in clear.reason.lower()


def test_fork_ends_handle_down_in_right_compartment(station: SimStation) -> None:
    compartment = 2 if CADDY_COMPARTMENTS >= 2 else 1
    result = insert_utensil_handle_first(station, compartment)
    assert result.ok, result.reason
    fork = station.fork
    assert fork.handle_down
    assert fork.tilt_deg >= 80.0
    assert fork.compartment == compartment
    sx, sy = station.caddy.slot_xy(compartment)
    assert abs(fork.x - sx) <= station.caddy.margin
    assert abs(fork.y - sy) <= station.caddy.margin
