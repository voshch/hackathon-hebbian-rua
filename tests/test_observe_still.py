import asyncio
import time
from types import SimpleNamespace

import pytest

from hackathon import observe


def test_the_frame_is_taken_after_the_arm_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(observe, "STILL_POLL_SECONDS", 0.01)
    monkeypatch.setattr(observe, "AFTER_STILL_SECONDS", 0.0)
    readings = iter([[0.0] * 5, [0.1] * 5, [0.2] * 5, [0.2] * 5, [0.2] * 5])

    async def state() -> SimpleNamespace:
        return SimpleNamespace(measured_joints=next(readings))

    fetched = []

    async def camera_jpeg(name: str) -> SimpleNamespace:
        # the first frame is buffered from before the arm stopped, then fresh ones
        captured = time.time_ns() - (10**9 if not fetched else 0)
        fetched.append(captured)
        return SimpleNamespace(
            jpeg=b"frame%d" % len(fetched), captured_at_unix_ns=captured
        )

    station = SimpleNamespace(
        arm=lambda name: SimpleNamespace(state=state), camera_jpeg=camera_jpeg
    )
    joints, jpeg, _ = asyncio.run(observe.still_frame(station, "sim_wrist"))
    assert joints == [0.2] * 5
    assert jpeg == b"frame2"
