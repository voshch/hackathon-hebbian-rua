"""Ask the running MuJoCo stack to sticky-hold a free body on the tool site.

The simulator polls these files each control step. Place stubs use this so we
can test place without a working pick. Not used by teammate pick.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from hackathon.agents.place.types import PoseXYZY
from hackathon.service import run_directory


def hold_path() -> Path:
    return run_directory() / "place_hold.json"


def teleport_path() -> Path:
    return run_directory() / "place_teleport.json"


def start_hold(
    body: str, item_in_tool: PoseXYZY, *, scenario: str | None = None
) -> None:
    """Sticky-attach `body` (short MJCF name, e.g. plate) to the tool site."""
    payload = {
        "body": body,
        "scenario": scenario,
        "item_in_tool": {
            "x": item_in_tool.x,
            "y": item_in_tool.y,
            "z": item_in_tool.z,
            "yaw": item_in_tool.yaw,
        },
        "updated_at": time.time(),
    }
    path = hold_path()
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def stop_hold() -> None:
    path = hold_path()
    if path.is_file():
        path.unlink()


def teleport_body(body: str, pose: PoseXYZY, *, scenario: str | None = None) -> None:
    """One-shot set of a free body's world pose (pos + yaw about Z)."""
    payload = {
        "body": body,
        "scenario": scenario,
        "pose": {"x": pose.x, "y": pose.y, "z": pose.z, "yaw": pose.yaw},
        "updated_at": time.time(),
    }
    path = teleport_path()
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
