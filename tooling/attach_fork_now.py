"""Sticky-weld the fork to the tool site without moving the arm.

Works even when the arm is effort-tripped: the sim kinematically attaches
``place_only/fork`` to the tool site every control step.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from hackathon.agents.place.held_fork import FORK_IN_TOOL
from hackathon.agents.place.sim_hold import hold_path, start_hold, stop_hold
from hackathon.service import run_directory


def main() -> None:
    stop_hold()
    start_hold("fork", FORK_IN_TOOL, scenario="place_only")
    path = hold_path()
    print(f"wrote {path}", flush=True)
    print(path.read_text(), flush=True)
    # Wait for objects.json to refresh.
    time.sleep(1.5)
    objects = run_directory() / "objects.json"
    if objects.is_file():
        data = json.loads(objects.read_text())
        print("fork pos:", data.get("bodies", {}).get("fork", {}).get("pos"), flush=True)
    print(
        "Fork should now sit in the jaws (weld). "
        "If the arm is still tripped, clear/enable before teach moves.",
        flush=True,
    )


if __name__ == "__main__":
    main()
