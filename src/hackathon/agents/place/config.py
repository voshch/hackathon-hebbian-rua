"""Place-stage defaults. Does not change pick or reach-limit numbers."""

from pathlib import Path

from hackathon.agents.dish_shiny.config import (  # noqa: F401
    REACH_MAX_METERS,
    REACH_MIN_METERS,
)

_AGENT_DIR = Path(__file__).resolve().parent

# Default scenario for truth slots / stub pick. Override with --scenario.
DEFAULT_SCENARIO = "plate_rack"

# Stub hold: plate origin in the tool frame while "held" (metres, yaw degrees).
# Tool approaches down; plate flat; rim toward +Y in world when yaw=0 and tool yaw=90.
STUB_PLATE_IN_TOOL = (0.0, -0.065, -0.012, 0.0)
STUB_CARRY_POSE = (0.220, 0.100, 0.120)  # tool xyz while stub-holding
STUB_CARRY_YAW = 90.0

# Measured slot offsets for plate_rack (from rack_upper_board).
PLATE_RACK_BODY = "rack_upper_board"
PLATE_RACK_SLOT_OFFSETS = (
    # slot_id, dx, dy, dz, accepts
    ("upper_slot_0", 0.0, 0.030, 0.052, ("plate",)),
    ("upper_slot_1", 0.0, -0.004, 0.052, ("plate",)),
)
