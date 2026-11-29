"""Shared contracts for the place stage only.

Pick, perception, and reach-limit numbers live with teammates. Place skills
consume HeldItem + SlotPose and return PlaceResult.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# Kinds the place stage knows how to set down.
ItemKind = Literal[
    "plate",
    "bowl",
    "cup",
    "mug",
    "fork",
    "spoon",
    "teaspoon",
    "knife",
    "chopstick",
]

GraspType = Literal[
    "rim_pinch",
    "under_edge",
    "handle_top_down",
    "handle_side",
    "stub_attach",
]

# Why a place attempt ended. ok=True uses reason "ok".
PlaceReason = Literal[
    "ok",
    "reach",
    "effort_limit",
    "dropped",
    "not_in_slot",
    "not_in_caddy",
    "head_too_wide",
    "not_in_spot",
    "not_upright",
    "occupied",
    "wrong_kind",
    "precondition",
    "timeout",
    "unknown",
]

ReleaseMode = Literal["flat_drop", "handle_first"]


@dataclass(frozen=True)
class PoseXYZY:
    """World or tool-frame pose: metres and yaw in degrees about +Z."""

    x: float
    y: float
    z: float
    yaw: float = 0.0


@dataclass
class SlotPose:
    """One destination a teammate (or the truth stub) hands to place.

    Required from slot teammate: slot_id, accepts, x, y, z, yaw, occupied.
    Optional: none for v1 — all fields listed are required.
    """

    slot_id: str
    accepts: list[str]
    x: float
    y: float
    z: float
    yaw: float
    occupied: bool = False

    def pose(self) -> PoseXYZY:
        return PoseXYZY(self.x, self.y, self.z, self.yaw)


@dataclass
class HeldItem:
    """What is in the jaws when place starts.

    Required from pick teammate: item_id, kind, grasp_type, tool pose at grasp,
    item_in_tool offset, rim_side_degrees (rim grasps), up_axis.
    Optional: release_mode (cutlery only; default flat_drop), inverted (grid
    spots only; stub, default False), confidence (0..1).
    """

    item_id: str
    kind: str
    grasp_type: GraspType
    # Tool pose in world at the moment the grasp closed / attach happened.
    tool_at_grasp: PoseXYZY
    # Item origin relative to the tool frame when held (metres, yaw degrees).
    item_in_tool: PoseXYZY
    # Outward rim direction used for the pinch, degrees. Unused for handle grasps.
    rim_side_degrees: float = 90.0
    # Unit vector of the item's "up" in the item frame when rightly oriented.
    up_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    release_mode: ReleaseMode = "flat_drop"
    inverted: bool = False
    confidence: float = 1.0


@dataclass
class PlaceResult:
    """Outcome of one place skill call."""

    ok: bool
    reason: PlaceReason
    final_item_pose: PoseXYZY | None = None
    seconds: float = 0.0
    detail: str = ""
    slot_id: str | None = None
    item_id: str | None = None


@dataclass
class PlaceRequest:
    """One place job: held item plus the destination slot."""

    held: HeldItem
    slot: SlotPose
    extras: dict[str, float | str | bool] = field(default_factory=dict)
