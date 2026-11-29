"""Destination checks for place skills."""

from __future__ import annotations

import json
import math

from hackathon.agents.place.types import PlaceReason, PoseXYZY, SlotPose
from hackathon.service import objects_file

UPRIGHT_DEG = 25.0
COMP_HALF_X = 0.0735 / 2.0
COMP_HALF_Y = 0.050 / 2.0


def _body(name: str) -> dict | None:
    path = objects_file()
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    return record.get("bodies", {}).get(name)


def check_utensil_in_caddy(
    slot: SlotPose, body_name: str, length_m: float
) -> tuple[bool, PlaceReason, PoseXYZY | None, str]:
    """Pass when centre in footprint, head above handle, ~vertical, resting."""
    body = _body(body_name)
    if body is None:
        return False, "not_in_caddy", None, f"{body_name} missing from ground truth"

    pos = body["pos"]
    xmat = body["xmat"]
    fx, fy, fz = float(pos[0]), float(pos[1]), float(pos[2])
    zz = float(xmat[8])  # local +Z (toward tip/head)
    tip_z = fz + (length_m / 2.0) * zz
    handle_z = fz - (length_m / 2.0) * zz
    lean = math.degrees(math.acos(min(1.0, abs(zz))))

    in_footprint = abs(fx - slot.x) <= COMP_HALF_X and abs(fy - slot.y) <= COMP_HALF_Y
    head_up = tip_z > handle_z
    upright = lean <= UPRIGHT_DEG
    resting = handle_z <= slot.z + 0.01 and fz < slot.z + length_m

    print(
        f"check {body_name}: in_footprint={in_footprint} "
        f"(centre {fx:.3f},{fy:.3f} vs slot {slot.x:.3f},{slot.y:.3f})",
        flush=True,
    )
    print(
        f"check {body_name}: head_up={head_up} (tip_z={tip_z:.3f} handle_z={handle_z:.3f})",
        flush=True,
    )
    print(
        f"check {body_name}: upright={upright} "
        f"(lean from vertical {lean:.1f} deg, limit {UPRIGHT_DEG})",
        flush=True,
    )
    print(
        f"check {body_name}: resting={resting} (fz={fz:.3f} rim_z={slot.z:.3f})",
        flush=True,
    )

    final = PoseXYZY(fx, fy, fz, yaw=0.0)
    if not in_footprint:
        return False, "not_in_caddy", final, "centre outside compartment footprint"
    if not head_up:
        return False, "not_upright", final, "head not above handle end"
    if not upright:
        return False, "not_upright", final, f"lean {lean:.1f} deg > {UPRIGHT_DEG}"
    if not resting:
        return False, "not_in_caddy", final, "utensil not resting in the caddy"
    return True, "ok", final, "all checks passed"


# Keep old name for any leftover imports.
def check_fork_in_caddy(
    slot: SlotPose, compartment: int = 1
) -> tuple[bool, PlaceReason, PoseXYZY | None, str]:
    return check_utensil_in_caddy(slot, "fork", 0.18)
