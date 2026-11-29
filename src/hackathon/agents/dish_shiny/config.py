"""Offsets for the dish-rack arm motions: cutlery grasp, reach limits, bowl rim side.

The jaw center sits this far from the tool along the jaw yaw, matching the SO-101
finger. A top-down grasp adds JAW_ACROSS_DEGREES to the handle yaw so the jaws
close across the handle, not along it.
"""

import os

JAW_CENTER_METERS = 0.021
JAW_ACROSS_DEGREES = 90.0
GRIPPER_OPEN = 0.8
GRIPPER_CLOSED = 0.0
MOVE_SPEED = 0.8
CLOSE_SPEED = 0.4
# Added above the top of the handle for the approach.
HOVER_CLEARANCE = 0.06
# How far the tool descends below the top of the handle before the jaws close.
CLOSE_INTO_HANDLE = 0.003

# Utensil cup, just in front of the rack. The rim is at 0.085 m.
# The drop stays above that rim: the utensil is released and falls in.
CADDY_X = 0.280
CADDY_Y = -0.050
CADDY_CARRY_Z = 0.16
CADDY_DROP_Z = 0.12
CADDY_RETREAT_Z = 0.20

# Mesh thickness in metres. The handle origin sits on the bottom face.
CUTLERY_THICKNESS = {
    "fork": 0.010,
    "knife": 0.010,
    "spoon": 0.010,
    "teaspoon": 0.008,
    "chopstick": 0.009,
}

# Tool-point distance from the arm base that the downward grasp has completed at.
# Closer than the minimum the wrist cannot point down. Replace both with the
# numbers from reach_probe.py once it has been run.
REACH_MIN_METERS = 0.16
REACH_MAX_METERS = 0.32
# Kept clear of both limits when choosing a bowl rim side, and when sampling trials.
REACH_MARGIN_METERS = 0.02

# (depth below the handle top, shift along the handle toward the head), per attempt.
# Attempt 0 is the original pinch. The retry changes something, because the sim is
# deterministic and an identical second attempt fails the same way.
RETRY_VARIATIONS = (
    (0.003, 0.0),
    (0.006, 0.012),
)

# Where on a bowl's rim the jaws close. "fixed" is the original +Y face, which is
# yaw 90. "auto" tries the sides in SIDE_ANGLES and keeps the one whose pick and
# rack points both sit furthest inside the reach band. Switch per run with
# DISH_BOWL_SIDE=auto. The plate always uses the +Y face.
BOWL_SIDE_MODE = os.environ.get("DISH_BOWL_SIDE", "fixed")
# Direction from the bowl centre out to the pinch point, degrees. 90 is +Y.
SIDE_ANGLES = (90.0, 45.0, 135.0, 0.0, 180.0, -45.0, -135.0, -90.0)
