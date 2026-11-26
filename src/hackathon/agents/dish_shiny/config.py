"""Offsets for the dish-rack cutlery grasp. The plate rim pinch does not use these.

The jaw center sits this far from the tool along the jaw yaw, matching the SO-101
finger. A top-down grasp adds JAW_ACROSS_DEGREES to the handle yaw so the jaws
close across the handle, not along it.
"""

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
