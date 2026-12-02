"""Phalior v2 Isaac Lab 3.0 migration and Sim2Sim verification package."""

ISAACLAB_BACKENDS = ("newton_mjwarp", "ovphysx", "isaacsim_physx")

PHALIOR_DOF_ORDER = (
    "left_leg_joint",
    "left_wheel_joint",
    "right_leg_joint",
    "right_wheel_joint",
)
PHALIOR_SHOULDER_JOINTS = ("left_leg_joint", "right_leg_joint")
PHALIOR_WHEEL_JOINTS = ("left_wheel_joint", "right_wheel_joint")
