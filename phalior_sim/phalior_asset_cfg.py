"""Isaac Lab 3.0 ArticulationCfg for Phalior v2."""

from __future__ import annotations

from pathlib import Path

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from . import PHALIOR_DOF_ORDER, PHALIOR_SHOULDER_JOINTS, PHALIOR_WHEEL_JOINTS

SIM_ROOT = Path(__file__).resolve().parents[1]
PHALIOR_USD_PATH = SIM_ROOT / "assets" / "phalior_v2" / "usd" / "phalior_v2" / "phalior_v2.usda"
PHALIOR_MJCF_PATH = SIM_ROOT / "assets" / "phalior_v2" / "phalior_v2.xml"

PHALIOR_V2_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(PHALIOR_USD_PATH),
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            max_depenetration_velocity=10.0,
            enable_gyroscopic_forces=True,
            linear_damping=0.0,
            angular_damping=0.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=1,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
        copy_from_source=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.58),
        joint_pos={name: 0.0 for name in PHALIOR_DOF_ORDER},
        joint_vel={name: 0.0 for name in PHALIOR_DOF_ORDER},
    ),
    actuators={
        # DM4310 shoulders: implicit velocity drive matching Isaac Gym DOF_MODE_VEL (damping=800).
        "shoulders": ImplicitActuatorCfg(
            joint_names_expr=list(PHALIOR_SHOULDER_JOINTS),
            stiffness=0.0,
            damping=800.0,
            joint_effort_limit=42.0,
        ),
        # M1502E_111 wheels: pure effort drive; current/delay/speed-curve dynamics run at 1 kHz.
        # Override URDF's 9.95 rad/s velocity limit (PhysX enforces it as a hard clamp < 210 rpm).
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=list(PHALIOR_WHEEL_JOINTS),
            stiffness=0.0,
            damping=0.0,
            joint_effort_limit=2.0,
            joint_velocity_limit=100.0,
        ),
    },
)
