"""Isaac Lab 3.0 DirectRLEnvCfg, DR events and physics configurations for Phalior v2."""

from __future__ import annotations

import math

import torch
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg, mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace

from . import ISAACLAB_BACKENDS
from .actuators import PhaliorActuatorDRCfg
from .friction import randomize_friction
from .mass_properties import randomize_wheel_mass_and_base_com
from .phalior_asset_cfg import PHALIOR_V2_CFG

PHALIOR_TERRAIN_CFG = TerrainImporterCfg(
    prim_path="/World/ground",
    terrain_type="plane",
    collision_group=-1,
    physics_material=sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="average",
        restitution_combine_mode="average",
        static_friction=1.0,
        dynamic_friction=1.0,
        restitution=0.0,
    ),
    debug_vis=False,
)


def make_physics_cfg(backend: str):
    """Select an explicit runtime. The legacy 'physx' alias selects kitless OvPhysX."""
    key = backend.lower().strip()
    if key in ("newton", "newton_mjwarp", "mjwarp"):
        return NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=64,
                nconmax=32,
                cone="pyramidal",
                integrator="implicitfast",
                impratio=1,
            ),
            num_substeps=1,
            debug_mode=False,
        )
    if key in ("ovphysx", "physx"):
        return OvPhysxCfg()
    if key == "isaacsim_physx":
        return PhysxCfg(solver_type=1)  # TGS; launch_simulation starts Kit even with --viz none.
    raise ValueError(f"Unsupported backend: {backend!r} (expected one of {ISAACLAB_BACKENDS})")


@configclass
class PhaliorSceneCfg(InteractiveSceneCfg):
    """Flat ground + Phalior v2 articulation + base contact sensor + dome light."""

    terrain = PHALIOR_TERRAIN_CFG
    robot: ArticulationCfg = replace(PHALIOR_V2_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link",
        history_length=1,
        track_air_time=False,
    )
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class PhaliorRewardsCfg:
    """Exact reward scales & parameters matching PhaliorShoulderServoCfg."""

    only_positive_rewards: bool = True
    tracking_sigma: float = 0.25
    soft_dof_pos_limit: float = 0.9
    action_rate_reference_dt: float = 0.02

    tracking_lin_vel: float = 3.0
    tracking_ang_vel: float = 3.0
    ang_vel_xy: float = -0.05
    orientation: float = -1.0
    dof_vel: float = -0.25
    action_rate: float = -0.08
    action_out_of_bound: float = -0.05
    dof_pos_limits: float = 0.0
    alive: float = 1.0
    arm_raise: float = 2.0
    arm_raise_error: float = 0.0
    arm_raise_stability: float = 0.0
    dof_pos_asymmetry: float = -1.5
    torques: float = -0.1
    wheel_spin_penalty: float = -0.2
    stand_still: float = 0.0
    pitch_rate_penalty: float = 0.0


@configclass
class PhaliorNoiseCfg:
    """Actor uniform observation noise scales matching PhaliorShoulderServoCfg."""

    noise_level: float = 1.0
    dof_pos: float = 0.01
    dof_vel: float = 0.05
    ang_vel: float = 0.03
    gravity: float = 0.01


@configclass
class PhaliorCommandsCfg:
    """3-mode mutually exclusive command ranges matching PhaliorShoulderServoCfg."""

    resampling_time_s: float = 10.0
    lin_vel_x_range: tuple[float, float] = (-0.5, 0.5)
    lin_vel_deadband: float = 0.1
    ang_vel_yaw_range: tuple[float, float] = (-0.5, 0.5)
    ang_vel_deadband: float = 0.2
    arm_raise_range: tuple[float, float] = (0.0, 0.0)


def push_at_episode_interval(env, env_ids, interval_s: float, max_velocity_xy: float):
    """Overwrite horizontal world velocity on due rows after autoreset (including age zero)."""
    ages = env.episode_length_buf
    interval_steps = math.ceil(interval_s / env.step_dt)
    if env_ids is None:
        due = (ages % interval_steps == 0).nonzero().flatten()
    else:
        rows = torch.arange(env.num_envs, device=env.device)[env_ids]
        due = rows[ages[rows] % interval_steps == 0]
    if len(due):
        robot = env.scene["robot"]
        velocity = robot.data.root_vel_w.torch[due]
        velocity[:, :2].uniform_(-max_velocity_xy, max_velocity_xy)
        robot.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=due)


@configclass
class PhaliorEventCfg:
    """Domain randomization events matching PhaliorShoulderServoCfg."""

    physics_material = EventTerm(func=randomize_friction, mode="startup")

    base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (0.80, 1.20),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    wheel_mass_and_base_com = EventTerm(func=randomize_wheel_mass_and_base_com, mode="startup")

    push_robot = EventTerm(
        func=push_at_episode_interval,
        mode="post_episode_step",
        params={"interval_s": 4.0, "max_velocity_xy": 0.2},
    )


@configclass
class PhaliorDirectEnvCfg(DirectRLEnvCfg):
    """Deterministic evaluation config (Phase 1 compatible, no DR/noise)."""

    episode_length_s: float = 30.0
    decimation: int = 5
    action_space: int = 4
    observation_space: int = 21
    state_space: int = 29

    sim: SimulationCfg = SimulationCfg(
        dt=0.001,
        render_interval=5,
        physics=make_physics_cfg("newton_mjwarp"),
    )

    scene: PhaliorSceneCfg = PhaliorSceneCfg(
        num_envs=4,
        env_spacing=3.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )

    events: PhaliorEventCfg | None = None
    rewards: PhaliorRewardsCfg = PhaliorRewardsCfg()
    noise: PhaliorNoiseCfg = PhaliorNoiseCfg()
    commands: PhaliorCommandsCfg = PhaliorCommandsCfg()

    # Action / observation scaling matching PhaliorShoulderServoCfg
    clip_actions: float = 2.0
    clip_observations: float = 100.0
    action_scale: float = 1.0
    obs_scale_lin_vel: float = 2.0
    obs_scale_ang_vel: float = 0.25
    obs_scale_dof_pos: float = 1.0
    obs_scale_dof_vel: float = 0.05
    obs_scale_arm_range: float = 1.0

    # Control / evaluation switches
    add_obs_noise: bool = False
    resample_commands: bool = False
    init_root_vel_range: float = 0.0
    lock_shoulder_targets: bool = False
    fixed_command: tuple[float, float, float] | None = None
    actuator_dr: PhaliorActuatorDRCfg = PhaliorActuatorDRCfg(enabled=False)
    actuator_max_delay_s: float | None = None
    obs_max_delay_steps: int = 0
    # None selects the original projected-gravity observation. B1 updates at physics_dt.
    imu_correction_per_s: float | None = None
    imu_accel_scale: float = 1.0  # 0 removes translational acceleration for paired ablations
    imu_offset_from_base_com_m: tuple[float, float, float] | None = None

    # Termination thresholds matching PhaliorRobot.check_termination()
    termination_height: float = 0.30
    termination_lateral_gravity: float = 0.717356
    termination_contact_force: float = 1.0


@configclass
class PhaliorTrainEnvCfg(PhaliorDirectEnvCfg):
    """Full training config with DR, observation noise, and 3-mode command resampling."""

    events: PhaliorEventCfg = PhaliorEventCfg()
    add_obs_noise: bool = True
    resample_commands: bool = True
    init_root_vel_range: float = 0.5
    scene: PhaliorSceneCfg = PhaliorSceneCfg(
        num_envs=4096,
        env_spacing=3.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )


@configclass
class PhaliorRobustEventCfg:
    """Wide URDF + contact DR for drop-in Sim2Real robustness without fine actuator Sys-ID."""

    physics_material = EventTerm(func=randomize_friction, mode="startup")

    base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (0.75, 1.25),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    leg_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_leg", "right_leg"]),
            "mass_distribution_params": (0.80, 1.20),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    wheel_mass_and_base_com = EventTerm(
        func=randomize_wheel_mass_and_base_com,
        mode="startup",
        params={
            "wheel_scale_range": (0.88, 1.22),
            "com_offset_xyz": (0.022, 0.012, 0.050),
        },
    )

    push_robot = EventTerm(
        func=push_at_episode_interval,
        mode="post_episode_step",
        params={"interval_s": 4.0, "max_velocity_xy": 0.20},
    )


@configclass
class PhaliorRobustTrainEnvCfg(PhaliorTrainEnvCfg):
    """Drop-in (21->4) wide actuator + URDF DR training config for zero-change hardware transfer."""

    events: PhaliorRobustEventCfg = PhaliorRobustEventCfg()
    actuator_dr: PhaliorActuatorDRCfg = PhaliorActuatorDRCfg(enabled=True)
    actuator_max_delay_s: float | None = 0.040
    obs_max_delay_steps: int = 3
    rewards: PhaliorRewardsCfg = PhaliorRewardsCfg(action_rate=-0.08)


@configclass
class PhaliorRealFastEventCfg(PhaliorRobustEventCfg):
    """Wider low-mass/inertia URDF DR calibrated after 2026-12-03 real-robot oscillation diagnostics."""

    base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (0.65, 1.20),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    leg_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_leg", "right_leg"]),
            "mass_distribution_params": (0.75, 1.20),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    wheel_mass_and_base_com = EventTerm(
        func=randomize_wheel_mass_and_base_com,
        mode="startup",
        params={
            "wheel_scale_range": (0.80, 1.20),
            "com_offset_xyz": (0.025, 0.012, 0.050),
        },
    )


@configclass
class PhaliorRealFastTrainEnvCfg(PhaliorTrainEnvCfg):
    """Real-calibrated fast wheel actuator + firmware 1kHz IMU + 100ms CAN velocity LPF (B1 12/12 gate target)."""

    events: PhaliorRealFastEventCfg = PhaliorRealFastEventCfg()
    imu_correction_per_s: float | None = 2.0
    actuator_dr: PhaliorActuatorDRCfg = PhaliorActuatorDRCfg(
        enabled=True,
        wheel_gain_base_range=(0.75, 1.55),
        wheel_gain_lr_rel_range=(0.92, 1.08),
        wheel_fast_fraction_range=(0.80, 1.00),
        wheel_fast_tau_s_range=(0.005, 0.020),
        wheel_slow_tau_s_range=(0.015, 0.060),
        wheel_delay_s_base_range=(0.000, 0.045),
        wheel_delay_s_lr_jitter=(-0.003, 0.003),
        wheel_delay_s_max=0.050,
        wheel_stiction_nm_range=(0.0, 0.14),
        wheel_coulomb_ratio_range=(0.70, 0.95),
        wheel_viscous_nm_s_range=(0.0, 0.020),
        wheel_torque_bias_nm_range=(-0.030, 0.030),
        obs_delay_steps_range=(0, 1),
        imu_pitch_bias_rad_range=(-0.030, 0.030),
        imu_roll_bias_rad_range=(-0.050, 0.050),
        wheel_vel_obs_lpf_tau_s_range=(0.050, 0.140),
        wheel_vel_obs_zoh_substeps=10,
        lock_shoulders_prob=0.70,
        curriculum_init_scale=0.80,
        curriculum_ramp_steps=960,
    )
    actuator_max_delay_s: float | None = 0.055
    obs_max_delay_steps: int = 2
    rewards: PhaliorRewardsCfg = PhaliorRewardsCfg(
        action_rate=-0.50,
        torques=-0.20,
        pitch_rate_penalty=-1.20,
    )


@configclass
class PhaliorB1LowBwCommandsCfg(PhaliorCommandsCfg):
    """Low-bandwidth stand / slow-walk commands for B1 locked-shoulder ice-breaker."""

    lin_vel_x_range: tuple[float, float] = (-0.15, 0.15)
    lin_vel_deadband: float = 0.05
    ang_vel_yaw_range: tuple[float, float] = (-0.15, 0.15)
    ang_vel_deadband: float = 0.05
    arm_raise_range: tuple[float, float] = (0.0, 0.0)


@configclass
class PhaliorB1LowBwEventCfg(PhaliorRealFastEventCfg):
    """Wide low-mass DR (0.6-1.2x) with gentle push (0.08 m/s) for B1 low-bandwidth stand."""

    base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (0.60, 1.20),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    leg_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_leg", "right_leg"]),
            "mass_distribution_params": (0.70, 1.20),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    push_robot = EventTerm(
        func=push_at_episode_interval,
        mode="post_episode_step",
        params={"interval_s": 4.0, "max_velocity_xy": 0.08},
    )


@configclass
class PhaliorB1LowBwTrainEnvCfg(PhaliorTrainEnvCfg):
    """Plan A: 21->4 low-bandwidth B1 stand/slow policy (100% locked shoulders, 0-40ms delay, gain 0.6-2.0x)."""

    events: PhaliorB1LowBwEventCfg = PhaliorB1LowBwEventCfg()
    commands: PhaliorB1LowBwCommandsCfg = PhaliorB1LowBwCommandsCfg()
    init_root_vel_range: float = 0.12
    lock_shoulder_targets: bool = True
    imu_correction_per_s: float | None = 2.0
    actuator_dr: PhaliorActuatorDRCfg = PhaliorActuatorDRCfg(
        enabled=True,
        wheel_gain_base_range=(0.60, 2.00),
        wheel_gain_lr_rel_range=(0.92, 1.08),
        wheel_fast_fraction_range=(0.80, 1.00),
        wheel_fast_tau_s_range=(0.005, 0.020),
        wheel_slow_tau_s_range=(0.015, 0.060),
        wheel_delay_s_base_range=(0.000, 0.040),
        wheel_delay_s_lr_jitter=(-0.003, 0.003),
        wheel_delay_s_max=0.045,
        wheel_stiction_nm_range=(0.0, 0.14),
        wheel_coulomb_ratio_range=(0.70, 0.95),
        wheel_viscous_nm_s_range=(0.0, 0.020),
        wheel_torque_bias_nm_range=(-0.030, 0.030),
        # 0/5/10 ms proprioceptive delay covers MPU-6500 DLPF_CFG=3 (~6 ms) and 0 ms eval
        obs_delay_steps_range=(0, 2),
        imu_pitch_bias_rad_range=(-0.030, 0.030),
        imu_roll_bias_rad_range=(-0.050, 0.050),
        wheel_vel_obs_lpf_tau_s_range=(0.060, 0.130),
        wheel_vel_obs_zoh_substeps=10,
        lock_shoulders_prob=1.0,
        curriculum_init_scale=0.35,
        curriculum_ramp_steps=4800,
    )
    actuator_max_delay_s: float | None = 0.050
    obs_max_delay_steps: int = 2
    rewards: PhaliorRewardsCfg = PhaliorRewardsCfg(
        action_rate=-0.80,
        torques=-0.30,
        pitch_rate_penalty=-2.00,
        stand_still=-0.40,
        wheel_spin_penalty=-0.50,
    )


@configclass
class PhaliorB1p5CommandsCfg(PhaliorCommandsCfg):
    """Locked-shoulder stand + low/mid-speed locomotion commands (B1.5)."""

    lin_vel_x_range: tuple[float, float] = (-0.35, 0.35)
    lin_vel_deadband: float = 0.05
    ang_vel_yaw_range: tuple[float, float] = (-0.50, 0.50)
    ang_vel_deadband: float = 0.05
    arm_raise_range: tuple[float, float] = (0.0, 0.0)


@configclass
class PhaliorB1p5EventCfg(PhaliorB1LowBwEventCfg):
    """Real-calibrated B1.5 DR: low-mass spread + moderate push (0.12 m/s)."""

    push_robot = EventTerm(
        func=push_at_episode_interval,
        mode="post_episode_step",
        params={"interval_s": 4.0, "max_velocity_xy": 0.12},
    )


@configclass
class PhaliorB1p5LockedLocoTrainEnvCfg(PhaliorB1LowBwTrainEnvCfg):
    """B1.5 locked-shoulder locomotion & stand policy calibrated against 2026-12-04 real run.

    Upgrades over PhaliorB1LowBwTrainEnvCfg based on offline Sim2Real verification:
      - IMU mount bias DR expanded to pitch ±0.060 rad (±3.44 deg), roll ±0.070 rad (±4.0 deg)
      - Wheel stiction expanded to [0, 0.22] N*m, viscous drag to [0, 0.050] N*m*s/rad,
        and torque bias to ±0.045 N*m (covers ~0.5-1 deg floor slope)
      - Commands widened to vx in [-0.35, 0.35] m/s, wz in [-0.50, 0.50] rad/s (shoulders locked)
      - Paired with left-right mirror symmetry in train_rsl_rl.py (--b1p5_loco)
    """

    events: PhaliorB1p5EventCfg = PhaliorB1p5EventCfg()
    commands: PhaliorB1p5CommandsCfg = PhaliorB1p5CommandsCfg()
    init_root_vel_range: float = 0.15
    actuator_dr: PhaliorActuatorDRCfg = PhaliorActuatorDRCfg(
        enabled=True,
        wheel_gain_base_range=(0.60, 2.00),
        wheel_gain_lr_rel_range=(0.92, 1.08),
        wheel_fast_fraction_range=(0.80, 1.00),
        wheel_fast_tau_s_range=(0.005, 0.020),
        wheel_slow_tau_s_range=(0.015, 0.060),
        wheel_delay_s_base_range=(0.000, 0.040),
        wheel_delay_s_lr_jitter=(-0.003, 0.003),
        wheel_delay_s_max=0.045,
        wheel_stiction_nm_range=(0.0, 0.22),
        wheel_coulomb_ratio_range=(0.70, 0.95),
        wheel_viscous_nm_s_range=(0.0, 0.050),
        wheel_torque_bias_nm_range=(-0.045, 0.045),
        obs_delay_steps_range=(0, 2),
        imu_pitch_bias_rad_range=(-0.060, 0.060),
        imu_roll_bias_rad_range=(-0.070, 0.070),
        wheel_vel_obs_lpf_tau_s_range=(0.060, 0.130),
        wheel_vel_obs_zoh_substeps=10,
        lock_shoulders_prob=1.0,
        curriculum_init_scale=0.30,
        curriculum_ramp_steps=4800,
    )
    rewards: PhaliorRewardsCfg = PhaliorRewardsCfg(
        action_rate=-0.65,
        torques=-0.25,
        pitch_rate_penalty=-1.80,
        stand_still=-0.40,
        wheel_spin_penalty=-0.50,
    )
