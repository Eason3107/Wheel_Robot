"""Isaac Lab 3.0 DirectRLEnvCfg, DR events & dual-backend presets for Phalior v2."""

from __future__ import annotations

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg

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
    """Build backend physics configuration for 'newton_mjwarp' or 'ovphysx'."""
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
    raise ValueError(f"Unsupported backend: {backend!r} (expected 'newton_mjwarp' or 'ovphysx')")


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


@configclass
class PhaliorEventCfg:
    """Domain randomization events matching PhaliorShoulderServoCfg."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.4, 1.5),
            "dynamic_friction_range": (0.4, 1.5),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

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

    wheel_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_wheel"),
            "mass_distribution_params": (0.95, 1.15),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    # Whole-body COM shift +/-[0.005, 0.01, 0.05] m scaled by M_total / M_base (9.90 / 4.538 = 2.1816).
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "com_range": {"x": (-0.0109, 0.0109), "y": (-0.0218, 0.0218), "z": (-0.1091, 0.1091)},
        },
    )

    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 4.0),
        params={
            "velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2)},
        },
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
