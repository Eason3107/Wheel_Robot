"""Isaac Lab 3.0 DirectRLEnvCfg & dual-backend presets for Phalior v2."""

from __future__ import annotations

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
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
    """Flat ground + Phalior v2 articulation + dome light."""

    terrain = PHALIOR_TERRAIN_CFG
    robot: ArticulationCfg = replace(PHALIOR_V2_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class PhaliorDirectEnvCfg(DirectRLEnvCfg):
    """1:1 Isaac Lab 3.0 port of PhaliorShoulderServoCfg (200 Hz policy, 1 kHz physics)."""

    episode_length_s: float = 30.0
    decimation: int = 5
    action_space: int = 4
    observation_space: int = 21
    state_space: int = 29

    # Simulation: 1 kHz physics, 200 Hz policy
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

    # Action / observation scaling matching PhaliorShoulderServoCfg
    clip_actions: float = 2.0
    clip_observations: float = 100.0
    action_scale: float = 1.0
    obs_scale_lin_vel: float = 2.0
    obs_scale_ang_vel: float = 0.25
    obs_scale_dof_pos: float = 1.0
    obs_scale_dof_vel: float = 0.05
    obs_scale_arm_range: float = 1.0

    # Evaluation / control options
    add_obs_noise: bool = False
    lock_shoulder_targets: bool = False
    fixed_command: tuple[float, float, float] | None = None

    # Termination thresholds matching PhaliorRobot.check_termination()
    termination_height: float = 0.30
    termination_lateral_gravity: float = 0.717356
