"""Legacy Gym friction buckets for the Phalior robot on its unit-friction plane."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

if TYPE_CHECKING:
    from isaaclab.envs import DirectRLEnv


_MU_MIN, _MU_MAX = 0.4, 1.5
_GROUND_MU = 1.0
_NUM_BUCKETS = 64


def _set_newton(env, rows, mu):
    from newton import ModelFlags

    manager = env.sim.physics_manager
    model = manager.get_model()
    ground_prefix = env.cfg.scene.terrain.prim_path + "/"
    (plane_id,) = [i for i, path in enumerate(model.shape_label) if path.startswith(ground_prefix)]

    # Equal-priority MJWarp geoms combine sliding friction by max. Encode the
    # lowest possible contact coefficient on the shared plane, and the desired
    # pair coefficient on each robot. Keep the model authoritative on refresh.
    robot_view = env.scene["robot"].root_view
    shapes = wp.to_torch(robot_view.get_attribute("shape_material_mu", model)[:, 0])
    wp.to_torch(model.shape_material_mu)[plane_id] = (_GROUND_MU + _MU_MIN) / 2
    shapes[rows.to(shapes.device)] = ((_GROUND_MU + mu) / 2).to(shapes.device)[:, None]
    manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


def _set_physx(view, rows, mu, *, ov):
    if ov:
        from isaaclab_ov.tensor_types import SHAPE_FRICTION_AND_RESTITUTION

        materials = wp.to_torch(view.get_attribute(SHAPE_FRICTION_AND_RESTITUTION))
    else:
        materials = wp.to_torch(view.get_material_properties())

    # Both APIs take a full material buffer plus the indices to commit.
    rows = rows.to(materials.device)
    materials[rows, :, :2] = mu.to(materials.device)[:, None, None]
    data = wp.from_torch(materials.contiguous())
    indices = wp.from_torch(rows.to(torch.int32).contiguous())
    if ov:
        view.set_attribute(SHAPE_FRICTION_AND_RESTITUTION, data, indices=indices)
    else:
        view.set_material_properties(data, indices)


def randomize_friction(env: DirectRLEnv, env_ids: torch.Tensor | slice | None) -> None:
    """Assign one material to all colliders of each selected robot at startup.

    ``env.friction_coeffs[i]`` records the raw Gym material coefficient. On
    the unit-friction plane the sliding contact target is (1 + coefficient)/2.
    """
    if env_ids is None or isinstance(env_ids, slice):
        rows = torch.arange(env.num_envs, device="cpu")[slice(None) if env_ids is None else env_ids]
    else:
        rows = env_ids.to(device="cpu", dtype=torch.long)
    if rows.numel() == 0:
        return

    # Draw IDs and then bucket values on CPU, in the order used by legged_gym.
    ids = torch.randint(_NUM_BUCKETS, (len(rows),), device="cpu")
    if not hasattr(env, "_friction_buckets"):
        env._friction_buckets = torch.empty(_NUM_BUCKETS, device="cpu").uniform_(_MU_MIN, _MU_MAX)
        env.friction_coeffs = torch.full((env.num_envs,), float("nan"), device="cpu")
    mu = env._friction_buckets[ids]

    cfg = env.sim.cfg.physics
    if isinstance(cfg, NewtonCfg) and isinstance(cfg.solver_cfg, MJWarpSolverCfg):
        _set_newton(env, rows, mu)
    elif isinstance(cfg, (OvPhysxCfg, PhysxCfg)):
        _set_physx(env.scene["robot"].root_view, rows, mu, ov=isinstance(cfg, OvPhysxCfg))
    else:
        raise NotImplementedError(f"Unsupported Phalior friction backend: {cfg!r}")
    env.friction_coeffs[rows] = mu
