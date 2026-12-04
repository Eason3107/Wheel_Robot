"""Left-right (X-Z plane, y -> -y) symmetry augmentation for Phalior v2 in rsl-rl >= 5.0.

Coordinate convention:
  - Body frame: +X forward, +Y left, +Z up.
  - All 4 joints rotate about +Y in DFS policy order:
    [0: left_leg_joint, 1: left_wheel_joint, 2: right_leg_joint, 3: right_wheel_joint].

Under X-Z plane reflection (y -> -y):
  - Linear velocity [vx, vy, vz]   -> [+vx, -vy, +vz]
  - Angular velocity [wx, wy, wz]  -> [-wx, +wy, -wz]
  - Projected gravity [gx, gy, gz] -> [+gx, -gy, +gz]
  - Commands [vx, wz, arm_raise]   -> [+vx, -wz, +arm_raise]
  - Joint pos / vel / actions      -> swap L <-> R ([2, 3, 0, 1]), signs unchanged
  - Scalar delay_norm (critic[28]) -> unchanged
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

_POLICY_PERM = (
    0, 1, 2,        # ang_vel
    3, 4, 5,        # projected_gravity
    6, 7, 8,        # commands
    11, 12, 9, 10,  # dof_pos: swap (L_sh, L_wh) <-> (R_sh, R_wh)
    15, 16, 13, 14, # dof_vel: swap (L_sh, L_wh) <-> (R_sh, R_wh)
    19, 20, 17, 18, # prev_actions: swap (L_sh, L_wh) <-> (R_sh, R_wh)
)
_POLICY_SIGN = (
    -1.0, 1.0, -1.0,  # ang_vel: [-wx, +wy, -wz]
    1.0, -1.0, 1.0,   # projected_gravity: [+gx, -gy, +gz]
    1.0, -1.0, 1.0,   # commands: [+vx, -wz, +arm_raise]
    1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,
)
_ACT_PERM = (2, 3, 0, 1)


def mirror_policy_obs(obs: torch.Tensor) -> torch.Tensor:
    """Mirror 21-D Phalior actor observations across the X-Z plane."""
    if obs.shape[-1] != 21:
        raise ValueError(f"Expected 21-D policy obs, got shape {tuple(obs.shape)}")
    perm = torch.tensor(_POLICY_PERM, dtype=torch.long, device=obs.device)
    sign = obs.new_tensor(_POLICY_SIGN)
    return obs.index_select(-1, perm) * sign


def mirror_critic_obs(obs: torch.Tensor) -> torch.Tensor:
    """Mirror 29-D Phalior critic observations: [lin_vel(3), clean_actor(21), actions(4), delay_norm(1)]."""
    if obs.shape[-1] != 29:
        raise ValueError(f"Expected 29-D critic obs, got shape {tuple(obs.shape)}")
    lin_vel = obs[..., 0:3] * obs.new_tensor((1.0, -1.0, 1.0))
    clean_actor = mirror_policy_obs(obs[..., 3:24])
    act_perm = torch.tensor(_ACT_PERM, dtype=torch.long, device=obs.device)
    actions = obs[..., 24:28].index_select(-1, act_perm)
    delay_norm = obs[..., 28:29]
    return torch.cat((lin_vel, clean_actor, actions, delay_norm), dim=-1)


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    """Mirror 4-D Phalior actions across the X-Z plane (swap L <-> R)."""
    if actions.shape[-1] != 4:
        raise ValueError(f"Expected 4-D actions, got shape {tuple(actions.shape)}")
    perm = torch.tensor(_ACT_PERM, dtype=torch.long, device=actions.device)
    return actions.index_select(-1, perm)


def phalior_symmetry_augmentation(
    env,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """rsl-rl >= 5.0 symmetry data_augmentation_func returning [orig; mirrored] along dim=0."""
    obs_aug: TensorDict | None = None
    if obs is not None:
        batch_size = obs.batch_size[0]
        aug_dict: dict[str, torch.Tensor] = {}
        for key, val in obs.items():
            if key == "policy":
                mirrored = mirror_policy_obs(val)
            elif key == "critic":
                mirrored = mirror_critic_obs(val)
            else:
                raise KeyError(f"Unsupported observation group '{key}' for Phalior symmetry augmentation")
            aug_dict[key] = torch.cat((val, mirrored), dim=0)
        obs_aug = TensorDict(aug_dict, batch_size=[batch_size * 2], device=obs.device)

    actions_aug: torch.Tensor | None = None
    if actions is not None:
        actions_aug = torch.cat((actions, mirror_actions(actions)), dim=0)

    return obs_aug, actions_aug
