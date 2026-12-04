"""Startup mass and center-of-mass randomization for Phalior v2."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import DirectRLEnv


def randomize_wheel_mass_and_base_com(
    env: DirectRLEnv,
    env_ids: torch.Tensor | slice | None,
    wheel_scale_range: tuple[float, float] = (0.95, 1.15),
    com_offset_xyz: tuple[float, float, float] = (0.005, 0.010, 0.050),
) -> None:
    """Run once after ``base_mass``. Whole-body COM offsets are in base-frame metres."""
    robot = env.scene["robot"]
    if env_ids is None or isinstance(env_ids, slice):
        rows = torch.arange(env.num_envs, device=robot.device)[slice(None) if env_ids is None else env_ids]
    else:
        rows = env_ids.to(device=robot.device, dtype=torch.long)
    if rows.numel() == 0:
        return

    (base_id,), _ = robot.find_bodies("base_link")
    wheel_ids, _ = robot.find_bodies(["left_wheel", "right_wheel"], preserve_order=True)

    # One scale per robot preserves left/right ratios for mass and all nine inertia entries.
    wheel_index = (rows[:, None], wheel_ids)
    wheel_mass = robot.data.body_mass.torch[wheel_index]
    wheel_inertia = robot.data.body_inertia.torch[wheel_index]
    scale = wheel_mass.new_empty((rows.numel(), 1)).uniform_(wheel_scale_range[0], wheel_scale_range[1])
    robot.set_masses_index(masses=wheel_mass * scale, body_ids=wheel_ids, env_ids=rows)
    robot.set_inertias_index(inertias=wheel_inertia * scale[..., None], body_ids=wheel_ids, env_ids=rows)

    # Moving only the base shifts the whole-body COM by (m_base / M_total) * delta_base.
    masses = robot.data.body_mass.torch[rows]
    total_over_base = masses.sum(dim=1) / masses[:, base_id]
    whole_body_offset = masses.new_empty((rows.numel(), 3)).uniform_(-1.0, 1.0)
    whole_body_offset *= masses.new_tensor(com_offset_xyz)
    base_pose = robot.data.body_com_pose_b.torch[rows, base_id].unsqueeze(1)
    base_pose[:, 0, :3] += whole_body_offset * total_over_base[:, None]
    robot.set_coms_index(coms=base_pose, body_ids=[base_id], env_ids=rows)
