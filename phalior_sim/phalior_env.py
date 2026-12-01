"""Isaac Lab 3.0 DirectRLEnv for Phalior v2 (PhaliorShoulderServoCfg parity)."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, wrap_to_pi

from . import PHALIOR_DOF_ORDER
from .actuators import PhaliorActuatorParams, PhaliorShoulderServo, PhaliorWheelActuator
from .phalior_env_cfg import PhaliorDirectEnvCfg


class PhaliorDirectEnv(DirectRLEnv):
    """1:1 Isaac Lab 3.0 port of unitree_rl_gym's phalior_wheel_torque_shoulder_servo."""

    cfg: PhaliorDirectEnvCfg

    def __init__(self, cfg: PhaliorDirectEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        if self._physics_handles_decimation:
            raise RuntimeError("PhaliorDirectEnv requires per-substep (1 kHz) actuator updates; keep num_substeps=1.")

        self.robot = self.scene["robot"]
        sim_ids, matched_names = self.robot.find_joints(list(PHALIOR_DOF_ORDER), preserve_order=True)
        if tuple(matched_names) != PHALIOR_DOF_ORDER:
            raise RuntimeError(f"Joint resolution mismatch: expected {PHALIOR_DOF_ORDER}, got {matched_names}")

        self._policy_to_sim_idx = torch.tensor(sim_ids, dtype=torch.long, device=self.device)
        self._shoulder_sim_ids = [sim_ids[0], sim_ids[2]]
        self._wheel_sim_ids = [sim_ids[1], sim_ids[3]]
        self._shoulder_policy_idx = [0, 2]
        self._wheel_policy_idx = [1, 3]

        self.actuator_params = PhaliorActuatorParams()
        self.wheel_actuator = PhaliorWheelActuator(
            num_envs=self.num_envs,
            dt=self.physics_dt,
            device=self.device,
            params=self.actuator_params,
        )
        self.shoulder_servo = PhaliorShoulderServo(
            num_envs=self.num_envs,
            dt=self.physics_dt,
            device=self.device,
            params=self.actuator_params,
            lock_targets=self.cfg.lock_shoulder_targets,
        )

        self.raw_actions = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        self.command_actions = torch.zeros_like(self.raw_actions)
        self.last_command_actions = torch.zeros_like(self.raw_actions)
        self.actions = torch.zeros_like(self.raw_actions)
        self.commands = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.commands_scale = torch.tensor(
            [self.cfg.obs_scale_lin_vel, self.cfg.obs_scale_ang_vel, self.cfg.obs_scale_arm_range],
            dtype=torch.float32,
            device=self.device,
        )
        self.default_dof_pos_policy = self.robot.data.default_joint_pos.torch[:, self._policy_to_sim_idx].clone()
        self.last_wheel_tau_applied = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self.last_shoulder_vel_tgt = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)

    def set_commands(self, vx: float, wz: float, arm_raise: float = 0.0) -> None:
        self.commands[:, 0] = float(vx)
        self.commands[:, 1] = float(wz)
        self.commands[:, 2] = float(arm_raise)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.last_command_actions.copy_(self.command_actions)
        self.raw_actions.copy_(actions)
        clip = self.cfg.clip_actions
        self.command_actions.copy_(torch.clamp(actions, -clip, clip))
        # action_filter_alpha == 0.0 in PhaliorShoulderServoCfg
        self.actions.copy_(self.command_actions)

    def _apply_action(self) -> None:
        """Runs every 1 ms physics substep."""
        q_policy = self.robot.data.joint_pos.torch[:, self._policy_to_sim_idx]
        dq_policy = self.robot.data.joint_vel.torch[:, self._policy_to_sim_idx]

        # 1. Shoulder velocity target from delayed rate-limited position servo
        shoulder_q_tgt = (
            self.default_dof_pos_policy[:, self._shoulder_policy_idx]
            + self.actions[:, self._shoulder_policy_idx] * self.cfg.action_scale
        )
        shoulder_v_tgt = self.shoulder_servo.step(shoulder_q_tgt, q_policy[:, self._shoulder_policy_idx])
        self.last_shoulder_vel_tgt.copy_(shoulder_v_tgt)
        self.robot.actuators.target_command.set_velocity_index(
            value=shoulder_v_tgt, joint_ids=self._shoulder_sim_ids
        )

        # 2. Wheel direct torque with dual-tau + delay + 210 rpm motoring curve
        wheel_tau_cmd = (
            torch.clamp(self.actions[:, self._wheel_policy_idx] / self.cfg.clip_actions, -1.0, 1.0)
            * self.actuator_params.wheel_torque_limit_nm
        )
        wheel_tau = self.wheel_actuator.step(wheel_tau_cmd, dq_policy[:, self._wheel_policy_idx])
        self.last_wheel_tau_applied.copy_(wheel_tau)
        self.robot.actuators.target_command.set_effort_index(
            value=wheel_tau, joint_ids=self._wheel_sim_ids
        )

    def get_continuous_body_pitch(self) -> torch.Tensor:
        g_b = self.robot.data.projected_gravity_b.torch
        return torch.atan2(g_b[:, 0], -g_b[:, 2])

    def get_heading_lin_vel(self) -> torch.Tensor:
        fwd_w = quat_apply(self.robot.data.root_quat_w.torch, self.robot.data.FORWARD_VEC_B.torch)
        heading_xy = fwd_w[:, :2]
        heading_xy = heading_xy / (torch.norm(heading_xy, dim=1, keepdim=True) + 1e-5)
        world_vel_xy = self.robot.data.root_lin_vel_w.torch[:, :2]
        return torch.sum(world_vel_xy * heading_xy, dim=1)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        q_policy = self.robot.data.joint_pos.torch[:, self._policy_to_sim_idx]
        dq_policy = self.robot.data.joint_vel.torch[:, self._policy_to_sim_idx]

        dof_pos_obs = (q_policy - self.default_dof_pos_policy) * self.cfg.obs_scale_dof_pos
        dof_pos_obs[:, self._wheel_policy_idx] = 0.0

        base_ang_vel = self.robot.data.root_ang_vel_b.torch
        proj_grav = self.robot.data.projected_gravity_b.torch
        base_lin_vel = self.robot.data.root_lin_vel_b.torch

        actor_obs = torch.cat(
            (
                base_ang_vel * self.cfg.obs_scale_ang_vel,
                proj_grav,
                self.commands * self.commands_scale,
                dof_pos_obs,
                dq_policy * self.cfg.obs_scale_dof_vel,
                self.actions,
            ),
            dim=-1,
        )
        actor_obs = torch.clamp(actor_obs, -self.cfg.clip_observations, self.cfg.clip_observations)

        delay_norm = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=self.device)
        critic_obs = torch.cat(
            (
                base_lin_vel * self.cfg.obs_scale_lin_vel,
                actor_obs,
                self.actions,
                delay_norm,
            ),
            dim=-1,
        )
        critic_obs = torch.clamp(critic_obs, -self.cfg.clip_observations, self.cfg.clip_observations)
        return {"policy": actor_obs, "critic": critic_obs}

    def _get_rewards(self) -> torch.Tensor:
        heading_vel = self.get_heading_lin_vel()
        lin_err = torch.square(self.commands[:, 0] - heading_vel)
        rew_lin = 3.0 * torch.exp(-lin_err / 0.25)

        yaw_err = torch.square(self.commands[:, 1] - self.robot.data.root_ang_vel_b.torch[:, 2])
        rew_ang = 3.0 * torch.exp(-yaw_err / 0.25)

        proj_g = self.robot.data.projected_gravity_b.torch
        rew_orient = -1.0 * torch.square(proj_g[:, 1])
        rew_alive = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)

        pitch = self.get_continuous_body_pitch()
        pitch_dev = torch.clamp(torch.abs(pitch) - 0.05, min=0.0)
        stat_factor = torch.exp(-torch.square(torch.abs(self.commands[:, 0])) / 0.1)
        rew_arm = 2.0 * torch.exp(-(torch.square(pitch_dev) * stat_factor) / 0.02)

        q_policy = self.robot.data.joint_pos.torch[:, self._policy_to_sim_idx]
        rew_asym = -1.5 * torch.abs(q_policy[:, 0] - q_policy[:, 2])

        total = (rew_lin + rew_ang + rew_orient + rew_alive + rew_arm + rew_asym) * self.step_dt
        return torch.clamp(total, min=0.0)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length
        base_z = self.robot.data.root_pos_w.torch[:, 2]
        lat_g = torch.abs(self.robot.data.projected_gravity_b.torch[:, 1])
        died = (base_z < self.cfg.termination_height) | (lat_g > self.cfg.termination_lateral_gravity)
        return died, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)

        super()._reset_idx(env_ids)

        root_pose = self.robot.data.default_root_pose.torch[env_ids].clone()
        root_pose[:, :3] += self.scene.env_origins[env_ids]
        root_vel = self.robot.data.default_root_vel.torch[env_ids].clone()
        self.robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)

        joint_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        joint_vel = self.robot.data.default_joint_vel.torch[env_ids].clone()
        self.robot.write_joint_state_to_sim_index(position=joint_pos, velocity=joint_vel, env_ids=env_ids)

        self.raw_actions[env_ids] = 0.0
        self.command_actions[env_ids] = 0.0
        self.last_command_actions[env_ids] = 0.0
        self.actions[env_ids] = 0.0
        self.wheel_actuator.reset(env_ids)
        self.shoulder_servo.reset(env_ids, initial_pos=joint_pos[:, self._shoulder_sim_ids])

        if self.cfg.fixed_command is not None:
            self.commands[env_ids, 0] = float(self.cfg.fixed_command[0])
            self.commands[env_ids, 1] = float(self.cfg.fixed_command[1])
            self.commands[env_ids, 2] = float(self.cfg.fixed_command[2])
        else:
            self.commands[env_ids] = 0.0
