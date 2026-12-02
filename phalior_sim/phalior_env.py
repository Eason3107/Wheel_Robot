"""Isaac Lab 3.0 DirectRLEnv for Phalior v2 (Full Phase 2 Training & Eval MDP)."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, sample_uniform, wrap_to_pi

from . import PHALIOR_DOF_ORDER
from .actuators import PhaliorActuatorParams, PhaliorShoulderServo, PhaliorWheelActuator
from .phalior_env_cfg import PhaliorDirectEnvCfg

REWARD_NAMES = (
    "tracking_lin_vel",
    "tracking_ang_vel",
    "ang_vel_xy",
    "orientation",
    "dof_vel",
    "action_rate",
    "action_out_of_bound",
    "dof_pos_limits",
    "alive",
    "arm_raise",
    "arm_raise_error",
    "arm_raise_stability",
    "dof_pos_asymmetry",
    "torques",
    "wheel_spin_penalty",
    "stand_still",
)


class PhaliorDirectEnv(DirectRLEnv):
    """1:1 Isaac Lab 3.0 port of unitree_rl_gym's phalior_wheel_torque_shoulder_servo."""

    cfg: PhaliorDirectEnvCfg

    def __init__(self, cfg: PhaliorDirectEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        if self._physics_handles_decimation:
            raise RuntimeError("PhaliorDirectEnv requires per-substep (1 kHz) actuator updates; keep num_substeps=1.")

        self.robot = self.scene["robot"]
        self.contact_forces = self.scene["contact_forces"]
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
        self.command_modes = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.commands_scale = torch.tensor(
            [self.cfg.obs_scale_lin_vel, self.cfg.obs_scale_ang_vel, self.cfg.obs_scale_arm_range],
            dtype=torch.float32,
            device=self.device,
        )
        self.default_dof_pos_policy = self.robot.data.default_joint_pos.torch[:, self._policy_to_sim_idx].clone()
        self.last_wheel_tau_applied = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self.last_shoulder_vel_tgt = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self.last_shoulder_tau_est = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)

        # Soft shoulder position limits matching URDF [-2, 2] * soft_dof_pos_limit
        lim_raw = self.robot.data.joint_pos_limits.torch[0, self._shoulder_sim_ids]
        mid = 0.5 * (lim_raw[:, 0] + lim_raw[:, 1])
        half = 0.5 * (lim_raw[:, 1] - lim_raw[:, 0]) * self.cfg.rewards.soft_dof_pos_limit
        self._soft_shoulder_limits = torch.stack((mid - half, mid + half), dim=-1)

        self._torque_limits_policy = torch.tensor(
            [
                self.actuator_params.shoulder_effort_limit_nm,
                self.actuator_params.wheel_torque_limit_nm,
                self.actuator_params.shoulder_effort_limit_nm,
                self.actuator_params.wheel_torque_limit_nm,
            ],
            dtype=torch.float32,
            device=self.device,
        )
        self._noise_scale_vec = self._build_noise_scale_vec()
        self._resample_interval_steps = max(1, int(round(self.cfg.commands.resampling_time_s / self.step_dt)))
        self._episode_sums = {
            name: torch.zeros(self.num_envs, dtype=torch.float32, device=self.device) for name in REWARD_NAMES
        }

    def _build_noise_scale_vec(self) -> torch.Tensor:
        vec = torch.zeros(21, dtype=torch.float32, device=self.device)
        ns = self.cfg.noise
        lvl = ns.noise_level
        vec[0:3] = ns.ang_vel * lvl * self.cfg.obs_scale_ang_vel
        vec[3:6] = ns.gravity * lvl
        # Commands [6:9] have zero sensor noise; only shoulder pos [9, 11] gets noise.
        vec[9] = ns.dof_pos * lvl * self.cfg.obs_scale_dof_pos
        vec[11] = ns.dof_pos * lvl * self.cfg.obs_scale_dof_pos
        vec[13:17] = ns.dof_vel * lvl * self.cfg.obs_scale_dof_vel
        return vec

    def set_commands(self, vx: float, wz: float, arm_raise: float = 0.0) -> None:
        self.commands[:, 0] = float(vx)
        self.commands[:, 1] = float(wz)
        self.commands[:, 2] = float(arm_raise)

    def _resample_commands(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        if self.cfg.fixed_command is not None:
            self.commands[env_ids, 0] = float(self.cfg.fixed_command[0])
            self.commands[env_ids, 1] = float(self.cfg.fixed_command[1])
            self.commands[env_ids, 2] = float(self.cfg.fixed_command[2])
            self.command_modes[env_ids] = 0
            return
        if not self.cfg.resample_commands:
            self.commands[env_ids] = 0.0
            self.command_modes[env_ids] = 0
            return

        c = self.cfg.commands
        modes = torch.randint(0, 3, (len(env_ids),), device=self.device)
        self.command_modes[env_ids] = modes

        idx_lin = env_ids[modes == 0]
        idx_ang = env_ids[modes == 1]
        idx_arm = env_ids[modes == 2]

        if len(idx_lin) > 0:
            vx = sample_uniform(c.lin_vel_x_range[0], c.lin_vel_x_range[1], (len(idx_lin),), self.device)
            vx = vx * (torch.abs(vx) > c.lin_vel_deadband)
            self.commands[idx_lin, 0] = vx
            self.commands[idx_lin, 1] = 0.0
            self.commands[idx_lin, 2] = 0.0

        if len(idx_ang) > 0:
            wz = sample_uniform(c.ang_vel_yaw_range[0], c.ang_vel_yaw_range[1], (len(idx_ang),), self.device)
            wz = wz * (torch.abs(wz) > c.ang_vel_deadband)
            self.commands[idx_ang, 0] = 0.0
            self.commands[idx_ang, 1] = wz
            self.commands[idx_ang, 2] = 0.0

        if len(idx_arm) > 0:
            arm = sample_uniform(c.arm_raise_range[0], c.arm_raise_range[1], (len(idx_arm),), self.device)
            self.commands[idx_arm, 0] = 0.0
            self.commands[idx_arm, 1] = 0.0
            self.commands[idx_arm, 2] = arm

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.last_command_actions.copy_(self.command_actions)
        self.raw_actions.copy_(actions)
        clip = self.cfg.clip_actions
        self.command_actions.copy_(torch.clamp(actions, -clip, clip))
        self.actions.copy_(self.command_actions)

    def _apply_action(self) -> None:
        """Runs every 1 ms physics substep."""
        q_policy = self.robot.data.joint_pos.torch[:, self._policy_to_sim_idx]
        dq_policy = self.robot.data.joint_vel.torch[:, self._policy_to_sim_idx]

        shoulder_q_tgt = (
            self.default_dof_pos_policy[:, self._shoulder_policy_idx]
            + self.actions[:, self._shoulder_policy_idx] * self.cfg.action_scale
        )
        shoulder_v_tgt = self.shoulder_servo.step(shoulder_q_tgt, q_policy[:, self._shoulder_policy_idx])
        self.last_shoulder_vel_tgt.copy_(shoulder_v_tgt)
        tau_sh = (shoulder_v_tgt - dq_policy[:, self._shoulder_policy_idx]) * self.actuator_params.shoulder_servo_damping
        self.last_shoulder_tau_est.copy_(
            torch.clamp(tau_sh, -self.actuator_params.shoulder_effort_limit_nm, self.actuator_params.shoulder_effort_limit_nm)
        )
        self.robot.actuators.target_command.set_velocity_index(
            value=shoulder_v_tgt, joint_ids=self._shoulder_sim_ids
        )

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

        clean_actor_obs = torch.cat(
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

        actor_obs = clean_actor_obs
        if self.cfg.add_obs_noise:
            actor_obs = clean_actor_obs + (2.0 * torch.rand_like(clean_actor_obs) - 1.0) * self._noise_scale_vec
        actor_obs = torch.clamp(actor_obs, -self.cfg.clip_observations, self.cfg.clip_observations)

        delay_norm = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=self.device)
        critic_obs = torch.cat(
            (base_lin_vel * self.cfg.obs_scale_lin_vel, clean_actor_obs, self.actions, delay_norm),
            dim=-1,
        )
        critic_obs = torch.clamp(critic_obs, -self.cfg.clip_observations, self.cfg.clip_observations)
        return {"policy": actor_obs, "critic": critic_obs}

    def _get_rewards(self) -> torch.Tensor:
        rw = self.cfg.rewards
        q_policy = self.robot.data.joint_pos.torch[:, self._policy_to_sim_idx]
        dq_policy = self.robot.data.joint_vel.torch[:, self._policy_to_sim_idx]
        ang_vel_b = self.robot.data.root_ang_vel_b.torch
        proj_g = self.robot.data.projected_gravity_b.torch
        pitch = self.get_continuous_body_pitch()
        heading_vel = self.get_heading_lin_vel()

        is_posture = self.command_modes == 2
        pitch_delta = wrap_to_pi(pitch - self.commands[:, 2])
        posture_rew = torch.exp(-torch.square(pitch_delta) / 0.10)
        pitch_dev = torch.clamp(torch.abs(pitch) - 0.05, min=0.0)
        stat_factor = torch.exp(-torch.square(torch.abs(self.commands[:, 0])) / 0.1)
        dyn_stand_rew = torch.exp(-(torch.square(pitch_dev) * stat_factor) / 0.02)

        near_target = torch.exp(-torch.square(torch.abs(pitch_delta) / 0.15))
        pitch_rate_ex = torch.relu(torch.abs(ang_vel_b[:, 1]) - 0.10)

        q_sh = q_policy[:, self._shoulder_policy_idx]
        out_lim = -(q_sh - self._soft_shoulder_limits[:, 0]).clamp(max=0.0) + (q_sh - self._soft_shoulder_limits[:, 1]).clamp(min=0.0)

        tau_all = torch.stack(
            (self.last_shoulder_tau_est[:, 0], self.last_wheel_tau_applied[:, 0],
             self.last_shoulder_tau_est[:, 1], self.last_wheel_tau_applied[:, 1]),
            dim=-1,
        )
        norm_tau = tau_all / (self._torque_limits_policy + 1e-5)

        act_rate_scaled = ((self.command_actions - self.last_command_actions) / self.step_dt) * rw.action_rate_reference_dt
        no_yaw_w = torch.exp(-torch.square(self.commands[:, 1] / 0.15))
        yaw_ex = torch.relu(torch.abs(ang_vel_b[:, 2]) - 0.05)
        is_still = ((torch.norm(self.commands[:, :2], dim=1) < 0.05) & (torch.abs(self.commands[:, 2]) < 0.05)).float()

        terms = {
            "tracking_lin_vel": torch.exp(-torch.square(self.commands[:, 0] - heading_vel) / rw.tracking_sigma),
            "tracking_ang_vel": torch.exp(-torch.square(self.commands[:, 1] - ang_vel_b[:, 2]) / rw.tracking_sigma),
            "ang_vel_xy": torch.square(ang_vel_b[:, 0]),
            "orientation": torch.square(proj_g[:, 1]),
            "dof_vel": torch.sum(torch.square(dq_policy[:, self._shoulder_policy_idx]), dim=1),
            "action_rate": torch.sum(torch.square(act_rate_scaled), dim=1),
            "action_out_of_bound": torch.sum(torch.relu(torch.abs(self.raw_actions) - self.cfg.clip_actions), dim=1),
            "dof_pos_limits": torch.sum(out_lim, dim=1),
            "alive": torch.ones(self.num_envs, dtype=torch.float32, device=self.device),
            "arm_raise": torch.where(is_posture, posture_rew, dyn_stand_rew),
            "arm_raise_error": torch.square(pitch_delta) * is_posture.float(),
            "arm_raise_stability": near_target * torch.square(pitch_rate_ex) * is_posture.float(),
            "dof_pos_asymmetry": torch.abs(q_sh[:, 0] - q_sh[:, 1]),
            "torques": torch.sum(torch.square(norm_tau), dim=1),
            "wheel_spin_penalty": torch.square(yaw_ex) * no_yaw_w,
            "stand_still": torch.sum(torch.square(dq_policy[:, self._wheel_policy_idx]), dim=1) * is_still,
        }

        total = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        for name in REWARD_NAMES:
            scale = float(getattr(rw, name))
            if scale == 0.0:
                continue
            val = terms[name] * (scale * self.step_dt)
            total += val
            self._episode_sums[name] += val

        if rw.only_positive_rewards:
            total = torch.clamp(total, min=0.0)
        return total

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # First post-physics hook, after episode counters advance and before rewards.
        if self.cfg.resample_commands and self.cfg.fixed_command is None:
            age = self.episode_length_buf
            self._resample_commands(((age > 0) & (age % self._resample_interval_steps == 0)).nonzero().flatten())
        time_out = self.episode_length_buf >= self.max_episode_length
        base_z = self.robot.data.root_pos_w.torch[:, 2]
        lat_g = torch.abs(self.robot.data.projected_gravity_b.torch[:, 1])
        base_contact = torch.any(
            torch.norm(self.contact_forces.data.net_forces_w.torch, dim=-1) > self.cfg.termination_contact_force,
            dim=1,
        )
        died = base_contact | (base_z < self.cfg.termination_height) | (lat_g > self.cfg.termination_lateral_gravity)
        return died, time_out

    def _reset_envs_from_buffer(self) -> torch.Tensor | None:
        reset_ids = super()._reset_envs_from_buffer()
        # The Gym push runs here: fresh resets have age zero, continuing rows keep their own clock.
        if self.cfg.events and "post_episode_step" in self.event_manager.available_modes:
            self.event_manager.apply(mode="post_episode_step")
        return reset_ids

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)

        if len(env_ids) > 0:
            log = self.extras.setdefault("log", {})
            for name in REWARD_NAMES:
                if float(getattr(self.cfg.rewards, name)) != 0.0:
                    log[f"Episode_Reward/{name}"] = torch.mean(self._episode_sums[name][env_ids]) / self.max_episode_length_s
                self._episode_sums[name][env_ids] = 0.0

        super()._reset_idx(env_ids)

        root_pose = self.robot.data.default_root_pose.torch[env_ids].clone()
        root_pose[:, :3] += self.scene.env_origins[env_ids]
        root_vel = self.robot.data.default_root_vel.torch[env_ids].clone()
        if self.cfg.init_root_vel_range > 0.0:
            v_rng = self.cfg.init_root_vel_range
            root_vel += sample_uniform(-v_rng, v_rng, root_vel.shape, self.device)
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
        self._resample_commands(env_ids)
