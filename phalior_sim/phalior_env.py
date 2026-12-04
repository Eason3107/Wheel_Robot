"""Isaac Lab 3.0 DirectRLEnv for Phalior v2 (Full Phase 2 Training & Eval MDP)."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_apply_inverse, sample_uniform, wrap_to_pi

from . import PHALIOR_DOF_ORDER
from .actuators import PhaliorActuatorParams, PhaliorShoulderServo, PhaliorWheelActuator
from .imu import update_gravity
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
    "pitch_rate_penalty",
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
        self.actuator_dr = self.cfg.actuator_dr
        self.wheel_actuator = PhaliorWheelActuator(
            num_envs=self.num_envs,
            dt=self.physics_dt,
            device=self.device,
            params=self.actuator_params,
            dr_cfg=self.actuator_dr,
            max_delay_s=self.cfg.actuator_max_delay_s,
        )
        self.shoulder_servo = PhaliorShoulderServo(
            num_envs=self.num_envs,
            dt=self.physics_dt,
            device=self.device,
            params=self.actuator_params,
            lock_targets=self.cfg.lock_shoulder_targets,
            dr_cfg=self.actuator_dr,
            max_delay_s=self.cfg.actuator_max_delay_s,
        )
        self._obs_max_delay = max(
            int(self.cfg.obs_max_delay_steps),
            int(self.actuator_dr.obs_delay_steps_range[1]) if self.actuator_dr.enabled else 0,
        )
        self._obs_buf_len = self._obs_max_delay + 1
        self._obs_delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._obs_prop_buf = torch.zeros((self._obs_buf_len, self.num_envs, 14), dtype=torch.float32, device=self.device)
        self._obs_buf_idx = 0
        self._obs_buf_needs_fill = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._obs_env_idx = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        self._imu_pitch_bias = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._imu_roll_bias = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._has_imu_bias = bool(self.actuator_dr.enabled)
        self._filtered_imu = cfg.imu_correction_per_s is not None
        if self._filtered_imu:
            self._gravity_m_s2 = sum(x*x for x in cfg.sim.gravity) ** 0.5
            if not 0 <= cfg.imu_correction_per_s * self.physics_dt <= 1 or self._gravity_m_s2 == 0:
                raise ValueError("B1 IMU requires gravity and correction_per_s * physics_dt in [0,1]")
            self._gravity_estimate = torch.zeros((self.num_envs, 3), device=self.device)
            self._gyro_sample = torch.zeros_like(self._gravity_estimate)
            self._previous_point_vel_w = torch.zeros_like(self._gravity_estimate)
            offset = cfg.imu_offset_from_base_com_m
            self._imu_offset = None if offset is None else self._gravity_estimate.new_tensor(offset).expand_as(self._gyro_sample)
        self._wheel_vel_lpf_enabled = bool(
            self.actuator_dr.enabled and self.actuator_dr.wheel_vel_obs_lpf_tau_s_range[1] > 0.0
        )
        self._wheel_vel_lpf_alpha = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self._wheel_vel_lpf_state = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self._wheel_vel_zoh_state = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self._wheel_vel_zoh_period = max(1, int(self.actuator_dr.wheel_vel_obs_zoh_substeps))
        self._wheel_vel_substep_counter = 0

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
        if self._filtered_imu:
            vec[:6] = 0.0  # sensor noise enters before attitude propagation and normalization
        # Commands [6:9] have zero sensor noise; only shoulder pos [9, 11] gets noise.
        vec[9] = ns.dof_pos * lvl * self.cfg.obs_scale_dof_pos
        vec[11] = ns.dof_pos * lvl * self.cfg.obs_scale_dof_pos
        vec[13:17] = ns.dof_vel * lvl * self.cfg.obs_scale_dof_vel
        return vec

    def set_commands(self, vx: float, wz: float, arm_raise: float = 0.0) -> None:
        self.commands[:, 0] = float(vx)
        self.commands[:, 1] = float(wz)
        self.commands[:, 2] = float(arm_raise)

    def set_obs_mismatch_override(
        self,
        env_ids: torch.Tensor | slice | None = None,
        *,
        obs_delay_steps: int | torch.Tensor | None = None,
        imu_pitch_bias_rad: float | torch.Tensor | None = None,
        imu_roll_bias_rad: float | torch.Tensor | None = None,
    ) -> None:
        rows = (
            torch.arange(self.num_envs, dtype=torch.long, device=self.device)[slice(None) if env_ids is None else env_ids]
            if env_ids is None or isinstance(env_ids, slice)
            else torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        )
        if rows.numel() == 0:
            return
        if obs_delay_steps is not None:
            d = torch.as_tensor(obs_delay_steps, dtype=torch.long, device=self.device).clamp(0, self._obs_max_delay)
            self._obs_delay_steps[rows] = d
        if imu_pitch_bias_rad is not None:
            self._imu_pitch_bias[rows] = torch.as_tensor(imu_pitch_bias_rad, dtype=torch.float32, device=self.device)
            self._has_imu_bias = True
        if imu_roll_bias_rad is not None:
            self._imu_roll_bias[rows] = torch.as_tensor(imu_roll_bias_rad, dtype=torch.float32, device=self.device)
            self._has_imu_bias = True

    def _apply_imu_gravity_bias(self, proj_grav: torch.Tensor) -> torch.Tensor:
        """Rotate projected gravity by per-env (roll, pitch) mounting bias while preserving unit norm."""
        cp = torch.cos(self._imu_pitch_bias)
        sp = torch.sin(self._imu_pitch_bias)
        cr = torch.cos(self._imu_roll_bias)
        sr = torch.sin(self._imu_roll_bias)
        gx, gy, gz = proj_grav[:, 0], proj_grav[:, 1], proj_grav[:, 2]
        # Ry(pitch) * g
        x1 = cp * gx + sp * gz
        y1 = gy
        z1 = -sp * gx + cp * gz
        # Rx(roll) * g1
        x2 = x1
        y2 = cr * y1 - sr * z1
        z2 = sr * y1 + cr * z1
        return torch.stack((x2, y2, z2), dim=-1)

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
        if self._filtered_imu and (self._sim_step_counter - 1) % self.cfg.decimation:
            self._sample_imu()  # previous physics substep has just completed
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
        if self._wheel_vel_lpf_enabled:
            w_true = dq_policy[:, self._wheel_policy_idx]
            self._wheel_vel_lpf_state.mul_(self._wheel_vel_lpf_alpha).add_(
                (1.0 - self._wheel_vel_lpf_alpha) * w_true
            )
            self._wheel_vel_substep_counter += 1
            if self._wheel_vel_substep_counter % self._wheel_vel_zoh_period == 0:
                self._wheel_vel_zoh_state.copy_(self._wheel_vel_lpf_state)

    def _imu_point_velocity(self, velocity_w, angular_b, quat, rows=slice(None)):
        if self._imu_offset is None:
            return velocity_w
        return velocity_w + quat_apply(quat, torch.linalg.cross(angular_b, self._imu_offset[rows]))

    def _sample_imu(self):
        data = self.robot.data
        quat = data.root_quat_w.torch
        gyro = data.root_ang_vel_b.torch
        velocity = self._imu_point_velocity(data.root_com_lin_vel_w.torch, gyro, quat)
        accel = quat_apply_inverse(quat, velocity - self._previous_point_vel_w) / self.physics_dt
        self._previous_point_vel_w.copy_(velocity)
        acc_down = data.projected_gravity_b.torch - accel * (self.cfg.imu_accel_scale / self._gravity_m_s2)
        if self.cfg.add_obs_noise:
            noise = self.cfg.noise
            gyro = gyro + (2 * torch.rand_like(gyro) - 1) * (noise.ang_vel * noise.noise_level)
            acc_down = acc_down + (2 * torch.rand_like(acc_down) - 1) * (noise.gravity * noise.noise_level)
        self._gyro_sample.copy_(gyro)
        self._gravity_estimate.copy_(update_gravity(self._gravity_estimate, gyro, acc_down, self.physics_dt,
                                                    self.cfg.imu_correction_per_s))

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

        if self._filtered_imu or self._has_imu_bias or self._obs_max_delay > 0 or self._wheel_vel_lpf_enabled:
            gyro_actor = base_ang_vel
            if self._filtered_imu:
                proj_grav_actor = self._apply_imu_gravity_bias(self._gravity_estimate)
                gyro_actor = self._apply_imu_gravity_bias(self._gyro_sample)
            else:
                proj_grav_actor = self._apply_imu_gravity_bias(proj_grav) if self._has_imu_bias else proj_grav
            if self._wheel_vel_lpf_enabled:
                dq_actor = dq_policy.clone()
                dq_actor[:, self._wheel_policy_idx] = self._wheel_vel_zoh_state
            else:
                dq_actor = dq_policy
            prop_now = torch.cat(
                (
                    gyro_actor * self.cfg.obs_scale_ang_vel,
                    proj_grav_actor,
                    dof_pos_obs,
                    dq_actor * self.cfg.obs_scale_dof_vel,
                ),
                dim=-1,
            )
            if self._obs_max_delay > 0:
                if torch.any(self._obs_buf_needs_fill):
                    fill_ids = self._obs_buf_needs_fill.nonzero().flatten()
                    self._obs_prop_buf[:, fill_ids, :] = prop_now[fill_ids].unsqueeze(0)
                    self._obs_buf_needs_fill[fill_ids] = False
                idx = self._obs_buf_idx
                self._obs_prop_buf[idx].copy_(prop_now)
                read_idx = (idx - self._obs_delay_steps) % self._obs_buf_len
                prop_actor = self._obs_prop_buf[read_idx, self._obs_env_idx]
                self._obs_buf_idx = (idx + 1) % self._obs_buf_len
            else:
                prop_actor = prop_now
            actor_obs = torch.cat(
                (
                    prop_actor[:, 0:6],
                    self.commands * self.commands_scale,
                    prop_actor[:, 6:14],
                    self.actions,
                ),
                dim=-1,
            )
        else:
            actor_obs = clean_actor_obs

        if self.cfg.add_obs_noise:
            actor_obs = actor_obs + (2.0 * torch.rand_like(actor_obs) - 1.0) * self._noise_scale_vec
        actor_obs = torch.clamp(actor_obs, -self.cfg.clip_observations, self.cfg.clip_observations)

        if self.actuator_dr.enabled or self._obs_max_delay > 0:
            total_delay_s = (
                self.wheel_actuator.delay_steps.float().mean(dim=1) * self.physics_dt
                + self._obs_delay_steps.float() * self.step_dt
            )
            delay_norm = (total_delay_s / 0.05).unsqueeze(-1)
        else:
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
            "pitch_rate_penalty": torch.square(ang_vel_b[:, 1]),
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
        if self._filtered_imu:
            self._sample_imu()  # final substep, before observations and row resets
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

    def _current_dr_scale(self) -> float:
        c = self.actuator_dr
        if not c.enabled or c.curriculum_ramp_steps <= 0:
            return 1.0
        prog = min(1.0, max(0.0, float(self.common_step_counter) / float(c.curriculum_ramp_steps)))
        return c.curriculum_init_scale + (1.0 - c.curriculum_init_scale) * prog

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
        if self._filtered_imu:
            quat = root_pose[:, 3:7]
            gyro = quat_apply_inverse(quat, root_vel[:, 3:6])
            self._gyro_sample[env_ids] = gyro
            gravity_w = root_vel.new_tensor(self.cfg.sim.gravity).expand_as(gyro) / self._gravity_m_s2
            self._gravity_estimate[env_ids] = quat_apply_inverse(quat, gravity_w)
            self._previous_point_vel_w[env_ids] = self._imu_point_velocity(root_vel[:, :3], gyro, quat, env_ids)

        joint_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        joint_vel = self.robot.data.default_joint_vel.torch[env_ids].clone()
        self.robot.write_joint_state_to_sim_index(position=joint_pos, velocity=joint_vel, env_ids=env_ids)

        self.raw_actions[env_ids] = 0.0
        self.command_actions[env_ids] = 0.0
        self.last_command_actions[env_ids] = 0.0
        self.actions[env_ids] = 0.0
        dr_scale = self._current_dr_scale()
        self.wheel_actuator.reset(env_ids, dr_scale=dr_scale)
        self.shoulder_servo.reset(env_ids, initial_pos=joint_pos[:, self._shoulder_sim_ids], dr_scale=dr_scale)
        self._obs_buf_needs_fill[env_ids] = True
        if self.actuator_dr.enabled and len(env_ids) > 0:
            c = self.actuator_dr
            lo, hi = c.obs_delay_steps_range
            eff_hi = lo + int(round((hi - lo) * dr_scale))
            self._obs_delay_steps[env_ids] = torch.randint(lo, eff_hi + 1, (len(env_ids),), device=self.device)
            self._imu_pitch_bias[env_ids] = sample_uniform(
                dr_scale * c.imu_pitch_bias_rad_range[0],
                dr_scale * c.imu_pitch_bias_rad_range[1],
                (len(env_ids),),
                self.device,
            )
            self._imu_roll_bias[env_ids] = sample_uniform(
                dr_scale * c.imu_roll_bias_rad_range[0],
                dr_scale * c.imu_roll_bias_rad_range[1],
                (len(env_ids),),
                self.device,
            )
            if self._wheel_vel_lpf_enabled:
                self._wheel_vel_lpf_state[env_ids] = 0.0
                self._wheel_vel_zoh_state[env_ids] = 0.0
                t_lo = max(1e-4, dr_scale * c.wheel_vel_obs_lpf_tau_s_range[0])
                t_hi = max(t_lo, dr_scale * c.wheel_vel_obs_lpf_tau_s_range[1])
                tau_w = torch.empty((len(env_ids), 2), device=self.device).uniform_(t_lo, t_hi)
                self._wheel_vel_lpf_alpha[env_ids] = torch.exp(-self.physics_dt / tau_w)
        self._resample_commands(env_ids)
