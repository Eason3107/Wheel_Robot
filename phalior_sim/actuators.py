"""Phalior v2 actuator dynamics (1:1 port of PhaliorShoulderServoCfg + opt-in DR/mismatch hooks).

Includes:
- PhaliorWheelActuator: per-wheel dual-time-constant current response, pure command delay,
  210 rpm motoring speed-torque curve (M1502E_111), plus optional per-env DR and
  stiction/Coulomb/viscous friction & torque bias.
- PhaliorShoulderServo: delayed rate-limited position-to-velocity loop (DM4310) with
  optional per-env gain/speed/delay randomization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PhaliorActuatorParams:
    """Verified actuator parameters from PhaliorShoulderServoCfg (unitree_rl_gym)."""

    # Wheel M1502E_111
    wheel_torque_limit_nm: float = 2.0
    wheel_torque_constant_nm_a: float = 1.30
    wheel_gain: tuple[float, float] = (0.952, 0.938)
    wheel_fast_fraction: tuple[float, float] = (0.485, 0.524)
    wheel_fast_tau_s: tuple[float, float] = (0.0048, 0.0169)
    wheel_slow_tau_s: tuple[float, float] = (0.218, 0.296)
    wheel_delay_s: tuple[float, float] = (0.012, 0.0)
    wheel_curve_no_load_rpm: float = 210.0
    wheel_curve_knee_rpm: float = 210.0 * 260.0 / 286.0

    # Shoulder DM4310
    shoulder_servo_gain: float = 1.37
    shoulder_servo_speed_rad_s: float = 0.40
    shoulder_servo_delay_s: float = 0.024
    shoulder_servo_damping: float = 800.0
    shoulder_effort_limit_nm: float = 42.0


@dataclass
class PhaliorActuatorDRCfg:
    """Opt-in per-episode actuator & observation mismatch DR ranges."""

    enabled: bool = False
    # Wheel M1502E_111 DR ranges (calibrated so corners stay physically stabilizable)
    wheel_gain_base_range: tuple[float, float] = (0.65, 1.30)
    wheel_gain_lr_rel_range: tuple[float, float] = (0.93, 1.07)
    wheel_fast_fraction_range: tuple[float, float] = (0.25, 0.85)
    wheel_fast_tau_s_range: tuple[float, float] = (0.002, 0.025)
    wheel_slow_tau_s_range: tuple[float, float] = (0.020, 0.400)
    wheel_delay_s_base_range: tuple[float, float] = (0.0, 0.026)
    wheel_delay_s_lr_jitter: tuple[float, float] = (-0.005, 0.006)
    wheel_delay_s_max: float = 0.032
    wheel_stiction_nm_range: tuple[float, float] = (0.0, 0.22)
    wheel_coulomb_ratio_range: tuple[float, float] = (0.70, 0.95)
    wheel_viscous_nm_s_range: tuple[float, float] = (0.0, 0.020)
    wheel_torque_bias_nm_range: tuple[float, float] = (-0.035, 0.035)
    wheel_stiction_vel_thresh_rad_s: float = 0.05
    # Shoulder DM4310 DR ranges
    shoulder_gain_range: tuple[float, float] = (0.90, 2.00)
    shoulder_speed_rad_s_range: tuple[float, float] = (0.28, 0.65)
    shoulder_delay_s_range: tuple[float, float] = (0.008, 0.036)
    # Proprioceptive observation delay (in 5 ms control steps) & IMU mount bias
    obs_delay_steps_range: tuple[int, int] = (0, 2)
    imu_pitch_bias_rad_range: tuple[float, float] = (-0.022, 0.022)
    imu_roll_bias_rad_range: tuple[float, float] = (-0.015, 0.015)
    # Optional real-driver wheel velocity CAN reporting LPF + ZOH (disabled when upper bound == 0)
    wheel_vel_obs_lpf_tau_s_range: tuple[float, float] = (0.0, 0.0)
    wheel_vel_obs_zoh_substeps: int = 1
    # Probability of locking shoulder targets to 0.0 per episode (for B1 locked-shoulder parity)
    lock_shoulders_prob: float = 0.0
    # Linear curriculum from init_scale -> 1.0 over ramp_steps control steps (0 disables ramp)
    curriculum_init_scale: float = 0.20
    curriculum_ramp_steps: int = 3840  # ~80 PPO iters at 48 steps/iter


def _as_env_ids(env_ids: torch.Tensor | slice | None, num_envs: int, device: torch.device) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(num_envs, dtype=torch.long, device=device)[slice(None) if env_ids is None else env_ids]
    return torch.as_tensor(env_ids, dtype=torch.long, device=device)


class PhaliorWheelActuator:
    """Vectorized 1 kHz wheel torque response matching unitree_rl_gym WheelActuator + curve."""

    def __init__(
        self,
        num_envs: int,
        dt: float,
        device: torch.device | str,
        params: PhaliorActuatorParams = PhaliorActuatorParams(),
        dr_cfg: PhaliorActuatorDRCfg | None = None,
        max_delay_s: float | None = None,
    ) -> None:
        self.num_envs = num_envs
        self.dt = float(dt)
        self.device = torch.device(device)
        self.params = params
        self.dr_cfg = dr_cfg if dr_cfg is not None else PhaliorActuatorDRCfg(enabled=False)

        nom_delay = tuple(round(d / self.dt) for d in params.wheel_delay_s)
        cap_s = max(max(params.wheel_delay_s), self.dr_cfg.wheel_delay_s_max if self.dr_cfg.enabled else 0.0)
        if max_delay_s is not None:
            cap_s = max(cap_s, float(max_delay_s))
        self.max_delay = max(max(nom_delay), round(cap_s / self.dt))
        self._buf_len = self.max_delay + 1

        self.gain = torch.tensor(params.wheel_gain, dtype=torch.float32, device=self.device).expand(num_envs, 2).clone()
        self.fast_fraction = (
            torch.tensor(params.wheel_fast_fraction, dtype=torch.float32, device=self.device).expand(num_envs, 2).clone()
        )
        self.fast_alpha = (
            torch.exp(-self.dt / torch.tensor(params.wheel_fast_tau_s, dtype=torch.float32, device=self.device))
            .expand(num_envs, 2)
            .clone()
        )
        self.slow_alpha = (
            torch.exp(-self.dt / torch.tensor(params.wheel_slow_tau_s, dtype=torch.float32, device=self.device))
            .expand(num_envs, 2)
            .clone()
        )
        self.delay_steps = torch.tensor(nom_delay, dtype=torch.long, device=self.device).expand(num_envs, 2).clone()
        self.stiction_nm = torch.zeros((num_envs, 2), dtype=torch.float32, device=self.device)
        self.coulomb_nm = torch.zeros((num_envs, 2), dtype=torch.float32, device=self.device)
        self.viscous_nm_s = torch.zeros((num_envs, 2), dtype=torch.float32, device=self.device)
        self.torque_bias_nm = torch.zeros((num_envs, 2), dtype=torch.float32, device=self.device)
        self._stiction_vel_thresh = float(self.dr_cfg.wheel_stiction_vel_thresh_rad_s)
        self._has_friction = bool(self.dr_cfg.enabled)

        self._env_idx = torch.arange(num_envs, dtype=torch.long, device=self.device).unsqueeze(1)
        self._lr_idx = torch.arange(2, dtype=torch.long, device=self.device).unsqueeze(0)
        self.history = torch.zeros((self._buf_len, num_envs, 2), dtype=torch.float32, device=self.device)
        self.history_index = 0
        self.fast_state = torch.zeros((num_envs, 2), dtype=torch.float32, device=self.device)
        self.slow_state = torch.zeros((num_envs, 2), dtype=torch.float32, device=self.device)

        rpm_to_rad_s = math.tau / 60.0
        self.no_load_rad_s = params.wheel_curve_no_load_rpm * rpm_to_rad_s
        self.curve_width_rad_s = (params.wheel_curve_no_load_rpm - params.wheel_curve_knee_rpm) * rpm_to_rad_s

    def set_override(
        self,
        env_ids: torch.Tensor | slice | None = None,
        *,
        gain: tuple[float, float] | torch.Tensor | None = None,
        fast_fraction: tuple[float, float] | torch.Tensor | None = None,
        fast_tau_s: tuple[float, float] | torch.Tensor | None = None,
        slow_tau_s: tuple[float, float] | torch.Tensor | None = None,
        delay_s: tuple[float, float] | torch.Tensor | None = None,
        stiction_nm: tuple[float, float] | torch.Tensor | None = None,
        coulomb_nm: tuple[float, float] | torch.Tensor | None = None,
        viscous_nm_s: tuple[float, float] | torch.Tensor | None = None,
        torque_bias_nm: tuple[float, float] | torch.Tensor | None = None,
    ) -> None:
        rows = _as_env_ids(env_ids, self.num_envs, self.device)
        if rows.numel() == 0:
            return
        if gain is not None:
            self.gain[rows] = torch.as_tensor(gain, dtype=torch.float32, device=self.device)
        if fast_fraction is not None:
            self.fast_fraction[rows] = torch.as_tensor(fast_fraction, dtype=torch.float32, device=self.device)
        if fast_tau_s is not None:
            t = torch.as_tensor(fast_tau_s, dtype=torch.float32, device=self.device).clamp(min=1e-4)
            self.fast_alpha[rows] = torch.exp(-self.dt / t)
        if slow_tau_s is not None:
            t = torch.as_tensor(slow_tau_s, dtype=torch.float32, device=self.device).clamp(min=1e-4)
            self.slow_alpha[rows] = torch.exp(-self.dt / t)
        if delay_s is not None:
            d = torch.round(torch.as_tensor(delay_s, dtype=torch.float32, device=self.device) / self.dt).long()
            self.delay_steps[rows] = d.clamp(0, self.max_delay)
        if stiction_nm is not None:
            self.stiction_nm[rows] = torch.as_tensor(stiction_nm, dtype=torch.float32, device=self.device)
            self._has_friction = True
        if coulomb_nm is not None:
            self.coulomb_nm[rows] = torch.as_tensor(coulomb_nm, dtype=torch.float32, device=self.device)
            self._has_friction = True
        if viscous_nm_s is not None:
            self.viscous_nm_s[rows] = torch.as_tensor(viscous_nm_s, dtype=torch.float32, device=self.device)
            self._has_friction = True
        if torque_bias_nm is not None:
            self.torque_bias_nm[rows] = torch.as_tensor(torque_bias_nm, dtype=torch.float32, device=self.device)
            self._has_friction = True

    def randomize(self, env_ids: torch.Tensor | slice | None = None, scale: float = 1.0) -> None:
        if not self.dr_cfg.enabled:
            return
        rows = _as_env_ids(env_ids, self.num_envs, self.device)
        n = rows.numel()
        if n == 0:
            return
        a = max(0.0, min(1.0, float(scale)))
        c = self.dr_cfg
        p = self.params

        def lerp_rng(nom: float, rng: tuple[float, float]) -> tuple[float, float]:
            return (nom + a * (rng[0] - nom), nom + a * (rng[1] - nom))

        nom_g = 0.5 * (p.wheel_gain[0] + p.wheel_gain[1])
        g_base = torch.empty((n, 1), device=self.device).uniform_(*lerp_rng(nom_g, c.wheel_gain_base_range))
        g_rel = torch.empty((n, 2), device=self.device).uniform_(*lerp_rng(1.0, c.wheel_gain_lr_rel_range))
        self.gain[rows] = g_base * g_rel

        nom_ff = 0.5 * (p.wheel_fast_fraction[0] + p.wheel_fast_fraction[1])
        self.fast_fraction[rows] = torch.empty((n, 2), device=self.device).uniform_(*lerp_rng(nom_ff, c.wheel_fast_fraction_range))
        nom_ft = 0.5 * (p.wheel_fast_tau_s[0] + p.wheel_fast_tau_s[1])
        nom_st = 0.5 * (p.wheel_slow_tau_s[0] + p.wheel_slow_tau_s[1])
        ftau = torch.empty((n, 2), device=self.device).uniform_(*lerp_rng(nom_ft, c.wheel_fast_tau_s_range))
        stau = torch.empty((n, 2), device=self.device).uniform_(*lerp_rng(nom_st, c.wheel_slow_tau_s_range))
        self.fast_alpha[rows] = torch.exp(-self.dt / ftau)
        self.slow_alpha[rows] = torch.exp(-self.dt / stau)

        nom_d = 0.5 * (p.wheel_delay_s[0] + p.wheel_delay_s[1])
        d_base = torch.empty((n, 1), device=self.device).uniform_(*lerp_rng(nom_d, c.wheel_delay_s_base_range))
        d_jit = torch.empty((n, 2), device=self.device).uniform_(a * c.wheel_delay_s_lr_jitter[0], a * c.wheel_delay_s_lr_jitter[1])
        d_s = (d_base + d_jit).clamp(0.0, c.wheel_delay_s_max)
        self.delay_steps[rows] = torch.round(d_s / self.dt).long().clamp(0, self.max_delay)

        st_base = torch.empty((n, 1), device=self.device).uniform_(a * c.wheel_stiction_nm_range[0], a * c.wheel_stiction_nm_range[1])
        st_rel = torch.empty((n, 2), device=self.device).uniform_(0.85, 1.15)
        st = (st_base * st_rel).clamp(min=0.0)
        ratio = torch.empty((n, 2), device=self.device).uniform_(*c.wheel_coulomb_ratio_range)
        self.stiction_nm[rows] = st
        self.coulomb_nm[rows] = st * ratio
        self.viscous_nm_s[rows] = torch.empty((n, 2), device=self.device).uniform_(a * c.wheel_viscous_nm_s_range[0], a * c.wheel_viscous_nm_s_range[1])
        self.torque_bias_nm[rows] = torch.empty((n, 2), device=self.device).uniform_(a * c.wheel_torque_bias_nm_range[0], a * c.wheel_torque_bias_nm_range[1])
        self._has_friction = True

    def reset(self, env_ids: torch.Tensor | slice = slice(None), dr_scale: float = 1.0) -> None:
        self.history[:, env_ids, :] = 0.0
        self.fast_state[env_ids] = 0.0
        self.slow_state[env_ids] = 0.0
        if self.dr_cfg.enabled:
            self.randomize(env_ids, scale=dr_scale)

    def step(self, torque_cmd_nm: torch.Tensor, wheel_vel_rad_s: torch.Tensor) -> torch.Tensor:
        """Advance one physics substep and return applied wheel torques [N, 2] in N·m."""
        if self.max_delay > 0:
            idx = self.history_index
            self.history[idx].copy_(torque_cmd_nm)
            read_idx = (idx - self.delay_steps) % self._buf_len
            delayed = self.history[read_idx, self._env_idx, self._lr_idx]
            self.history_index = (idx + 1) % self._buf_len
        else:
            delayed = torque_cmd_nm

        self.slow_state.mul_(self.slow_alpha).add_((1.0 - self.slow_alpha) * delayed)
        self.fast_state.mul_(self.fast_alpha).add_((1.0 - self.fast_alpha) * delayed)

        applied = self.gain * (
            self.fast_fraction * self.fast_state + (1.0 - self.fast_fraction) * self.slow_state
        )
        limit = self.params.wheel_torque_limit_nm
        applied = torch.clamp(applied, -limit, limit)

        # Motoring speed-torque roll-off above knee speed; braking bound stays symmetric.
        remaining = torch.clamp((self.no_load_rad_s - wheel_vel_rad_s.abs()) / self.curve_width_rad_s, 0.0, 1.0)
        motoring_limit = remaining * limit
        applied = torch.where(
            applied * wheel_vel_rad_s > 0.0,
            torch.clamp(applied, -motoring_limit, motoring_limit),
            applied,
        )
        if self._has_friction:
            applied = applied + self.torque_bias_nm
            blend = torch.clamp(wheel_vel_rad_s.abs() / self._stiction_vel_thresh, 0.0, 1.0)
            static_resist = torch.clamp(applied, -self.stiction_nm, self.stiction_nm)
            kinetic_resist = self.coulomb_nm * torch.sign(wheel_vel_rad_s)
            resist = (1.0 - blend) * static_resist + blend * kinetic_resist + self.viscous_nm_s * wheel_vel_rad_s
            applied = applied - resist
        return applied


class PhaliorShoulderServo:
    """Vectorized 1 kHz delayed rate-limited position-to-velocity shoulder servo."""

    def __init__(
        self,
        num_envs: int,
        dt: float,
        device: torch.device | str,
        params: PhaliorActuatorParams = PhaliorActuatorParams(),
        lock_targets: bool = False,
        dr_cfg: PhaliorActuatorDRCfg | None = None,
        max_delay_s: float | None = None,
    ) -> None:
        self.num_envs = num_envs
        self.dt = float(dt)
        self.device = torch.device(device)
        self.params = params
        self.lock_targets = lock_targets
        self.dr_cfg = dr_cfg if dr_cfg is not None else PhaliorActuatorDRCfg(enabled=False)

        nom_delay = round(params.shoulder_servo_delay_s / self.dt)
        cap_s = max(params.shoulder_servo_delay_s, self.dr_cfg.shoulder_delay_s_range[1] if self.dr_cfg.enabled else 0.0)
        if max_delay_s is not None:
            cap_s = max(cap_s, float(max_delay_s))
        self.max_delay = max(nom_delay, round(cap_s / self.dt))
        self._buf_len = self.max_delay + 1

        self.servo_gain = torch.full((num_envs, 2), params.shoulder_servo_gain, dtype=torch.float32, device=self.device)
        self.speed_limit = torch.full(
            (num_envs, 2), params.shoulder_servo_speed_rad_s, dtype=torch.float32, device=self.device
        )
        self.delay_steps = torch.full((num_envs, 2), nom_delay, dtype=torch.long, device=self.device)

        self._env_idx = torch.arange(num_envs, dtype=torch.long, device=self.device).unsqueeze(1)
        self._lr_idx = torch.arange(2, dtype=torch.long, device=self.device).unsqueeze(0)
        self.history = torch.zeros((self._buf_len, num_envs, 2), dtype=torch.float32, device=self.device)
        self.history_index = 0
        self.locked_mask = torch.full((num_envs, 1), bool(lock_targets), dtype=torch.bool, device=self.device)
        self._has_locked_envs = bool(lock_targets) or (self.dr_cfg.enabled and self.dr_cfg.lock_shoulders_prob > 0.0)

    def set_override(
        self,
        env_ids: torch.Tensor | slice | None = None,
        *,
        servo_gain: float | tuple[float, float] | torch.Tensor | None = None,
        speed_limit: float | tuple[float, float] | torch.Tensor | None = None,
        delay_s: float | tuple[float, float] | torch.Tensor | None = None,
    ) -> None:
        rows = _as_env_ids(env_ids, self.num_envs, self.device)
        if rows.numel() == 0:
            return
        if servo_gain is not None:
            self.servo_gain[rows] = torch.as_tensor(servo_gain, dtype=torch.float32, device=self.device)
        if speed_limit is not None:
            self.speed_limit[rows] = torch.as_tensor(speed_limit, dtype=torch.float32, device=self.device)
        if delay_s is not None:
            d = torch.round(torch.as_tensor(delay_s, dtype=torch.float32, device=self.device) / self.dt).long()
            self.delay_steps[rows] = d.clamp(0, self.max_delay)

    def randomize(self, env_ids: torch.Tensor | slice | None = None, scale: float = 1.0) -> None:
        if not self.dr_cfg.enabled:
            return
        rows = _as_env_ids(env_ids, self.num_envs, self.device)
        n = rows.numel()
        if n == 0:
            return
        a = max(0.0, min(1.0, float(scale)))
        c = self.dr_cfg
        p = self.params
        g_lo = p.shoulder_servo_gain + a * (c.shoulder_gain_range[0] - p.shoulder_servo_gain)
        g_hi = p.shoulder_servo_gain + a * (c.shoulder_gain_range[1] - p.shoulder_servo_gain)
        s_lo = p.shoulder_servo_speed_rad_s + a * (c.shoulder_speed_rad_s_range[0] - p.shoulder_servo_speed_rad_s)
        s_hi = p.shoulder_servo_speed_rad_s + a * (c.shoulder_speed_rad_s_range[1] - p.shoulder_servo_speed_rad_s)
        d_lo = p.shoulder_servo_delay_s + a * (c.shoulder_delay_s_range[0] - p.shoulder_servo_delay_s)
        d_hi = p.shoulder_servo_delay_s + a * (c.shoulder_delay_s_range[1] - p.shoulder_servo_delay_s)
        self.servo_gain[rows] = torch.empty((n, 2), device=self.device).uniform_(g_lo, g_hi)
        self.speed_limit[rows] = torch.empty((n, 2), device=self.device).uniform_(s_lo, s_hi)
        d_s = torch.empty((n, 2), device=self.device).uniform_(d_lo, d_hi)
        self.delay_steps[rows] = torch.round(d_s / self.dt).long().clamp(0, self.max_delay)
        if not self.lock_targets and c.lock_shoulders_prob > 0.0:
            self.locked_mask[rows, 0] = torch.rand(n, device=self.device) < float(c.lock_shoulders_prob)
            self._has_locked_envs = True

    def reset(
        self,
        env_ids: torch.Tensor | slice = slice(None),
        initial_pos: torch.Tensor | None = None,
        dr_scale: float = 1.0,
    ) -> None:
        if self.lock_targets or initial_pos is None:
            self.history[:, env_ids, :] = 0.0
        else:
            self.history[:, env_ids, :] = initial_pos.unsqueeze(0)
        if self.dr_cfg.enabled:
            self.randomize(env_ids, scale=dr_scale)

    def step(self, target_pos_rad: torch.Tensor, current_pos_rad: torch.Tensor) -> torch.Tensor:
        """Advance one physics substep and return shoulder velocity targets [N, 2] in rad/s."""
        idx = self.history_index
        if self.lock_targets:
            self.history[idx].zero_()
        elif self._has_locked_envs:
            self.history[idx].copy_(torch.where(self.locked_mask, torch.zeros_like(target_pos_rad), target_pos_rad))
        else:
            self.history[idx].copy_(target_pos_rad)
        read_idx = (idx - self.delay_steps) % self._buf_len
        delayed_tgt = self.history[read_idx, self._env_idx, self._lr_idx]
        self.history_index = (idx + 1) % self._buf_len
        err = delayed_tgt - current_pos_rad
        return torch.clamp(err * self.servo_gain, -self.speed_limit, self.speed_limit)
