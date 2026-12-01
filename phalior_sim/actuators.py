"""Phalior v2 actuator dynamics (1:1 port of PhaliorShoulderServoCfg).

Includes:
- PhaliorWheelActuator: per-wheel dual-time-constant current response, pure command delay,
  and 210 rpm motoring speed-torque curve (M1502E_111).
- PhaliorShoulderServo: delayed rate-limited position-to-velocity loop (DM4310).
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


class PhaliorWheelActuator:
    """Vectorized 1 kHz wheel torque response matching unitree_rl_gym WheelActuator + curve."""

    def __init__(
        self,
        num_envs: int,
        dt: float,
        device: torch.device | str,
        params: PhaliorActuatorParams = PhaliorActuatorParams(),
    ) -> None:
        self.num_envs = num_envs
        self.dt = float(dt)
        self.device = torch.device(device)
        self.params = params

        self.gain = torch.tensor(params.wheel_gain, dtype=torch.float32, device=self.device)
        self.fast_fraction = torch.tensor(params.wheel_fast_fraction, dtype=torch.float32, device=self.device)
        self.fast_alpha = torch.exp(-self.dt / torch.tensor(params.wheel_fast_tau_s, dtype=torch.float32, device=self.device))
        self.slow_alpha = torch.exp(-self.dt / torch.tensor(params.wheel_slow_tau_s, dtype=torch.float32, device=self.device))

        self.delay_steps = tuple(round(d / self.dt) for d in params.wheel_delay_s)
        self.max_delay = max(self.delay_steps)
        self.history = torch.zeros((self.max_delay + 1, num_envs, 2), dtype=torch.float32, device=self.device)
        self.history_index = 0
        self.fast_state = torch.zeros((num_envs, 2), dtype=torch.float32, device=self.device)
        self.slow_state = torch.zeros((num_envs, 2), dtype=torch.float32, device=self.device)

        rpm_to_rad_s = math.tau / 60.0
        self.no_load_rad_s = params.wheel_curve_no_load_rpm * rpm_to_rad_s
        self.curve_width_rad_s = (params.wheel_curve_no_load_rpm - params.wheel_curve_knee_rpm) * rpm_to_rad_s

    def reset(self, env_ids: torch.Tensor | slice = slice(None)) -> None:
        self.history[:, env_ids, :] = 0.0
        self.fast_state[env_ids] = 0.0
        self.slow_state[env_ids] = 0.0

    def step(self, torque_cmd_nm: torch.Tensor, wheel_vel_rad_s: torch.Tensor) -> torch.Tensor:
        """Advance one physics substep and return applied wheel torques [N, 2] in N·m."""
        if self.max_delay > 0:
            idx = self.history_index
            self.history[idx].copy_(torque_cmd_nm)
            d_l, d_r = self.delay_steps
            delayed = torque_cmd_nm.clone()
            delayed[:, 0] = self.history[idx - d_l, :, 0]
            delayed[:, 1] = self.history[idx - d_r, :, 1]
            self.history_index = (idx + 1) % (self.max_delay + 1)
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
    ) -> None:
        self.num_envs = num_envs
        self.dt = float(dt)
        self.device = torch.device(device)
        self.params = params
        self.lock_targets = lock_targets
        self.delay_steps = round(params.shoulder_servo_delay_s / self.dt)
        self.history = torch.zeros((self.delay_steps + 1, num_envs, 2), dtype=torch.float32, device=self.device)
        self.history_index = 0

    def reset(self, env_ids: torch.Tensor | slice = slice(None), initial_pos: torch.Tensor | None = None) -> None:
        if self.lock_targets or initial_pos is None:
            self.history[:, env_ids, :] = 0.0
        else:
            self.history[:, env_ids, :] = initial_pos.unsqueeze(0)

    def step(self, target_pos_rad: torch.Tensor, current_pos_rad: torch.Tensor) -> torch.Tensor:
        """Advance one physics substep and return shoulder velocity targets [N, 2] in rad/s."""
        idx = self.history_index
        if self.lock_targets:
            self.history[idx].zero_()
        else:
            self.history[idx].copy_(target_pos_rad)
        idx = (idx + 1) % (self.delay_steps + 1)
        self.history_index = idx
        err = self.history[idx] - current_pos_rad
        v_lim = self.params.shoulder_servo_speed_rad_s
        return torch.clamp(err * self.params.shoulder_servo_gain, -v_lim, v_lim)
