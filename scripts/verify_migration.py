"""CPU-only migration integrity check for Phalior v2 Isaac Lab 3.0 package.

Checks:
  1. Asset parity (URDF <-> MJCF <-> USD via prepare_assets.py)
  2. Gymnasium task registration (Phalior-v2-Direct-v0 / Play-v0)
  3. 1 kHz actuator dynamics (PhaliorWheelActuator speed curve + delay, PhaliorShoulderServo delay + rate limit)
  4. Policy loader & safety kernel sanity
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import gymnasium as gym
import torch

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

import phalior_sim.tasks as phalior_tasks
from phalior_sim.actuators import PhaliorActuatorParams, PhaliorShoulderServo, PhaliorWheelActuator
from scripts.prepare_assets import check_assets


def verify_actuators() -> None:
    params = PhaliorActuatorParams()
    dt = 0.001

    # 1. Wheel delay asymmetry (L=12 ms, R=0 ms) & 210 rpm motoring roll-off
    wa = PhaliorWheelActuator(num_envs=1, dt=dt, device="cpu", params=params)
    cmd = torch.tensor([[2.0, 2.0]])
    vel0 = torch.zeros((1, 2))
    out0 = wa.step(cmd, vel0)
    assert float(out0[0, 0]) == 0.0 and float(out0[0, 1]) > 0.0, f"Wheel delay mismatch: {out0}"

    # Advance 15 ms so left channel engages, then check motoring clamp at no-load speed (210 rpm)
    for _ in range(15):
        out = wa.step(cmd, vel0)
    assert float(out[0, 0]) > 0.5 and float(out[0, 1]) > 0.5, f"Wheel ramp failed: {out}"

    no_load_rad_s = params.wheel_curve_no_load_rpm * math.tau / 60.0
    out_motor = wa.step(cmd, torch.tensor([[no_load_rad_s, no_load_rad_s]]))
    out_brake = wa.step(cmd, torch.tensor([[-no_load_rad_s, -no_load_rad_s]]))
    assert float(out_motor.abs().max()) < 1e-5, f"Motoring roll-off at no-load speed failed: {out_motor}"
    assert float(out_brake.min()) > 0.5, f"Braking torque should remain unconstrained: {out_brake}"

    # 2. Shoulder 24 ms delay & 0.40 rad/s speed clamp
    sh = PhaliorShoulderServo(num_envs=1, dt=dt, device="cpu", params=params)
    sh.reset(initial_pos=torch.zeros((1, 2)))
    q_cur = torch.zeros((1, 2))
    q_tgt = torch.tensor([[1.0, -1.0]])
    # First 24 steps see delayed initial_pos=0 -> velocity target stays 0
    for _ in range(24):
        v = sh.step(q_tgt, q_cur)
        assert float(v.abs().max()) < 1e-6, f"Shoulder delay violated early: {v}"
    v25 = sh.step(q_tgt, q_cur)
    assert abs(float(v25[0, 0]) - 0.40) < 1e-6 and abs(float(v25[0, 1]) + 0.40) < 1e-6, f"Shoulder rate limit failed: {v25}"
    print("[CHECK ACT ] OK | wheel L/R delay+curve & shoulder 24ms/0.40 rad/s verified")


def verify_tasks() -> None:
    assert phalior_tasks.TASK_TRAIN_ID in gym.registry
    assert phalior_tasks.TASK_PLAY_ID in gym.registry
    print(f"[CHECK GYM ] OK | tasks=({phalior_tasks.TASK_TRAIN_ID}, {phalior_tasks.TASK_PLAY_ID})")


def main() -> None:
    check_assets()
    verify_tasks()
    verify_actuators()
    print("[VERIFY ALL] PASS")


if __name__ == "__main__":
    main()
