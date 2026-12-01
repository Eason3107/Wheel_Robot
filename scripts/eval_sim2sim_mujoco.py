"""Native MuJoCo Sim2Sim evaluator for Phalior v2 (PhaliorShoulderServoCfg).

Reuses the exact PhaliorWheelActuator, PhaliorShoulderServo, and PhaliorActorMLP
used in Isaac Lab 3.0 so engine-only differences are cleanly isolated.

Usage (from D:\\IsaacLab):
  uv run --no-sync python D:\\__Wheel\\Code\\sim\\scripts\\eval_sim2sim_mujoco.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from phalior_sim.actuators import PhaliorActuatorParams, PhaliorShoulderServo, PhaliorWheelActuator
from phalior_sim.policy import load_phalior_actor

DEFAULT_MJCF = SIM_ROOT / "assets" / "phalior_v2" / "phalior_v2.xml"
DEFAULT_CKPT = SIM_ROOT / "checkpoints" / "model_11500.pt"

SCENARIOS = (
    ("stand", 0.0, 0.0),
    ("fwd_0.3", 0.3, 0.0),
    ("rev_0.3", -0.3, 0.0),
    ("yaw_0.4", 0.0, 0.4),
)


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, q)
    return mat.reshape(3, 3)


def projected_gravity_body(quat_wxyz: np.ndarray) -> np.ndarray:
    R = quat_wxyz_to_rotmat(quat_wxyz)
    return R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)


def verify_frame_math() -> None:
    """Sanity check gravity projection & pitch sign against Isaac Lab convention."""
    g0 = projected_gravity_body(np.array([1.0, 0.0, 0.0, 0.0]))
    assert np.allclose(g0, [0.0, 0.0, -1.0], atol=1e-7), f"Unexpected upright g: {g0}"
    # Rotate +0.2 rad around +Y: forward nose pitches down, so g_body.x = +sin(0.2)
    q_pitch = np.array([math.cos(0.1), 0.0, math.sin(0.1), 0.0])
    gp = projected_gravity_body(q_pitch)
    pitch = math.atan2(gp[0], -gp[2])
    assert abs(pitch - 0.2) < 1e-6, f"Pitch sign mismatch: {pitch}"


def run_scenario(
    model: mujoco.MjModel,
    actor: torch.nn.Module,
    name: str,
    cmd_vx: float,
    cmd_wz: float,
    duration_s: float = 6.0,
    decimation: int = 5,
    lock_shoulders: bool = False,
) -> dict:
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.58]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)

    dt = float(model.opt.timestep)
    params = PhaliorActuatorParams()
    wheel_act = PhaliorWheelActuator(1, dt, "cpu", params)
    shoulder_act = PhaliorShoulderServo(1, dt, "cpu", params, lock_targets=lock_shoulders)
    shoulder_act.reset(initial_pos=torch.zeros((1, 2), dtype=torch.float32))

    cmd = np.array([cmd_vx, cmd_wz, 0.0], dtype=np.float32)
    cmd_scale = np.array([2.0, 0.25, 1.0], dtype=np.float32)
    actions = np.zeros(4, dtype=np.float32)

    total_steps = int(round(duration_s / (dt * decimation)))
    warmup_steps = int(round(1.0 / (dt * decimation)))
    vx_hist, wz_hist, pitch_hist, z_hist, asym_hist = [], [], [], [], []
    survived_steps = 0
    terminated = False

    with torch.no_grad():
        for step in range(total_steps):
            # Build 21-D actor observation
            ang_vel_b = data.qvel[3:6].astype(np.float32)
            g_b = projected_gravity_body(data.qpos[3:7]).astype(np.float32)
            q_dof = data.qpos[7:11].astype(np.float32)
            dq_dof = data.qvel[6:10].astype(np.float32)

            dof_pos_obs = q_dof.copy()
            dof_pos_obs[[1, 3]] = 0.0

            obs = np.concatenate([
                ang_vel_b * 0.25,
                g_b,
                cmd * cmd_scale,
                dof_pos_obs * 1.0,
                dq_dof * 0.05,
                actions,
            ]).astype(np.float32)
            obs = np.clip(obs, -100.0, 100.0)

            raw = actor(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
            actions = np.clip(raw, -2.0, 2.0)

            for _ in range(decimation):
                q_cur = torch.tensor([[data.qpos[7], data.qpos[9]]], dtype=torch.float32)
                q_tgt = torch.tensor([[actions[0], actions[2]]], dtype=torch.float32)
                v_sh = shoulder_act.step(q_tgt, q_cur).squeeze(0).numpy()

                w_cmd = torch.tensor([[actions[1], actions[3]]], dtype=torch.float32)
                w_vel = torch.tensor([[data.qvel[7], data.qvel[9]]], dtype=torch.float32)
                tau_w = wheel_act.step(w_cmd, w_vel).squeeze(0).numpy()

                data.ctrl[0] = float(v_sh[0])
                data.ctrl[1] = float(tau_w[0])
                data.ctrl[2] = float(v_sh[1])
                data.ctrl[3] = float(tau_w[1])
                mujoco.mj_step(model, data)

            survived_steps = step + 1
            base_z = float(data.qpos[2])
            g_after = projected_gravity_body(data.qpos[3:7])
            pitch = math.atan2(float(g_after[0]), -float(g_after[2]))
            R = quat_wxyz_to_rotmat(data.qpos[3:7])
            fwd_xy = R[:2, 0]
            fwd_xy = fwd_xy / (np.linalg.norm(fwd_xy) + 1e-5)
            heading_vx = float(np.dot(data.qvel[0:2], fwd_xy))
            yaw_rate = float(data.qvel[5])
            asym = abs(float(data.qpos[7] - data.qpos[9]))

            if step >= warmup_steps:
                vx_hist.append(heading_vx)
                wz_hist.append(yaw_rate)
                pitch_hist.append(pitch)
                z_hist.append(base_z)
                asym_hist.append(asym)

            if base_z < 0.30 or abs(float(g_after[1])) > 0.717356:
                terminated = True
                break

    arr = lambda xs: np.asarray(xs, dtype=np.float64) if xs else np.array([float("nan")])
    vx_a, wz_a, pitch_a, z_a, asym_a = arr(vx_hist), arr(wz_hist), arr(pitch_hist), arr(z_hist), arr(asym_hist)
    return {
        "scenario": name,
        "cmd_vx": cmd_vx,
        "cmd_wz": cmd_wz,
        "survived_s": round(survived_steps * dt * decimation, 3),
        "terminated": terminated,
        "vx_mean": round(float(np.mean(vx_a)), 4),
        "vx_rmse": round(float(np.sqrt(np.mean((vx_a - cmd_vx) ** 2))), 4),
        "wz_mean": round(float(np.mean(wz_a)), 4),
        "wz_rmse": round(float(np.sqrt(np.mean((wz_a - cmd_wz) ** 2))), 4),
        "pitch_rms_deg": round(float(np.degrees(np.sqrt(np.mean(pitch_a**2)))), 3),
        "z_mean": round(float(np.mean(z_a)), 4),
        "shoulder_asym_max_deg": round(float(np.degrees(np.max(asym_a))), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--duration", type=float, default=6.0)
    ap.add_argument("--lock-shoulders", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    verify_frame_math()
    model = mujoco.MjModel.from_xml_path(str(args.mjcf))
    actor = load_phalior_actor(args.ckpt, device="cpu")

    results = [
        run_scenario(model, actor, name, vx, wz, duration_s=args.duration, lock_shoulders=args.lock_shoulders)
        for name, vx, wz in SCENARIOS
    ]
    payload = {"engine": "mujoco", "checkpoint": str(args.ckpt.name), "results": results}
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
