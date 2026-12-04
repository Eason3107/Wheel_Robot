"""Paired Sim2Real Actuator & URDF Mismatch Stress Benchmark for Phalior v2.

Evaluates one or more 21->4 policies under identical deterministic hardware-mismatch conditions:
  - Part 1 (72 envs): 18 controlled 1D mismatch conditions x 4 commands (stand, fwd, bwd, yaw)
  - Part 2 (64 envs): Combined realistic Sim2Real hardware stress suite (with t=3s push)
  - Part 3 (32 envs): Hard OOD stress suite (beyond typical DR bounds, with t=3s push)

Usage (from D:\\IsaacLab):
  uv run --no-sync python D:\\__Wheel\\Code\\sim\\scripts\\eval_actuator_mismatch.py \\
    --ckpts baseline=D:\\__Wheel\\Code\\sim\\logs\\...\\model_499.pt --viz none
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[1]
TMP_DIR = SIM_ROOT / ".cache" / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = os.environ["TMP"] = str(TMP_DIR)
os.environ.setdefault("WARP_CACHE_PATH", str(SIM_ROOT / ".cache" / "warp"))
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from isaaclab.app import add_launcher_args, launch_simulation
from phalior_sim import ISAACLAB_BACKENDS

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--backend", default="newton_mjwarp", choices=ISAACLAB_BACKENDS)
parser.add_argument("--ckpts", nargs="+", required=True, help="List of name=path checkpoint entries")
parser.add_argument("--duration", type=float, default=6.0)
parser.add_argument("--seed", type=int, default=20261202)
parser.add_argument("--out", type=Path, default=None, help="Optional JSON output report path")
add_launcher_args(parser)
args = parser.parse_args()

import numpy as np
import torch
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

from phalior_sim.actuators import PhaliorActuatorParams
from phalior_sim.friction import _set_newton, _set_physx
from phalior_sim.phalior_env import PhaliorDirectEnv
from phalior_sim.phalior_env_cfg import PhaliorDirectEnvCfg, make_physics_cfg
from phalior_sim.policy import load_phalior_actor

CMDS_4 = (
    (0.0, 0.0, 0.0),    # stand
    (0.35, 0.0, 0.0),   # fwd
    (-0.35, 0.0, 0.0),  # bwd
    (0.0, 0.35, 0.0),   # yaw
)

SWEEP_1D_SPECS: list[tuple[str, dict]] = [
    ("nominal", {}),
    ("wheel_delay_20ms", {"delay_s": (0.020, 0.020)}),
    ("wheel_delay_30ms", {"delay_s": (0.030, 0.030)}),
    ("wheel_delay_40ms", {"delay_s": (0.040, 0.040)}),
    ("obs_delay_10ms", {"obs_delay": 2}),
    ("obs_delay_20ms", {"obs_delay": 4}),
    ("gain_0.65x", {"gain": (0.65, 0.65)}),
    ("gain_1.35x", {"gain": (1.35, 1.35)}),
    ("gain_asym_0.75_1.15", {"gain": (0.75, 1.15)}),
    ("tau_fast_20ms", {"slow_tau_s": (0.020, 0.020), "fast_tau_s": (0.003, 0.003)}),
    ("tau_slow_450ms", {"slow_tau_s": (0.450, 0.450)}),
    ("stiction_0.15Nm", {"stiction_nm": (0.15, 0.15), "coulomb_nm": (0.12, 0.12)}),
    ("stiction_0.25Nm", {"stiction_nm": (0.25, 0.25), "coulomb_nm": (0.20, 0.20)}),
    ("stiction_0.35Nm", {"stiction_nm": (0.35, 0.35), "coulomb_nm": (0.28, 0.28)}),
    ("imu_pitch_bias_2deg", {"imu_pitch_deg": 2.0}),
    ("com_x_+2.5cm_mass+15%", {"com_x_m": 0.025, "base_mass_scale": 1.15}),
    ("com_x_-2.5cm_mass-15%", {"com_x_m": -0.025, "base_mass_scale": 0.85}),
    ("low_mu_0.45", {"mu": 0.45}),
]

N_SWEEP = len(SWEEP_1D_SPECS) * len(CMDS_4)  # 72
N_REAL = 64
N_OOD = 32
N_TOTAL = N_SWEEP + N_REAL + N_OOD  # 168


def build_stress_manifest(seed: int) -> dict[str, np.ndarray]:
    """Deterministically build per-env hardware parameters for all 168 envs."""
    rng = np.random.default_rng(seed)
    nom = PhaliorActuatorParams()

    cmds = np.zeros((N_TOTAL, 3), dtype=np.float32)
    gain = np.tile(np.array(nom.wheel_gain, dtype=np.float32), (N_TOTAL, 1))
    fast_frac = np.tile(np.array(nom.wheel_fast_fraction, dtype=np.float32), (N_TOTAL, 1))
    fast_tau = np.tile(np.array(nom.wheel_fast_tau_s, dtype=np.float32), (N_TOTAL, 1))
    slow_tau = np.tile(np.array(nom.wheel_slow_tau_s, dtype=np.float32), (N_TOTAL, 1))
    delay_s = np.tile(np.array(nom.wheel_delay_s, dtype=np.float32), (N_TOTAL, 1))
    stiction = np.zeros((N_TOTAL, 2), dtype=np.float32)
    coulomb = np.zeros((N_TOTAL, 2), dtype=np.float32)
    viscous = np.zeros((N_TOTAL, 2), dtype=np.float32)
    bias = np.zeros((N_TOTAL, 2), dtype=np.float32)

    sh_gain = np.full((N_TOTAL, 2), nom.shoulder_servo_gain, dtype=np.float32)
    sh_speed = np.full((N_TOTAL, 2), nom.shoulder_servo_speed_rad_s, dtype=np.float32)
    sh_delay = np.full((N_TOTAL, 2), nom.shoulder_servo_delay_s, dtype=np.float32)

    obs_delay = np.zeros(N_TOTAL, dtype=np.int64)
    imu_pitch = np.zeros(N_TOTAL, dtype=np.float32)
    imu_roll = np.zeros(N_TOTAL, dtype=np.float32)

    base_mass_scale = np.ones(N_TOTAL, dtype=np.float32)
    wheel_mass_scale = np.ones(N_TOTAL, dtype=np.float32)
    com_xyz = np.zeros((N_TOTAL, 3), dtype=np.float32)
    mu = np.ones(N_TOTAL, dtype=np.float32)
    push_xy = np.zeros((N_TOTAL, 2), dtype=np.float32)

    # Part 1: 1D sweeps
    for ci, (_, spec) in enumerate(SWEEP_1D_SPECS):
        s = slice(ci * 4, (ci + 1) * 4)
        cmds[s] = np.array(CMDS_4, dtype=np.float32)
        if "delay_s" in spec:
            delay_s[s] = spec["delay_s"]
        if "obs_delay" in spec:
            obs_delay[s] = spec["obs_delay"]
        if "gain" in spec:
            gain[s] = spec["gain"]
        if "slow_tau_s" in spec:
            slow_tau[s] = spec["slow_tau_s"]
        if "fast_tau_s" in spec:
            fast_tau[s] = spec["fast_tau_s"]
        if "stiction_nm" in spec:
            stiction[s] = spec["stiction_nm"]
        if "coulomb_nm" in spec:
            coulomb[s] = spec["coulomb_nm"]
        if "imu_pitch_deg" in spec:
            imu_pitch[s] = math.radians(spec["imu_pitch_deg"])
        if "com_x_m" in spec:
            com_xyz[s, 0] = spec["com_x_m"]
        if "base_mass_scale" in spec:
            base_mass_scale[s] = spec["base_mass_scale"]
        if "mu" in spec:
            mu[s] = spec["mu"]

    # Part 2: Realistic combined Sim2Real suite (64 envs)
    s2 = slice(N_SWEEP, N_SWEEP + N_REAL)
    cmds[s2] = np.array([CMDS_4[i % 4] for i in range(N_REAL)], dtype=np.float32)
    g2 = rng.uniform(0.70, 1.30, size=(N_REAL, 1)) * rng.uniform(0.92, 1.08, size=(N_REAL, 2))
    gain[s2] = g2
    fast_frac[s2] = rng.uniform(0.25, 0.85, size=(N_REAL, 2))
    fast_tau[s2] = rng.uniform(0.002, 0.030, size=(N_REAL, 2))
    slow_tau[s2] = rng.uniform(0.020, 0.400, size=(N_REAL, 2))
    d2 = rng.uniform(0.0, 0.028, size=(N_REAL, 1)) + rng.uniform(-0.005, 0.007, size=(N_REAL, 2))
    delay_s[s2] = np.clip(d2, 0.0, 0.035)
    st2 = rng.uniform(0.0, 0.25, size=(N_REAL, 1)) * rng.uniform(0.85, 1.15, size=(N_REAL, 2))
    stiction[s2] = st2
    coulomb[s2] = st2 * rng.uniform(0.70, 1.00, size=(N_REAL, 2))
    viscous[s2] = rng.uniform(0.0, 0.020, size=(N_REAL, 2))
    bias[s2] = rng.uniform(-0.04, 0.04, size=(N_REAL, 2))
    sh_gain[s2] = rng.uniform(0.85, 2.20, size=(N_REAL, 2))
    sh_speed[s2] = rng.uniform(0.25, 0.70, size=(N_REAL, 2))
    sh_delay[s2] = rng.uniform(0.0, 0.040, size=(N_REAL, 2))
    obs_delay[s2] = rng.integers(0, 4, size=N_REAL)
    imu_pitch[s2] = np.radians(rng.uniform(-2.0, 2.0, size=N_REAL))
    imu_roll[s2] = np.radians(rng.uniform(-1.0, 1.0, size=N_REAL))
    base_mass_scale[s2] = rng.uniform(0.75, 1.25, size=N_REAL)
    wheel_mass_scale[s2] = rng.uniform(0.85, 1.25, size=N_REAL)
    com_xyz[s2, 0] = rng.uniform(-0.025, 0.025, size=N_REAL)
    com_xyz[s2, 1] = rng.uniform(-0.015, 0.015, size=N_REAL)
    com_xyz[s2, 2] = rng.uniform(-0.050, 0.050, size=N_REAL)
    mu[s2] = rng.uniform(0.45, 1.40, size=N_REAL)
    push_xy[s2] = rng.uniform(-0.15, 0.15, size=(N_REAL, 2))

    # Part 3: Hard OOD suite (32 envs, beyond training DR)
    s3 = slice(N_SWEEP + N_REAL, N_TOTAL)
    cmds[s3] = np.array([CMDS_4[i % 4] for i in range(N_OOD)], dtype=np.float32)
    g3 = rng.choice([0.62, 1.38], size=(N_OOD, 1)) * rng.uniform(0.90, 1.10, size=(N_OOD, 2))
    gain[s3] = g3
    fast_frac[s3] = rng.uniform(0.15, 0.90, size=(N_OOD, 2))
    fast_tau[s3] = rng.uniform(0.002, 0.035, size=(N_OOD, 2))
    slow_tau[s3] = rng.uniform(0.015, 0.500, size=(N_OOD, 2))
    delay_s[s3] = rng.uniform(0.024, 0.042, size=(N_OOD, 2))
    st3 = rng.uniform(0.18, 0.32, size=(N_OOD, 2))
    stiction[s3] = st3
    coulomb[s3] = st3 * rng.uniform(0.75, 0.95, size=(N_OOD, 2))
    viscous[s3] = rng.uniform(0.01, 0.03, size=(N_OOD, 2))
    bias[s3] = rng.uniform(-0.06, 0.06, size=(N_OOD, 2))
    sh_gain[s3] = rng.uniform(0.70, 2.50, size=(N_OOD, 2))
    sh_speed[s3] = rng.uniform(0.20, 0.80, size=(N_OOD, 2))
    sh_delay[s3] = rng.uniform(0.020, 0.045, size=(N_OOD, 2))
    obs_delay[s3] = rng.integers(2, 5, size=N_OOD)
    imu_pitch[s3] = np.radians(rng.uniform(-2.8, 2.8, size=N_OOD))
    imu_roll[s3] = np.radians(rng.uniform(-1.5, 1.5, size=N_OOD))
    base_mass_scale[s3] = rng.uniform(0.70, 1.30, size=N_OOD)
    wheel_mass_scale[s3] = rng.uniform(0.80, 1.30, size=N_OOD)
    com_xyz[s3, 0] = rng.uniform(-0.032, 0.032, size=N_OOD)
    com_xyz[s3, 1] = rng.uniform(-0.020, 0.020, size=N_OOD)
    com_xyz[s3, 2] = rng.uniform(-0.060, 0.060, size=N_OOD)
    mu[s3] = rng.uniform(0.35, 1.40, size=N_OOD)
    push_xy[s3] = rng.uniform(-0.20, 0.20, size=(N_OOD, 2))

    return {
        "cmds": cmds, "gain": gain, "fast_frac": fast_frac, "fast_tau": fast_tau, "slow_tau": slow_tau,
        "delay_s": delay_s, "stiction": stiction, "coulomb": coulomb, "viscous": viscous, "bias": bias,
        "sh_gain": sh_gain, "sh_speed": sh_speed, "sh_delay": sh_delay, "obs_delay": obs_delay,
        "imu_pitch": imu_pitch, "imu_roll": imu_roll, "base_mass_scale": base_mass_scale,
        "wheel_mass_scale": wheel_mass_scale, "com_xyz": com_xyz, "mu": mu, "push_xy": push_xy,
    }


def apply_static_urdf_overrides(env: PhaliorDirectEnv, m: dict[str, np.ndarray]) -> None:
    """Apply deterministic URDF mass, COM, and friction overrides once at startup."""
    robot = env.scene["robot"]
    dev = robot.device
    rows = torch.arange(env.num_envs, dtype=torch.long, device=dev)

    (base_id,), _ = robot.find_bodies("base_link")
    wheel_ids, _ = robot.find_bodies(["left_wheel", "right_wheel"], preserve_order=True)

    # Base mass + inertia scaling
    bm_scale = torch.as_tensor(m["base_mass_scale"], dtype=torch.float32, device=dev)
    m0 = robot.data.body_mass.torch[rows, base_id]
    i0 = robot.data.body_inertia.torch[rows, base_id]
    robot.set_masses_index(masses=(m0 * bm_scale).unsqueeze(1), body_ids=[base_id], env_ids=rows)
    robot.set_inertias_index(inertias=(i0 * bm_scale[:, None]).unsqueeze(1), body_ids=[base_id], env_ids=rows)

    # Wheel mass + inertia scaling
    wm_scale = torch.as_tensor(m["wheel_mass_scale"], dtype=torch.float32, device=dev)[:, None]
    w_idx = (rows[:, None], wheel_ids)
    wm0 = robot.data.body_mass.torch[w_idx]
    wi0 = robot.data.body_inertia.torch[w_idx]
    robot.set_masses_index(masses=wm0 * wm_scale, body_ids=wheel_ids, env_ids=rows)
    robot.set_inertias_index(inertias=wi0 * wm_scale[..., None], body_ids=wheel_ids, env_ids=rows)

    # Whole-body COM shift encoded onto base_link
    masses = robot.data.body_mass.torch[rows]
    total_over_base = masses.sum(dim=1) / masses[:, base_id]
    com_off = torch.as_tensor(m["com_xyz"], dtype=torch.float32, device=dev)
    base_pose = robot.data.body_com_pose_b.torch[rows, base_id].unsqueeze(1).clone()
    base_pose[:, 0, :3] += com_off * total_over_base[:, None]
    robot.set_coms_index(coms=base_pose, body_ids=[base_id], env_ids=rows)

    # Friction buckets
    mu_cpu = torch.as_tensor(m["mu"], dtype=torch.float32, device="cpu")
    rows_cpu = torch.arange(env.num_envs, dtype=torch.long, device="cpu")
    pcfg = env.sim.cfg.physics
    if isinstance(pcfg, NewtonCfg) and isinstance(pcfg.solver_cfg, MJWarpSolverCfg):
        _set_newton(env, rows_cpu, mu_cpu)
    elif isinstance(pcfg, (OvPhysxCfg, PhysxCfg)):
        _set_physx(robot.root_view, rows_cpu, mu_cpu, ov=isinstance(pcfg, OvPhysxCfg))


def apply_episode_overrides(env: PhaliorDirectEnv, m: dict[str, np.ndarray]) -> None:
    """Apply deterministic actuator, obs-delay, IMU bias, and command overrides."""
    env.wheel_actuator.set_override(
        gain=m["gain"],
        fast_fraction=m["fast_frac"],
        fast_tau_s=m["fast_tau"],
        slow_tau_s=m["slow_tau"],
        delay_s=m["delay_s"],
        stiction_nm=m["stiction"],
        coulomb_nm=m["coulomb"],
        viscous_nm_s=m["viscous"],
        torque_bias_nm=m["bias"],
    )
    env.shoulder_servo.set_override(
        servo_gain=m["sh_gain"],
        speed_limit=m["sh_speed"],
        delay_s=m["sh_delay"],
    )
    env.set_obs_mismatch_override(
        obs_delay_steps=m["obs_delay"],
        imu_pitch_bias_rad=m["imu_pitch"],
        imu_roll_bias_rad=m["imu_roll"],
    )
    env.commands.copy_(torch.as_tensor(m["cmds"], dtype=torch.float32, device=env.device))


def eval_one_policy(env: PhaliorDirectEnv, ckpt_path: Path, m: dict[str, np.ndarray], duration_s: float) -> dict:
    actor = load_phalior_actor(ckpt_path, device=env.device)
    obs, _ = env.reset()
    apply_episode_overrides(env, m)
    # Refresh initial observation so commands & IMU bias take effect at t=0
    obs = env._get_observations()

    steps = round(duration_s / env.step_dt)
    push_step = round(3.0 / env.step_dt)
    push_xy = torch.as_tensor(m["push_xy"], dtype=torch.float32, device=env.device)
    push_mask = torch.norm(push_xy, dim=1) > 1e-6
    push_ids = push_mask.nonzero().flatten()

    alive = torch.ones(N_TOTAL, dtype=torch.bool, device=env.device)
    surv_steps = torch.zeros(N_TOTAL, dtype=torch.long, device=env.device)
    vx_err_sq = torch.zeros(N_TOTAL, dtype=torch.float32, device=env.device)
    wz_err_sq = torch.zeros(N_TOTAL, dtype=torch.float32, device=env.device)
    pitch_sq = torch.zeros(N_TOTAL, dtype=torch.float32, device=env.device)
    act_diff_sq = torch.zeros(N_TOTAL, dtype=torch.float32, device=env.device)
    prev_act = torch.zeros((N_TOTAL, 4), dtype=torch.float32, device=env.device)

    with torch.no_grad():
        for step in range(1, steps + 1):
            act = actor(obs["policy"])
            obs, _, term, trunc, _ = env.step(act)
            if step == push_step and len(push_ids) > 0:
                vel = env.robot.data.root_vel_w.torch[push_ids].clone()
                vel[:, :2] += push_xy[push_ids]
                env.robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=push_ids)

            step_alive = alive & (~term) & (~trunc)
            f = step_alive.float()
            vx = env.get_heading_lin_vel()
            wz = env.robot.data.root_ang_vel_b.torch[:, 2]
            pitch_deg = env.get_continuous_body_pitch().rad2deg()
            vx_err_sq += ((vx - env.commands[:, 0]) ** 2) * f
            wz_err_sq += ((wz - env.commands[:, 1]) ** 2) * f
            pitch_sq += (pitch_deg ** 2) * f
            if step > 1:
                act_diff_sq += torch.mean((env.command_actions - prev_act) ** 2, dim=1) * f
            prev_act.copy_(env.command_actions)
            surv_steps += step_alive.long()
            alive = step_alive

    surv_np = alive.cpu().numpy()
    steps_np = surv_steps.cpu().numpy()
    denom = np.maximum(steps_np, 1)
    vx_rmse = np.sqrt(vx_err_sq.cpu().numpy() / denom)
    wz_rmse = np.sqrt(wz_err_sq.cpu().numpy() / denom)
    pitch_rms = np.sqrt(pitch_sq.cpu().numpy() / denom)
    act_jitter = np.sqrt(act_diff_sq.cpu().numpy() / np.maximum(steps_np - 1, 1))

    def summarize(sl: slice) -> dict:
        sv = surv_np[sl]
        st = steps_np[sl]
        ok = sv
        return {
            "survived": int(sv.sum()),
            "total": int(len(sv)),
            "survival_pct": round(100.0 * float(sv.mean()), 1),
            "mean_surv_s": round(float(st.mean()) * env.step_dt, 2),
            "vx_rmse_all": round(float(vx_rmse[sl].mean()), 4),
            "vx_rmse_surv": round(float(vx_rmse[sl][ok].mean()), 4) if ok.any() else None,
            "pitch_rms_surv_deg": round(float(pitch_rms[sl][ok].mean()), 2) if ok.any() else None,
            "act_jitter_surv": round(float(act_jitter[sl][ok].mean()), 4) if ok.any() else None,
        }

    sweeps = {}
    for ci, (label, _) in enumerate(SWEEP_1D_SPECS):
        sweeps[label] = summarize(slice(ci * 4, (ci + 1) * 4))

    return {
        "checkpoint": str(ckpt_path),
        "sweeps_1d": sweeps,
        "sweep_1d_total": summarize(slice(0, N_SWEEP)),
        "realistic_64": summarize(slice(N_SWEEP, N_SWEEP + N_REAL)),
        "hard_ood_32": summarize(slice(N_SWEEP + N_REAL, N_TOTAL)),
    }


def main() -> None:
    parsed_ckpts: list[tuple[str, Path]] = []
    for item in args.ckpts:
        if "=" not in item:
            raise ValueError(f"Expected name=path for --ckpts, got {item!r}")
        name, path_s = item.split("=", 1)
        parsed_ckpts.append((name, Path(path_s).resolve(strict=True)))

    manifest = build_stress_manifest(args.seed)
    cfg = PhaliorDirectEnvCfg()
    cfg.seed = args.seed
    cfg.scene.num_envs = N_TOTAL
    cfg.sim.device = args.device
    cfg.sim.physics = make_physics_cfg(args.backend)
    cfg.actuator_max_delay_s = 0.050
    cfg.obs_max_delay_steps = 5
    cfg.add_obs_noise = False
    cfg.resample_commands = False

    results: dict[str, dict] = {}
    with launch_simulation(cfg.sim, args):
        env = PhaliorDirectEnv(cfg)
        try:
            apply_static_urdf_overrides(env, manifest)
            for name, ckpt_path in parsed_ckpts:
                results[name] = eval_one_policy(env, ckpt_path, manifest, args.duration)
        finally:
            env.close()

    # Print crisp comparison table
    names = list(results.keys())
    print("\n=== SUMMARY (6.0s rollout) ===")
    header = f"{'Suite':<26}" + "".join(f" | {n:<24}" for n in names)
    print(header)
    print("-" * len(header))
    for key in ["sweep_1d_total", "realistic_64", "hard_ood_32"]:
        row = f"{key:<26}"
        for n in names:
            r = results[n][key]
            cell = f"{r['survived']}/{r['total']} ({r['survival_pct']:5.1f}%) {r['mean_surv_s']:4.2f}s"
            row += f" | {cell:<24}"
        print(row)

    print("\n=== 1D MISMATCH SWEEPS (4 cmds each) ===")
    print(header)
    print("-" * len(header))
    for label, _ in SWEEP_1D_SPECS:
        row = f"{label:<26}"
        for n in names:
            r = results[n]["sweeps_1d"][label]
            pr = f"{r['pitch_rms_surv_deg']}°" if r["pitch_rms_surv_deg"] is not None else "FAIL"
            cell = f"{r['survived']}/4 {r['mean_surv_s']:4.2f}s p={pr}"
            row += f" | {cell:<24}"
        print(row)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved report -> {args.out}")


if __name__ == "__main__":
    main()
