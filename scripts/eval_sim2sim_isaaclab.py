"""Isaac Lab 3.0 Sim2Sim evaluator for Phalior v2 (newton_mjwarp / ovphysx).

Usage (from D:\\IsaacLab):
  uv run --no-sync python D:\\__Wheel\\Code\\sim\\scripts\\eval_sim2sim_isaaclab.py --backend newton_mjwarp --viz none
  uv run --no-sync python D:\\__Wheel\\Code\\sim\\scripts\\eval_sim2sim_isaaclab.py --backend ovphysx --viz none
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[1]
TMP_DIR = SIM_ROOT / ".cache" / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Evaluate Phalior v2 checkpoint in Isaac Lab 3.0.")
parser.add_argument("--backend", type=str, default="newton_mjwarp", choices=("newton_mjwarp", "ovphysx"))
parser.add_argument("--ckpt", type=Path, default=SIM_ROOT / "checkpoints" / "model_11500.pt")
parser.add_argument("--duration", type=float, default=6.0)
parser.add_argument("--lock-shoulders", action="store_true")
parser.add_argument("--out", type=Path, default=None)
add_launcher_args(parser)
args_cli = parser.parse_args()

import numpy as np
import torch

from phalior_sim.phalior_env import PhaliorDirectEnv
from phalior_sim.phalior_env_cfg import PhaliorDirectEnvCfg, make_physics_cfg
from phalior_sim.policy import load_phalior_actor

SCENARIOS = (
    ("stand", 0.0, 0.0),
    ("fwd_0.3", 0.3, 0.0),
    ("rev_0.3", -0.3, 0.0),
    ("yaw_0.4", 0.0, 0.4),
)


def main() -> None:
    cfg = PhaliorDirectEnvCfg()
    cfg.scene.num_envs = len(SCENARIOS)
    cfg.sim.device = args_cli.device
    cfg.sim.physics = make_physics_cfg(args_cli.backend)
    cfg.lock_shoulder_targets = args_cli.lock_shoulders

    with launch_simulation(cfg.sim, args_cli):
        env = PhaliorDirectEnv(cfg)
        actor = load_phalior_actor(args_cli.ckpt, device=env.device)

        obs_dict, _ = env.reset()
        for i, (_, vx, wz) in enumerate(SCENARIOS):
            env.commands[i, 0] = vx
            env.commands[i, 1] = wz
            env.commands[i, 2] = 0.0
        # Refresh observations with scenario commands before step 0
        obs_dict = env._get_observations()
        obs = obs_dict["policy"]

        total_steps = int(round(args_cli.duration / env.step_dt))
        warmup_steps = int(round(1.0 / env.step_dt))
        n = len(SCENARIOS)

        survived = [0] * n
        terminated_flag = [False] * n
        vx_hist = [[] for _ in range(n)]
        wz_hist = [[] for _ in range(n)]
        pitch_hist = [[] for _ in range(n)]
        z_hist = [[] for _ in range(n)]
        asym_hist = [[] for _ in range(n)]

        with torch.no_grad():
            for step in range(total_steps):
                raw_actions = actor(obs)
                obs_dict, _, term, trunc, _ = env.step(raw_actions)
                obs = obs_dict["policy"]

                # Re-assert scenario commands in case an env reset occurred
                for i, (_, vx, wz) in enumerate(SCENARIOS):
                    env.commands[i, 0] = vx
                    env.commands[i, 1] = wz
                    env.commands[i, 2] = 0.0

                heading_vx = env.get_heading_lin_vel().cpu().numpy()
                yaw_rate = env.robot.data.root_ang_vel_b.torch[:, 2].cpu().numpy()
                pitch = env.get_continuous_body_pitch().cpu().numpy()
                base_z = env.robot.data.root_pos_w.torch[:, 2].cpu().numpy()
                q_pol = env.robot.data.joint_pos.torch[:, env._policy_to_sim_idx].cpu().numpy()
                term_np = term.cpu().numpy()

                for i in range(n):
                    if terminated_flag[i]:
                        continue
                    survived[i] = step + 1
                    if bool(term_np[i]):
                        terminated_flag[i] = True
                        continue
                    if step >= warmup_steps:
                        vx_hist[i].append(float(heading_vx[i]))
                        wz_hist[i].append(float(yaw_rate[i]))
                        pitch_hist[i].append(float(pitch[i]))
                        z_hist[i].append(float(base_z[i]))
                        asym_hist[i].append(abs(float(q_pol[i, 0] - q_pol[i, 2])))

        results = []
        for i, (name, cmd_vx, cmd_wz) in enumerate(SCENARIOS):
            arr = lambda xs: np.asarray(xs, dtype=np.float64) if xs else np.array([float("nan")])
            vx_a, wz_a, pitch_a, z_a, asym_a = (
                arr(vx_hist[i]), arr(wz_hist[i]), arr(pitch_hist[i]), arr(z_hist[i]), arr(asym_hist[i])
            )
            results.append({
                "scenario": name,
                "cmd_vx": cmd_vx,
                "cmd_wz": cmd_wz,
                "survived_s": round(survived[i] * env.step_dt, 3),
                "terminated": terminated_flag[i],
                "vx_mean": round(float(np.mean(vx_a)), 4),
                "vx_rmse": round(float(np.sqrt(np.mean((vx_a - cmd_vx) ** 2))), 4),
                "wz_mean": round(float(np.mean(wz_a)), 4),
                "wz_rmse": round(float(np.sqrt(np.mean((wz_a - cmd_wz) ** 2))), 4),
                "pitch_rms_deg": round(float(np.degrees(np.sqrt(np.mean(pitch_a**2)))), 3),
                "z_mean": round(float(np.mean(z_a)), 4),
                "shoulder_asym_max_deg": round(float(np.degrees(np.max(asym_a))), 3),
            })

        payload = {
            "engine": f"isaaclab3_{args_cli.backend}",
            "checkpoint": str(args_cli.ckpt.name),
            "sim_joint_names": list(env.robot.joint_names),
            "results": results,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        if args_cli.out is not None:
            args_cli.out.parent.mkdir(parents=True, exist_ok=True)
            args_cli.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        env.close()


if __name__ == "__main__":
    main()
