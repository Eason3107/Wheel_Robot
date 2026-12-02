"""Interactive playback of a Phalior v2 policy in Isaac Lab 3.0.

Usage (from D:\\IsaacLab):
  # Browser-based Viser visualizer (recommended on Windows Optimus laptops)
  uv run --no-sync python D:\\__Wheel\\Code\\sim\\scripts\\play_policy.py --ckpt <path.pt> --backend newton_mjwarp --viz viser --vx 0.3 --wz 0.0
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[1]
TMP_DIR = SIM_ROOT / ".cache" / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from isaaclab.app import add_launcher_args, launch_simulation
from phalior_sim import ISAACLAB_BACKENDS

parser = argparse.ArgumentParser(description="Play a trained Phalior v2 policy in Isaac Lab 3.0.")
parser.add_argument("--backend", default="newton_mjwarp", choices=ISAACLAB_BACKENDS)
parser.add_argument("--ckpt", type=Path, default=SIM_ROOT / "checkpoints" / "model_11500.pt")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--vx", type=float, default=0.3, help="Forward velocity command (m/s)")
parser.add_argument("--wz", type=float, default=0.0, help="Yaw rate command (rad/s)")
parser.add_argument("--duration", type=float, default=20.0, help="Playback duration (s)")
parser.add_argument("--realtime", action="store_true", help="Pace loop to real time")
add_launcher_args(parser)
args_cli = parser.parse_args()

import torch

from phalior_sim.phalior_env import PhaliorDirectEnv
from phalior_sim.phalior_env_cfg import PhaliorDirectEnvCfg, make_physics_cfg
from phalior_sim.policy import load_phalior_actor


def main() -> None:
    cfg = PhaliorDirectEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.sim.physics = make_physics_cfg(args_cli.backend)
    cfg.fixed_command = (args_cli.vx, args_cli.wz, 0.0)

    with launch_simulation(cfg.sim, args_cli):
        env = PhaliorDirectEnv(cfg)
        actor = load_phalior_actor(args_cli.ckpt, device=env.device)
        obs_dict, _ = env.reset()
        obs = obs_dict["policy"]
        total_steps = int(round(args_cli.duration / env.step_dt))
        print(f"[PLAY] ckpt={args_cli.ckpt.name} | backend={args_cli.backend} | cmd=(vx={args_cli.vx:+.2f}, wz={args_cli.wz:+.2f}) | steps={total_steps}")

        with torch.no_grad():
            for step in range(total_steps):
                t0 = time.perf_counter()
                actions = actor(obs)
                obs_dict, _, _, _, _ = env.step(actions)
                obs = obs_dict["policy"]
                if (step + 1) % 200 == 0:
                    vx = float(env.get_heading_lin_vel()[0])
                    wz = float(env.robot.data.root_ang_vel_b.torch[0, 2])
                    pitch = float(torch.rad2deg(env.get_continuous_body_pitch()[0]))
                    z = float(env.robot.data.root_pos_w.torch[0, 2])
                    print(f"  t={(step + 1) * env.step_dt:5.2f}s | vx={vx:+.3f} | wz={wz:+.3f} | pitch={pitch:+.2f} deg | z={z:.4f} m")
                if args_cli.realtime:
                    rem = env.step_dt - (time.perf_counter() - t0)
                    if rem > 0:
                        time.sleep(rem)
        env.close()


if __name__ == "__main__":
    main()
