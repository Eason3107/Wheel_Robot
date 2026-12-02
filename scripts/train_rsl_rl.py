"""Train Phalior v2 in Isaac Lab 3.0 with RSL-RL PPO.

Usage (from D:\\IsaacLab):
  # Smoke test (2 iterations, 64 envs)
  uv run --no-sync python D:\\__Wheel\\Code\\sim\\scripts\\train_rsl_rl.py --num_envs 64 --max_iterations 2 --viz none

  # Full training (Phase 3)
  uv run --no-sync python D:\\__Wheel\\Code\\sim\\scripts\\train_rsl_rl.py --num_envs 4096 --max_iterations 15000 --seed 42 --viz none
"""

from __future__ import annotations

import argparse
import datetime as dt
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
from phalior_sim import ISAACLAB_BACKENDS

parser = argparse.ArgumentParser(description="Train Phalior v2 with RSL-RL PPO in Isaac Lab 3.0.")
parser.add_argument("--backend", default="newton_mjwarp", choices=ISAACLAB_BACKENDS)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--max_iterations", type=int, default=15000)
parser.add_argument("--save_interval", type=int, default=500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--run_name", type=str, default="")
parser.add_argument("--log_root", type=Path, default=SIM_ROOT / "logs" / "rsl_rl")
parser.add_argument("--no_dr", action="store_true", help="Disable domain randomization for ablations")
parser.add_argument("--stand_still_scale", type=float, default=0.0, help="Optional stand_still reward scale")
parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint path to resume training from")
add_launcher_args(parser)
args_cli = parser.parse_args()

from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

from phalior_sim.phalior_env import PhaliorDirectEnv
from phalior_sim.phalior_env_cfg import PhaliorTrainEnvCfg, make_physics_cfg
from phalior_sim.rsl_rl_cfg import PhaliorPPORunnerCfg


def main() -> None:
    env_cfg = PhaliorTrainEnvCfg()
    env_cfg.seed = args_cli.seed
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.sim.physics = make_physics_cfg(args_cli.backend)
    env_cfg.rewards.stand_still = float(args_cli.stand_still_scale)
    if args_cli.no_dr:
        env_cfg.events = None

    agent_cfg = PhaliorPPORunnerCfg()
    agent_cfg.seed = args_cli.seed
    agent_cfg.device = args_cli.device
    agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.save_interval = args_cli.save_interval
    agent_cfg.run_name = args_cli.run_name or f"{args_cli.backend}_s{args_cli.seed}"
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = args_cli.log_root / agent_cfg.experiment_name / f"{stamp}_{agent_cfg.run_name}"
    log_dir.mkdir(parents=True, exist_ok=True)

    with launch_simulation(env_cfg.sim, args_cli):
        env = PhaliorDirectEnv(env_cfg)
        # Keep clip_actions=None so PhaliorDirectEnv receives unclipped raw_actions for action_out_of_bound penalty
        # and applies its own [-clip_actions, +clip_actions] clamping internally.
        wrapped_env = RslRlVecEnvWrapper(env, clip_actions=None)
        runner = create_rsl_rl_runner(wrapped_env, agent_cfg, log_dir=str(log_dir))
        if args_cli.resume is not None:
            runner.load(str(args_cli.resume))
            print(f"[TRAIN] Resumed from {args_cli.resume}")
        print(
            f"[TRAIN] backend={args_cli.backend} | num_envs={args_cli.num_envs} | "
            f"max_iter={args_cli.max_iterations} | stand_still={args_cli.stand_still_scale} | log_dir={log_dir}"
        )
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
        env.close()


if __name__ == "__main__":
    main()
