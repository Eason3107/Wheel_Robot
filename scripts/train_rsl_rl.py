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
parser.add_argument(
    "--robust_dr",
    action="store_true",
    help="Enable drop-in wide actuator + URDF + obs-delay DR (21->4 interface unchanged)",
)
parser.add_argument(
    "--real_fast_dr",
    action="store_true",
    help="Enable real-calibrated fast wheel torque + 100ms CAN velocity LPF + locked-shoulder mix DR",
)
parser.add_argument(
    "--b1_low_bw",
    action="store_true",
    help="Plan A: low-bandwidth B1 stand/slow policy (100%% locked shoulders, 0-40ms delay, gain 0.6-2.0x, mass 0.6-1.2x)",
)
parser.add_argument(
    "--b1p5_loco",
    action="store_true",
    help="B1.5 real-calibrated locked-shoulder locomotion (vx±0.35, wz±0.50, stic<=0.22, pitch/roll bias, symmetry ON)",
)
parser.add_argument(
    "--symmetry",
    action="store_true",
    default=None,
    help="Enable X-Z mirror symmetry augmentation + mirror loss (default ON for --b1p5_loco, OFF otherwise)",
)
parser.add_argument(
    "--no_symmetry",
    action="store_true",
    help="Explicitly disable symmetry augmentation (overrides --b1p5_loco default)",
)
parser.add_argument(
    "--mirror_loss_coeff",
    type=float,
    default=0.2,
    help="Weight for PPO mirror symmetry loss when symmetry is enabled (default 0.2)",
)
parser.add_argument(
    "--stand_still_scale",
    type=float,
    default=None,
    help="Optional stand_still reward scale override (keeps env_cfg default if omitted)",
)
parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint path to resume training from")
parser.add_argument(
    "--init_weights",
    type=Path,
    default=None,
    help="Warm-start actor/critic weights from a checkpoint with fresh optimizer & exploration std",
)
parser.add_argument("--init_std", type=float, default=0.22, help="Initial action std when using --init_weights")
add_launcher_args(parser)
args_cli = parser.parse_args()

from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

from phalior_sim.phalior_env import PhaliorDirectEnv
from phalior_sim.phalior_env_cfg import (
    PhaliorB1LowBwTrainEnvCfg,
    PhaliorB1p5LockedLocoTrainEnvCfg,
    PhaliorRealFastTrainEnvCfg,
    PhaliorRobustTrainEnvCfg,
    PhaliorTrainEnvCfg,
    make_physics_cfg,
)
from phalior_sim.rsl_rl_cfg import PhaliorPPORunnerCfg, enable_phalior_symmetry


def main() -> None:
    if args_cli.b1p5_loco:
        env_cfg = PhaliorB1p5LockedLocoTrainEnvCfg()
    elif args_cli.b1_low_bw:
        env_cfg = PhaliorB1LowBwTrainEnvCfg()
    elif args_cli.real_fast_dr:
        env_cfg = PhaliorRealFastTrainEnvCfg()
    elif args_cli.robust_dr:
        env_cfg = PhaliorRobustTrainEnvCfg()
    else:
        env_cfg = PhaliorTrainEnvCfg()
    env_cfg.seed = args_cli.seed
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.sim.physics = make_physics_cfg(args_cli.backend)
    if args_cli.stand_still_scale is not None:
        env_cfg.rewards.stand_still = float(args_cli.stand_still_scale)
    if args_cli.no_dr:
        env_cfg.events = None

    use_sym = (bool(args_cli.symmetry) or args_cli.b1p5_loco) and not args_cli.no_symmetry

    agent_cfg = PhaliorPPORunnerCfg()
    agent_cfg.seed = args_cli.seed
    agent_cfg.device = args_cli.device
    agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.save_interval = args_cli.save_interval
    agent_cfg.run_name = args_cli.run_name or f"{args_cli.backend}_s{args_cli.seed}"
    if use_sym:
        enable_phalior_symmetry(
            agent_cfg,
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=float(args_cli.mirror_loss_coeff),
        )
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
        elif args_cli.init_weights is not None:
            import torch

            runner.load(
                str(args_cli.init_weights),
                load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False, "rnd": False},
            )
            raw_actor = getattr(runner.alg, "_raw_actor", runner.alg.actor)
            if hasattr(raw_actor, "distribution") and hasattr(raw_actor.distribution, "std_param"):
                with torch.no_grad():
                    raw_actor.distribution.std_param.fill_(float(args_cli.init_std))
            print(f"[TRAIN] Warm-started weights from {args_cli.init_weights} (std={args_cli.init_std})")
        print(
            f"[TRAIN] backend={args_cli.backend} | num_envs={args_cli.num_envs} | "
            f"max_iter={args_cli.max_iterations} | stand_still={env_cfg.rewards.stand_still} | "
            f"symmetry={use_sym} (coeff={args_cli.mirror_loss_coeff if use_sym else 0.0}) | log_dir={log_dir}"
        )
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
        env.close()


if __name__ == "__main__":
    main()
