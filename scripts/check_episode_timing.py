"""Exercise the 4 s push, 10 s command change and an autoreset in one physics step."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
tmp = ROOT / ".cache" / "tmp"
tmp.mkdir(parents=True, exist_ok=True)
os.environ["TMP"] = os.environ["TEMP"] = str(tmp)
sys.path.insert(0, str(ROOT))

import torch
from isaaclab.app import add_launcher_args, launch_simulation

from phalior_sim import ISAACLAB_BACKENDS
from phalior_sim.phalior_env import PhaliorDirectEnv
from phalior_sim.phalior_env_cfg import PhaliorTrainEnvCfg, make_physics_cfg


class TimingProbe(PhaliorDirectEnv):
    def _get_rewards(self):
        self.reward_commands = self.commands.clone()
        return super()._get_rewards()

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self.before_push = self.robot.data.root_vel_w.torch.clone()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=ISAACLAB_BACKENDS, default="newton_mjwarp")
    add_launcher_args(parser)
    args = parser.parse_args()
    cfg = PhaliorTrainEnvCfg()
    cfg.scene.num_envs = 3
    cfg.seed = 49
    cfg.sim.device = args.device
    cfg.sim.physics = make_physics_cfg(args.backend)
    with launch_simulation(cfg.sim, args):
        env = TimingProbe(cfg)
        try:
            env.reset()
            env.episode_length_buf[:] = torch.tensor([1999, 799, 37], device=env.device)
            env.commands[:] = 0.9  # outside every valid command range
            robot = env.robot
            pose = robot.data.root_pose_w.torch[2:].clone()
            pose[:, 2] = 0.23  # force env 2 to reset on this step
            ids = torch.arange(3, device=env.device)
            robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids[2:])
            velocity = robot.data.root_vel_w.torch.clone()
            velocity[:, 0] = 0.8  # distinguish overwrite from additive push on env 1
            robot.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
            obs, _, died, _, _ = env.step(torch.zeros((3, 4), device=env.device))
            assert died.tolist() == [False, False, True]
            assert env.episode_length_buf.tolist() == [2000, 800, 0]
            assert env.reward_commands[0].abs().max() <= 0.5
            torch.testing.assert_close(env.reward_commands[1:], torch.full_like(env.reward_commands[1:], 0.9))
            torch.testing.assert_close(obs["policy"][0, 6:9], env.reward_commands[0] * env.commands_scale)
            # Querying observations repeatedly at step 2000 must preserve all commands and modes.
            commands, modes = env.commands.clone(), env.command_modes.clone()
            for _ in range(3):
                env._get_observations()
                torch.testing.assert_close(env.commands, commands)
                torch.testing.assert_close(env.command_modes, modes)
            after = robot.data.root_vel_w.torch
            assert env.before_push[1, 0] > 0.5
            assert torch.all(after[1:, :2].abs() <= 0.200001)
            assert torch.all((after[1:, :2] - env.before_push[1:, :2]).abs().amax(1) > 1e-6)
            torch.testing.assert_close(after[0], env.before_push[0])
            torch.testing.assert_close(after[:, 2:], env.before_push[:, 2:])
            print(f"PASS {args.backend} ages [2000,800,0], reward command {commands[0].tolist()}, "
                  f"pushed world XY {after[1:, :2].tolist()}")
        finally:
            env.close()


if __name__ == "__main__":
    main()
