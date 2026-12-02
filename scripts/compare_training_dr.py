"""Evaluate a frozen actor under the selected source tree's Newton training MDP.

Run each side in a fresh Isaac Lab process. --source-root contains phalior_sim and assets.
--out is a JSON file. The adjacent NPZ holds one row per policy step for each environment.
"""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / '.cache' / 'tmp'
TMP.mkdir(parents=True, exist_ok=True)
os.environ['TEMP'] = os.environ['TMP'] = str(TMP)
os.environ.setdefault('WARP_CACHE_PATH', str(ROOT / '.cache' / 'warp'))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-root', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--ckpt', type=Path, default=ROOT / 'logs/rsl_rl/phalior_v2_isaaclab3/2026-12-01_22-29-56_p3_base_s100/model_499.pt')
parser.add_argument('--seed', type=int, default=3107)
parser.add_argument('--num-envs', type=int, default=16)
parser.add_argument('--duration', type=float, default=14.0)
add_launcher_args(parser)
args = parser.parse_args()
source = args.source_root.resolve(strict=True)
sys.path.insert(0, str(source))

import numpy as np
import torch

from phalior_sim import phalior_env as task
from phalior_sim.phalior_asset_cfg import PHALIOR_USD_PATH
from phalior_sim.phalior_env_cfg import PhaliorTrainEnvCfg, make_physics_cfg
from phalior_sim.policy import load_phalior_actor

CKPT = args.ckpt.resolve(strict=True)


def evaluate(env):
    actor = load_phalior_actor(CKPT, device=env.device)
    n, dt = env.num_envs, env.step_dt
    steps = round(args.duration / dt)
    step = 0
    pushes, samples = [], []
    push_cfg = env.event_manager.get_term_cfg('push_robot')
    original_push = push_cfg.func
    original_sample = env._resample_commands

    def record_write(write, ids):
        before = env.robot.data.root_lin_vel_w.torch[ids, :2].clone()
        result = write()
        after = env.robot.data.root_lin_vel_w.torch[ids, :2]
        pushes.append(dict(step=step, ids=ids.tolist(), before_xy=before.tolist(), after_xy=after.tolist()))
        return result

    def trace_push(environment, env_ids, **kwargs):
        if push_cfg.mode == 'post_episode_step':
            # This term filters episode ages internally. Observe the actual indexed write,
            # so empty ticks cause no trace-related GPU read or host synchronization.
            writer = env.robot.write_root_velocity_to_sim_index

            def trace_velocity(root_velocity, env_ids):
                return record_write(lambda: writer(root_velocity=root_velocity, env_ids=env_ids), env_ids)

            env.robot.write_root_velocity_to_sim_index = trace_velocity
            try:
                return original_push(environment, env_ids, **kwargs)
            finally:
                env.robot.write_root_velocity_to_sim_index = writer

        ids = torch.arange(n, device=env.device) if env_ids is None else env_ids
        return record_write(lambda: original_push(environment, env_ids, **kwargs), ids)

    def trace_sample(ids):
        if len(ids) == 0:
            return original_sample(ids)
        before = env.commands[ids].clone()
        original_sample(ids)
        samples.append(dict(step=step, ids=ids.tolist(), before=before.tolist(), after=env.commands[ids].tolist()))

    push_cfg.func = trace_push
    env._resample_commands = trace_sample
    obs, _ = env.reset()
    startup = dict(body_names=list(env.robot.body_names), mass_kg=env.robot.data.body_mass.torch.tolist(),
                   com_xyz_m=env.robot.data.body_com_pose_b.torch[..., :3].tolist(),
                   root_velocity_w=env.robot.data.root_vel_w.torch.tolist())
    fields = ['cmd_vx', 'cmd_wz', 'heading_vx', 'body_wz', 'pitch_deg', 'terminated', 'truncated']
    trace = torch.empty((steps, n, len(fields)), device=env.device)
    with torch.no_grad():
        for step in range(1, steps + 1):
            row = trace[step - 1]
            # Commands used to generate this action. A draw at the end affects the next action.
            row[:, :2] = env.commands[:, :2]
            obs, _, term, trunc, _ = env.step(actor(obs['policy']))
            row[:, 2:] = torch.stack((env.get_heading_lin_vel(), env.robot.data.root_ang_vel_b.torch[:, 2],
                                      env.get_continuous_body_pitch().rad2deg(), term, trunc), dim=-1)

    data = trace.cpu().numpy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out.with_suffix('.npz'), fields=fields, trace=data)
    done = data[:, :, 5:].any(axis=2)
    valid = ~np.logical_or.accumulate(done, axis=0)  # discard terminal/reset state and subsequent episodes
    time = np.arange(1, steps + 1) * dt
    windows = {}
    for title, start, end in [('full', 0, args.duration), ('before_switch', 0, 10), ('after_switch', 10, args.duration)]:
        mask = valid & ((time > start) & (time <= end))[:, None]
        rows = data[mask].astype(float)
        windows[title] = dict(valid_steps=len(rows))
        if len(rows):
            if not np.isfinite(rows).all():
                raise ValueError(f'Non-finite first-episode state in {title}')
            rms = np.sqrt(np.mean(np.stack((rows[:, 2]-rows[:, 0], rows[:, 3]-rows[:, 1], rows[:, 4]), axis=1)**2, axis=0))
            windows[title].update(vx_rmse_m_s=rms[0], wz_rmse_rad_s=rms[1], pitch_rms_deg=rms[2])
    return dict(source=str(source), asset_usd=str(PHALIOR_USD_PATH.resolve(strict=True)), checkpoint=str(CKPT),
                backend='newton_mjwarp', actor='deterministic mean', seed=args.seed, num_envs=n, dt_s=dt,
                duration_s=steps*dt, active_events=env.event_manager.active_terms,
                noise=env.cfg.add_obs_noise, initial_velocity_range=env.cfg.init_root_vel_range,
                first_termination_step=[int(np.argmax(col)+1) if col.any() else None for col in done.T],
                full_survivors=int(valid[-1].sum()), sample_windows=windows, startup=startup,
                pushes=pushes, command_draws=samples)


if __name__ == '__main__':
    if Path(task.__file__).resolve().parent != source / 'phalior_sim':
        raise RuntimeError(f'Unexpected environment source: {task.__file__}')
    cfg = PhaliorTrainEnvCfg()
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.sim.physics = make_physics_cfg('newton_mjwarp')
    with launch_simulation(cfg.sim, args):
        env = task.PhaliorDirectEnv(cfg)
        try:
            report = evaluate(env)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
            print('RESULT', report['full_survivors'], report['sample_windows'], flush=True)
        finally:
            env.close()
