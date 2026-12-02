"""Paired evaluation of a frozen policy across baseline vs fixed training MDP.

Runs one source tree per process while replaying an identical paired manifest:
  - exact initial root velocities
  - exact task modes & commands at draw 0 (reset) and draw 1 (step 2000)
  - exact per-step Actor observation noise samples
  - exact raw push XY samples (additive on baseline, overwrite on fixed env)
  - exact base_mass delta (paired to remove nuisance variance)
Native implementations are preserved for the DR terms under test:
  - physics_material (friction buckets), wheel_mass, base_com, push semantics, command timing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / ".cache" / "tmp"
TMP.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = os.environ["TMP"] = str(TMP)
os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / ".cache" / "warp"))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source-root", type=Path, required=True)
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument(
    "--ckpt",
    type=Path,
    default=ROOT / "logs/rsl_rl/phalior_v2_isaaclab3/2026-12-01_22-29-56_p3_base_s100/model_499.pt",
)
parser.add_argument("--seed", type=int, default=3107)
parser.add_argument("--num-envs", type=int, default=16)
parser.add_argument("--duration", type=float, default=14.0)
parser.add_argument("--no-push", action="store_true", help="Disable push_robot for pure dynamics-DR ablation")
add_launcher_args(parser)
args = parser.parse_args()

source = args.source_root.resolve(strict=True)
sys.path.insert(0, str(source))

import numpy as np
import torch
import warp as wp

from phalior_sim import phalior_env as task
from phalior_sim.phalior_asset_cfg import PHALIOR_USD_PATH
from phalior_sim.phalior_env_cfg import PhaliorTrainEnvCfg, make_physics_cfg
from phalior_sim.policy import load_phalior_actor

CKPT = args.ckpt.resolve(strict=True)


def load_or_create_manifest(path: Path, n: int, steps: int, seed: int) -> dict[str, np.ndarray]:
    if path.is_file():
        return dict(np.load(path))
    rng = np.random.default_rng(seed)
    # 25% linear, 25% yaw, 50% stand/posture (arm_raise_range=(0,0)), matching PhaliorCommandsCfg.
    modes = np.zeros((2, n), dtype=np.int64)
    cmds = np.zeros((2, n, 3), dtype=np.float32)
    for d in range(2):
        r = rng.random(n)
        m = np.where(r < 0.25, 0, np.where(r < 0.50, 1, 2))
        modes[d] = m
        vx = rng.uniform(-0.5, 0.5, size=n).astype(np.float32)
        vx = np.where(np.abs(vx) > 0.05, vx, 0.0)
        wz = rng.uniform(-0.5, 0.5, size=n).astype(np.float32)
        wz = np.where(np.abs(wz) > 0.05, wz, 0.0)
        cmds[d, m == 0, 0] = vx[m == 0]
        cmds[d, m == 1, 1] = wz[m == 1]

    manifest = {
        "init_root_vel": rng.uniform(-0.5, 0.5, size=(n, 6)).astype(np.float32),
        "modes": modes,
        "commands": cmds,
        "push_xy": rng.uniform(-0.2, 0.2, size=(4, n, 2)).astype(np.float32),
        "reset_push_xy": rng.uniform(-0.2, 0.2, size=(n, 2)).astype(np.float32),
        "obs_noise_u01": rng.uniform(0.0, 1.0, size=(steps + 2, n, 21)).astype(np.float32),
        "base_mass_delta": rng.uniform(-0.5, 1.5, size=(n,)).astype(np.float32),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **manifest)
    return manifest


def read_newton_friction(env) -> dict:
    model = env.sim.physics_manager.get_model()
    ground_prefix = env.cfg.scene.terrain.prim_path + "/"
    (plane_id,) = [i for i, p in enumerate(model.shape_label) if p.startswith(ground_prefix)]
    plane_mu = float(wp.to_torch(model.shape_material_mu)[plane_id].item())
    robot_mu = wp.to_torch(env.scene["robot"].root_view.get_attribute("shape_material_mu", model)[:, 0]).cpu().numpy()
    eff_mu = np.maximum(plane_mu, robot_mu)
    if eff_mu.ndim == 2:
        eff_mu_env = eff_mu.mean(axis=1)
    else:
        eff_mu_env = eff_mu
    return {
        "plane_mu": plane_mu,
        "robot_shape_mu": robot_mu.tolist(),
        "effective_contact_mu_per_shape": eff_mu.tolist(),
        "effective_contact_mu_env_mean": eff_mu_env.tolist(),
    }


def evaluate(env, manifest: dict[str, np.ndarray]) -> dict:
    actor = load_phalior_actor(CKPT, device=env.device)
    n, dt = env.num_envs, env.step_dt
    steps = round(args.duration / dt)
    dev = env.device

    init_vel_t = torch.as_tensor(manifest["init_root_vel"], dtype=torch.float32, device=dev)
    modes_t = torch.as_tensor(manifest["modes"], dtype=torch.long, device=dev)
    cmds_t = torch.as_tensor(manifest["commands"], dtype=torch.float32, device=dev)
    push_xy_t = torch.as_tensor(manifest["push_xy"], dtype=torch.float32, device=dev)
    reset_push_t = torch.as_tensor(manifest["reset_push_xy"], dtype=torch.float32, device=dev)
    obs_u01_t = torch.as_tensor(manifest["obs_noise_u01"], dtype=torch.float32, device=dev)

    step = 0
    obs_call = 0
    pushes: list[dict] = []
    step2000_cmds: dict = {}

    orig_reset_idx = env._reset_idx
    orig_get_obs = env._get_observations
    orig_get_rew = env._get_rewards

    def paired_reset_idx(env_ids):
        orig_reset_idx(env_ids)
        ids = torch.arange(n, dtype=torch.long, device=dev) if env_ids is None else torch.as_tensor(env_ids, dtype=torch.long, device=dev)
        if len(ids) > 0 and step == 0:
            v = env.robot.data.default_root_vel.torch[ids].clone() + init_vel_t[ids]
            env.robot.write_root_velocity_to_sim_index(root_velocity=v, env_ids=ids)

    def paired_resample(env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=dev)
        if len(ids) == 0:
            return
        draw_idx = 0 if step < 1000 else 1
        env.command_modes[ids] = modes_t[draw_idx, ids]
        env.commands[ids] = cmds_t[draw_idx, ids]

    def paired_get_obs():
        nonlocal obs_call
        idx = min(obs_call, obs_u01_t.shape[0] - 1)
        obs_call += 1
        orig_rand_like = task.torch.rand_like

        def fake_rand_like(t, *a, **kw):
            if t.shape == (n, 21):
                return obs_u01_t[idx]
            return orig_rand_like(t, *a, **kw)

        task.torch.rand_like = fake_rand_like
        try:
            return orig_get_obs()
        finally:
            task.torch.rand_like = orig_rand_like

    def traced_get_rew():
        if step == 2000:
            step2000_cmds["reward_cmd"] = env.commands[:, :2].detach().cpu().tolist()
        return orig_get_rew()

    env._reset_idx = paired_reset_idx
    env._resample_commands = paired_resample
    env._get_observations = paired_get_obs
    env._get_rewards = traced_get_rew

    push_mode_desc = "disabled"
    all_active_terms = [t for terms in env.event_manager.active_terms.values() for t in terms]
    if not args.no_push and "push_robot" in all_active_terms:
        push_cfg = env.event_manager.get_term_cfg("push_robot")
        is_overwrite = push_cfg.mode == "post_episode_step"
        push_mode_desc = "overwrite_world_xy_by_age" if is_overwrite else "additive_world_xy_interval"

        def paired_push(environment, env_ids, **kwargs):
            if is_overwrite:
                ages = env.episode_length_buf
                interval_steps = math.ceil(kwargs["interval_s"] / dt)
                rows = torch.arange(n, device=dev) if env_ids is None else torch.arange(n, device=dev)[env_ids]
                due = rows[ages[rows] % interval_steps == 0]
                if len(due) == 0:
                    return
                vel = env.robot.data.root_vel_w.torch[due].clone()
                before = vel[:, :2].clone()
                sample = torch.empty_like(before)
                due_ages = ages[due]
                for i, (r_id, ag) in enumerate(zip(due.tolist(), due_ages.tolist())):
                    if ag == 0:
                        sample[i] = reset_push_t[r_id]
                    else:
                        k = min(max(ag // interval_steps - 1, 0), push_xy_t.shape[0] - 1)
                        sample[i] = push_xy_t[k, r_id]
                vel[:, :2] = sample
                env.robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=due)
                after = env.robot.data.root_vel_w.torch[due, :2]
                pushes.append(dict(step=step, mode="overwrite", ids=due.tolist(), ages=due_ages.tolist(),
                                   sample_xy=sample.cpu().tolist(), before_xy=before.cpu().tolist(), after_xy=after.cpu().tolist()))
            else:
                due = torch.arange(n, device=dev) if env_ids is None else env_ids
                if len(due) == 0:
                    return
                k = min(max(step // 800 - 1, 0), push_xy_t.shape[0] - 1)
                vel = env.robot.data.root_vel_w.torch[due].clone()
                before = vel[:, :2].clone()
                sample = push_xy_t[k, due]
                vel[:, :2] = before + sample
                env.robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=due)
                after = env.robot.data.root_vel_w.torch[due, :2]
                pushes.append(dict(step=step, mode="additive", ids=due.tolist(),
                                   sample_xy=sample.cpu().tolist(), before_xy=before.cpu().tolist(), after_xy=after.cpu().tolist()))

        push_cfg.func = paired_push

    obs, _ = env.reset()
    friction_info = read_newton_friction(env)
    masses_np = env.robot.data.body_mass.torch.cpu().numpy()
    coms_np = env.robot.data.body_com_pose_b.torch[..., :3].cpu().numpy()
    body_names = list(env.robot.body_names)
    lw_i, rw_i = body_names.index("left_wheel"), body_names.index("right_wheel")
    base_i = body_names.index("base_link")
    wheel_mass_diff = np.abs(masses_np[:, lw_i] - masses_np[:, rw_i])
    startup = dict(
        body_names=body_names,
        mass_kg=masses_np.tolist(),
        com_xyz_m=coms_np.tolist(),
        root_velocity_w=env.robot.data.root_vel_w.torch.cpu().tolist(),
        friction=friction_info,
        max_wheel_mass_diff_kg=float(wheel_mass_diff.max()),
    )

    fields = ["cmd_vx", "cmd_wz", "heading_vx", "body_wz", "pitch_deg", "terminated", "truncated"]
    trace = torch.empty((steps, n, len(fields)), device=dev)
    with torch.no_grad():
        for step in range(1, steps + 1):
            row = trace[step - 1]
            row[:, :2] = env.commands[:, :2]
            if step == 2000:
                step2000_cmds["action_cmd"] = env.commands[:, :2].detach().cpu().tolist()
            obs, _, term, trunc, _ = env.step(actor(obs["policy"]))
            if step == 2000:
                step2000_cmds["next_obs_cmd"] = env.commands[:, :2].detach().cpu().tolist()
                obs_cmd_unscaled = (obs["policy"][:, 6:8] / env.commands_scale[:2]).detach().cpu().tolist()
                step2000_cmds["next_obs_policy_cmd"] = obs_cmd_unscaled
            row[:, 2:] = torch.stack(
                (env.get_heading_lin_vel(), env.robot.data.root_ang_vel_b.torch[:, 2],
                 env.get_continuous_body_pitch().rad2deg(), term, trunc),
                dim=-1,
            )

    data = trace.cpu().numpy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out.with_suffix(".npz"), fields=fields, trace=data)
    done = data[:, :, 5:].any(axis=2)
    valid = ~np.logical_or.accumulate(done, axis=0)
    time = np.arange(1, steps + 1) * dt

    windows = {}
    for title, start, end in [("full", 0, args.duration), ("before_switch", 0, 10), ("after_switch", 10, args.duration)]:
        mask = valid & ((time > start) & (time <= end))[:, None]
        rows = data[mask].astype(float)
        windows[title] = dict(valid_steps=int(len(rows)))
        if len(rows):
            rms = np.sqrt(np.mean(np.stack((rows[:, 2] - rows[:, 0], rows[:, 3] - rows[:, 1], rows[:, 4]), axis=1) ** 2, axis=0))
            windows[title].update(vx_rmse_m_s=float(rms[0]), wz_rmse_rad_s=float(rms[1]), pitch_rms_deg=float(rms[2]))

    per_env = []
    for i in range(n):
        v_i = valid[:, i]
        r_i = data[v_i, i].astype(float)
        rms_i = np.sqrt(np.mean(np.stack((r_i[:, 2] - r_i[:, 0], r_i[:, 3] - r_i[:, 1], r_i[:, 4]), axis=1) ** 2, axis=0)) if len(r_i) else [float("nan")] * 3
        per_env.append(dict(
            env=i, survived=bool(v_i[-1]), valid_steps=int(v_i.sum()),
            first_term_step=int(np.argmax(done[:, i]) + 1) if done[:, i].any() else None,
            vx_rmse_m_s=float(rms_i[0]), wz_rmse_rad_s=float(rms_i[1]), pitch_rms_deg=float(rms_i[2]),
            draw0_mode=int(manifest["modes"][0, i]), draw0_cmd=manifest["commands"][0, i, :2].tolist(),
            draw1_mode=int(manifest["modes"][1, i]), draw1_cmd=manifest["commands"][1, i, :2].tolist(),
            base_mass_kg=float(masses_np[i, base_i]), wheel_mass_diff_kg=float(wheel_mass_diff[i]),
            base_com_z_m=float(coms_np[i, base_i, 2]),
            effective_mu_mean=float(friction_info["effective_contact_mu_env_mean"][i]),
        ))

    return dict(
        source=str(source), asset_usd=str(PHALIOR_USD_PATH.resolve(strict=True)), checkpoint=str(CKPT),
        backend="newton_mjwarp", actor="deterministic mean", seed=args.seed, num_envs=n, dt_s=dt,
        duration_s=steps * dt, no_push=args.no_push, push_semantics=push_mode_desc,
        pairing=dict(
            init_root_vel="exact_manifest", modes_and_commands="exact_manifest_native_timing",
            obs_noise="exact_manifest", push_samples="exact_manifest_native_semantics" if not args.no_push else "disabled",
            base_mass="exact_manifest", physics_material="native_per_codebase",
            wheel_mass="native_per_codebase", base_com="native_per_codebase",
        ),
        full_survivors=int(valid[-1].sum()), sample_windows=windows, per_env=per_env,
        step2000_commands=step2000_cmds, pushes=pushes, startup=startup,
    )


if __name__ == "__main__":
    if Path(task.__file__).resolve().parent != source / "phalior_sim":
        raise RuntimeError(f"Unexpected environment source: {task.__file__}")
    steps_total = round(args.duration / 0.005)
    manifest = load_or_create_manifest(args.manifest, args.num_envs, steps_total, args.seed)
    cfg = PhaliorTrainEnvCfg()
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.sim.physics = make_physics_cfg("newton_mjwarp")
    if args.no_push:
        cfg.events.push_robot = None

    bm_delta = manifest["base_mass_delta"]

    def paired_base_mass(env, env_ids):
        robot = env.scene["robot"]
        rows = torch.arange(env.num_envs, device=robot.device) if env_ids is None else env_ids.to(robot.device, dtype=torch.long)
        (base_id,), _ = robot.find_bodies("base_link")
        m0 = robot.data.body_mass.torch[rows, base_id]
        i0 = robot.data.body_inertia.torch[rows, base_id]
        dm = torch.as_tensor(bm_delta, dtype=m0.dtype, device=robot.device)[rows]
        m1 = m0 + dm
        robot.set_masses_index(masses=m1.unsqueeze(1), body_ids=[base_id], env_ids=rows)
        robot.set_inertias_index(inertias=(i0 * (m1 / m0).unsqueeze(-1)).unsqueeze(1), body_ids=[base_id], env_ids=rows)

    cfg.events.base_mass.func = paired_base_mass
    cfg.events.base_mass.params = {}

    with launch_simulation(cfg.sim, args):
        env = task.PhaliorDirectEnv(cfg)
        try:
            report = evaluate(env, manifest)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print("PAIRED_RESULT", args.out.name, f"surv={report['full_survivors']}/{args.num_envs}",
                  report["sample_windows"]["full"], flush=True)
        finally:
            env.close()
