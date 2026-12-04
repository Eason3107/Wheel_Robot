"""Fixed B1 stand test. Pulse both wheels in phase or in opposition and measure both body rates."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
tmp = ROOT / '.cache' / 'tmp'
tmp.mkdir(parents=True, exist_ok=True)
os.environ['TMP'] = os.environ['TEMP'] = str(tmp)
os.environ.setdefault('WARP_CACHE_PATH', str(ROOT / '.cache' / 'warp'))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation

from phalior_sim.phalior_env import PhaliorDirectEnv
from phalior_sim.phalior_env_cfg import PhaliorRealFastTrainEnvCfg, make_physics_cfg
from phalior_sim.policy import load_phalior_actor

DELAYS_MS = (0, 5, 10, 35)
PULSE_NM = 0.08  # applied load per wheel, downstream of command delay
LOADS = ((0, 0), (1, 1), (-1, -1), (-1, 1), (1, -1))
# Nominal 12-group gate: (label, roll_bias_rad, pitch_bias_rad, delay_ms, gain_L, gain_R, stic_nm, visc_nm_s, wy_lim, wz_mean_lim)
NOMINAL_GROUPS = [
    (f"nom_r{roll:+.2f}_d{delay}", roll, 0.0, delay, 1.0, 1.0, 0.0, 0.0, 0.10, None)
    for roll in (0.0, -0.04, 0.04)
    for delay in DELAYS_MS
]
# 2026-12-04 Sim2Real stress suite: stiction=0.16 N*m, viscous=0.025, reported pitch=-2.5 deg (p_bias=+0.0436),
# reported roll=+3.0 deg (r_bias=-0.0524), sweeping delay {15,25,35} ms x low/high asymmetric gain.
REAL_STRESS_GROUPS = [
    (f"real_d{delay}_g{gL:.2f}_{gR:.2f}", -0.0524, +0.0436, delay, gL, gR, 0.16, 0.025, 0.12, 0.05)
    for delay in (15, 25, 35)
    for (gL, gR) in ((0.85, 0.85), (1.40, 1.20))
]
# Static-commissioning deploy_config.h and deploy_runtime.c::check_inputs.
LIMITS = {'wheel_speed': 3.50, 'wheel_difference': 1.80, 'mounted_pitch_rate': 1.20}
B1 = ROOT / 'logs/rsl_rl/phalior_v2_isaaclab3/2026-12-02_19-15-35_robust_dr_ws_s100/model_299.pt'


def select_groups(suite: str):
    if suite == 'nominal':
        return NOMINAL_GROUPS
    if suite == 'real_stress':
        return REAL_STRESS_GROUPS
    return NOMINAL_GROUPS + REAL_STRESS_GROUPS


def configure(args, num_groups: int):
    cfg = PhaliorRealFastTrainEnvCfg()
    cfg.scene.num_envs = len(LOADS) * num_groups
    cfg.seed = 3107
    cfg.sim.device = args.device
    cfg.sim.physics = make_physics_cfg(args.backend)
    cfg.events = None
    cfg.init_root_vel_range = 0.0
    cfg.fixed_command = (0., 0., 0.)
    cfg.lock_shoulder_targets = True
    cfg.add_obs_noise = False
    cfg.imu_accel_scale = args.accel_scale
    dr = cfg.actuator_dr
    dr.curriculum_ramp_steps = 0
    dr.obs_delay_steps_range = (0, 0)
    dr.imu_pitch_bias_rad_range = dr.imu_roll_bias_rad_range = (0., 0.)
    dr.wheel_vel_obs_lpf_tau_s_range = (0.100, 0.100)
    return cfg


class GuardProbe(PhaliorDirectEnv):
    def _sample_imu(self):
        super()._sample_imu()
        wheels = self._wheel_sim_ids
        data = self.robot.data
        self.guard_samples.append(torch.cat((data.joint_vel.torch[:, wheels], data.joint_pos.torch[:, wheels],
            self._wheel_vel_zoh_state, self._apply_imu_gravity_bias(self._gyro_sample)[:, 1:2],
            self._apply_imu_gravity_bias(self._gravity_estimate)[:, 2:3], self.actions[:, [1, 3]]), dim=1))


@torch.inference_mode()
def run(env, checkpoint, groups):
    actor = load_phalior_actor(checkpoint, env.device)
    obs, _ = env.reset()
    assert env.step_dt == 0.005 and env.physics_dt == 0.001
    n_loads = len(LOADS)
    roll_t = torch.tensor([g[1] for g in groups], dtype=torch.float32, device=env.device).repeat_interleave(n_loads)
    pitch_t = torch.tensor([g[2] for g in groups], dtype=torch.float32, device=env.device).repeat_interleave(n_loads)
    delay = torch.tensor([[g[3] / 1000.0] for g in groups], dtype=torch.float32, device=env.device).repeat_interleave(n_loads, dim=0)
    gain_lr = torch.tensor([[g[4], g[5]] for g in groups], dtype=torch.float32, device=env.device).repeat_interleave(n_loads, dim=0)
    stic = torch.tensor([[g[6], g[6]] for g in groups], dtype=torch.float32, device=env.device).repeat_interleave(n_loads, dim=0)
    visc = torch.tensor([[g[7], g[7]] for g in groups], dtype=torch.float32, device=env.device).repeat_interleave(n_loads, dim=0)
    env.set_obs_mismatch_override(imu_roll_bias_rad=roll_t, imu_pitch_bias_rad=pitch_t)
    obs = env._get_observations()
    torch.testing.assert_close(obs['policy'][:, 4], roll_t.sin() * pitch_t.cos(), atol=1e-5, rtol=0.)
    initial_q = env.robot.data.joint_pos.torch[:, env._wheel_sim_ids].cpu().numpy().copy()
    env.guard_samples = []
    env.wheel_actuator.set_override(gain=gain_lr, fast_fraction=(1., 1.), fast_tau_s=(.010, .010),
                                    delay_s=delay, stiction_nm=stic, coulomb_nm=stic * 0.85,
                                    viscous_nm_s=visc, torque_bias_nm=0.)
    env.shoulder_servo.set_override(servo_gain=1.37, speed_limit=.4, delay_s=.024)
    torch.testing.assert_close(env.wheel_actuator.delay_steps, (delay.expand(-1, 2)*1000).round().long())
    loads = torch.tensor(LOADS, device=env.device).repeat(len(groups), 1) * PULSE_NM
    end_ms = torch.full((env.num_envs,), 3000, device=env.device)
    trace, lost = [], torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    for step in range(600):  # pulse [1.00, 1.05) s, recovery until 3.00 s
        if step in (200, 210):
            env.wheel_actuator.set_override(torque_bias_nm=loads if step == 200 else 0.)
        obs, _, term, trunc, _ = env.step(actor(obs['policy']))
        end_ms = torch.where(term | trunc, end_ms.clamp(max=5*(step+1)), end_ms)
        gyro = env.robot.data.root_ang_vel_b.torch[:, 1:3]
        pitch = env.get_continuous_body_pitch()
        q = env.robot.data.joint_pos.torch[:, env._shoulder_sim_ids]
        sample = torch.cat((gyro, pitch[:, None], q.abs().amax(1, keepdim=True)), dim=1)
        lost |= term | trunc | (pitch.abs() >= np.deg2rad(15)) | ~torch.isfinite(sample).all(1)
        trace.append(sample.clone())
    assert len(env.guard_samples) == 3000
    return (torch.stack(trace).cpu().numpy(), lost.cpu().numpy(), torch.stack(env.guard_samples).cpu().numpy(),
            initial_q, end_ms.cpu().numpy())


def crossings(x, limit, period_ms):
    over = x > limit
    entries = np.flatnonzero(over & ~np.r_[False, over[:-1]])
    return {'peak': float(x.max()), 'over_samples': int(over.sum()), 'excursions': len(entries),
            'first_ms': int((entries[0]+1)*period_ms) if len(entries) else None}


def guard_report(row, initial_q):
    # Synchronous 100 Hz feedback, one valid encoder anchor at t=0. Signed joint coordinates.
    step = 2*np.pi/32768
    counts = np.rint(np.vstack((initial_q, row[9::10, 2:4])) / step).astype(np.int64)
    encoder = ((np.diff(counts, axis=0)+16384) % 32768-16384) * (step/.010)
    out = {'compared_ms': len(row), 'peak_policy_wheel_nm_lr': np.max(abs(row[:, 8:10]), axis=0).tolist()}
    guards = {}
    for key, speeds, period in [('instantaneous', row[:, :2], 1), ('encoder', encoder, 10),
                                ('reported', row[9::10, 4:6], 10)]:
        if len(speeds):
            guards[key+'_speed'] = crossings(abs(speeds).max(axis=1), LIMITS['wheel_speed'], period)
            guards[key+'_difference'] = crossings(abs(speeds[:, 0]-speeds[:, 1]), LIMITS['wheel_difference'], period)
    guards['mounted_pitch_rate'] = crossings(abs(row[:, 6]), LIMITS['mounted_pitch_rate'], 1)
    guards['estimated_tilt_deg'] = crossings(np.rad2deg(np.arccos(np.clip(-row[:, 7], -1., 1.))), 15., 1)
    out['guards'] = guards
    out['pass'] = all(not item['over_samples'] for item in guards.values()) and bool(np.isfinite(row).all())
    return out


def score(trace, lost, samples, initial_q, end_ms, groups):
    rms = lambda x: np.sqrt(np.mean(x*x, axis=0))
    cases = []
    for group, (label, roll, pitch_b, delay, gL, gR, stic, visc, wy_lim, wz_mean_lim) in enumerate(groups):
        start = group * len(LOADS)
        rates = trace[:, start:start + len(LOADS), :2]
        intact = not lost[start:start + len(LOADS)].any()
        rows = [dict(load=load, **guard_report(samples[:end_ms[i], i], initial_q[i]))
                for i, load in enumerate(('baseline','common+','common-','differential+','differential-'), start)]
        result = {
            'label': label, 'delay_ms': delay, 'mount_roll_rad': roll, 'mount_pitch_rad': pitch_b,
            'gain_lr': [gL, gR], 'stiction_nm': stic, 'viscous_nm_s': visc,
            'intact': intact, 'trajectories': rows, 'response': {},
        }
        if intact:
            base = rms(rates[500:, 0])
            mean_wz = float(np.mean(rates[200:, 0, 1]))
            result['baseline_tail_rms_rad_s'] = base.tolist()
            result['baseline_mean_wz_rad_s'] = mean_wz
            result['shoulder_abs_max_rad'] = float(trace[:, start:start+len(LOADS), 3].max())
            passed = bool(base[0] < wy_lim and base[1] < max(0.10, wy_lim))
            if wz_mean_lim is not None:
                passed &= abs(mean_wz) < wz_mean_lim
            for axis, label_ax in enumerate(('common', 'differential')):
                plus = 1 + 2*axis
                response = (rates[:, plus] - rates[:, plus+1]) / 2
                pre, early, late = (rms(response[i:i+100]) for i in (100, 200, 500))
                resolved = bool(early[axis] > max(1e-4, 2 * pre[axis]))
                decayed = bool(np.linalg.norm(late) < np.linalg.norm(early))
                result['response'][label_ax] = {'pre_rms_rad_s': pre.tolist(), 'early_rms_rad_s': early.tolist(),
                                                'late_rms_rad_s': late.tolist(), 'resolved': resolved, 'decayed': decayed}
                passed &= resolved and decayed
            result['response_and_baseline_pass'] = passed
            result['pass'] = passed and all(row['pass'] for row in rows)
        else:
            result['failed_rows'] = np.flatnonzero(lost[start:start+len(LOADS)]).tolist()
            result['pass'] = False
        cases.append(result)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', type=Path, default=B1)
    parser.add_argument('--backend', choices=('ovphysx', 'newton_mjwarp'), default='newton_mjwarp')
    parser.add_argument('--suite', choices=('nominal', 'real_stress', 'all'), default='nominal')
    parser.add_argument('--accel-scale', type=float, choices=(0., 1.), default=1.)
    parser.add_argument('--out', type=Path)
    add_launcher_args(parser)
    args = parser.parse_args()
    ckpt = args.ckpt.resolve(strict=True)
    groups = select_groups(args.suite)
    cfg = configure(args, len(groups))
    with launch_simulation(cfg.sim, args):
        env = GuardProbe(cfg)
        try:
            cases = score(*run(env, ckpt, groups), groups)
        finally:
            env.close()
    report = {'checkpoint': str(ckpt), 'backend': args.backend, 'suite': args.suite,
              'accel_scale': args.accel_scale, 'pulse_per_wheel_nm': PULSE_NM,
              'active_limits_rad_s': LIMITS, 'rate_order': ['pitch', 'yaw'], 'cases': cases}
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.out:
        args.out.write_text(text + '\n', encoding='utf-8')
    return 0 if all(case['pass'] for case in cases) else 1


if __name__ == '__main__':
    raise SystemExit(main())
