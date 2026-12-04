"""Fit suspended wheel probes and plot Phalior policy / WTR1 captures (NumPy, SciPy, Matplotlib).

Run with no arguments for 2026-12-03. Raw-to-amp labels use 8 A at 32767 counts.
RL_ALIGN already contains the recording firmware's current conversion. Probe fits
retain native CAN signs. WTR1 plots use robot-forward signs (left +, right -).
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares, nnls

DEFAULT_LOGS = Path(r'D:\__Wheel\hardware\logs\2026-12-03')
SPD = np.pi / 3000  # rad/s per 0.01 rpm
RAD = 2 * np.pi / 32768
AMP = 8 / 32767
COLORS = ('#066776', '#bc5029')
KINDS = ('queued', 'tx_ok', 'left_fb', 'right_fb')


def rows_from(path):
    with path.open(encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp))


@dataclass
class Pulse:
    wheel: str
    source: str
    cmd: int
    on: float
    off: float
    t: np.ndarray
    pos: np.ndarray  # unwrapped radians
    speed: np.ndarray  # reported rad/s
    cur: np.ndarray  # raw counts

    def encoder(self):
        return (self.t[1:] + self.t[:-1]) / 2, np.diff(self.pos) / np.diff(self.t)


def read_pulses(path):
    rows = rows_from(path)
    queued = {r['sequence']: int(r['raw_a']) for r in rows
              if r['event'] == 'queued' and int(r['can_id'], 16) == 0x032}
    edges = []
    for r in rows:
        if r['event'] == 'tx_ok' and int(r['can_id'], 16) == 0x032 and r['sequence'] in queued:
            cmd = queued[r['sequence']]
            if not edges or cmd != edges[-1][1]:
                edges.append((int(r['time_us']) * 1e-6, cmd))
    fb = [r for r in rows if r['event'] == 'feedback' and int(r['can_id'], 16) in (0x97, 0x98)]
    ids = {int(r['can_id'], 16) for r in fb}
    if len(ids) != 1:
        print(f'{path.name}: skipped (expected one feedback ID)')
        return []
    wheel = 'LW' if ids == {0x97} else 'RW'
    t = np.asarray([int(r['time_us']) * 1e-6 for r in fb])
    mode, raw, speed, cur, fault = np.array([[int(r[k]) for k in
        ('mode', 'raw_c', 'raw_a', 'raw_b', 'fault')] for r in fb]).T
    pos = np.r_[0, np.cumsum((np.diff(raw) + 16384) % 32768 - 16384)] * RAD
    good = (mode == 1) & (fault == 0)
    pulses = []
    for j, ((on, cmd), (off, clear)) in enumerate(zip(edges, edges[1:])):
        if not cmd or clear != 0:
            continue
        invalid = t[(t >= on) & ~good]
        bound = min(invalid[0] if len(invalid) else np.inf,
                    edges[j+2][0] if j+2 < len(edges) else np.inf)
        mask = good & (t >= on - .05) & (t < bound) & (t <= off + .75)
        dt = np.diff(t[mask])
        if (len(dt) < 8 or np.min(dt) <= 0 or np.max(dt) > 3*np.median(dt)
                or t[mask][0] >= on or t[mask][-1] < off or np.ptp(pos[mask]) < 8*RAD):
            print(f'{path.name}: skipped {cmd:+d} (insufficient contiguous motion)')
            continue
        pulses.append(Pulse(wheel, path.stem, cmd, on, off, t[mask], pos[mask], speed[mask]*SPD, cur[mask]))
    if not pulses:
        print(f'{path.name}: no usable complete pulse ({len(fb)} feedback frames)')
    return pulses


def fit_observer(p):
    """Filter interval-average w_enc exactly on its native time grid, then shift by d."""
    m = p.t <= p.off + .300
    t, target = p.t[m], p.speed[m]
    dt = np.diff(t)
    u = np.diff(p.pos[m]) / dt

    def residual(params):
        tau, delay = params
        y = np.empty(len(t))
        y[0] = target[0]
        for i, a in enumerate(-np.expm1(-dt/tau)):
            y[i+1] = y[i] + a*(u[i] - y[i])
        s = np.maximum(t - delay, t[0])
        i = np.clip(t.searchsorted(s, side='right') - 1, 0, len(u)-1)
        return y[i] - np.expm1(-(s-t[i])/tau)*(u[i]-y[i]) - target

    fit = least_squares(residual, [.1, .001], bounds=([.001, 0], [.4, .08]))
    rmse = np.sqrt(np.mean(fit.fun**2))
    r2 = 1 - np.sum(fit.fun**2)/np.sum((target-target.mean())**2) if target.std() else np.nan
    return *fit.x, rmse, r2


def coast_arc(p):
    t, w = p.encoder()
    # Discard edge transient and stop before first near-rest interval.
    indices = np.flatnonzero((p.t[:-1] >= p.off + .050) & (p.t[1:] <= p.off + .750))
    if len(indices):
        stop = np.flatnonzero(np.sign(p.cmd)*w[indices] < .18)
        if len(stop):
            indices = indices[:stop[0]]
    return t[indices], w[indices]


def fit_coast(group):
    """Fit d|w|/dt = -C - B |w| with one free integration constant per moving coast."""
    xs, ys = [], []
    for p in group:
        t, w = coast_arc(p)
        if len(t) < 5:
            continue
        v = abs(w)
        x = np.column_stack((t-t[0], cumulative_trapezoid(v, t, initial=0)))
        xs.append(x - x.mean(axis=0))
        ys.append(v.mean() - v)
    if not xs or np.linalg.matrix_rank(np.vstack(xs)) < 2:
        return None
    x, y = np.vstack(xs), np.concatenate(ys)
    coeff, norm = nnls(x, y)
    return *coeff, norm/np.sqrt(len(y)), len(y)


def mechanical(p, coulomb, viscous):
    # Centre-of-interval velocities. Use only complete loaded feedback intervals,
    # after initial breakaway, and compensate sign changes during a reversal.
    t, w = p.encoder()
    m = (p.t[:-1] >= p.on + .020) & (p.t[1:] < p.off)
    t, w = t[m], w[m]
    if len(t) < 4:
        return None
    drag = coulomb*np.sign(w) + viscous*w
    compensated = w + cumulative_trapezoid(drag, t, initial=0)
    alpha = np.polyfit(t-t[0], compensated, 1)[0]
    current = (p.cur[:-1]+p.cur[1:])[m] / 2
    return alpha, np.average(current, weights=np.diff(p.t)[m])


def current_step(p):
    """TX-complete -> cur_fb loading response. Free plateau absorbs the count-domain gain."""
    m = p.t < p.off
    t, cur = p.t[m]-p.on, p.cur[m]
    pre = cur[t < 0]
    if not len(pre) or sum(t >= 0) < 5:
        return None
    y = (cur - np.median(pre))/p.cmd
    def residual(params):
        delay, tau, gain = params
        return gain * -np.expm1(-np.maximum(t-delay, 0)/tau) - y
    fit = least_squares(residual, [.002, .01, .6], bounds=([0, .0001, 0], [.08, .4, np.inf]))
    return fit.x[0], np.sqrt(np.mean(fit.fun**2))*abs(p.cmd)


def motion_onset(p):
    """TX to change of acceleration, from raw position over the first 100 ms.

    Extrapolate the measured pre-pulse coast on reversals. For a stationary
    wheel this fit includes breakaway as well as electrical response.
    """
    m = p.t < min(p.off, p.on + .100)
    t = p.t[m] - p.on
    q = p.pos[m] - p.pos[m][0]
    pre = t < 0
    if sum(pre) < 4 or sum(~pre) < 5:
        return None
    if np.ptp(q[pre]) < 2*RAD:
        baseline = np.mean(q[pre])
    else:
        baseline = np.polyval(np.polyfit(t[pre], q[pre], 2), t)

    def residual(params):
        delay, accel_change = params
        return baseline + .5*accel_change*np.maximum(t-delay, 0)**2 - q

    fit = least_squares(residual, [.005, np.sign(p.cmd)*10], bounds=([0, -np.inf], [.060, np.inf]))
    return fit.x[0], np.sqrt(np.mean(fit.fun**2))


def summarize(pulses, inertia, kt):
    print(f'\nProbe scale: 8 A / 32767. FS inversion assumes J={inertia[0]:g}..{inertia[1]:g} kg m^2, Kt={kt:g} Nm/A.')
    print('Coast: effective C,B with zero command and mode=1 (current tails included).')
    print('Delays below the feedback period are model-dependent. Implied FS ranges vary J only.')
    for wheel in sorted({p.wheel for p in pulses}):
        group = [p for p in pulses if p.wheel == wheel]
        coast = fit_coast(group)
        if coast:
            print(f'\n{wheel} coast C={coast[0]:.3f} rad/s^2, B={coast[1]:.3f} /s, '
                  f'integrated RMSE={coast[2]:.3f} rad/s (n={coast[3]})')
            if min(coast[:2]) == 0:
                print('  At nonnegative fit boundary; the data do not resolve both drag terms.')
        else:
            print(f'{wheel}: insufficient moving coast for friction fit')
        for p in group:
            tau, d, err, r2 = fit_observer(p)
            print(f'  {p.source} {p.cmd:+d} counts ({p.cmd*AMP:+.3f} A@8): '
                  f'tau_obs={1000*tau:.2f} ms, d_obs={1000*d:.2f} ms, RMSE={err:.4f} rad/s, '
                  f'R2={r2:.5f}, median dt={1000*np.median(np.diff(p.t)):.1f} ms')
            step = current_step(p)
            if step:
                print(f'    TX -> cur_fb one-pole loading d={step[0]*1000:.2f} ms, RMSE={step[1]:.1f} counts')
            onset = motion_onset(p)
            if onset:
                print(f'    TX -> encoder acceleration onset d={1000*onset[0]:.2f} ms, RMSE={onset[1]:.5f} rad')
            mech = mechanical(p, *coast[:2]) if coast else None
            if mech:
                alpha, current = mech
                print(f'    effective alpha_em={alpha:+.2f} rad/s^2, loaded cur_fb={current:+.1f} counts ({current*AMP:+.3f} A@8)')
                for label, denom in [('cmd', p.cmd), ('cur_fb', current)]:
                    if alpha*denom > 0:
                        lo, hi = np.asarray(inertia)*32767*abs(alpha/denom)/kt
                        print(f'    implied FS ({label})={lo:.2f}..{hi:.2f} A')
                    else:
                        print(f'    implied FS ({label}) unavailable: inconsistent sign or zero')


def save_figure(fig, path):
    # Keep prior runs intact. All new figures go to the selected plots directory.
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path
    n = 1
    while candidate.exists():
        n += 1
        candidate = path.with_stem(f'{path.stem}_{n}')
    with candidate.open('xb') as fp:
        fig.savefig(fp, format='png', dpi=145, facecolor='white')
    plt.close(fig)
    print(candidate)


def style(ax, title, ylabel):
    ax.set_title(title, loc='left', fontsize=12, fontweight='bold', pad=8)
    ax.set_ylabel(ylabel)
    ax.spines[['right', 'top']].set_visible(False)
    ax.grid(axis='y', color='#dae2e4', linewidth=.7)
    ax.margins(x=.015)


def plot_pair(ax, t, a, b, names, title, unit):
    style(ax, title, unit)
    for data, name, color in zip((a, b), names, COLORS):
        ax.plot(t, data, color=color, label=name, lw=1.05, marker='.' if len(t)<25 else None)
    ax.legend(loc='upper right', ncol=2, framealpha=.85, fontsize=8)
    ax.set_xlabel('Board time from first displayed report (s)')


def fft_panel(ax, ticks, align, active):
    style(ax, 'Sampled spectrum', 'Amplitude / channel peak')
    ax.set_xlabel('Frequency (Hz)')
    valid = np.flatnonzero(np.isfinite(align[:, 3]) & np.isfinite(align[:, 9:11]).all(axis=1))
    # Longest continuous segment: never Fourier-transform across missing reports.
    dt = np.median(np.diff(ticks)) if len(ticks)>1 else 0
    segments = np.split(valid, np.flatnonzero(abs(np.diff(ticks[valid])-dt) > .05*dt)+1)
    ix = max(segments, key=len)
    if not active or len(ix)<6 or dt <= 0:
        ax.text(.5, .5, 'No ACTIVE samples' if not active else 'Too few contiguous paired samples',
                transform=ax.transAxes, ha='center', color='#526871')
        return
    n = len(ix)
    window = np.hanning(n)
    freq = np.fft.rfftfreq(n, dt/1000)
    for y, name, color in zip((align[ix, 3], align[ix, 9]-align[ix, 10]), ('wy', 'τL − τR'), COLORS):
        spec = abs(np.fft.rfft(window*(y-y.mean())))
        maximum = np.max(spec[1:])
        amp = spec[1:]/maximum if maximum else np.zeros(len(freq)-1)
        label = f'{name}  {freq[1+amp.argmax()]:.2f} Hz' if maximum else name+'  flat'
        ax.plot(freq[1:], amp, lw=1.2, color=color, label=label, marker='.' if n<25 else None)
    ax.set_xlim(0, 500/dt)
    ax.legend(loc='upper right', fontsize=8)
    ax.set_xlabel(f'Frequency (Hz)   ·   Hann   ·   Δf {1000/dt/n:.2f} Hz   ·   N {n}')


def policy_figures(path, out):
    rl, aligned = [], {}
    for line in path.read_text(encoding='utf-8-sig', errors='replace').splitlines():
        f = line.split(',')
        if f[0] not in ('RL', 'RL_ALIGN'):
            f = f[1:]
        if f and f[0]=='RL' and len(f)>=20:
            rl.append(tuple(map(int, f[1:20])))
        elif f and f[0]=='RL_ALIGN' and len(f)>=13:
            aligned[int(f[1])] = np.asarray(f[2:13], dtype=float)/1000
    if not rl:
        print(f'{path.name}: no RL reports')
        return
    runs = [list(rows) for state, rows in groupby(rl, key=lambda r:r[1]) if state==3]
    for j, run in enumerate(runs or [rl]):
        data = np.array(run)
        ticks = data[:, 0]
        time = (ticks-ticks[0])/1000
        a = np.array([aligned.get(t, np.full(11, np.nan)) for t in ticks])
        gx, gy, gz = data[:, 12:15].T.astype(float)
        pitch = np.degrees(np.arctan2(gx, np.hypot(gy, gz)))
        roll = np.degrees(np.arctan2(-gy, -gz))
        fig, axes = plt.subplots(3, 2, figsize=(13.4, 9.7), layout='constrained')
        state = 'ACTIVE' if runs else 'No ACTIVE reports · full recording'
        fig.suptitle(f'{path.stem.removeprefix("policy_b_")}    /    {state}\n'
                     f'Board {ticks[0]}–{ticks[-1]} ms   ·   {len(run)} reports   ·   {np.isfinite(a[:,3]).sum()} paired RL_ALIGN',
                     x=.04, ha='left', fontsize=14, fontweight='bold')
        panels = [(pitch, roll, ('pitch', 'roll'), 'Body attitude', 'deg'),
                  (a[:,3], a[:,4], ('wy','wz'), 'Body angular velocity', 'rad/s'),
                  (a[:,5], a[:,6], ('left','right'), 'Wheel speed', 'rad/s'),
                  (a[:,9], a[:,10], ('left','right'), 'Policy torque command', 'N·m'),
                  (a[:,7], a[:,8], ('left','right'), 'Reported wheel current', 'A (recording firmware)')]
        for ax, panel in zip(axes.flat, panels):
            plot_pair(ax, time, *panel)
        fft_panel(axes.flat[-1], ticks, a, bool(runs))
        suffix = f'_active{j+1}' if len(runs)>1 else ''
        save_figure(fig, out/(path.stem+suffix+'.png'))


def wtr_figure(path, out, labels):
    rows = rows_from(path)
    if not rows:
        print(f'{path.name}: empty trace')
        return
    kinds = {r['kind'] for r in rows}
    numeric = {str(i): name for i, name in enumerate(KINDS, 1)}
    if labels=='auto':
        if kinds <= numeric.keys() or 'queued' in kinds:
            labels='current'
        elif '4' in kinds:
            labels='legacy'
        else:
            raise ValueError(f'{path.name}: ambiguous partial WTR1 tags, specify --wtr-labels current or legacy')
    mapping = (dict(zip(('tx_ok','left_fb','right_fb','4'), KINDS)) if labels=='legacy' else
               {**numeric, **{k:k for k in KINDS}})
    if kinds - mapping.keys():
        raise ValueError(f'{path.name}: unknown {labels} WTR1 tags {kinds-mapping.keys()}')
    streams = {k: [] for k in KINDS}
    for r in rows:
        streams[mapping[r['kind']]].append((int(r['time_us'])*1e-6, int(r['a']), int(r['b'])))
    print(f'{path.name}: {labels} WTR1 tags, '+', '.join(f'{k}={len(v)}' for k,v in streams.items()))
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 7), sharex=True, layout='constrained')
    fig.suptitle(f'{path.stem.removeprefix("wheel_trace_")}    /    CAN wheel trace\n'
                 f'WTR1 {labels} decoder labels   ·   robot-forward signs   ·   8 A / 32767 counts',
                 x=.04, ha='left', fontsize=14, fontweight='bold')
    tx = np.asarray(streams['tx_ok'])
    for i, (name, sign) in enumerate((('left',1), ('right',-1))):
        current, speed = axes[:, i]
        fb = np.asarray(streams[name+'_fb'])
        style(current, name.title()+' wheel current', 'A @ 8 A FS')
        style(speed, name.title()+' wheel speed', 'rad/s')
        if len(tx):
            current.step(tx[:,0], tx[:,i+1]*AMP*sign, where='post', color='#84919a', lw=.9, label='TX command')
        if len(fb):
            current.plot(fb[:,0], fb[:,1]*AMP*sign, color=COLORS[i], lw=1, label='CAN feedback')
            speed.plot(fb[:,0], fb[:,2]*SPD*sign, color=COLORS[i], lw=1)
        if len(tx) or len(fb):
            current.legend(fontsize=8)
        speed.set_xlabel('Time from WTR1 start (s)')
    save_figure(fig, out/(path.stem+'.png'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('logs', nargs='?', type=Path, default=DEFAULT_LOGS)
    parser.add_argument('--plots', type=Path, help='PNG directory (default: LOGS/plots)')
    parser.add_argument('--wtr-labels', choices=['auto','current','legacy'], default='auto')
    parser.add_argument('--inertia', type=float, nargs=2, default=(.005,.0065), metavar=('MIN','MAX'),
                        help='effective rotating inertia range, kg m^2 (METRICS.md assumption: 0.005 0.0065)')
    parser.add_argument('--kt', type=float, default=1.30, help='Nm/A in compatible current convention')
    args = parser.parse_args()
    if not (np.isfinite([*args.inertia, args.kt]).all() and 0<args.inertia[0]<=args.inertia[1] and args.kt>0):
        parser.error('expected positive finite, ordered inertia range and positive Kt')
    out = args.plots or args.logs/'plots'
    probes, policies, traces = [sorted(args.logs.glob(pattern)) for pattern in
                               ('probe_*.csv','policy_b_*.log','wheel_trace_*.csv')]
    if not any((probes, policies, traces)):
        parser.error(f'no supported captures in {args.logs}')
    pulses = [p for path in probes for p in read_pulses(path)]
    print(f'{len(pulses)} complete usable pulses from {len(probes)} probe files')
    if pulses:
        summarize(pulses, args.inertia, args.kt)
    for path in policies:
        policy_figures(path, out)
    for path in traces:
        wtr_figure(path, out, args.wtr_labels)


if __name__ == '__main__':
    main()
