#!/usr/bin/env python3
"""Phalior NX shoulder bench. Manual inspection and V9 single-shoulder traces.

manual  Hold the fixture's mechanical zero, then move the disabled linkage by
        hand. Forward swing is negative joint angle (body +Y joint axis).
sweep   V9 TRACE_START,LS|RS,1|2 only. The board targets physical forward from
        the compiled zero, holds about 0.9 s, then returns to its starting pose.
fit     Read one of this tool's CSVs offline. Dynamic fit needs NumPy only.
"""

import argparse
import csv
import math
import os
import statistics
import sys
import time
from pathlib import Path


# deploy_config.h / deploy_can.c. Raw CAN position is the protocol shaft angle.
AXIS = {'LS': (0, -0.837, -1, 0x103), 'RS': (2, -0.823, +1, 0x101)}
RATIO = 6.0
DISABLED = (0, 9, 0, 9)
V9, JOG = 'TRACE,FOUR_V9', 'JOG,READY_V1'
POSE_FIELDS = 'firmware side pose tick_ms raw_rad joint_deg ref_joint_deg'.split()
TRACE_FIELDS = ('firmware command wire time_us sequence event can_id mode fault '
                'raw_position_rad raw_velocity_rad_s joint_rad joint_rad_s '
                'queued_target_raw_rad queued_target_joint_rad').split()


class BenchError(Exception):
    pass


def joint_angle(side, raw):
    _, zero, sign, _ = AXIS[side]
    return sign * (raw - zero) / RATIO


class Link:
    def __init__(self, ser):
        self.ser = ser
        self.partial = bytearray()

    def discard(self):
        self.ser.reset_input_buffer()
        self.partial.clear()

    def send(self, text):
        data = (text + '\n').encode('ascii')
        if self.ser.write(data) != len(data):
            raise BenchError('UART write incomplete')

    def line(self):
        self.partial.extend(self.ser.readline())  # a timeout may split a line
        if len(self.partial) > 2048:
            raise BenchError('Unframed UART data')
        if not self.partial.endswith(b'\n'):
            return ''
        line = self.partial.decode('ascii', errors='replace').strip()
        self.partial.clear()
        return line

    def identify(self):
        self.discard()
        for cmd, reply in [('PING', 'PONG'), ('TRACE_FOUR_INFO', V9), ('JOG_INFO', JOG)]:
            self.send(cmd)
            until = time.monotonic() + 2
            while time.monotonic() < until:
                line = self.line()
                if line == reply:
                    if cmd != 'PING':
                        return reply
                    break
                if line == 'ERR,UNKNOWN' and cmd == 'TRACE_FOUR_INFO':
                    break
            else:
                raise BenchError('No expected reply to ' + cmd)
        raise BenchError('Unsupported bench firmware')

    def poses(self, side, count=4):
        self.discard()  # operator may have spent minutes positioning the fixture
        slot = AXIS[side][0]
        out = []
        rl = None
        until = time.monotonic() + 3
        while time.monotonic() < until:
            p = self.line().split(',')
            if p[0] == 'RL' and len(p) == 21:
                rl = list(map(int, p[1:]))
            elif p[0] == 'RL_FB' and len(p) == 16 and rl and int(p[1]) == rl[0]:
                if (rl[1] != 0 or rl[4] or rl[5] != 15 or tuple(map(int, p[12:16])) != DISABLED):
                    raise BenchError('Need PREVIEW, fault=0, fresh_mask=15 and four disabled drives')
                if max(abs(int(x)) for x in p[8:12]) > 50:
                    raise BenchError('Hold the robot still before sampling (raw speed > 0.05 rad/s)')
                if out and rl[0] <= out[-1][0]:
                    raise BenchError('Board clock repeated or reset')
                out.append((rl[0], rl[10 + slot // 2] * .001))
                rl = None
                if len(out) == count:
                    if max(r for _, r in out) - min(r for _, r in out) > .01:
                        raise BenchError('Shoulder moved during pose measurement')
                    return out
        raise BenchError('No fresh time-matched RL/RL_FB pose')


def manual(link, fw, side, fp):
    w = csv.DictWriter(fp, fieldnames=POSE_FIELDS)
    w.writeheader()
    rows = []
    print(f'{side} 手动查零。固定机身，先确认四驱失能，再接触连杆。'
          '量角器测输出连杆相对机械零位的角度，向前摆为负。')
    link.poses(side)
    input('摆到机械零位并保持，按 Enter 采样：')
    pose, ref = 'zero', 0.0
    while True:
        samples = link.poses(side)
        raw = statistics.median(r for _, r in samples)
        q = math.degrees(joint_angle(side, raw))
        row = dict(firmware=fw, side=side, pose=pose, tick_ms=samples[-1][0],
                   raw_rad=raw, joint_deg=q, ref_joint_deg=ref)
        w.writerow(row)
        fp.flush()
        rows.append(row)
        print(f'CAN {raw:+.4f} rad，按固件零位与 6:1 换算 {q:+.3f}°')
        if pose == 'zero':
            print(f'机械零位与固件之差 {raw - AXIS[side][1]:+.4f} rad（CAN 轴）')
        else:
            delta = q - rows[0]['joint_deg']
            print(f'相对实测零位 {delta:+.3f}°')
            if pose == 'forward':
                print('向前方向吻合' if delta < -.05 else '方向未确认，检查运动方向和角差')
        choice = input('手动向前摆并保持 [f]，其他已知姿态 [p]，结束 [Enter]：').strip().lower()
        if not choice:
            break
        if choice not in ('f', 'p'):
            raise BenchError('Expected f, p or Enter')
        pose = 'forward' if choice == 'f' else 'other'
        value = input('输入量角器实测带符号角度（度），仅查方向可直接 Enter：').strip()
        ref = float(value) if value else ''
        if value and (not math.isfinite(ref) or (pose == 'forward' and ref >= 0)):
            raise BenchError('Forward reference must be finite and negative')
    fit_ratio(rows)


def fit_ratio(rows):
    side = rows[0]['side']
    pts = [(math.radians(float(r['ref_joint_deg'])), float(r['raw_rad'])) for r in rows
           if r['ref_joint_deg'] != '']
    if len(pts) < 2 or math.degrees(max(x for x, _ in pts) - min(x for x, _ in pts)) < .5:
        print('6:1 误差不可辨识。需要含机械零位、相距至少 0.5° 的独立输出轴角度读数。')
        return
    mx, my = (statistics.mean(s) for s in zip(*pts))
    slope = sum((x-mx)*(y-my) for x, y in pts) / sum((x-mx)**2 for x, _ in pts)
    intercept = my - slope * mx
    signed_ratio = AXIS[side][2] * slope
    print(f'{side} CAN = {intercept:+.5f} + ({slope:+.4f}) × q_reference [rad]。'
          f'按标定符号换算的传动比 {signed_ratio:.4f}，相对 6:1 偏差 {(signed_ratio/6-1)*100:+.2f}%')
    if signed_ratio <= 0:
        print('实测方向与固件符号冲突，先检查量角器基准与左右肩。')
    if len(pts) == 2:
        print('两点斜率，无法估计重复性。')
    else:
        rms = math.sqrt(statistics.mean((y-intercept-slope*x)**2 for x, y in pts))
        print(f'{len(pts)} 个姿态，CAN 角残差 RMS {rms:.5f} rad')


def run_motion(link, cmd, record):
    # A start write can reach the board even if its ACK is lost. Cover that interval.
    uncertain = True
    try:
        link.send(cmd)
        start = last_keep = time.monotonic()
        started = False
        while time.monotonic() - start < (12 if started else 2):
            now = time.monotonic()
            if now - last_keep >= .10:
                link.send('TRACE_KEEP')
                last_keep = now
            line = link.line()
            if not line.startswith(('TRACE,', 'JOG,', 'ERR,')):
                continue
            record(line)
            print(line, flush=True)
            if line in ('TRACE,REJECTED', 'TRACE,NOT_STATIONARY') and not started:
                uncertain = False
                raise BenchError(line)
            if line == 'TRACE,START':
                started = True
            elif line == 'TRACE,READY' and started:
                uncertain = False  # bench is idle. Fresh disabled telemetry checked below.
                return
            elif 'DISABLE_UNCONFIRMED' in line:
                print('失能未确认，立即使用独立断动力急停。', file=sys.stderr, flush=True)
            elif line.startswith('ERR,'):
                raise BenchError(line)
        raise BenchError('Timed out waiting for TRACE,START/READY')
    finally:
        if uncertain:
            print('中断或回包不明。立即确认独立断动力，正在请求 STOP。', file=sys.stderr, flush=True)
            link.send('STOP')  # TRACE STOP has no immediate OK acknowledgement
            link.poses(cmd.split(',')[1], count=2)
            print('收到新的四驱失能反馈。', file=sys.stderr)


def event(line):
    p = line.split(',')
    if len(p) != 12 or p[:2] != ['TRACE', 'ROW']:
        raise BenchError('Malformed single-shoulder TRACE row')
    return tuple(map(int, p[2:]))


def csv_event(fw, cmd, side, line):
    row = dict(firmware=fw, command=cmd, wire=line)
    if line.startswith('TRACE,ROW,'):
        _, us, seq, ev, can, a, b, _, mode, fault = event(line)
        row.update(time_us=us, sequence=seq, event=ev, can_id=hex(can))
        if ev == 5:
            row.update(mode=mode, fault=fault, raw_position_rad=a*1e-6, raw_velocity_rad_s=b*1e-6,
                       joint_rad=joint_angle(side, a*1e-6), joint_rad_s=AXIS[side][2]*b*1e-6/RATIO)
        elif ev == 1 and can == AXIS[side][3]:
            row.update(queued_target_raw_rad=a*1e-6, queued_target_joint_rad=joint_angle(side, a*1e-6))
    return row


def unpack(lines, side):
    headers = [l for l in lines if l.startswith('TRACE,BEGIN,')]
    ends = [l for l in lines if l.startswith('TRACE,END,')]
    if len(headers) != 1 or len(ends) != 1:
        raise BenchError('Incomplete or concatenated dump')
    meta = list(map(int, headers[0].split(',')[2:]))
    slot, zero, sign, _ = AXIS[side]
    if len(meta) != 10 or meta[:2] != [1, slot] or meta[6:] != [round(zero*1e6), 6000, sign, sign]:
        raise BenchError('Firmware trace version/axis/zero/ratio/sign mismatch')
    rows = [event(l) for l in lines if l.startswith('TRACE,ROW,')]
    if ends != [f'TRACE,END,{len(rows)}'] or meta[3] != len(rows) or any(r[0] != i for i, r in enumerate(rows)):
        raise BenchError('Trace count/index mismatch')
    if (meta[2] != 1 or any(meta[4:6]) or 'TRACE,READY' not in lines or
            'HOST,DISABLED' not in lines or any('ABORT' in l or 'UNCONFIRMED' in l or l == 'JOG,REJECTED' for l in lines)):
        raise BenchError(f'Unusable motion trace (success/count/dropped/overruns={meta[2:6]})')
    return rows


def sweep(link, fw, side, deg, fp):
    if fw != V9:
        raise BenchError('Small steps require TRACE,FOUR_V9. Legacy JOG offers only 30/60 degrees.')
    cmd = f'TRACE_START,{side},{deg}'
    w = csv.DictWriter(fp, fieldnames=TRACE_FIELDS)
    w.writeheader()
    lines = []

    def record(line):
        w.writerow(csv_event(fw, cmd, side, line))
        lines.append(line)

    print(f'{side} 从固件机械零位向前 {deg}°，回到启动姿态。速度参数为关节侧 0.020 rad/s。'
          '支撑机身、轮子悬空、双肩可自由运动，清空连杆行程，手放在独立断动力急停上。')
    if input(f'确认手动零位和方向后输入 MOVE {side}：').strip() != f'MOVE {side}':
        raise BenchError('Motion cancelled before start')
    samples = link.poses(side)
    if any(abs(raw - AXIS[side][1]) > .10 for _, raw in samples):
        raise BenchError('Selected shoulder outside 0.10 raw rad firmware zero window')
    print('运动期间可按 Ctrl-C 请求 STOP，串口失联时用独立急停。', flush=True)
    run_motion(link, cmd, record)
    try:
        link.poses(side, count=2)
    except (BenchError, OSError) as exc:
        print(f'未能确认四驱已静止失能，请立即独立断动力。{exc}', file=sys.stderr, flush=True)
        record('HOST,DISABLE_UNCONFIRMED')
    else:
        record('HOST,DISABLED')
    link.send('TRACE_DUMP')
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        line = link.line()
        if line.startswith('TRACE,'):
            record(line)
            if line.startswith(('TRACE,END,', 'TRACE,NO_CAPTURE')):
                break
    fp.flush()
    rows = unpack(lines, side)
    print(f'已记录 {len(rows)} 条 STM32 事件，四驱失能已确认。')


def series(rows, side):
    cmd_id = AXIS[side][3]
    pending, cmd, fb = {}, [], []
    for _, us, seq, ev, can, a, b, _, mode, fault in rows:
        t = us * 1e-6
        if ev == 1 and can == cmd_id:
            if seq in pending or b != 120000:
                raise BenchError('Unexpected position command sequence or speed ceiling')
            pending[seq] = joint_angle(side, a*1e-6)
        elif ev == 2 and can == cmd_id:
            if seq not in pending:
                raise BenchError('TX_OK without matching queued target')
            q = pending.pop(seq)
            if not cmd or q != cmd[-1][1]:
                cmd.append((t, q))
        elif ev in (3, 4, 6, 7) and can == cmd_id:
            raise BenchError('Position CAN transmission failed/cancelled')
        elif ev == 5 and mode == 1 and not fault:
            fb.append((t, joint_angle(side, a*1e-6), AXIS[side][2]*b*1e-6/RATIO))
    if pending or len(cmd) < 3 or len(fb) < 20:
        raise BenchError('Need paired CAN targets, outward and return edges, and enabled feedback')
    return cmd, fb


def fit_dynamic(cmd, fb):
    """Profile delay in v=clip(k*(target(t-delay)-q(t)), +/-cap). For each
    delay the globally best clipped-line LS fit is found over all breakpoints.
    Sorting by |e| splits linear and capped samples. Their independent LS
    optima apply if the breakpoint lies between them, else it is at an edge.
    """
    import numpy as np

    ct, u = np.asarray(cmd).T
    t, q, v = np.asarray(fb).T
    if np.any(np.diff(t) < 0) or np.any(np.diff(ct) <= 0):
        raise BenchError('Non-monotonic board time')
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        raise BenchError('Unresolved feedback cadence')
    max_delay = .150
    keep = t >= ct[0] + max_delay  # same samples at every trial delay; preserve first edge
    if ct[1] - ct[0] < max_delay:
        # Pre-enable target is the measured hold position, as sent in jog_start.
        keep = t >= ct[0]
    t, q, v = t[keep], q[keep], v[keep]
    if len(q) < 20 or np.ptp(q) < .001 or np.ptp(u) < .001 or min(v) >= 0 or max(v) <= 0:
        raise BenchError('Insufficient bidirectional motion for a dynamics fit')
    delays = np.linspace(0, max_delay, 1 + math.ceil(max_delay/max(.001, dt/2)))
    vv = v @ v
    profile = []
    for delay in delays:
        e = u[np.maximum(0, ct.searchsorted(t-delay, side='right')-1)] - q
        order = np.argsort(abs(e))
        x, y = abs(e[order]), np.sign(e[order])*v[order]
        # SSE = vv - 2*k*sum(x*y) + k^2*sum(x^2) in the linear region,
        # with an analogous constant-cap term in the saturated region.
        xx, xy = np.cumsum(x*x), np.cumsum(x*y)
        n = np.arange(len(x)-1, -1, -1)
        sy = np.sum(y) - np.cumsum(y)
        k = np.maximum(0, xy/np.maximum(xx, 1e-30))
        cap = np.maximum(0, sy/np.maximum(n, 1))
        k0 = k[-1]
        linear = max(0., vv - k0*xy[-1])
        # Linear-only and pure-cap optima plus each split and its boundary.
        scores = [(linear, k0, np.inf)]
        positive = x > 0
        c0 = max(0., np.mean(y[positive])) if positive.any() else 0.
        pure = max(0., vv - c0*np.sum(y[positive]))
        scores.append((pure, np.inf, c0))
        valid = (n > 0) & (k*x <= cap) & (cap <= k*np.r_[x[1:], x[-1]])
        if valid.any():
            cost = np.where(valid, vv - k*xy - cap*sy, np.inf)
            i = cost.argmin()
            scores.append((max(0., cost[i]), k[i], cap[i]))
        kb = np.maximum(0, (xy+x*sy)/np.maximum(xx+n*x*x, 1e-30))
        cost = vv - kb*(xy+x*sy)
        i = cost.argmin()
        scores.append((max(0., cost[i]), kb[i], kb[i]*x[i]))
        score, gain, limit = min(scores, key=lambda s: s[0])
        profile.append((math.sqrt(score/len(t)), gain, limit, math.sqrt(linear/len(t)), math.sqrt(pure/len(t))))
    p = np.array(profile)
    i = p[:, 0].argmin()
    rms, gain, limit = p[i, :3]
    signal = math.sqrt(vv/len(v))
    if rms >= .5*signal:
        raise BenchError(f'Poor velocity fit (RMSE {rms:.5f}, signal RMS {signal:.5f} rad/s)')
    tol = max(.02*signal, .12*rms, 1e-6)
    plausible = delays[p[:, 0] <= rms+tol]
    e = abs(u[np.maximum(0, ct.searchsorted(t-delays[i], side='right')-1)] - q)
    enough = max(5, len(e)//50)
    lin = np.isfinite(gain) and np.sum((e*gain > tol) & (e*gain < .95*limit)) >= enough
    sat = np.isfinite(limit) and np.sum((e > 0) & (e > 1.05*limit/max(gain, 1e-12))) >= enough
    gain_ok = lin and p[:, 4].min() > rms+tol
    cap_ok = sat and p[:, 3].min() > rms+tol
    print(f'板上反馈中位间隔 {dt*1000:.1f} ms，{len(t)} 个使能样本，速度 RMSE {rms:.5f} rad/s')
    print(f'gain = {gain:.3f} s^-1' if gain_ok else 'gain 不可辨识，比例区激励不足')
    print(f'本次有效 speed limit = {limit:.4f} rad/s（关节侧）' if cap_ok else
          f'speed limit 不可辨识，未区分出饱和平台。实测速率 |v| P95 = {np.percentile(abs(v),95):.4f} rad/s')
    lo, hi = plausible[[0,-1]]*1000
    print(f'有效 delay 近优范围 {lo:.1f}–{hi:.1f} ms（速度 RMSE 容差 {tol:.5f} rad/s）')
    if hi >= 149.99 or hi-lo > max(20., dt*2000) or lo == 0:
        print('delay 点值不可分辨，范围含零、过宽或触及 150 ms 搜索边界。')
    else:
        print(f'有效 delay ≈ {delays[i]*1000:.1f} ms，含 CAN 发送结果至反馈上报的延迟。')
    print('速度参数为 0.120 raw rad/s（按 6:1 为 0.020 joint rad/s）。驱动全速上限需另测。'
          '传动比误差需 manual 的独立量角器读数。')


def fit(path):
    with path.open(newline='', encoding='utf-8-sig') as fp:
        reader = csv.DictReader(fp)
        rows = list(reader)
        if not rows:
            raise BenchError('Empty capture')
        if reader.fieldnames == POSE_FIELDS and len({r['side'] for r in rows}) == 1:
            fit_ratio(rows)
        elif reader.fieldnames == TRACE_FIELDS and len({(r['command'], r['firmware']) for r in rows}) == 1:
            name, side, deg = rows[0]['command'].split(',')
            if name != 'TRACE_START' or side not in AXIS or deg not in ('1','2') or rows[0]['firmware'] != V9:
                raise BenchError('Unsupported command or firmware')
            fit_dynamic(*series(unpack([r['wire'] for r in rows], side), side))
        else:
            raise BenchError('Expected one manual or sweep CSV from shoulder_align_bench')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = ap.add_subparsers(dest='mode', required=True)
    for mode, desc in [('manual', '只读手动查零、方向与传动比'), ('sweep', '固件 A 单肩慢速向前再返回')]:
        parser = subs.add_parser(mode, help=desc, description=desc)
        parser.add_argument('--side', choices=AXIS, required=True)
        parser.add_argument('--port', default='/dev/ttyTHS1', help='NX UART at 115200 8N1')
        parser.add_argument('--out', type=Path, required=True, help='New CSV path (never overwrite)')
        if mode == 'sweep':
            parser.add_argument('--degrees', type=int, choices=(1, 2), default=1)
    subs.add_parser('fit', help='离线读取 manual 或 sweep CSV').add_argument('csv', type=Path)
    args = ap.parse_args()
    if args.mode == 'fit':
        fit(args.csv)
        return
    if not sys.stdin.isatty():
        raise BenchError('Interactive terminal required for bench operations')
    import serial
    with serial.Serial(args.port, 115200, timeout=.025, write_timeout=.1,
                       exclusive=True if os.name == 'posix' else None) as ser:
        link = Link(ser)
        fw = link.identify()
        print(f'Board {fw}')
        with args.out.open('x', newline='', encoding='utf-8') as fp:
            print(f'CSV {args.out.resolve()}')
            if args.mode == 'manual':
                manual(link, fw, args.side, fp)
            else:
                sweep(link, fw, args.side, args.degrees, fp)


if __name__ == '__main__':
    try:
        main()
    except (BenchError, OSError, ValueError, ImportError, EOFError, KeyboardInterrupt) as exc:
        sys.exit(f'Stopped. {exc or type(exc).__name__}')
