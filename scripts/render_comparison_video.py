"""Render a side-by-side MuJoCo comparison MP4 between two Phalior v2 checkpoints.

Usage (from D:\\IsaacLab):
  uv run --no-sync python D:\\__Wheel\\Code\\sim\\scripts\\render_comparison_video.py \
      --left-ckpt D:\\__Wheel\\model_11500.pt --left-label "Legacy IsaacGym (model_11500)" \
      --right-ckpt <new_ckpt.pt> --right-label "Isaac Lab 3.0 (s100/model_499)" \
      --out D:\\__Wheel\\docs\\compare_model11500_vs_isaaclab3.mp4
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

SIM_ROOT = Path(__file__).resolve().parents[1]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from phalior_sim.actuators import PhaliorActuatorParams, PhaliorShoulderServo, PhaliorWheelActuator
from phalior_sim.policy import load_phalior_actor

DEFAULT_MJCF = SIM_ROOT / "assets" / "phalior_v2" / "phalior_v2.xml"
SCENARIOS = (
    ("STAND (vx=0.0, wz=0.0)", 0.0, 0.0, True),
    ("FWD (vx=+0.3 m/s)", 0.3, 0.0, False),
    ("REV (vx=-0.3 m/s)", -0.3, 0.0, False),
    ("YAW (wz=+0.4 rad/s)", 0.0, 0.4, False),
)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def projected_gravity_body(q_wxyz: np.ndarray) -> np.ndarray:
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, q_wxyz)
    return mat.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)


class RolloutInstance:
    def __init__(self, model: mujoco.MjModel, actor: torch.nn.Module) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.actor = actor
        self.dt = float(model.opt.timestep)
        self.params = PhaliorActuatorParams()
        self.wheel_act = PhaliorWheelActuator(1, self.dt, "cpu", self.params)
        self.shoulder_act = PhaliorShoulderServo(1, self.dt, "cpu", self.params)
        self.actions = np.zeros(4, dtype=np.float32)
        self.cmd_scale = np.array([2.0, 0.25, 1.0], dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [0.0, 0.0, 0.58]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)
        self.wheel_act.reset()
        self.shoulder_act.reset(initial_pos=torch.zeros((1, 2), dtype=torch.float32))
        self.actions[:] = 0.0

    def step_policy(self, cmd_vx: float, cmd_wz: float, decimation: int = 5) -> dict:
        d = self.data
        ang_vel_b = d.qvel[3:6].astype(np.float32)
        g_b = projected_gravity_body(d.qpos[3:7]).astype(np.float32)
        q_dof = d.qpos[7:11].astype(np.float32)
        dq_dof = d.qvel[6:10].astype(np.float32)
        dof_pos_obs = q_dof.copy()
        dof_pos_obs[[1, 3]] = 0.0

        cmd = np.array([cmd_vx, cmd_wz, 0.0], dtype=np.float32)
        obs = np.concatenate([ang_vel_b * 0.25, g_b, cmd * self.cmd_scale, dof_pos_obs, dq_dof * 0.05, self.actions])
        obs = np.clip(obs, -100.0, 100.0).astype(np.float32)
        with torch.no_grad():
            raw = self.actor(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
        self.actions = np.clip(raw, -2.0, 2.0)

        for _ in range(decimation):
            v_sh = self.shoulder_act.step(
                torch.tensor([[self.actions[0], self.actions[2]]], dtype=torch.float32),
                torch.tensor([[d.qpos[7], d.qpos[9]]], dtype=torch.float32),
            ).squeeze(0).numpy()
            tau_w = self.wheel_act.step(
                torch.tensor([[self.actions[1], self.actions[3]]], dtype=torch.float32),
                torch.tensor([[d.qvel[7], d.qvel[9]]], dtype=torch.float32),
            ).squeeze(0).numpy()
            d.ctrl[0], d.ctrl[1], d.ctrl[2], d.ctrl[3] = float(v_sh[0]), float(tau_w[0]), float(v_sh[1]), float(tau_w[1])
            mujoco.mj_step(self.model, d)

        g_after = projected_gravity_body(d.qpos[3:7])
        pitch_deg = math.degrees(math.atan2(float(g_after[0]), -float(g_after[2])))
        mat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat, d.qpos[3:7])
        fwd_xy = mat.reshape(3, 3)[:2, 0]
        fwd_xy = fwd_xy / (np.linalg.norm(fwd_xy) + 1e-5)
        vx = float(np.dot(d.qvel[0:2], fwd_xy))
        return {
            "vx": vx,
            "wz": float(d.qvel[5]),
            "pitch_deg": pitch_deg,
            "asym_deg": math.degrees(abs(float(d.qpos[7] - d.qpos[9]))),
            "x": float(d.qpos[0]),
            "y": float(d.qpos[1]),
        }


def make_camera(pos_xy: tuple[float, float], fixed_world: bool) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.05
    cam.elevation = -18.0
    cam.azimuth = 135.0
    if fixed_world:
        cam.lookat[:] = [0.25, 0.0, 0.42]
    else:
        cam.lookat[:] = [pos_xy[0], pos_xy[1], 0.42]
    return cam


def compose_frame(
    img_l: np.ndarray,
    img_r: np.ndarray,
    left_label: str,
    right_label: str,
    scen_title: str,
    t_s: float,
    m_l: dict,
    m_r: dict,
    fonts: tuple,
) -> bytes:
    f_title, f_sub, f_hud = fonts
    h, w, _ = img_l.shape
    header_h = 54
    canvas = Image.new("RGB", (w * 2 + 4, h + header_h), (18, 20, 26))
    canvas.paste(Image.fromarray(img_l), (0, header_h))
    canvas.paste(Image.fromarray(img_r), (w + 4, header_h))

    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle([0, 0, w * 2 + 4, header_h], fill=(20, 24, 34, 255))
    draw.text((18, 12), f"Scenario: {scen_title}   |   t = {t_s:4.2f} s", fill=(245, 248, 255), font=f_title)
    draw.text((w * 2 - 255, 16), "Native MuJoCo (1 kHz)", fill=(160, 180, 210), font=f_sub)

    for ox, label, m, accent in (
        (0, left_label, m_l, (255, 145, 110)),
        (w + 4, right_label, m_r, (110, 235, 165)),
    ):
        draw.rectangle([ox + 10, header_h + 10, ox + w - 10, header_h + 44], fill=(15, 18, 25, 195))
        draw.text((ox + 20, header_h + 16), label, fill=accent, font=f_sub)

        hud_y = header_h + h - 78
        draw.rectangle([ox + 10, hud_y, ox + w - 10, header_h + h - 10], fill=(15, 18, 25, 205))
        line1 = f"vx: {m['vx']:+.3f} m/s   wz: {m['wz']:+.3f} rad/s"
        line2 = f"pitch: {m['pitch_deg']:+5.2f} deg  asym: {m['asym_deg']:4.2f} deg  x: {m['x']:+.2f} m"
        draw.text((ox + 20, hud_y + 10), line1, fill=(245, 248, 255), font=f_hud)
        draw.text((ox + 20, hud_y + 38), line2, fill=(205, 220, 235), font=f_hud)

    return np.asarray(canvas, dtype=np.uint8).tobytes()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    ap.add_argument("--left-ckpt", type=Path, required=True)
    ap.add_argument("--left-label", type=str, default="Legacy IsaacGym (model_11500)")
    ap.add_argument("--right-ckpt", type=Path, required=True)
    ap.add_argument("--right-label", type=str, default="Isaac Lab 3.0 (s100/model_499)")
    ap.add_argument("--duration", type=float, default=5.0, help="Seconds per scenario")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg executable not found in PATH.")

    model = mujoco.MjModel.from_xml_path(str(args.mjcf))
    actor_l = load_phalior_actor(args.left_ckpt, device="cpu")
    actor_r = load_phalior_actor(args.right_ckpt, device="cpu")
    sim_l = RolloutInstance(model, actor_l)
    sim_r = RolloutInstance(model, actor_r)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    fonts = (load_font(22), load_font(18), load_font(17))

    out_w, out_h = args.width * 2 + 4, args.height + 54
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{out_w}x{out_h}", "-pix_fmt", "rgb24", "-r", str(args.fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
        str(args.out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    policy_hz = 200
    steps_per_frame = max(1, round(policy_hz / args.fps))
    total_frames = int(round(args.duration * args.fps))

    for scen_title, cmd_vx, cmd_wz, fixed_cam in SCENARIOS:
        sim_l.reset()
        sim_r.reset()
        m_l = {"vx": 0.0, "wz": 0.0, "pitch_deg": 0.0, "asym_deg": 0.0, "x": 0.0, "y": 0.0}
        m_r = dict(m_l)
        for frame_idx in range(total_frames):
            for _ in range(steps_per_frame):
                m_l = sim_l.step_policy(cmd_vx, cmd_wz)
                m_r = sim_r.step_policy(cmd_vx, cmd_wz)
            renderer.update_scene(sim_l.data, camera=make_camera((m_l["x"], m_l["y"]), fixed_cam))
            img_l = renderer.render().copy()
            renderer.update_scene(sim_r.data, camera=make_camera((m_r["x"], m_r["y"]), fixed_cam))
            img_r = renderer.render().copy()
            t_s = (frame_idx + 1) / args.fps
            proc.stdin.write(compose_frame(img_l, img_r, args.left_label, args.right_label, scen_title, t_s, m_l, m_r, fonts))

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    renderer.close()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (rc={rc}):\n{err}")
    print(f"[VIDEO] Saved {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
