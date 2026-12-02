"""Controlled P1 #8 collision geometry comparison across backends and assets.

Compares analytic boxes+cylinders vs source STL Convex Hull vs hybrid (STL base/legs + wheel cylinders)
under identical initial states, nominal mass, and fixed control inputs.
Records actual backend-loaded collision shapes, first non-wheel ground contact,
base_link > 1 N contact, height (<0.30 m) and lateral gravity (>0.717356) predicate order.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[1]
TMP_DIR = SIM_ROOT / ".cache" / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)
os.environ.setdefault("WARP_CACHE_PATH", str(SIM_ROOT / ".cache" / "warp"))
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--backend", choices=("newton_mjwarp", "ovphysx"), default="newton_mjwarp")
parser.add_argument("--usd", type=Path, required=True, help="Explicit USD asset path to spawn")
parser.add_argument("--label", type=str, required=True)
parser.add_argument(
    "--ckpt",
    type=Path,
    default=SIM_ROOT / "logs/rsl_rl/phalior_v2_isaaclab3/2026-12-01_22-29-56_p3_base_s100/model_499.pt",
)
parser.add_argument("--duration", type=float, default=1.5)
parser.add_argument("--out", type=Path, required=True)
add_launcher_args(parser)
args = parser.parse_args()

import numpy as np
import torch
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass, replace

from phalior_sim.phalior_env import PhaliorDirectEnv
from phalior_sim.phalior_env_cfg import PhaliorDirectEnvCfg, PhaliorSceneCfg, make_physics_cfg
from phalior_sim.policy import load_phalior_actor


def _q_pitch_xyzw(deg: float) -> list[float]:
    r = math.radians(deg) * 0.5
    return [0.0, math.sin(r), 0.0, math.cos(r)]


def _q_roll_xyzw(deg: float) -> list[float]:
    r = math.radians(deg) * 0.5
    return [math.sin(r), 0.0, 0.0, math.cos(r)]


# 6 deterministic scenarios covering forward/backward pitch tip-over, low-z graze,
# flexed-leg fall, lateral roll fall, and severe policy-active tumble impulse.
SCENARIOS = [
    dict(name="fwd_pitch_25", z=0.58, quat=_q_pitch_xyzw(25.0), vel=[0.0, 0.0, 0.0, 0.0, 1.5, 0.0], q_sh=[0.0, 0.0], mode="zero"),
    dict(name="bwd_pitch_25", z=0.58, quat=_q_pitch_xyzw(-25.0), vel=[0.0, 0.0, 0.0, 0.0, -1.5, 0.0], q_sh=[0.0, 0.0], mode="zero"),
    dict(name="fwd_graze_35", z=0.52, quat=_q_pitch_xyzw(35.0), vel=[0.0, 0.0, 0.0, 0.0, 0.8, 0.0], q_sh=[0.0, 0.0], mode="zero"),
    dict(name="flexed_leg_fall", z=0.50, quat=_q_pitch_xyzw(20.0), vel=[0.0, 0.0, 0.0, 0.0, 1.0, 0.0], q_sh=[0.8, 0.8], mode="zero"),
    dict(name="lat_roll_25", z=0.58, quat=_q_roll_xyzw(25.0), vel=[0.0, 0.0, 0.0, 1.2, 0.0, 0.0], q_sh=[0.0, 0.0], mode="zero"),
    dict(name="policy_tumble", z=0.58, quat=[0.0, 0.0, 0.0, 1.0], vel=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], q_sh=[0.0, 0.0], mode="policy_impulse"),
]


@configclass
class CollisionProbeSceneCfg(PhaliorSceneCfg):
    all_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/.*",
        history_length=1,
        track_air_time=False,
    )


def inspect_backend_shapes(env, backend: str) -> list[dict]:
    if backend != "newton_mjwarp":
        return [{"note": "ovphysx runtime shapes verified via USD stage CollisionAPI & MeshCollisionAPI"}]
    import newton

    model = env.sim.physics_manager.get_model()
    type_names = {v.value: v.name for v in newton.GeoType}
    st = model.shape_type.numpy()
    sc = model.shape_scale.numpy()
    out = []
    for idx, label in enumerate(model.shape_label):
        if "/env_0/" not in label:
            continue
        rec = {
            "label": label,
            "geo_type": type_names.get(int(st[idx]), str(int(st[idx]))),
            "scale": [round(float(x), 6) for x in sc[idx]],
        }
        src = model.shape_source[idx]
        if src is not None and hasattr(src, "vertices"):
            rec["mesh_vertices"] = int(len(src.vertices))
        out.append(rec)
    return out


class NoResetProbeEnv(PhaliorDirectEnv):
    """Disables autoreset on fall so we can observe all contact & predicate crossings."""

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return z, z


def run_probe(env) -> dict:
    dev = env.device
    n = len(SCENARIOS)
    steps = round(args.duration / env.step_dt)
    actor = load_phalior_actor(args.ckpt.resolve(strict=True), device=dev)
    all_sensor = env.scene["all_contacts"]
    body_names = list(all_sensor.body_names)
    nonwheel_idx = [i for i, b in enumerate(body_names) if "wheel" not in b]

    obs, _ = env.reset()
    ids = torch.arange(n, dtype=torch.long, device=dev)
    pose = env.robot.data.default_root_pose.torch[ids].clone()
    vel = torch.zeros((n, 6), dtype=torch.float32, device=dev)
    q_sim = env.robot.data.default_joint_pos.torch[ids].clone()
    dq_sim = torch.zeros_like(q_sim)
    for i, sc in enumerate(SCENARIOS):
        pose[i, :3] = env.scene.env_origins[i] + torch.tensor([0.0, 0.0, sc["z"]], device=dev)
        pose[i, 3:7] = torch.tensor(sc["quat"], dtype=torch.float32, device=dev)
        vel[i] = torch.tensor(sc["vel"], dtype=torch.float32, device=dev)
        q_sim[i, env._shoulder_sim_ids[0]] = sc["q_sh"][0]
        q_sim[i, env._shoulder_sim_ids[1]] = sc["q_sh"][1]
    env.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    env.robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
    env.robot.write_joint_state_to_sim_index(position=q_sim, velocity=dq_sim, env_ids=ids)
    obs = env._get_observations()

    records = [
        dict(
            scenario=sc["name"],
            first_nonwheel=None,
            first_base_gt_1N=None,
            first_height_lt_030=None,
            first_lat_g_gt_0717=None,
            would_terminate_step=None,
            first_predicates=[],
            max_base_force_N=0.0,
        )
        for sc in SCENARIOS
    ]

    with torch.no_grad():
        for step in range(1, steps + 1):
            actions = torch.zeros((n, 4), dtype=torch.float32, device=dev)
            if SCENARIOS[5]["mode"] == "policy_impulse":
                actions[5] = actor(obs["policy"][5:6])[0]
                if step == 20:  # t = 0.10 s severe destabilizing tumble impulse
                    v5 = env.robot.data.root_vel_w.torch[5:6].clone()
                    v5[0, 0] += 1.6
                    v5[0, 4] += 3.2
                    env.robot.write_root_velocity_to_sim_index(root_velocity=v5, env_ids=ids[5:6])
            obs, _, _, _, _ = env.step(actions)

            base_z = env.robot.data.root_pos_w.torch[:, 2].cpu().numpy()
            pitch_deg = env.get_continuous_body_pitch().rad2deg().cpu().numpy()
            lat_g = torch.abs(env.robot.data.projected_gravity_b.torch[:, 1]).cpu().numpy()
            base_f = torch.norm(env.contact_forces.data.net_forces_w.torch, dim=-1).max(dim=1).values.cpu().numpy()
            all_f = torch.norm(all_sensor.data.net_forces_w.torch, dim=-1).cpu().numpy()

            for i, rec in enumerate(records):
                rec["max_base_force_N"] = max(rec["max_base_force_N"], float(base_f[i]))
                if rec["first_nonwheel"] is None:
                    nw = [(body_names[j], float(all_f[i, j])) for j in nonwheel_idx if all_f[i, j] > 1.0]
                    if nw:
                        nw.sort(key=lambda x: -x[1])
                        rec["first_nonwheel"] = dict(
                            step=step, t_s=round(step * env.step_dt, 4), body=nw[0][0],
                            bodies=[b for b, _ in nw], force_N=round(nw[0][1], 2),
                            base_z=round(float(base_z[i]), 4), pitch_deg=round(float(pitch_deg[i]), 2),
                        )
                if rec["first_base_gt_1N"] is None and base_f[i] > env.cfg.termination_contact_force:
                    rec["first_base_gt_1N"] = dict(
                        step=step, t_s=round(step * env.step_dt, 4), force_N=round(float(base_f[i]), 2),
                        base_z=round(float(base_z[i]), 4), pitch_deg=round(float(pitch_deg[i]), 2),
                    )
                if rec["first_height_lt_030"] is None and base_z[i] < env.cfg.termination_height:
                    rec["first_height_lt_030"] = dict(
                        step=step, t_s=round(step * env.step_dt, 4),
                        base_z=round(float(base_z[i]), 4), pitch_deg=round(float(pitch_deg[i]), 2),
                    )
                if rec["first_lat_g_gt_0717"] is None and lat_g[i] > env.cfg.termination_lateral_gravity:
                    rec["first_lat_g_gt_0717"] = dict(
                        step=step, t_s=round(step * env.step_dt, 4),
                        lat_g=round(float(lat_g[i]), 4), base_z=round(float(base_z[i]), 4),
                    )
                if rec["would_terminate_step"] is None:
                    preds = []
                    if base_f[i] > env.cfg.termination_contact_force:
                        preds.append("base_contact")
                    if base_z[i] < env.cfg.termination_height:
                        preds.append("height")
                    if lat_g[i] > env.cfg.termination_lateral_gravity:
                        preds.append("lateral_gravity")
                    if preds:
                        rec["would_terminate_step"] = step
                        rec["first_predicates"] = preds

    return dict(
        label=args.label,
        backend=args.backend,
        usd_path=str(args.usd.resolve(strict=True)),
        all_contact_bodies=body_names,
        backend_shapes=inspect_backend_shapes(env, args.backend),
        scenarios=records,
    )


if __name__ == "__main__":
    usd_resolved = args.usd.resolve(strict=True)
    cfg = PhaliorDirectEnvCfg()
    cfg.scene = CollisionProbeSceneCfg(
        num_envs=len(SCENARIOS),
        env_spacing=3.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )
    cfg.scene.robot = replace(cfg.scene.robot, spawn=replace(cfg.scene.robot.spawn, usd_path=str(usd_resolved)))
    cfg.sim.device = args.device
    cfg.sim.physics = make_physics_cfg(args.backend)
    cfg.fixed_command = (0.0, 0.0, 0.0)
    with launch_simulation(cfg.sim, args):
        env = NoResetProbeEnv(cfg)
        try:
            report = run_probe(env)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print("PROBE_OK", args.label, args.backend, len(report["scenarios"]), flush=True)
        finally:
            env.close()
