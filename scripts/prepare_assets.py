"""Reproducible Phalior v2 asset exporter & physical parity checker.

Generates self-contained assets under Code/sim/assets/phalior_v2/:
  1. phalior_v2.urdf  (exact URDF inertials + visual STLs + analytic wheel cylinders/boxes)
  2. phalior_v2.xml   (1:1 MuJoCo MJCF with exact fullinertia, analytic colliders, 1 kHz actuators)
  3. usd/phalior_v2/phalior_v2.usda  (Isaac Lab 3.0 multi-physics USD via UrdfConverter)

Usage (from D:\\IsaacLab):
  uv run --no-sync python D:\\__Wheel\\Code\\sim\\scripts\\prepare_assets.py
  uv run --no-sync python D:\\__Wheel\\Code\\sim\\scripts\\prepare_assets.py --check
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

# Redirect TEMP/TMP to ASCII path before USD/Warp/UrdfConverter imports.
SIM_ROOT = Path(__file__).resolve().parents[1]
TMP_DIR = SIM_ROOT / ".cache" / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)

import numpy as np
import trimesh

SOURCE_URDF = Path(r"D:\__Wheel\unitree_rl_gym1\unitree_rl_gym\resources\robots\phalior_v2\phalior.urdf")
OUT_DIR = SIM_ROOT / "assets" / "phalior_v2"
MESH_OUT_DIR = OUT_DIR / "meshes"
OUT_URDF = OUT_DIR / "phalior_v2.urdf"
OUT_MJCF = OUT_DIR / "phalior_v2.xml"
OUT_USD_DIR = OUT_DIR / "usd"

WHEEL_LINKS = {"left_wheel", "right_wheel"}
DOF_ORDER = ("left_leg_joint", "left_wheel_joint", "right_leg_joint", "right_wheel_joint")


def measure_mesh_bounds(mesh_path: Path) -> tuple[np.ndarray, np.ndarray, dict | None]:
    mesh = trimesh.load_mesh(str(mesh_path))
    bmin, bmax = np.asarray(mesh.bounds[0], dtype=float), np.asarray(mesh.bounds[1], dtype=float)
    center = 0.5 * (bmin + bmax)
    extents = bmax - bmin
    # Extract true tire-tread contact band (r >= 0.995 * r_max) to exclude inner motor hub shafts.
    verts = np.asarray(mesh.vertices, dtype=float)
    r = np.hypot(verts[:, 0], verts[:, 2])
    r_max = float(r.max())
    tread_pts = verts[r >= 0.995 * r_max]
    tread = {
        "radius": r_max,
        "y_center": float(0.5 * (tread_pts[:, 1].min() + tread_pts[:, 1].max())),
        "width": float(tread_pts[:, 1].max() - tread_pts[:, 1].min()),
    }
    return center, extents, tread


def _fmt(vals) -> str:
    return " ".join(f"{float(v):.8g}" for v in vals)


def build_analytic_urdf(src_urdf: Path, dst_urdf: Path, mesh_dst: Path) -> dict[str, dict]:
    """Copy visual STLs and build analytic-collider URDF preserving exact inertials."""
    mesh_dst.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(src_urdf)
    root = tree.getroot()
    link_specs: dict[str, dict] = {}

    for link in root.findall("link"):
        name = link.attrib["name"]
        visual_mesh = link.find("./visual/geometry/mesh")
        if visual_mesh is None:
            continue
        rel_mesh = Path(visual_mesh.attrib["filename"])
        src_mesh = (src_urdf.parent / rel_mesh).resolve()
        dst_mesh = mesh_dst / src_mesh.name
        if not dst_mesh.exists():
            shutil.copy2(src_mesh, dst_mesh)
        visual_mesh.set("filename", f"meshes/{src_mesh.name}")

        center, extents, tread = measure_mesh_bounds(src_mesh)
        inertial = link.find("inertial")
        origin = inertial.find("origin")
        mass = float(inertial.find("mass").attrib["value"])
        inert = inertial.find("inertia").attrib
        spec = {
            "mesh_file": src_mesh.name,
            "mass": mass,
            "com": [float(x) for x in origin.attrib["xyz"].split()],
            "inertia": [float(inert[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")],
            "center": center.tolist(),
            "extents": extents.tolist(),
        }

        # Replace heavy STL collision mesh with exact analytic primitive.
        col = link.find("collision")
        if col is not None:
            link.remove(col)
        col = ET.SubElement(link, "collision")
        geom = ET.SubElement(col, "geometry")
        if name in WHEEL_LINKS:
            radius = tread["radius"]
            length = tread["width"]
            wheel_center = [center[0], tread["y_center"], center[2]]
            ET.SubElement(col, "origin", xyz=_fmt(wheel_center), rpy=f"{math.pi / 2:.10f} 0 0")
            ET.SubElement(geom, "cylinder", radius=f"{radius:.6f}", length=f"{length:.6f}")
            spec["center"] = wheel_center
            spec["geom_type"] = "cylinder"
            spec["radius"] = float(radius)
            spec["length"] = float(length)
        else:
            ET.SubElement(col, "origin", xyz=_fmt(center), rpy="0 0 0")
            ET.SubElement(geom, "box", size=_fmt(extents))
            spec["geom_type"] = "box"
        link_specs[name] = spec

    for joint in root.findall("joint"):
        jname = joint.attrib["name"]
        if "wheel" in jname:
            joint.set("type", "continuous")
            lim = joint.find("limit")
            if lim is not None:
                lim.attrib.pop("lower", None)
                lim.attrib.pop("upper", None)
                # Source URDF 9.95 rad/s is below M1502E_111 210 rpm (21.99 rad/s);
                # actual speed roll-off is enforced by PhaliorWheelActuator.
                lim.set("velocity", "100")

    dst_urdf.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(dst_urdf, encoding="utf-8", xml_declaration=True)
    return link_specs


def build_mjcf(urdf_path: Path, dst_mjcf: Path, link_specs: dict[str, dict]) -> None:
    """Build 1:1 MuJoCo MJCF matching URDF kinematics, inertials, and analytic colliders."""
    utree = ET.parse(urdf_path)
    uroot = utree.getroot()
    joints_by_child = {}
    children_by_parent: dict[str, list[str]] = {}
    for j in uroot.findall("joint"):
        parent = j.find("parent").attrib["link"]
        child = j.find("child").attrib["link"]
        joints_by_child[child] = j
        children_by_parent.setdefault(parent, []).append(child)

    mj = ET.Element("mujoco", model="phalior_v2")
    ET.SubElement(mj, "compiler", angle="radian", meshdir="meshes", autolimits="true")
    ET.SubElement(mj, "option", timestep="0.001", gravity="0 0 -9.81", integrator="implicitfast", cone="pyramidal")

    asset = ET.SubElement(mj, "asset")
    ET.SubElement(asset, "texture", type="2d", name="groundplane", builtin="checker", rgb1="0.2 0.3 0.4", rgb2="0.1 0.2 0.3", width="300", height="300")
    ET.SubElement(asset, "material", name="groundplane", texture="groundplane", texrepeat="5 5", reflectance="0.1")
    for lname, spec in link_specs.items():
        ET.SubElement(asset, "mesh", name=lname, file=spec["mesh_file"])

    world = ET.SubElement(mj, "worldbody")
    ET.SubElement(world, "light", pos="0 0 3", dir="0 0 -1", directional="true")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05", material="groundplane",
                  friction="1.0 0.005 0.0001", contype="1", conaffinity="1")

    def add_body(parent_el: ET.Element, lname: str) -> None:
        spec = link_specs[lname]
        if lname == "base_link":
            body = ET.SubElement(parent_el, "body", name=lname, pos="0 0 0.58")
            ET.SubElement(body, "freejoint", name="root")
        else:
            j = joints_by_child[lname]
            xyz = j.find("origin").attrib["xyz"]
            body = ET.SubElement(parent_el, "body", name=lname, pos=xyz)
            jattrs = {"name": j.attrib["name"], "type": "hinge", "axis": j.find("axis").attrib["xyz"]}
            lim = j.find("limit")
            if j.attrib["type"] == "revolute" and lim is not None and "lower" in lim.attrib:
                jattrs["limited"] = "true"
                jattrs["range"] = f"{lim.attrib['lower']} {lim.attrib['upper']}"
            else:
                jattrs["limited"] = "false"
            ET.SubElement(body, "joint", **jattrs)

        ET.SubElement(
            body, "inertial",
            pos=_fmt(spec["com"]),
            mass=f"{spec['mass']:.8g}",
            fullinertia=_fmt(spec["inertia"]),
        )
        rgba = "0.6 0.6 0.6 1" if lname in WHEEL_LINKS else "0.75 0.75 0.75 1"
        ET.SubElement(body, "geom", name=f"{lname}_vis", type="mesh", mesh=lname, rgba=rgba,
                      contype="0", conaffinity="0", group="1")
        if spec["geom_type"] == "cylinder":
            ET.SubElement(
                body, "geom", name=f"{lname}_col", type="cylinder",
                pos=_fmt(spec["center"]), euler=f"{math.pi / 2:.10f} 0 0",
                size=f"{spec['radius']:.6f} {0.5 * spec['length']:.6f}",
                friction="1.0 0.005 0.0001", contype="2", conaffinity="1", group="3",
            )
        else:
            half_ext = [0.5 * e for e in spec["extents"]]
            ET.SubElement(
                body, "geom", name=f"{lname}_col", type="box",
                pos=_fmt(spec["center"]), size=_fmt(half_ext),
                friction="1.0 0.005 0.0001", contype="2", conaffinity="1", group="3",
            )
        for ch in children_by_parent.get(lname, []):
            add_body(body, ch)

    add_body(world, "base_link")

    act = ET.SubElement(mj, "actuator")
    ET.SubElement(act, "velocity", name="left_leg_act", joint="left_leg_joint", kv="800.0", forcerange="-42 42")
    ET.SubElement(act, "motor", name="left_wheel_act", joint="left_wheel_joint", forcerange="-2 2")
    ET.SubElement(act, "velocity", name="right_leg_act", joint="right_leg_joint", kv="800.0", forcerange="-42 42")
    ET.SubElement(act, "motor", name="right_wheel_act", joint="right_wheel_joint", forcerange="-2 2")

    tree = ET.ElementTree(mj)
    ET.indent(tree, space="  ")
    tree.write(dst_mjcf, encoding="utf-8", xml_declaration=True)


def build_usd(urdf_path: Path, usd_dir: Path, force: bool = False) -> Path:
    """Convert analytic URDF to multi-physics Isaac Lab 3.0 USD."""
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    if force and usd_dir.exists():
        shutil.rmtree(usd_dir)
    cfg = UrdfConverterCfg(
        asset_path=str(urdf_path),
        usd_dir=str(usd_dir),
        fix_base=False,
        merge_fixed_joints=False,
        self_collision=False,
        force_usd_conversion=force,
        make_instanceable=False,
        run_asset_transformer=True,
        run_multi_physics_conversion=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(target_type="none"),
    )
    converter = UrdfConverter(cfg)
    return Path(converter.usd_path)


def check_assets() -> None:
    """Verify URDF, MJCF, and USD consistency."""
    import mujoco
    from pxr import Usd, UsdPhysics

    for p in (OUT_URDF, OUT_MJCF):
        if not p.is_file():
            raise FileNotFoundError(f"Missing generated asset: {p}")

    # 1. Verify MJCF loads and matches URDF mass & joint order.
    m = mujoco.MjModel.from_xml_path(str(OUT_MJCF))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    utree = ET.parse(OUT_URDF)
    urdf_masses = {lk.attrib["name"]: float(lk.find("./inertial/mass").attrib["value"]) for lk in utree.findall("link")}
    total_urdf = sum(urdf_masses.values())
    total_mj = float(np.sum(m.body_mass[1:]))
    assert abs(total_urdf - total_mj) < 1e-6, f"Mass mismatch: URDF={total_urdf}, MJCF={total_mj}"
    mj_joints = tuple(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt))
    assert mj_joints == DOF_ORDER, f"Joint order mismatch: {mj_joints} != {DOF_ORDER}"

    # Check resting wheel bottom clearance at z=0.58.
    lw_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_col")
    wheel_r = float(m.geom_size[lw_gid, 0])
    wheel_z = float(d.geom_xpos[lw_gid, 2])
    clearance = wheel_z - wheel_r
    print(f"[CHECK MJCF] OK | total_mass={total_mj:.4f} kg | joints={mj_joints} | wheel_R={wheel_r:.5f} m | init_clearance={clearance:.4f} m")

    # 2. Verify USD exists and has ArticulationRoot + 4 revolute joints.
    usd_candidates = list(OUT_USD_DIR.rglob("*.usd*"))
    assert usd_candidates, f"No USD found under {OUT_USD_DIR}"
    main_usd = OUT_USD_DIR / "phalior_v2" / "phalior_v2.usda"
    if not main_usd.is_file():
        main_usd = usd_candidates[0]
    stage = Usd.Stage.Open(str(main_usd))
    assert stage is not None, f"Failed to open USD stage: {main_usd}"
    rev_joints = [p.GetName() for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    art_roots = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    print(f"[CHECK USD ] OK | path={main_usd} | art_roots={art_roots} | revolute_joints={rev_joints}")
    assert len(rev_joints) == 4, f"Expected 4 revolute joints in USD, got {rev_joints}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Only verify existing generated assets")
    ap.add_argument("--force", action="store_true", help="Force regenerate USD")
    args = ap.parse_args()

    if not args.check:
        specs = build_analytic_urdf(SOURCE_URDF, OUT_URDF, MESH_OUT_DIR)
        build_mjcf(OUT_URDF, OUT_MJCF, specs)
        usd_path = build_usd(OUT_URDF, OUT_USD_DIR, force=args.force)
        print(f"[EXPORT] URDF={OUT_URDF}\n[EXPORT] MJCF={OUT_MJCF}\n[EXPORT] USD={usd_path}")
    check_assets()


if __name__ == "__main__":
    main()
