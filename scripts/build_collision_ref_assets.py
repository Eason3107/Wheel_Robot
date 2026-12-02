"""Build isolated P1 #8 reference collision assets under .cache/collision_p1_8/.

Never modifies Code/sim/assets/phalior_v2/. Creates:
  1. stl_hull: source URDF with all 5 STL collision meshes (Convex Hull in USD),
     wheel joints set to continuous & velocity=100 (isolating #8 from #9).
  2. hybrid_hull: source STL collision meshes (Convex Hull) for base_link & legs,
     true tire-tread analytic cylinders for wheels.
"""

from __future__ import annotations

import math
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[1]
TMP_DIR = SIM_ROOT / ".cache" / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)

import numpy as np
import trimesh

SOURCE_URDF = Path(r"D:\__Wheel\unitree_rl_gym1\unitree_rl_gym\resources\robots\phalior_v2\phalior.urdf")
OUT_BASE = SIM_ROOT / ".cache" / "collision_p1_8"
WHEEL_LINKS = {"left_wheel", "right_wheel"}


def _fmt(vals) -> str:
    return " ".join(f"{float(v):.8g}" for v in vals)


def _measure_wheel_tread(mesh_path: Path) -> tuple[list[float], float, float]:
    mesh = trimesh.load_mesh(str(mesh_path))
    bmin, bmax = np.asarray(mesh.bounds[0], float), np.asarray(mesh.bounds[1], float)
    center = 0.5 * (bmin + bmax)
    verts = np.asarray(mesh.vertices, float)
    r = np.hypot(verts[:, 0], verts[:, 2])
    r_max = float(r.max())
    tread = verts[r >= 0.995 * r_max]
    y_c = float(0.5 * (tread[:, 1].min() + tread[:, 1].max()))
    width = float(tread[:, 1].max() - tread[:, 1].min())
    return [float(center[0]), y_c, float(center[2])], r_max, width


def make_urdf(variant: str, out_dir: Path) -> Path:
    mesh_dir = out_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(SOURCE_URDF)
    root = tree.getroot()

    for link in root.findall("link"):
        name = link.attrib["name"]
        vis_mesh = link.find("./visual/geometry/mesh")
        if vis_mesh is None:
            continue
        src_mesh = (SOURCE_URDF.parent / vis_mesh.attrib["filename"]).resolve()
        dst_mesh = mesh_dir / src_mesh.name
        if not dst_mesh.exists():
            shutil.copy2(src_mesh, dst_mesh)
        vis_mesh.set("filename", f"meshes/{src_mesh.name}")

        col = link.find("collision")
        if variant == "hybrid_hull" and name in WHEEL_LINKS:
            if col is not None:
                link.remove(col)
            w_center, r_max, width = _measure_wheel_tread(src_mesh)
            col = ET.SubElement(link, "collision")
            ET.SubElement(col, "origin", xyz=_fmt(w_center), rpy=f"{math.pi / 2:.10f} 0 0")
            geom = ET.SubElement(col, "geometry")
            ET.SubElement(geom, "cylinder", radius=f"{r_max:.6f}", length=f"{width:.6f}")
        else:
            col_mesh = col.find("./geometry/mesh")
            col_mesh.set("filename", f"meshes/{src_mesh.name}")

    for joint in root.findall("joint"):
        if "wheel" in joint.attrib["name"]:
            joint.set("type", "continuous")
            lim = joint.find("limit")
            if lim is not None:
                lim.attrib.pop("lower", None)
                lim.attrib.pop("upper", None)
                lim.set("velocity", "100")

    urdf_path = out_dir / f"phalior_v2_{variant}.urdf"
    ET.indent(tree, space="  ")
    tree.write(urdf_path, encoding="utf-8", xml_declaration=True)
    return urdf_path


def convert_to_usd(urdf_path: Path, usd_dir: Path) -> Path:
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    if usd_dir.exists():
        shutil.rmtree(usd_dir)
    cfg = UrdfConverterCfg(
        asset_path=str(urdf_path),
        usd_dir=str(usd_dir),
        fix_base=False,
        merge_fixed_joints=False,
        self_collision=False,
        collision_type="Convex Hull",
        force_usd_conversion=True,
        make_instanceable=False,
        run_asset_transformer=True,
        run_multi_physics_conversion=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(target_type="none"),
    )
    return Path(UrdfConverter(cfg).usd_path)


def inspect_usd_colliders(usd_path: Path) -> list[dict]:
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    rows = []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        info = {"path": str(prim.GetPath()), "type": prim.GetTypeName()}
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            api = UsdPhysics.MeshCollisionAPI(prim)
            info["approx"] = str(api.GetApproximationAttr().Get())
        if prim.IsA(UsdGeom.Mesh):
            pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            info["n_points"] = len(pts) if pts else 0
        rows.append(info)
    return rows


if __name__ == "__main__":
    for variant in ("stl_hull", "hybrid_hull"):
        out_dir = OUT_BASE / variant
        urdf_path = make_urdf(variant, out_dir)
        usd_path = convert_to_usd(urdf_path, out_dir / "usd")
        print(f"=== {variant.upper()} USD ===", usd_path)
        for row in inspect_usd_colliders(usd_path):
            print(" ", row)
    default_usd = SIM_ROOT / "assets" / "phalior_v2" / "usd" / "phalior_v2" / "phalior_v2.usda"
    print("=== DEFAULT ANALYTIC USD ===", default_usd)
    for row in inspect_usd_colliders(default_usd):
        print(" ", row)
