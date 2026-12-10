#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Build the real-aligned 24.5 cm x 7.0 cm v6_real245 knife asset and its 5-pin bundle (CPU-only).

Generates into --out-dir (never modifies existing v4/v5/v5b USDs or pins):
  1. knife_wrist_v6_real245.usda          (24.5 cm blade, 7.0 cm height, 1.87 mm spine [hand], 0.40 mm edge,
                                           belly_length=0.045 m [hand], tip_rise=0.012 m [hand], knife_wrist_link)
  2. knife_mount_v6_real245.json          (v4 pinned T_G_knife with +11 deg horizontal-blade pitch correction [README])
  3. collider_hulls_v6_real245.npz        (existing arm link hulls + new v6_real245 blade/bolster/handle convex hulls)
  4. elrobot_hand_points_v6_real245.npz   (hand_points_knife_frame + hand_centroid in v6_real245 knife frame)

Run with simfoundry-editor Python (standalone pxr, 0 GPU):
  /path/to/miniforge3/envs/simfoundry-editor/bin/python build_knife_v6_real245.py \
      --out-dir /path/to/simfoundry_logs/onearm_dice_policy/knife_v6_real245
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot

REPO = Path(__file__).resolve().parents[3]
TWOARM = REPO / "scripts" / "elrobot" / "twoarm"
CUTTING = REPO / "scripts" / "cutting"
for _p in (str(REPO), str(TWOARM), str(CUTTING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import t2_knife_path  # noqa: E402

# Real-aligned v6_real245 geometry parameters (REAL_ALIGN_PLAN_r3 G1 + Coordinator 2026-12-08 18:49)
BLADE_LEN = 0.245       # [measured/README] 24.5 cm (+/- 1 cm)
BLADE_H = 0.070         # [measured/README] 7.0 cm (+/- 1.5 cm)
SPINE_T = 0.00187       # [hand] T2_KNIFE spine_thickness default 1.87 mm
EDGE_T = 0.00040        # [hand] 0.40 mm edge
BELLY_LEN = 0.045       # [hand] straight edge_span = 0.199 m >= 0.128 m tofu + 0.050 m saw push
TIP_RISE = 0.012        # [hand] 12 mm tip rise over last 45 mm
SPINE_TAPER = 0.090     # [hand] spine taper length
BOLSTER_LEN = 0.012     # [hand] same bolster/handle scale as v4
HANDLE_LEN = 0.110
HANDLE_H = 0.024
HANDLE_T = 0.016
KNIFE_MASS = 0.24       # [hand] scaled slightly from 0.18 kg for 24.5x7 cm steel blade
MOUNT_PITCH_CORR_DEG = 11.0  # [README] +11 deg commanded pitch for horizontal real blade


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return V, F


def build_v6_meshes() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Blade, bolster, and handle (V, F) triangle meshes in knife link frame (x=0 at bolster, x=BLADE_LEN at tip)."""
    xs = np.linspace(0.0, BLADE_LEN, 41)
    u = xs - 0.5 * BLADE_LEN
    s_e = np.clip((u - (0.5 * BLADE_LEN - BELLY_LEN)) / BELLY_LEN, 0.0, 1.0)
    edge_z = TIP_RISE * s_e * s_e
    s_s = np.clip((u - (0.5 * BLADE_LEN - SPINE_TAPER)) / SPINE_TAPER, 0.0, 1.0)
    spine_z = TIP_RISE + (BLADE_H - TIP_RISE) * (1.0 - s_s * s_s)
    t = xs / BLADE_LEN
    thick = SPINE_T * (1.0 - 0.35 * t)

    V, F = [], []
    for i, x in enumerate(xs):
        V += [
            [x, -EDGE_T / 2, edge_z[i]],
            [x, EDGE_T / 2, edge_z[i]],
            [x, thick[i] / 2, spine_z[i]],
            [x, -thick[i] / 2, spine_z[i]],
        ]
    for i in range(len(xs) - 1):
        a, b = 4 * i, 4 * (i + 1)
        for k in range(4):
            k2 = (k + 1) % 4
            F += [[a + k, b + k2, b + k], [a + k, a + k2, b + k2]]
    e = 4 * (len(xs) - 1)
    F += [[0, 2, 1], [0, 3, 2], [e, e + 1, e + 2], [e, e + 2, e + 3]]
    blade = (np.array(V, dtype=float), np.array(F, dtype=int))
    bolster = _box([-BOLSTER_LEN, -0.006, 0.014], [0.0, 0.006, BLADE_H])
    handle = _box([-BOLSTER_LEN - HANDLE_LEN, -HANDLE_T / 2, BLADE_H - HANDLE_H], [-BOLSTER_LEN, HANDLE_T / 2, BLADE_H])
    return {"blade": blade, "bolster": bolster, "handle": handle}


def write_v6_usd(path: Path, meshes: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    """Write standalone knife_wrist_v6_real245.usda with knife_wrist_link rigid body + 3 convex colliders."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    from simfoundry.cutting.usd_io import _author_mesh, _define_flat_material, _identity_ops

    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/knife")
    stage.SetDefaultPrim(root.GetPrim())
    link = UsdGeom.Xform.Define(stage, "/knife/knife_wrist_link")
    _identity_ops(link)
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(link.GetPrim())
    mass_api.CreateMassAttr().Set(float(KNIFE_MASS))

    mat_steel = _define_flat_material(stage, "/knife/Looks/steel", (0.78, 0.79, 0.81), roughness=0.22)
    mat_handle = _define_flat_material(stage, "/knife/Looks/handle", (0.10, 0.10, 0.11), roughness=0.55)

    for name, (V, F) in meshes.items():
        v_prim = _author_mesh(stage, f"/knife/knife_wrist_link/visual_{name}", V, F)
        from pxr import UsdShade
        UsdShade.MaterialBindingAPI.Apply(v_prim.GetPrim()).Bind(mat_handle if name == "handle" else mat_steel)

        hull = ConvexHull(V)
        hv = V[hull.vertices]
        idx_map = {orig: new for new, orig in enumerate(hull.vertices)}
        hf = np.array([[idx_map[i] for i in s] for s in hull.simplices], dtype=int)
        c_prim = _author_mesh(stage, f"/knife/knife_wrist_link/{name}", hv, hf)
        UsdGeom.Imageable(c_prim.GetPrim()).MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(c_prim.GetPrim())
        mcol = UsdPhysics.MeshCollisionAPI.Apply(c_prim.GetPrim())
        mcol.CreateApproximationAttr().Set("convexHull")

    stage.GetRootLayer().Save()


def write_v6_mount(path: Path) -> np.ndarray:
    """Derive v6_real245 T_G_knife from v4 pinned mount + +11 deg real-aligned pitch correction (orthonormalized)."""
    v4_doc = json.loads(Path(t2_knife_path.KNIFE_FRAME).read_text(encoding="utf-8"))
    T_v4 = np.asarray(v4_doc["T_G_knife"], dtype=float)
    # Apply +11 deg pitch rotation about knife y-axis (blade normal) in knife frame
    R_corr = Rot.from_euler("y", math.radians(MOUNT_PITCH_CORR_DEG)).as_matrix()
    R_raw = T_v4[:3, :3] @ R_corr
    U, _, Vt = np.linalg.svd(R_raw)
    R_orth = U @ Vt
    if np.linalg.det(R_orth) < 0:
        U[:, -1] *= -1
        R_orth = U @ Vt
    T_v6 = np.eye(4, dtype=float)
    T_v6[:3, :3] = R_orth
    T_v6[:3, 3] = T_v4[:3, 3]
    out_doc = {
        "schema": "elrobot_knife_mount/v6_real245",
        "source_v4_mount": str(t2_knife_path.KNIFE_FRAME),
        "source_v4_sha256": t2_knife_path.KNIFE_FRAME_SHA256,
        "pitch_correction_deg": MOUNT_PITCH_CORR_DEG,
        "T_G_knife": T_v6.tolist(),
    }
    path.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    return T_v6


def write_v6_collider_hulls(path: Path, meshes: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    """Copy v4 robot arm link hulls verbatim and replace knife_blade/bolster/handle with v6_real245 hulls."""
    v4_hulls = np.load(TWOARM / "collider_hulls.npz")
    arrays = {k: v4_hulls[k] for k in v4_hulls.files if not k.startswith("knife_") and k != "meta_json"}
    meta = json.loads(str(v4_hulls["meta_json"]))
    empty = np.zeros((0, 3), dtype=float)
    for part_short, (V, _) in meshes.items():
        pname = f"knife_{part_short}"
        hull = ConvexHull(V)
        pts = V[np.sort(hull.vertices)]
        center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
        radius = float(np.linalg.norm(pts - center, axis=1).max())
        arrays[f"{pname}__usd_points"] = pts
        arrays[f"{pname}__stl_points"] = empty
        arrays[f"{pname}__points"] = pts
        arrays[f"{pname}__center"] = center
        arrays[f"{pname}__radius"] = np.array(radius, dtype=float)
        meta["vertices"][pname] = {"usd": int(len(pts)), "stl": 0, "union": int(len(pts))}
    meta["description"] = "v6_real245 (24.5x7.0 cm blade) collider hulls with v4 robot arm link hulls"
    arrays["meta_json"] = np.array(json.dumps(meta))
    np.savez(path, **arrays)


def write_v6_hand_points(path: Path, meshes: dict[str, tuple[np.ndarray, np.ndarray]], T_v6: np.ndarray) -> None:
    """Transform v4 hand points into v6_real245 knife frame and include v6_real245 bolster/handle points."""
    v4_hp = np.load(CUTTING / "data" / "elrobot_hand_points.npz")
    pts_v4 = np.asarray(v4_hp["hand_points_knife_frame"], dtype=float)
    v4_doc = json.loads(Path(t2_knife_path.KNIFE_FRAME).read_text(encoding="utf-8"))
    T_v4 = np.asarray(v4_doc["T_G_knife"], dtype=float)
    # Knife_v4 frame has origin at link+(0.08,0,0); knife_v6 frame has origin at link+(0.1225,0,0)
    K_in_L_v4 = np.eye(4); K_in_L_v4[0, 3] = 0.08
    K_in_L_v6 = np.eye(4); K_in_L_v6[0, 3] = 0.5 * BLADE_LEN
    T_k6_from_k4 = np.linalg.inv(T_v6 @ K_in_L_v6) @ (T_v4 @ K_in_L_v4)
    pts_tf = (pts_v4 @ T_k6_from_k4[:3, :3].T) + T_k6_from_k4[:3, 3]

    # Add v6 bolster + handle vertices in v6 knife frame (link - [0.1225, 0, 0])
    extra = []
    for nm in ("bolster", "handle"):
        V = meshes[nm][0] - np.array([0.5 * BLADE_LEN, 0.0, 0.0])
        extra.append(V)
    all_pts = np.vstack([pts_tf] + extra)
    centroid = all_pts.mean(axis=0)
    np.savez(path, hand_points_knife_frame=all_pts, hand_centroid=centroid)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    meshes = build_v6_meshes()
    usd_p = out / "knife_wrist_v6_real245.usda"
    mnt_p = out / "knife_mount_v6_real245.json"
    hul_p = out / "collider_hulls_v6_real245.npz"
    hpt_p = out / "elrobot_hand_points_v6_real245.npz"

    write_v6_usd(usd_p, meshes)
    T_v6 = write_v6_mount(mnt_p)
    write_v6_collider_hulls(hul_p, meshes)
    write_v6_hand_points(hpt_p, meshes, T_v6)

    pins = {
        "usd": {"path": str(usd_p), "sha256": _sha256(usd_p)},
        "mount": {"path": str(mnt_p), "sha256": _sha256(mnt_p)},
        "hulls": {"path": str(hul_p), "sha256": _sha256(hul_p)},
        "hand_points": {"path": str(hpt_p), "sha256": _sha256(hpt_p)},
    }
    (out / "pins_v6_real245.json").write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(pins, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
