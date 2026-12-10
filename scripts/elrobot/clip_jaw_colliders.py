# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Clips the ElRobot's jaw collision hulls to their pad planes (coder 2, 2026-11-13).

Why: each jaw's collision shape is one convex hull. Its hull bulges into the open gap between the jaws (the inner body of
Gripper_Jaw_01 reaches x = -9 mm, Gripper_Jaw_02 reaches x = +10.7 mm in the Gripper_Base frame), so a 40 mm object cannot
sit between the open jaws. The pads are the tip faces; the pad gap is 51.03 mm at gear 0 (TOOL_FRAME_FINAL.json).

Rule (the pad definition of TOOL_FRAME_FINAL.json): a jaw's pad band is the top 6 mm of that jaw along +Y of the
Gripper_Base frame G (y >= max_y - 6 mm). The pad plane is the inner face of that band: the minimum x of the band for
Gripper_Jaw_01 (its inner side faces -x) and the maximum x for Gripper_Jaw_02. The new collider is the convex hull of the
jaw's collision points on the outer side of that plane, plus the four corners of the band on the plane (y = band min and max,
z = band min and max). The corners make the pad face flat: without them the hull bridges from the tip to the body and the
tip face slants 35-40 deg, while the STL pad face is flat (0.65 and 4.9 deg; diag pad_angle_cpu.py, 11-13).

Units: the USD is in metres, the report is in millimetres. Only the collider mesh points and faces are rewritten; the
visual meshes, the joints and the other links are not touched. The result of this rule is checked against the variant copy
made by diag/padfix_cpu.py (elrobot_usd/variants/elrobot_b1_007_padfix) by check_jaw_colliders.py.

Usage (CPU, after the conversion and before the collision filters):
  python -I -B clip_jaw_colliders.py --usd <elrobot.usda> --backup <copy.usda> --report <json> [--dry-run]
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt
from scipy.spatial import ConvexHull

JAWS = {"Gripper_Jaw_01_v1_1": "min_x", "Gripper_Jaw_02_v1_1": "max_x"}
BASE_LINK = "Gripper_Base_v1_1"
TIP_MM = 6.0
PAD_GAP_FILE_MM = 51.033


def world_of(stage, prim):
    tc = Usd.TimeCode.Default()
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(tc)
    return np.array([[m[i][j] for j in range(4)] for i in range(4)]).T


def find_rigid(stage, name):
    hits = [p for p in stage.Traverse() if p.GetName() == name and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(hits) != 1:
        raise SystemExit(f"expected one rigid body named {name}, found {[str(h.GetPath()) for h in hits]}")
    return hits[0]


def collision_mesh(jaw_prim):
    cols = [c for c in Usd.PrimRange(jaw_prim) if c.IsA(UsdGeom.Mesh) and c.HasAPI(UsdPhysics.CollisionAPI)]
    if len(cols) != 1:
        raise SystemExit(f"expected one collision mesh under {jaw_prim.GetPath()}, found {len(cols)}")
    return cols[0]


def clip_points(points_g_mm, side):
    """Returns (plane_x_mm, kept points) for the rule; points_g_mm are in the Gripper_Base frame."""
    max_y = points_g_mm[:, 1].max()
    band = points_g_mm[points_g_mm[:, 1] >= max_y - TIP_MM]
    if len(band) == 0:
        raise SystemExit("empty pad band: the jaw has no points in the top 6 mm")
    if side == "min_x":
        plane = band[:, 0].min()
        kept = points_g_mm[points_g_mm[:, 0] >= plane - 1e-6]
    else:
        plane = band[:, 0].max()
        kept = points_g_mm[points_g_mm[:, 0] <= plane + 1e-6]
    return float(plane), kept


def clip_jaw(stage, jaw_name, side, dry_run):
    jaw = find_rigid(stage, jaw_name)
    col = collision_mesh(jaw)
    mesh = UsdGeom.Mesh(col)
    local = np.array(mesh.GetPointsAttr().Get(Usd.TimeCode.Default()), dtype=float)
    A = np.linalg.inv(world_of(stage, find_rigid(stage, BASE_LINK))) @ world_of(stage, col)  # collider local -> G (m)
    pG = (A @ np.c_[local, np.ones(len(local))].T).T[:, :3] * 1000.0
    plane, kept = clip_points(pG, side)
    band = pG[pG[:, 1] >= pG[:, 1].max() - TIP_MM]
    ylo, yhi = band[:, 1].min(), band[:, 1].max()
    zlo, zhi = band[:, 2].min(), band[:, 2].max()
    corners = np.array([[plane, y, z] for y in (ylo, yhi) for z in (zlo, zhi)])
    allp = np.vstack([kept, corners])
    hull = ConvexHull(allp)
    verts = hull.vertices
    newG = allp[verts]
    remap = {int(v): i for i, v in enumerate(verts)}
    faces = [[remap[int(i)] for i in s] for s in hull.simplices if all(int(i) in remap for i in s)]
    newLocal = (np.linalg.inv(A) @ np.c_[newG / 1000.0, np.ones(len(newG))].T).T[:, :3]
    entry = {"collider": str(col.GetPath()), "pad_plane_x_mm": round(plane, 3), "points_before": int(len(local)),
             "points_after": int(len(newLocal)), "faces_after": len(faces),
             "x_range_after_mm": [round(float(newG[:, 0].min()), 3), round(float(newG[:, 0].max()), 3)]}
    if not dry_run:
        mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in newLocal]))
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(faces)))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([int(i) for f in faces for i in f]))
    return entry


def main(argv=None):
    ap = argparse.ArgumentParser(description="Clip the ElRobot jaw collision hulls to the pad planes.")
    ap.add_argument("--usd", required=True)
    ap.add_argument("--backup", required=True, help="copy of the USD before the write (written unless --dry-run)")
    ap.add_argument("--report", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    usd = Path(args.usd)
    stage = Usd.Stage.Open(str(usd))
    report = {}
    for jaw, side in JAWS.items():
        report[jaw] = clip_jaw(stage, jaw, side, args.dry_run)
        print(jaw, report[jaw], flush=True)
    gap = report["Gripper_Jaw_01_v1_1"]["pad_plane_x_mm"] - report["Gripper_Jaw_02_v1_1"]["pad_plane_x_mm"]
    report["pad_gap_after_mm"] = round(gap, 3)
    report["pad_gap_file_mm"] = PAD_GAP_FILE_MM
    print("pad gap after the clip (mm):", round(gap, 3), "file:", PAD_GAP_FILE_MM, flush=True)
    if not args.dry_run:
        if not Path(args.backup).exists():
            shutil.copy2(usd, args.backup)
        stage.GetRootLayer().Save()
    report["dry_run"] = bool(args.dry_run)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
