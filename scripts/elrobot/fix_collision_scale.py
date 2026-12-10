# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Corrects the convex collision meshes of a converted ElRobot USD: their scale is 1000 times too large (coder 2, 2026-11-12).

Cause: the collision hulls were generated from the STL files in millimetres, without the 0.001 scale that the visual meshes
carry (the URDF's <mesh scale="0.001">). The hull is the unit box times the bounding box in millimetres, so in the converted
USD each collider is xformOp:scale = bbox_mm (e.g. base_link: 100 x 67.25 x 62.54), read as metres: 1000 times the visual.
The visual of base_link is 0.100 x 0.0673 x 0.0625 m, the collider 100 x 67.25 x 62.54 m.

The correction multiplies each collider's xformOp:scale by 0.001. Then the collider's world box must equal the visual's world box
of the same link (both are the same mesh), to 0.5 mm. The script checks that for every collider before it writes anything.
The original file is copied to --backup first. A dry run writes nothing.

Usage:
  python -I -B fix_collision_scale.py --usd <elrobot.usda> --backup <copy.usda> --summary <json> [--dry-run]
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

from pxr import Gf, Usd, UsdGeom

FACTOR = 0.001
# the hull and the visual of nine links differ by up to 0.3 mm in their box (the hull export rounds): far below
# the millimetre overlaps this step is about, and the summary records every difference
TOLERANCE_M = 5e-4


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _world_box(stage, prim_path):
    # the collision meshes have purpose 'guide': without it the box is empty (min = -6.8e38)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.guide])
    box = cache.ComputeWorldBound(stage.GetPrimAtPath(prim_path)).ComputeAlignedRange()
    return [float(v) for v in box.GetMin()], [float(v) for v in box.GetMax()]


def _size(box):
    return [b - a for a, b in zip(box[0], box[1])]


def _colliders(stage):
    """(link name, collider prim path, the scale op) for every collider mesh under /<robot>/<link>/collisions/."""
    found = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh":
            continue
        parent = prim.GetParent()
        if parent.GetName() != "collisions" or parent.GetParent().GetParent().GetPath() != stage.GetDefaultPrim().GetPath():
            continue
        scale_ops = [op for op in UsdGeom.Xformable(prim).GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeScale]
        if len(scale_ops) != 1:
            raise SystemExit(f"{prim.GetPath()} has {len(scale_ops)} scale ops; expected one")
        found.append((parent.GetParent().GetName(), prim.GetPath().pathString, scale_ops[0]))
    return found


def fix(usd_path, backup_path, dry_run=False):
    usd_path, backup_path = Path(usd_path), Path(backup_path)
    stage = Usd.Stage.Open(str(usd_path))
    if not stage.GetDefaultPrim().IsValid():
        raise SystemExit(f"{usd_path} has no default prim")
    colliders = _colliders(stage)
    if len(colliders) != 18:
        raise SystemExit(f"expected 18 collider meshes (the convex links), found {len(colliders)}")
    summary = {
        "time": time.strftime("%F %T"),
        "usd": str(usd_path),
        "dry_run": dry_run,
        "factor": FACTOR,
        "tolerance_m": TOLERANCE_M,
        "sha256_before": sha256_of(usd_path),
        "tool": {"pxr": ".".join(str(v) for v in Usd.GetVersion()), "python": sys.version.split()[0]},
        "rows": [],
    }
    problems = []
    planned = []
    for link, path, op in colliders:
        visual = f"/visuals/{link}"
        visual_size = _size(_world_box(stage, visual)) if stage.GetPrimAtPath(visual).IsValid() else None
        old_scale = op.Get()
        new_scale = Gf.Vec3d(old_scale[0] * FACTOR, old_scale[1] * FACTOR, old_scale[2] * FACTOR)
        # the check is made with the new scale applied in memory, before anything is saved
        before_size = _size(_world_box(stage, path))
        op.Set(new_scale)
        after_box = _world_box(stage, path)
        after_size = _size(after_box)
        if visual_size is None:
            problems.append(f"{link}: no visual to compare with")
            ok = False
        else:
            diff = max(abs(a - v) for a, v in zip(after_size, visual_size))
            ok = diff <= TOLERANCE_M
            if not ok:
                problems.append(f"{link}: collider size {after_size} differs from the visual {visual_size} by {diff:.3g} m")
        summary["rows"].append({
            "link": link,
            "collider": path,
            "scale_before": [float(v) for v in old_scale],
            "scale_after": [float(v) for v in new_scale],
            "size_before_m": before_size,
            "size_after_m": after_size,
            "visual_size_m": visual_size,
            "matches_visual": ok,
        })
        planned.append((op, old_scale))
        # restore for now: the write happens only after every check passes
        op.Set(old_scale)
    summary["checks_passed"] = not problems
    summary["problems"] = problems
    if problems or dry_run:
        summary["written"] = False
        return summary

    # apply, then check the saved result by reopening it
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    if backup_path.exists():
        raise SystemExit(f"backup {backup_path} exists: refusing to overwrite it")
    shutil.copy2(usd_path, backup_path)
    summary["backup"] = str(backup_path)
    summary["backup_sha256"] = sha256_of(backup_path)
    for op, old_scale in planned:
        op.Set(Gf.Vec3d(old_scale[0] * FACTOR, old_scale[1] * FACTOR, old_scale[2] * FACTOR))
    stage.GetRootLayer().Save()
    summary["sha256_after"] = sha256_of(usd_path)
    reopened = Usd.Stage.Open(str(usd_path))
    worst = 0.0
    for row in summary["rows"]:
        size = _size(_world_box(reopened, row["collider"]))
        worst = max(worst, max(abs(a - v) for a, v in zip(size, row["visual_size_m"])))
    summary["reopened_worst_size_diff_m"] = worst
    summary["written"] = True
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Scale the convex collision meshes of a converted ElRobot USD by 0.001.")
    ap.add_argument("--usd", required=True)
    ap.add_argument("--backup", required=True, help="where the unchanged file is copied before it is written")
    ap.add_argument("--summary", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    summary = fix(args.usd, args.backup, dry_run=args.dry_run)
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    for row in summary["rows"]:
        print(f"{row['link']:20s} scale {row['scale_before'][0]:.4g} -> {row['scale_after'][0]:.4g} | "
              f"size {[round(v, 5) for v in row['size_after_m']]} vs visual {[round(v, 5) for v in row['visual_size_m']]} "
              f"{'ok' if row['matches_visual'] else 'MISMATCH'}", flush=True)
    for p in summary["problems"]:
        print("PROBLEM:", p, flush=True)
    print(f"checks_passed={summary['checks_passed']} written={summary['written']} dry_run={summary['dry_run']}", flush=True)
    return 0 if summary["checks_passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
