# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adds the tool-frame link to a converted ElRobot USD, on CPU with pxr (coder 2, 2026-11-12).

The Kit conversion (import_elrobot.py) writes the asset. This step adds the tool frame after it: a rigid Xform with no
geometry, under the parent link, joined to it by a fixed joint at the offset in the config. It is plain USD, so it runs
without Isaac Sim (the simfoundry-editor env, usd-core). The first attempt to add the link inside Kit stopped at
XFormPrim(prim_path=...): the XFormPrim of this Isaac version takes prim_paths_expr (run 003, 11-12 21:49).

Before anything is written, the script checks the result in memory: the tool frame's world transform must equal the
offset applied to the parent's world transform, the joint must read back as configured, and the lowest point of the
robot must not move. A file that already has the link is refused, and the file is backed up before it is changed.

Usage:
  python -I -B finish_asset.py --usd <elrobot.usda> --config elrobot_import.yaml --backup <copy.usda> \\
      --summary <finish_summary.json> [--dry-run]
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

TOLERANCE_M = 1e-5  # float32 transform ops in the asset: a world matrix agrees to about 1e-7 m


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _world(prim):
    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def _lowest_z(stage):
    root = stage.GetDefaultPrim()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    return float(cache.ComputeWorldBound(root).ComputeAlignedRange().GetMin()[2])


def _joint_count(stage):
    kinds = {"PhysicsJoint", "PhysicsFixedJoint", "PhysicsRevoluteJoint", "PhysicsPrismaticJoint", "PhysicsSphericalJoint"}
    return sum(1 for prim in stage.Traverse() if prim.GetTypeName() in kinds)


def _rigid_body_count(stage):
    return sum(1 for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI))


def _vec(precision, v):
    if precision == UsdGeom.XformOp.PrecisionDouble:
        return Gf.Vec3d(float(v[0]), float(v[1]), float(v[2]))
    return Gf.Vec3f(float(v[0]), float(v[1]), float(v[2]))


def _quat(precision, q):
    real, imag = q.GetReal(), q.GetImaginary()
    if precision == UsdGeom.XformOp.PrecisionDouble:
        return Gf.Quatd(float(real), float(imag[0]), float(imag[1]), float(imag[2]))
    return Gf.Quatf(float(real), float(imag[0]), float(imag[1]), float(imag[2]))


def _discard_edits(path):
    """pxr keeps one cached layer per file path: an edit made here would stay in every later open of that file in
    this process, so a dry run or a failed check reloads the layer from disk."""
    from pxr import Sdf

    Sdf.Layer.FindOrOpen(str(path)).Reload(force=True)


def add_tool_frame(usd_path, eef, backup_path, dry_run=False):
    """Adds the eef link and its fixed joint in memory, checks them, and saves only if every check passes."""
    link_name, parent_name = eef["eef_link"], eef["eef_parent_link"]
    if link_name == "none":
        raise SystemExit("gripper.eef_link is none: nothing to add")
    pos = [float(v) for v in eef["eef_position"]]
    x, y, z, w = [float(v) for v in eef["eef_orientation"]]  # the config writes (x, y, z, w); USD stores (w, x, y, z)

    usd_path, backup_path = Path(usd_path), Path(backup_path)
    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    if not root.IsValid():
        raise SystemExit(f"{usd_path} has no default prim")
    root_path = root.GetPath()
    parent_path = root_path.AppendChild(parent_name)
    link_path = root_path.AppendChild(link_name)
    parent = stage.GetPrimAtPath(parent_path)
    if not parent.IsValid():
        raise SystemExit(f"parent link {parent_path} is not in the asset")
    if stage.GetPrimAtPath(link_path).IsValid():
        raise SystemExit(f"{link_path} already exists: refusing to add it twice")

    summary = {
        "time": time.strftime("%F %T"),
        "usd": str(usd_path),
        "dry_run": dry_run,
        "sha256_before": sha256_of(usd_path),
        "tool": {"pxr": ".".join(str(v) for v in Usd.GetVersion()), "python": sys.version.split()[0]},
        "parent": str(parent_path),
        "link": str(link_path),
        "offset_position_m": pos,
        "offset_quaternion_xyzw": [x, y, z, w],
        "tolerance_m": TOLERANCE_M,
    }
    summary["links_before"] = _rigid_body_count(stage)
    summary["joints_before"] = _joint_count(stage)
    summary["lowest_z_before_m"] = _lowest_z(stage)

    # the offset maps the child's frame into the parent's frame (row-vector convention, as USD and Gf use)
    offset = Gf.Matrix4d(1.0)
    offset.SetRotateOnly(Gf.Quatd(w, x, y, z))
    offset.SetTranslateOnly(Gf.Vec3d(*pos))
    parent_xf = UsdGeom.Xformable(parent)
    local = parent_xf.GetLocalTransformation(Usd.TimeCode.Default())  # the parent's own transform, in the root's frame
    parent_local = local[0] if isinstance(local, tuple) else local
    child_local = offset * parent_local  # the child's transform in the root's frame

    parent_ops = {op.GetOpType(): op for op in parent_xf.GetOrderedXformOps()}
    summary["parent_xform_ops"] = [str(op.GetOpName()) for op in parent_xf.GetOrderedXformOps()]
    link = UsdGeom.Xform.Define(stage, link_path)
    if UsdGeom.XformOp.TypeTranslate in parent_ops and UsdGeom.XformOp.TypeOrient in parent_ops:
        t_prec = parent_ops[UsdGeom.XformOp.TypeTranslate].GetPrecision()
        o_prec = parent_ops[UsdGeom.XformOp.TypeOrient].GetPrecision()
        link.AddTranslateOp(precision=t_prec).Set(_vec(t_prec, child_local.ExtractTranslation()))
        link.AddOrientOp(precision=o_prec).Set(_quat(o_prec, child_local.ExtractRotationQuat()))
        if UsdGeom.XformOp.TypeScale in parent_ops:
            s_prec = parent_ops[UsdGeom.XformOp.TypeScale].GetPrecision()
            link.AddScaleOp(precision=s_prec).Set(_vec(s_prec, (1.0, 1.0, 1.0)))
        summary["link_xform_form"] = "translate, orient" + (", scale" if UsdGeom.XformOp.TypeScale in parent_ops else "")
    else:
        link.AddTransformOp().Set(child_local)
        summary["link_xform_form"] = "transform"
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())

    joints_scope = root_path.AppendChild("joints")
    joint_parent = joints_scope if stage.GetPrimAtPath(joints_scope).IsValid() else root_path
    joint_path = joint_parent.AppendChild(f"{parent_name}_{link_name}_joint")
    joint = UsdPhysics.FixedJoint.Define(stage, joint_path)
    joint.CreateBody0Rel().SetTargets([parent_path])
    joint.CreateBody1Rel().SetTargets([link_path])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*pos))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(w, x, y, z))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    summary["joint"] = str(joint_path)

    # the checks run on the in-memory stage, before anything is written
    world_parent = _world(stage.GetPrimAtPath(parent_path))
    world_link = _world(stage.GetPrimAtPath(link_path))
    expected = offset * world_parent
    matrix_diff = max(abs(world_link[i][j] - expected[i][j]) for i in range(4) for j in range(4))
    origin_expected = world_parent.Transform(Gf.Vec3d(*pos))
    origin_link = world_link.ExtractTranslation()
    origin_diff = max(abs(origin_link[k] - origin_expected[k]) for k in range(3))
    summary["link_origin_world_m"] = [float(v) for v in origin_link]
    summary["link_origin_expected_world_m"] = [float(v) for v in origin_expected]
    summary["world_matrix_max_diff_m"] = float(matrix_diff)
    summary["world_origin_max_diff_m"] = float(origin_diff)
    summary["joint_body0"] = [str(p) for p in joint.GetBody0Rel().GetTargets()]
    summary["joint_body1"] = [str(p) for p in joint.GetBody1Rel().GetTargets()]
    summary["joint_local_pos0_m"] = [float(v) for v in joint.GetLocalPos0Attr().Get()]
    summary["joint_local_rot0_wxyz"] = [float(v) for v in [joint.GetLocalRot0Attr().Get().GetReal()]] + [
        float(v) for v in joint.GetLocalRot0Attr().Get().GetImaginary()
    ]
    summary["lowest_z_after_m"] = _lowest_z(stage)
    summary["links_after"] = _rigid_body_count(stage)
    summary["joints_after"] = _joint_count(stage)

    checks = {
        "world_matrix": matrix_diff <= TOLERANCE_M,
        "world_origin": origin_diff <= TOLERANCE_M,
        "joint_bodies": summary["joint_body0"] == [str(parent_path)] and summary["joint_body1"] == [str(link_path)],
        # the offset is stored as float32 (about 4e-9 m of rounding at 0.1 m), so this is looser than the z check
        "joint_frame": max(abs(a - b) for a, b in zip(summary["joint_local_pos0_m"], pos)) <= 1e-7,
        "lowest_z_unchanged": abs(summary["lowest_z_after_m"] - summary["lowest_z_before_m"]) <= 1e-9,
        "counts": summary["links_after"] == summary["links_before"] + 1 and summary["joints_after"] == summary["joints_before"] + 1,
    }
    summary["checks"] = checks
    summary["checks_passed"] = all(checks.values())
    if not summary["checks_passed"] or dry_run:
        _discard_edits(usd_path)
        summary["written"] = False
        return summary

    if backup_path.exists():
        raise SystemExit(f"backup {backup_path} exists: refusing to overwrite it")
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(usd_path, backup_path)
    summary["backup"] = str(backup_path)
    summary["backup_sha256"] = sha256_of(backup_path)
    stage.GetRootLayer().Save()
    summary["sha256_after"] = sha256_of(usd_path)
    reopened = Usd.Stage.Open(str(usd_path))
    summary["reopened_links"] = _rigid_body_count(reopened)
    summary["reopened_joints"] = _joint_count(reopened)
    summary["reopened_world_matrix_max_diff_m"] = float(
        max(
            abs(_world(reopened.GetPrimAtPath(link_path))[i][j] - (offset * _world(reopened.GetPrimAtPath(parent_path)))[i][j])
            for i in range(4)
            for j in range(4)
        )
    )
    summary["written"] = True
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Add the tool-frame link to a converted ElRobot USD (CPU, usd-core).")
    ap.add_argument("--usd", required=True, help="the converted elrobot.usda")
    ap.add_argument("--config", required=True, help="elrobot_import.yaml (the gripper section gives the eef values)")
    ap.add_argument("--backup", required=True, help="where the unchanged file is copied before it is written")
    ap.add_argument("--summary", required=True, help="JSON summary of the checks")
    ap.add_argument("--dry-run", action="store_true", help="run every check and write nothing")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    summary = add_tool_frame(args.usd, cfg["gripper"], args.backup, dry_run=args.dry_run)
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, ok in summary["checks"].items():
        print(f"check {name}: {'ok' if ok else 'FAILED'}", flush=True)
    print(f"checks_passed={summary['checks_passed']} written={summary['written']} dry_run={summary['dry_run']}", flush=True)
    return 0 if summary["checks_passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
