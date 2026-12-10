# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarises an imported ElRobot USD as JSON: joints, mimic relations, drives, masses, collision shapes, links.

Runs on CPU with the standalone usd-core (the simfoundry-editor env has it). It does not import Isaac Sim, so it needs no
GPU lock. Attributes are read by name, not through the PhysX schema modules, because usd-core does not ship those.

Usage:
  python -I -B inspect_usd.py <asset.usda> [--out summary.json] [--fingers rev_motor_08_1,rev_motor_08_2]
"""

# Keep CUDA out of this process before any import (CPU job, see simfoundry_logs GPU_LOCK_PROTOCOL.md).
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

JOINT_TYPES = {
    "PhysicsRevoluteJoint": "revolute",
    "PhysicsPrismaticJoint": "prismatic",
    "PhysicsFixedJoint": "fixed",
    "PhysicsSphericalJoint": "spherical",
    "PhysicsDistanceJoint": "distance",
    "PhysicsJoint": "joint",
}


def _plain(value):
    """USD values (Gf vectors, Sdf paths, arrays) as JSON-friendly Python values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "pathString"):
        return value.pathString
    try:
        return [_plain(v) for v in value]
    except TypeError:
        return str(value)


def _attrs_with_prefix(prim, prefixes):
    out = {}
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if any(name.startswith(p) for p in prefixes):
            value = attr.Get()
            if value is not None:
                out[name] = _plain(value)
    return out


def _rel_targets(prim, name_filter=None):
    out = {}
    for rel in prim.GetRelationships():
        name = rel.GetName()
        if name_filter is not None and not name_filter(name):
            continue
        targets = [t.pathString for t in rel.GetTargets()]
        if targets:
            out[name] = targets
    return out


def _nearest_rigid_ancestor(prim, UsdPhysics):
    cur = prim.GetParent()
    while cur and cur.IsValid() and not cur.IsPseudoRoot():
        if cur.HasAPI(UsdPhysics.RigidBodyAPI):
            return cur.GetPath().pathString
        cur = cur.GetParent()
    return None


def summarise(usd_path, finger_joints):
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        raise SystemExit(f"cannot open {usd_path}")
    default_prim = stage.GetDefaultPrim()
    meta = {
        "usd": str(usd_path),
        "up_axis": UsdGeom.GetStageUpAxis(stage),
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
        "default_prim": default_prim.GetPath().pathString if default_prim else None,
    }
    articulation_roots, links, joints, collisions, visual_counts = [], [], [], {}, {}
    for prim in stage.Traverse():
        path = prim.GetPath().pathString
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation_roots.append(path)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            mass = prim.GetAttribute("physics:mass").Get() if prim.HasAPI(UsdPhysics.MassAPI) else None
            links.append(
                {
                    "name": prim.GetName(),
                    "path": path,
                    "mass_kg": _plain(mass),
                    "applied_schemas": list(prim.GetAppliedSchemas()),
                }
            )
        type_name = prim.GetTypeName()
        if type_name in JOINT_TYPES:
            rel = _rel_targets(prim, lambda n: n in ("physics:body0", "physics:body1"))
            mimic_refs = _rel_targets(prim, lambda n: "referenceJoint" in n)
            schemas = list(prim.GetAppliedSchemas())
            drive = _attrs_with_prefix(prim, ["drive:"])
            physx = _attrs_with_prefix(prim, ["physxJoint:"])
            mimic_attrs = _attrs_with_prefix(prim, ["physxMimicJoint"])
            is_mimic = bool(mimic_attrs or mimic_refs or any(s.startswith("PhysxMimicJointAPI") for s in schemas))
            joints.append(
                {
                    "name": prim.GetName(),
                    "path": path,
                    "kind": JOINT_TYPES[type_name],
                    "body0": rel.get("physics:body0", []),
                    "body1": rel.get("physics:body1", []),
                    "axis": _plain(prim.GetAttribute("physics:axis").Get()),
                    "lower": _plain(prim.GetAttribute("physics:lowerLimit").Get()),
                    "upper": _plain(prim.GetAttribute("physics:upperLimit").Get()),
                    "drive": drive,
                    "physx_joint": physx,
                    "is_mimic": is_mimic,
                    "mimic_attrs": mimic_attrs,
                    "mimic_reference": mimic_refs,
                    "applied_schemas": schemas,
                }
            )
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            approx = None
            if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                approx = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            parent = _nearest_rigid_ancestor(prim, UsdPhysics) or "(no rigid body above)"
            physx_apis = [s for s in prim.GetAppliedSchemas() if "Collision" in s]
            collisions.setdefault(parent, []).append(
                {"path": path, "type": type_name, "approximation": approx, "apis": physx_apis}
            )
        if type_name == "Mesh" and not prim.HasAPI(UsdPhysics.CollisionAPI):
            parent = _nearest_rigid_ancestor(prim, UsdPhysics) or "(no rigid body above)"
            visual_counts[parent] = visual_counts.get(parent, 0) + 1

    warnings = []
    by_name = {j["name"]: j for j in joints}
    for name in finger_joints:
        j = by_name.get(name)
        if j is None:
            warnings.append(f"finger joint {name} not found in the asset")
        elif not j["is_mimic"]:
            warnings.append(f"finger joint {name} has no mimic relation in the asset (drive and effort are read as they are)")
    for link in links:
        if link["mass_kg"] is None:
            warnings.append(f"link {link['name']} has no physics:mass authored")
    if not articulation_roots:
        warnings.append("no ArticulationRootAPI found")
    return {
        "meta": meta,
        "articulation_roots": articulation_roots,
        "links": sorted(links, key=lambda x: x["path"]),
        "joints": sorted(joints, key=lambda x: x["path"]),
        "mimic_joints": [j["name"] for j in sorted(joints, key=lambda x: x["path"]) if j["is_mimic"]],
        "collisions_by_link": {k: sorted(v, key=lambda x: x["path"]) for k, v in sorted(collisions.items())},
        "visual_mesh_count_by_link": dict(sorted(visual_counts.items())),
        "total_mass_kg": round(sum(float(l["mass_kg"]) for l in links if l["mass_kg"] is not None), 6),
        "warnings": warnings,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Summarise an ElRobot USD as JSON.")
    ap.add_argument("usd", help="path to the converted .usda or .usd")
    ap.add_argument("--out", default=None, help="write the JSON here instead of stdout")
    ap.add_argument(
        "--fingers",
        default="rev_motor_08_1,rev_motor_08_2",
        help="comma-separated finger joint names to check for mimic relations",
    )
    args = ap.parse_args(argv)
    try:
        summary = summarise(args.usd, [n for n in args.fingers.split(",") if n])
    except ImportError as exc:
        print(f"pxr (usd-core) is needed: run this with the simfoundry-editor env ({exc})", file=sys.stderr)
        return 3
    text = json.dumps(summary, indent=1, ensure_ascii=False, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"wrote {args.out}: {len(summary['joints'])} joints, {len(summary['links'])} links, "
              f"{len(summary['warnings'])} warnings", flush=True)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
