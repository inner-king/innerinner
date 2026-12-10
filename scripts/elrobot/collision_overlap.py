# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pairwise overlap of the ElRobot's collision hulls at a pose, computed on CPU (coder 2, 2026-11-12).

For each pair of links that have a collision shape, the script puts every link at the pose (zero by default) with the
URDF's joint origins, places each convex collision hull in the world, and measures the penetration depth of the pair with
the separating-axis test. For two convex polyhedra that test is exact: the depth is the smallest overlap over the face
normals of both hulls and the cross products of their edges. A pair with no overlap has depth 0.

Each pair also gets its distance in the kinematic tree (the number of joints between the two links: 1 means directly
connected, 2 means two joints apart), because joint-connected neighbours need a different treatment from the rest.

Reads the patched URDF in a work copy (the convex collision meshes and their <mesh scale> are there). Writes JSON and a
markdown table to --out. Nothing in the source or in deps/ is changed.

Usage:
  python -I -B collision_overlap.py --work <work copy folder> --urdf elrobot_follower.urdf --out <folder>
"""

import argparse
import itertools
import json
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh


def _origin(el):
    if el is None:
        return np.zeros(3), np.zeros(3)
    xyz = np.array([float(v) for v in el.get("xyz", "0 0 0").split()])
    rpy = np.array([float(v) for v in el.get("rpy", "0 0 0").split()])
    return xyz, rpy


def _rpy_matrix(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _transform(xyz, rpy):
    t = np.eye(4)
    t[:3, :3] = _rpy_matrix(rpy)
    t[:3, 3] = xyz
    return t


def load_tree(urdf_path):
    """Returns the links, the joints (child -> parent, joint name, origin matrix) and each link's collision elements."""
    root = ET.parse(urdf_path).getroot()
    parent_of = {}
    for joint in root.findall("joint"):
        child = joint.find("child").get("link")
        parent = joint.find("parent").get("link")
        xyz, rpy = _origin(joint.find("origin"))
        parent_of[child] = (parent, joint.get("name"), joint.get("type"), _transform(xyz, rpy))
    links = {}
    for link in root.findall("link"):
        name = link.get("name")
        cols = []
        for col in link.findall("collision"):
            mesh = col.find("geometry/mesh")
            if mesh is None:
                continue
            xyz, rpy = _origin(col.find("origin"))
            scale = np.array([float(v) for v in mesh.get("scale", "1 1 1").split()])
            cols.append({"file": mesh.get("filename"), "scale": scale, "origin": _transform(xyz, rpy)})
        links[name] = {"collisions": cols}
    return links, parent_of


def link_transforms(links, parent_of, q_by_joint):
    """World pose of every link (the base is the link with no parent). Revolute joints turn about their axis."""
    transforms = {}

    def solve(name):
        if name in transforms:
            return transforms[name]
        if name not in parent_of:
            transforms[name] = np.eye(4)
            return transforms[name]
        parent, joint_name, joint_type, origin = parent_of[name]
        base = solve(parent)
        # the joint's own motion at q (zero for the pose used here; a revolute joint turns about its z axis)
        motion = np.eye(4)
        transforms[name] = base @ origin @ motion
        return transforms[name]

    for name in links:
        solve(name)
    return transforms


def hull_of(path, scale, origin, link_t, work):
    mesh = trimesh.load(str(work / path), force="mesh", process=False)
    verts = np.asarray(mesh.vertices) * scale  # the OBJ is in unit-box units; the URDF scale is the box size
    homog = np.c_[verts, np.ones(len(verts))]
    world = (link_t @ origin @ homog.T).T[:, :3]
    return world, np.asarray(mesh.faces)


def edges_and_normals(verts, faces):
    tri = verts[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norms = np.linalg.norm(normals, axis=1)
    normals = normals[norms > 1e-12] / norms[norms > 1e-12, None]
    edges = set()
    for f in faces:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            edges.add((min(a, b), max(a, b)))
    edge_dirs = np.array([verts[b] - verts[a] for a, b in edges])
    edge_dirs = edge_dirs / np.linalg.norm(edge_dirs, axis=1)[:, None]
    return normals, edge_dirs


def penetration_depth(va, fa, vb, fb):
    """Separating-axis test for two convex hulls. Returns the penetration depth (0 if they do not overlap)."""
    na, ea = edges_and_normals(va, fa)
    nb, eb = edges_and_normals(vb, fb)
    cross = np.cross(ea[:, None, :], eb[None, :, :]).reshape(-1, 3)
    lengths = np.linalg.norm(cross, axis=1)
    cross = cross[lengths > 1e-9] / lengths[lengths > 1e-9, None]
    axes = np.vstack([na, nb, cross])
    pa = va @ axes.T  # (points of A) x (axes)
    pb = vb @ axes.T
    min_a, max_a = pa.min(axis=0), pa.max(axis=0)
    min_b, max_b = pb.min(axis=0), pb.max(axis=0)
    overlap = np.minimum(max_a, max_b) - np.maximum(min_a, min_b)
    if np.any(overlap <= 0):
        return 0.0
    return float(overlap.min())


def tree_distance(a, b, parent_of):
    """Number of joints on the path between links a and b in the kinematic tree."""

    def ancestors(x):
        chain = [x]
        while chain[-1] in parent_of:
            chain.append(parent_of[chain[-1]][0])
        return chain

    chain_a, chain_b = ancestors(a), ancestors(b)
    common = next(x for x in chain_a if x in chain_b)
    return chain_a.index(common) + chain_b.index(common)


def hulls_from_usd(usd_path, robot_path="/elrobot"):
    """Convex collision hulls as the simulator has them: each collider mesh's points and faces, in the world frame.

    Reads the converted USD itself (the collider's xformOp:scale and its link's pose are what PhysX collides with). The
    links are at the pose stored in the asset, which is the zero pose.
    """
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    hulls = {}
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh" or prim.GetParent().GetName() != "collisions":
            continue
        link = prim.GetParent().GetParent().GetName()
        mesh = UsdGeom.Mesh(prim)
        points = np.array([tuple(p) for p in mesh.GetPointsAttr().Get()], dtype=float)
        counts = list(mesh.GetFaceVertexCountsAttr().Get())
        indices = list(mesh.GetFaceVertexIndicesAttr().Get())
        if any(c != 3 for c in counts):
            raise SystemExit(f"{prim.GetPath()} is not triangulated")
        faces = np.array(indices, dtype=int).reshape(-1, 3)
        xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        world = np.array([[float(xf[i][j]) for j in range(4)] for i in range(4)])
        # row-vector convention, as USD uses: p_world = [p, 1] @ M
        homog = np.c_[points, np.ones(len(points))]
        hulls[link] = ((homog @ world)[:, :3], faces)
    return hulls


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pairwise penetration of the ElRobot's collision hulls at a pose (CPU).")
    ap.add_argument("--work", required=True, help="the work copy folder (patched URDF and meshes/collision)")
    ap.add_argument("--urdf", default="elrobot_follower.urdf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--usd", default=None, help="read the collision hulls from this converted USD (what PhysX collides with)")
    args = ap.parse_args(argv)

    work = Path(args.work)
    links, parent_of = load_tree(work / args.urdf)
    transforms = link_transforms(links, parent_of, {})
    hulls = {}
    if args.usd:
        hulls = hulls_from_usd(args.usd)
    for name, info in (links.items() if not args.usd else []):
        if not info["collisions"]:
            continue
        verts, faces = [], []
        offset = 0
        for col in info["collisions"]:
            v, f = hull_of(col["file"], col["scale"], col["origin"], transforms[name], work)
            verts.append(v)
            faces.append(f + offset)
            offset += len(v)
        hulls[name] = (np.vstack(verts), np.vstack(faces))

    rows = []
    names = sorted(hulls)
    for a, b in itertools.combinations(names, 2):
        depth = penetration_depth(hulls[a][0], hulls[a][1], hulls[b][0], hulls[b][1])
        rows.append({"a": a, "b": b, "depth_mm": depth * 1000.0, "joints_between": tree_distance(a, b, parent_of)})
    rows.sort(key=lambda r: -r["depth_mm"])
    overlapping = [r for r in rows if r["depth_mm"] > 0]
    result = {
        "time": time.strftime("%F %T"),
        "work": str(work),
        "hulls": args.usd or "URDF collision meshes (unit box times the URDF scale)",
        "urdf": args.urdf,
        "pose": "zero (every joint at 0)",
        "shells": len(names),
        "shell_links": names,
        "pairs": len(rows),
        "overlapping_pairs": len(overlapping),
        "rows": rows,
        "trimesh": trimesh.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "usd" if args.usd else "urdf"
    (out / f"overlap_zero_pose_{tag}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    lines = [
        "| # | link A | link B | depth (mm) | joints between |",
        "|---|---|---|---|---|",
    ]
    for i, r in enumerate(overlapping, 1):
        lines.append(f"| {i} | {r['a']} | {r['b']} | {r['depth_mm']:.3f} | {r['joints_between']} |")
    (out / f"overlap_zero_pose_{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"shells {len(names)}, pairs {len(rows)}, overlapping {len(overlapping)}", flush=True)
    for r in overlapping:
        print(f"{r['a']:20s} {r['b']:20s} {r['depth_mm']:8.3f} mm  joints_between={r['joints_between']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
