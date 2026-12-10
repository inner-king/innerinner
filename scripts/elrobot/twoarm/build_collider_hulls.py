#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build collider_hulls.npz for exact_clearance.ExactClearance (coder 1, 2026-11-14; design 5.13 and 5.20).

Inputs are research 1's extracts in jaw_colliders_20261114 (the defaults):
  usd_colliders_left.npz   the arm's links: each link's collider points, <link>__col0_points_link, in the link's own frame (18 links).
  usd_colliders_right.npz  the wrist knife's three colliders (knife_wrist_link__col0..2: blade, bolster, handle), in the knife's frame.
  usd_visuals_left.npz     the arm's visible meshes, one (n, 3) array per link, in the link's own frame (19 links, Gripper_Gear included).

Every point set is reduced to the vertices of its convex hull, since interior points cannot change a hull. Each arm link has three sets
(design 5.20): usd, the hull of its collider (empty for a link without one, Gripper_Gear_v1_1); stl, the hull of its visible mesh, which is the
URDF's mesh and covers the body the simulator's collider does not; and union, the hull of the two together, which the clearance measures.
The knife's parts have only usd, and their union is that. Each part's enclosing sphere comes from its union. A degenerate hull keeps all its
points. The meta records the input hashes, this script's hash, the units and the vertex counts.

The build is deterministic: the same inputs give the same arrays and meta. The .npz bytes differ between runs only by zip timestamps, which is
why the test compares arrays, not files.

Usage:
    python build_collider_hulls.py [--left PATH] [--knife PATH] [--visuals PATH] [--out PATH]
"""

import argparse, os
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError

import exact_clearance as ec

HERE = Path(__file__).resolve().parent
EXTRACTS = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/jaw_colliders_20261114'))
DEFAULT_LEFT = EXTRACTS / "usd_colliders_left.npz"
DEFAULT_KNIFE = EXTRACTS / "usd_colliders_right.npz"
DEFAULT_VISUALS = EXTRACTS / "usd_visuals_left.npz"
DEFAULT_OUT = HERE / "collider_hulls.npz"
GEAR = "Gripper_Gear_v1_1"
GEAR_NOTE = "Gripper_Gear_v1_1 has no collider in the USD: its union is its visible mesh (STL) only"
EMPTY = np.zeros((0, 3))


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hull_vertices(points):
    """The vertices of the convex hull of the points, in index order; all the points when the hull is degenerate (flat or collinear)."""
    P = np.asarray(points, dtype=float)
    if len(P) == 0:
        return EMPTY
    try:
        return P[np.sort(ConvexHull(P).vertices)]
    except QhullError:
        return P


def link_points(z):
    """{link name: points} for the arm's links with a col0 collider."""
    out = {}
    for key in z.files:
        if key.endswith("__col0_points_link"):
            out[key[: -len("__col0_points_link")]] = np.asarray(z[key], dtype=float)
    return out


def knife_points(z, meta):
    """{knife part name: points}, named by the collider's prim (blade, bolster, handle) as knife_blade and so on."""
    out = {}
    for link, colliders in meta["links"].items():
        for index, collider in enumerate(colliders):
            leaf = collider["prim"].rsplit("/", 1)[-1]
            out[f"knife_{leaf}"] = np.asarray(z[f"{link}__col{index}_points_link"], dtype=float)
    return out


def visual_points(z):
    """{link name: visible-mesh points} for every link in the visuals extract."""
    return {key: np.asarray(z[key], dtype=float) for key in z.files if key != "meta_json"}


def build(left_path, knife_path, visuals_path, out_path):
    """Write the hulls file from the three extracts and return its path.

    Raises:
        ValueError: when the knife extract does not hold the three parts, or a collider's link has no visible mesh.
    """
    zl = np.load(left_path, allow_pickle=False)
    zk = np.load(knife_path, allow_pickle=False)
    zv = np.load(visuals_path, allow_pickle=False)
    ml = json.loads(str(zl["meta_json"]))
    mk = json.loads(str(zk["meta_json"]))
    links = link_points(zl)
    knives = knife_points(zk, mk)
    visuals = visual_points(zv)
    if sorted(knives) != sorted(ec.KNIFE_PARTS):
        raise ValueError(f"the knife extract holds {sorted(knives)}, expected {sorted(ec.KNIFE_PARTS)}")
    missing = sorted(set(links) - set(visuals))
    if missing:
        raise ValueError(f"the visible meshes have no entry for the colliders' links {missing}")
    sets = {}
    for name in sorted(visuals):
        stl = hull_vertices(visuals[name])
        usd = hull_vertices(links[name]) if name in links else EMPTY
        union = hull_vertices(np.vstack([usd, stl])) if len(usd) else stl
        sets[name] = {"usd": usd, "stl": stl, "union": union}
    for name in ec.KNIFE_PARTS:
        usd = hull_vertices(knives[name])
        sets[name] = {"usd": usd, "stl": EMPTY, "union": usd}
    meta = {
        "description": "Collider hulls of the two arms for exact_clearance (design 5.20). For each arm link: the hull of its USD collider (usd), "
                       "of its visible mesh (stl), and of the two together (union, the body the clearance measures). The knife's blade, bolster "
                       "and handle: their collider hulls (usd, and union). Points are in each part's frame.",
        "units": "m",
        "frames": {"links": "each link's own frame (both arms share the names)",
                   "knife_blade, knife_bolster, knife_handle": "the knife_wrist_link frame"},
        "notes": {GEAR: GEAR_NOTE},
        "inputs": {
            "left": {"path": str(left_path), "sha256": sha256_of(left_path), "usd_sha256": ml.get("usd_sha256")},
            "knife": {"path": str(knife_path), "sha256": sha256_of(knife_path), "usd_sha256": mk.get("usd_sha256")},
            "visuals": {"path": str(visuals_path), "sha256": sha256_of(visuals_path)},
        },
        "builder_sha256": sha256_of(Path(__file__)),
        "vertices": {n: {"usd": len(s["usd"]), "stl": len(s["stl"]), "union": len(s["union"])} for n, s in sets.items()},
    }
    ec.write_hulls(out_path, sets, meta)
    return Path(out_path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build collider_hulls.npz from research 1's collider and visible-mesh extracts.")
    ap.add_argument("--left", type=Path, default=DEFAULT_LEFT, help="the arm's collider extract (usd_colliders_left.npz)")
    ap.add_argument("--knife", type=Path, default=DEFAULT_KNIFE, help="the knife's collider extract (usd_colliders_right.npz)")
    ap.add_argument("--visuals", type=Path, default=DEFAULT_VISUALS, help="the arm's visible meshes (usd_visuals_left.npz)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="the hulls file to write (.npz)")
    a = ap.parse_args(argv)
    print(f"wrote {build(a.left, a.knife, a.visuals, a.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
