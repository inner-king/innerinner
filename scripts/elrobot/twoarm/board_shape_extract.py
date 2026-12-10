# SPDX-License-Identifier: Apache-2.0
"""The cutting board's shapes from its USD, extracted once (t2_scene_calls.level_board_pose and t2_board_check).

Run in the environment that has pxr (the light editor's usd-core, simfoundry-editor), read-only:
    python board_shape_extract.py <board.usd> <out.json>

The USD has two mesh prims, and they are kept apart (EPISODE_T2_SCENE_APPLY.md, 5.3):
  * visual: the mesh under .../visuals/ (21,949 points, 40,000 faces, no collision API). P3 levels the board with this mesh alone
    (tofu_policy_episodes.level_board on the reconstructed board mesh). Kept as its centroid, covariance (the PCA of its points), and the
    convex hull's vertices (a linear height over all the points is extreme at a hull vertex, so the lowest and highest points are exact).
  * collision: the mesh under .../collisions/ (58 points, a convex-hull approximation with CollisionAPI). PhysX collides with this mesh, so
    it is the board's collider for the 6c check; kept whole (58 points).
The USD's sha256 is written in the file: a different asset stops the reader.
"""

import hashlib
import json
import sys

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull


def main(usd_path, out_path):
    stage = Usd.Stage.Open(usd_path)
    root = stage.GetDefaultPrim()
    visual, collision = [], []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        M = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        world_local = pts @ M[:3, :3].T + M[:3, 3]
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collision.append(world_local)
        else:
            visual.append(world_local)
    v = np.vstack(visual)
    c = np.vstack(collision)
    centroid = v.mean(axis=0)
    cov = np.cov((v - centroid).T, bias=True)
    hull = v[ConvexHull(v).vertices]
    with open(usd_path, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    out = {"usd": usd_path.rsplit("/", 1)[-1], "usd_sha256": sha,
           "visual": {"n_points": int(len(v)), "centroid": centroid.tolist(), "cov": cov.tolist(), "hull": hull.tolist()},
           "collision": {"n_points": int(len(c)), "points": c.tolist()},
           "note": "asset frame. Levelling uses the visual shape only (PCA of cov, smallest eigenvector; heights from the visual hull)."}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("visual", len(v), "hull", len(hull), "collision", len(c), "sha256", sha[:16])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
