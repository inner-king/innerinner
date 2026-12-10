# SPDX-License-Identifier: Apache-2.0
"""5.20에서 정확 거리로 대체됨 (exact_clearance.py, C14c-1). Two-arm clearance for the runner: the smallest distance between the right arm (with its wrist knife) and the left arm.

연구 1, 2026-11-14. Pure numpy + scipy, no URDF and no forward kinematics: the caller passes each link's world pose as the simulator
reports it, and this module moves fixed surface samples with them.

The samples come from ``clearance_points.npz``, written by ``build_clearance_points.py``:

- every link's PhysX collider (the convex hull of its URDF STL, as the USD's ``physics:approximation = "convexHull"``; the
  Gripper_Gear has no collider), sampled about every 2 mm (``dense``) or 4 mm (``coarse``), in that link's own frame;
- the knife's three colliders (blade, bolster, handle, knife_asset.py's geometry) in the right arm's Gripper_Base_v1_1 frame, at
  코더 2's v4 wrist mount.

The distance is between samples, so it overestimates the true gap by up to about the spacing (dense ~2 mm, coarse ~4 mm).

Usage::

    pc = PairClearance("clearance_points.npz", density="dense")
    d_m, right_part, left_part = pc.min_distance(left_poses, right_poses)
    # left_poses / right_poses: {link name: 4x4 world transform}; the right arm's Gripper_Base_v1_1 pose carries the knife

When the left arm does not move (it presses while the right arm cuts), call ``set_left(left_poses)`` once and then
``min_distance_right(right_poses)``, which skips rebuilding the left arm's tree.
"""

import numpy as np
from scipy.spatial import cKDTree

KNIFE_PARENT = "Gripper_Base_v1_1"


class PairClearance:
    def __init__(self, path, density="dense"):
        z = np.load(path, allow_pickle=False)
        names = [str(n) for n in z[f"{density}_names"]]
        self.links = {n: z[f"{density}__{n}"] for n in names}
        self.knife = z[f"{density}__knife"]                       # in the right Gripper_Base_v1_1 frame (v4 mount)
        self.knife_k = z[f"{density}__knife_kframe"]              # the same points in the knife's own frame (knife_asset.py)
        self.knife_parts = np.array([str(s) for s in z[f"{density}__knife_parts"]])
        self._left = None

    def _cloud(self, poses, with_knife, knife_pose=None):
        P, own = [], []
        for n, pts in self.links.items():
            T = poses.get(n)
            if T is None:
                continue
            P.append(pts @ T[:3, :3].T + T[:3, 3]); own += [n] * len(pts)
        if with_knife and knife_pose is not None:              # the knife prim's own world pose, as the simulator reports it
            T = knife_pose
            P.append(self.knife_k @ T[:3, :3].T + T[:3, 3]); own += list(self.knife_parts)
        elif with_knife and KNIFE_PARENT in poses:              # else: the v4 mount on the right Gripper_Base
            T = poses[KNIFE_PARENT]
            P.append(self.knife @ T[:3, :3].T + T[:3, 3]); own += list(self.knife_parts)
        return np.vstack(P), np.array(own)

    def set_left(self, left_poses):
        PL, ownL = self._cloud(left_poses, False)
        self._left = (cKDTree(PL), ownL)

    def min_distance_right(self, right_poses, upper_m=None, knife_pose=None):
        """Smallest distance (m) and the right and left parts. With ``upper_m`` (e.g. 0.03) the search stops looking beyond that
        distance, which is much faster; if nothing is closer it returns (inf, None, None). ``knife_pose`` (4x4, the knife prim's
        world pose) replaces the v4 mount when given."""
        tree, ownL = self._left
        PR, ownR = self._cloud(right_poses, True, knife_pose)
        if upper_m is None:
            d, i = tree.query(PR)
        else:
            d, i = tree.query(PR, distance_upper_bound=float(upper_m))
        k = int(np.argmin(d))
        if not np.isfinite(d[k]):
            return float("inf"), None, None
        return float(d[k]), str(ownR[k]), str(ownL[i[k]])

    def min_distance(self, left_poses, right_poses, upper_m=None, knife_pose=None):
        self.set_left(left_poses)
        return self.min_distance_right(right_poses, upper_m, knife_pose)
