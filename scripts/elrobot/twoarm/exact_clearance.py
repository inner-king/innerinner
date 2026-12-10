# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact clearance between the two arms, from their collider hulls: the convex distance (convex_distance.gjk_distance) between each part of
the right arm (its links and the knife) and each left link, at the arms' world poses (coder 1, 2026-11-14; design 5.13 and 5.20).

pair_clearance.PairClearance measures between surface samples, which overestimate the gap by about the sample spacing (2–4 mm). This module
measures between convex hulls and keeps PairClearance's method names and return values, so dart_plan.gap_functions can use either. The caller
passes each link's world pose, as the simulator or the kinematics reports it.

Each link's body is the convex hull of the union of two shapes (design 5.20): the simulator's collider (USD) and the visible mesh (STL), because
the simulator's gripper body has no collider while the picture and the hardware have one. The shape argument chooses one of the three:
"union" (the default, the two-arm distance), "usd" (the collider alone; a part with no collider, Gripper_Gear_v1_1, is then absent), or "stl"
(the visible mesh alone; the knife has no separate mesh, so it keeps its collider). distance_to_convex measures one arm against one convex body,
such as the tofu box or a board; the caller makes that object with shape="stl" for the visible-penetration records.

The hulls come from collider_hulls.npz, which build_collider_hulls.py writes. Layout of the file, for each part name:

    part_names           the part names: the arm's 19 links (both arms share the names), then the knife's blade, bolster and handle
    <name>__usd_points   the collider's hull vertices in the part's frame, (n, 3) in metres; (0, 3) when the part has no collider
    <name>__stl_points   the visible mesh's hull vertices in the part's frame; (0, 3) for the knife parts
    <name>__points       the union's hull vertices (for the knife, its collider's), the body the default shape measures
    <name>__center       the centre of an enclosing sphere of the union: the centre of its box
    <name>__radius       the sphere's radius: the largest distance from the centre to a union vertex
    meta_json            a JSON string: the input hashes, the builder's hash, the units and a description

The spheres give each pair a lower bound, |c_a - c_b| - r_a - r_b, which is never above the true distance. The object computes the spheres of
its own shape, and pairs are taken in the order of their bound. The result equals computing every pair (a test checks it); the spheres only
save the work.
"""

import hashlib
import json
from collections import namedtuple
from pathlib import Path

import numpy as np

from convex_distance import gjk_distance, minkowski_hull_distance

KNIFE_PARENT = "Gripper_Base_v1_1"  # the knife sits at this link's world pose times T_G_knife, the mount of knife_mount.py
KNIFE_PARTS = ("knife_blade", "knife_bolster", "knife_handle")
SHAPES = ("union", "usd", "stl")
TIE_M = 1e-12  # distances this close count as a tie, and the tie goes to the pair the all-pairs search would meet first

Part = namedtuple("Part", "name points center radius")  # points and centre are in the frame the caller gives them in


def _cloud(P, what, allow_empty):
    """A finite (n, 3) array in metres; an empty set is (0, 3) and is allowed only where allow_empty says so."""
    arr = np.asarray(P, dtype=float)
    if arr.size == 0 and allow_empty:
        return np.zeros((0, 3))
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 1 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{what}: expected a finite (n, 3) array with n >= 1, got shape {arr.shape}")
    return arr


def write_hulls(path, parts, meta=None):
    """Write a hulls file in the layout above.

    Args:
        path: the output path; it must end in .npz.
        parts: {name: {"usd": points, "stl": points, "union": points}}, each an (n, 3) array in metres; usd and stl may be empty, union not.
        meta: a JSON-serialisable dict stored as meta_json (sorted keys, so the same meta gives the same bytes).

    Raises:
        ValueError: for a path that is not .npz, a part missing one of its three sets, or a set that is not a finite (n, 3) array.
    """
    if not str(path).endswith(".npz"):
        raise ValueError(f"the hulls file must be an .npz, got {path}")
    arrays = {"part_names": np.array(list(parts), dtype=str)}
    for name, sets in parts.items():
        if not {"usd", "stl", "union"} <= set(sets):
            raise ValueError(f"part {name} needs the usd, stl and union sets")
        usd = _cloud(sets["usd"], f"part {name} usd", allow_empty=True)
        stl = _cloud(sets["stl"], f"part {name} stl", allow_empty=True)
        union = _cloud(sets["union"], f"part {name} union", allow_empty=False)
        c = (union.min(axis=0) + union.max(axis=0)) / 2.0
        arrays[f"{name}__usd_points"] = usd
        arrays[f"{name}__stl_points"] = stl
        arrays[f"{name}__points"] = union
        arrays[f"{name}__center"] = c
        arrays[f"{name}__radius"] = np.array(float(np.max(np.linalg.norm(union - c, axis=1))))
    arrays["meta_json"] = np.array(json.dumps(meta or {}, sort_keys=True))
    np.savez(path, **arrays)


def _pose(T, name):
    arr = np.asarray(T, dtype=float)
    if arr.shape != (4, 4):
        raise ValueError(f"{name} must be a 4x4 transform, got shape {arr.shape}")
    return arr


def _place(part, T):
    """The part under the rigid transform T: its points and centre in the world. The radius does not change under a rigid motion."""
    R, t = T[:3, :3], T[:3, 3]
    return Part(part.name, part.points @ R.T + t, R @ part.center + t, part.radius)


def _part(name, P):
    """A part whose sphere is the centre of its points' box, with the largest distance from that centre as radius."""
    c = (P.min(axis=0) + P.max(axis=0)) / 2.0
    return Part(name, P, c, float(np.max(np.linalg.norm(P - c, axis=1))))


def _chosen_points(z, name, shape):
    """The points of one part for the shape. The knife has no visible mesh, so its collider stands in for the stl shape."""
    if shape == "union":
        return np.asarray(z[f"{name}__points"], dtype=float)
    if shape == "usd":
        return np.asarray(z[f"{name}__usd_points"], dtype=float)
    stl = np.asarray(z[f"{name}__stl_points"], dtype=float)
    return stl if len(stl) else np.asarray(z[f"{name}__points"], dtype=float)


def _nearest(right, left, upper_m, distance):
    """The nearest pair of placed parts, as (distance, right name, left name), or (inf, None, None) when none is below upper_m.

    The lower bounds of all pairs are computed at once; pairs are then taken in order of their bound, and the search stops once a bound
    exceeds both the best distance so far and upper_m. A bound never exceeds its pair's distance, so no pair that could win is skipped.
    distance(right_part, left_part) gives a pair's exact distance; the caller decides how a failure is answered."""
    nl = len(left)
    C_r = np.array([p.center for p in right])
    R_r = np.array([p.radius for p in right])
    C_l = np.array([p.center for p in left])
    R_l = np.array([p.radius for p in left])
    lb = (np.linalg.norm(C_r[:, None, :] - C_l[None, :, :], axis=2) - R_r[:, None] - R_l[None, :]).ravel()
    order = np.argsort(lb, kind="stable")
    limit = np.inf if upper_m is None else float(upper_m)
    best_d, best_k = np.inf, None
    for k in order:
        if lb[k] > min(limit, best_d) + TIE_M:
            break
        i, j = divmod(int(k), nl)
        d = distance(right[i], left[j])
        if not d < limit:
            continue
        if best_k is None or d < best_d - TIE_M or (abs(d - best_d) <= TIE_M and k < best_k):
            best_d, best_k = d, int(k)
    if best_k is None:
        return float("inf"), None, None
    i, j = divmod(best_k, nl)
    return float(best_d), right[i].name, left[j].name


class ExactClearance:
    """The exact clearance between the two arms. The methods and their results follow pair_clearance.PairClearance.

    Attributes:
        shape: "union", "usd" or "stl": which points each body is the hull of (see the module docstring).
        parts: {name: Part} of this shape, in their own frames; a part with no points for the shape is absent.
        links: the arm's link parts (the same names serve both arms).
        knife: the knife's parts, in the knife frame.
        T_G_knife: the knife's 4x4 mount on Gripper_Base_v1_1, or None when the knife is always given by its pose.
        fallbacks: the pairs answered by the Minkowski hull because gjk_distance raised RuntimeError.
        _left: the left arm's placed parts, set by set_left; None before it is called, and a new object after each call.
            dart_plan.gap_functions compares this object by identity to tell whether its cache entry is still its own.
    """

    def __init__(self, hulls_path, T_G_knife=None, shape="union"):
        if shape not in SHAPES:
            raise ValueError(f"shape must be one of {SHAPES}, got {shape!r}")
        z = np.load(hulls_path, allow_pickle=False)
        self.shape = shape
        self.hulls_file = Path(hulls_path).name  # the record of which hulls made the plan (the runner's json)
        self.hulls_sha256 = hashlib.sha256(Path(hulls_path).read_bytes()).hexdigest()
        self.parts = {}
        for name in (str(n) for n in z["part_names"]):
            points = _chosen_points(z, name, shape)
            if len(points):
                self.parts[name] = _part(name, points)
        self.links = {n: p for n, p in self.parts.items() if n not in KNIFE_PARTS}
        self.knife = {n: self.parts[n] for n in KNIFE_PARTS if n in self.parts}
        self.meta = json.loads(str(z["meta_json"]))
        self.T_G_knife = None if T_G_knife is None else _pose(T_G_knife, "T_G_knife")
        self._left = None
        self.fallbacks = 0

    def _pair_distance(self, r, l):
        """The exact distance between two placed parts: gjk_distance, or the Minkowski hull when GJK raises (the pair is then counted in
        fallbacks). The hull is slower but has no stall or iteration limit, so a plan does not die on one pair.

        Raises:
            RuntimeError: when both fail, which happens for a flat pair (two plates in parallel planes); the message names both parts.
        """
        try:
            return gjk_distance(r.points, l.points)[0]
        except RuntimeError as gjk_error:
            self.fallbacks += 1
            try:
                return minkowski_hull_distance(r.points, l.points)
            except RuntimeError as hull_error:
                raise RuntimeError(f"no distance between {r.name} and {l.name}: GJK failed ({gjk_error}) and so did the hull fallback "
                                   f"({hull_error})") from hull_error

    def _arm(self, poses):
        """The arm's link parts placed at their poses. A link with no pose in the dict is skipped, as pair_clearance skips it."""
        out = []
        for name, part in self.links.items():
            T = poses.get(name)
            if T is not None:
                out.append(_place(part, _pose(T, f"the pose of {name}")))
        return out

    def _knife_pose(self, right_poses, knife_pose):
        """The knife's world pose: knife_pose when given, else Gripper_Base_v1_1's pose times T_G_knife, else None (no knife in the dict)."""
        if knife_pose is not None:
            return _pose(knife_pose, "knife_pose")
        if KNIFE_PARENT not in right_poses:
            return None
        if self.T_G_knife is None:
            raise ValueError(f"the knife sits on {KNIFE_PARENT}, which needs T_G_knife (or pass knife_pose)")
        return _pose(right_poses[KNIFE_PARENT], KNIFE_PARENT) @ self.T_G_knife

    def set_left(self, left_poses):
        """Place the left arm for the searches that follow. Each call makes a new cache object (see _left)."""
        self._left = self._arm(left_poses)

    def min_distance_right(self, right_poses, upper_m=None, knife_pose=None):
        """The smallest distance (m) between the right arm, its links and the knife, and the left arm set by set_left.

        Args:
            right_poses: {link name: 4x4 world pose} of the right arm; the Gripper_Base_v1_1 pose places the knife unless knife_pose is given.
            upper_m: only distances below this count; if none is, the result is (inf, None, None), as in pair_clearance.
            knife_pose: the knife prim's 4x4 world pose, used instead of the mount.

        Returns:
            (distance_m, right_part, left_part), the distance at least zero; right_part and left_part name the parts that realise it.

        Raises:
            RuntimeError: when set_left has not been called.
        """
        if self._left is None:
            raise RuntimeError("set_left(left_poses) must be called before min_distance_right")
        right = self._arm(right_poses)
        knife = self._knife_pose(right_poses, knife_pose)
        if knife is not None:
            right += [_place(part, knife) for part in self.knife.values()]
        if not right or not self._left:
            return float("inf"), None, None
        return _nearest(right, self._left, upper_m, self._pair_distance)

    def min_distance(self, left_poses, right_poses, upper_m=None, knife_pose=None):
        """set_left(left_poses), then min_distance_right(right_poses, ...): the two arms' full search, as in pair_clearance."""
        self.set_left(left_poses)
        return self.min_distance_right(right_poses, upper_m=upper_m, knife_pose=knife_pose)

    def distance_to_convex(self, poses, points_world, parts=None, knife_pose=None):
        """The exact distance (m) from one arm to one convex body, with the nearest part and every part's distance.

        The arm's links are placed at poses, a dict of world poses as for set_left; a link without a pose is skipped. The body is the convex hull
        of points_world. The knife joins the measurement only when knife_pose is given, as the right arm's knife does in min_distance_right.

        Args:
            poses: {link name: 4x4 world pose} of one arm.
            points_world: the body's points in the world, (n, 3) metres: a box's eight corners, a board's corners.
            parts: the link names to measure; None measures every link of this object.
            knife_pose: the knife's 4x4 world pose; None leaves the knife out.

        Returns:
            (distance_m, nearest, distances): the smallest distance (zero when the body touches or overlaps a part), the part that gives it,
            and {part name: its distance in m} for every part measured. With no part placed, (inf, None, {}).

        Raises:
            ValueError: for a part name this object does not have.
        """
        body = Part("convex body", _cloud(points_world, "points_world", allow_empty=False), None, None)
        names = list(self.links) if parts is None else list(parts)
        unknown = [n for n in names if n not in self.links]
        if unknown:
            raise ValueError(f"no link named {unknown} in this object (shape {self.shape})")
        placed = []
        for n in names:
            T = poses.get(n)
            if T is not None:
                placed.append(_place(self.links[n], _pose(T, f"the pose of {n}")))
        if knife_pose is not None:
            K = _pose(knife_pose, "knife_pose")
            placed += [_place(part, K) for part in self.knife.values()]
        if not placed:
            return float("inf"), None, {}
        distances = {part.name: self._pair_distance(part, body) for part in placed}
        nearest = min(distances, key=distances.get)  # the first of equal distances, in the order measured
        return float(distances[nearest]), nearest, distances

    def max_vertex_displacement_mm(self, poses_a, poses_b):
        """The largest move (mm) of one arm's link vertices between two poses of the arm.

        Each vertex of each link that both dicts place is taken in its link frame and moved from its world position under poses_a to its
        world position under poses_b. Zero when no link is in both dicts. The knife is not included; see relative_step_motion_mm."""
        worst = 0.0
        for name, part in self.links.items():
            if name not in poses_a or name not in poses_b:
                continue
            a = _place(part, _pose(poses_a[name], f"the pose of {name}")).points
            b = _place(part, _pose(poses_b[name], f"the pose of {name}")).points
            worst = max(worst, float(np.linalg.norm(a - b, axis=1).max()))
        return 1000.0 * worst

    def relative_step_motion_mm(self, left_a, left_b, right_a, right_b, knife_a=None, knife_b=None):
        """An upper bound (mm) on how much the distance between a left point and a right point can change in one step.

        It is the left arm's largest vertex move plus the right side's largest move, where the right side is the larger of its links' move and
        the knife's. The knife is included only when its pose is known at both steps (knife_a and knife_b, or the mount on each right pose)."""
        left = self.max_vertex_displacement_mm(left_a, left_b)
        right = self.max_vertex_displacement_mm(right_a, right_b)
        Ka = self._knife_pose(right_a, knife_a)
        Kb = self._knife_pose(right_b, knife_b)
        if Ka is not None and Kb is not None:
            worst = 0.0
            for part in self.knife.values():
                a = _place(part, Ka).points
                b = _place(part, Kb).points
                worst = max(worst, float(np.linalg.norm(a - b, axis=1).max()))
            right = max(right, 1000.0 * worst)
        return left + right
