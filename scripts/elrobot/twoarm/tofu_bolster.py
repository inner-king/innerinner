# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The bolster and tip clearances of the two-arm tofu cut, the blade's axis deviation and the bolster path gap, as pure functions (coder 1,
2026-11-14; design 5.18 and its section 6; research 2's tofu/CUTTING_ko.md, lines 244–249, and line 195 for the blade's values).

The knife frame is the knife prim's own frame: x runs from the handle to the tip, and the origin is on the edge line at the bolster side. The
bolster face is at x = bolster_face_knife_x_m (0 in the layout). The edge is straight from x = 0 to 0.096 and rises to the tip at x = 0.16 (the
layout's knife.edge_straight_knife_x_m and knife.edge_rises_to_tip_m); KnifeGeometry.edge_height gives the rise at u = x - half_length.

The clearances measure the tofu box's corners in the knife frame. bolster_clearance_mm is positive while the tofu is past the bolster face,
toward the tip. tip_clearance_mm is positive while the tofu's far corner stays short of x_0.5, where the edge stands 0.5 mm above its straight
part. bolster_path_gap_mm is the exact distance from the tofu box to the bolster and handle boxes, which convex_distance computes.
blade_axis_deviation_mm projects the planned-to-actual knife offset onto the blade's axis.
"""

import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))  # the simfoundry package, as build_tofu_box.py does
from simfoundry.cutting.box_asset import TOFU_SIZE_M  # noqa: E402

from convex_distance import gjk_distance  # noqa: E402

TIP_REFERENCE_HEIGHT_M = 0.0005  # x_0.5 is where the edge stands this far above its straight part
ORTHO_TOL = 1e-6  # the rotation block of a pose must be orthonormal to this (a scaled matrix is refused, not silently used)
AXIS_NORM_TOL = 1e-6  # the blade's axis must be a unit vector to this
_SIGNS = np.array([[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)])  # the eight corners, as signs


def _pose(T, name):
    arr = np.asarray(T, dtype=float)
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 4x4 transform, got shape {arr.shape}")
    if not np.allclose(arr[3], [0.0, 0.0, 0.0, 1.0]):
        raise ValueError(f"{name} must end in the row [0, 0, 0, 1]")
    if not np.allclose(arr[:3, :3].T @ arr[:3, :3], np.eye(3), atol=ORTHO_TOL):
        raise ValueError(f"{name} must be rigid: its rotation block is not orthonormal")
    return arr


def _points(P, name):
    arr = np.asarray(P, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 1 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite (n, 3) array with n >= 1, got shape {arr.shape}")
    return arr


def _quat_to_matrix(q):
    """The rotation matrix of a unit quaternion (x, y, z, w)."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def box_corners(box):
    """The eight corners of an axis-aligned box, given as {"x": [lo, hi], "y": [lo, hi], "z": [lo, hi]} in metres (the layout's
    bolster_box_knife_m and handle_box_knife_m have this form, in the knife frame).

    Raises:
        ValueError: when an axis is missing or its lo exceeds its hi.
    """
    ranges = []
    for axis in ("x", "y", "z"):
        if axis not in box:
            raise ValueError(f"the box has no {axis} range")
        lo, hi = (float(v) for v in box[axis])
        if not lo <= hi:
            raise ValueError(f"the box's {axis} range is {lo}..{hi}: lo exceeds hi")
        ranges.append((lo, hi))
    return np.array([[x, y, z] for x in ranges[0] for y in ranges[1] for z in ranges[2]])


def tofu_vertices_world(centre_m, quat_xyzw, size_m=TOFU_SIZE_M):
    """The eight corners of the tofu box in the world (m).

    Args:
        centre_m: the box's centre in the world, (3,).
        quat_xyzw: the box's orientation as a quaternion (x, y, z, w); it is normalised here.
        size_m: the box's full size along its own axes (m); the default is box_asset.TOFU_SIZE_M (96.3 x 91.8 x 30 mm).

    Returns:
        (8, 3) world points.
    """
    c = np.asarray(centre_m, dtype=float)
    if c.shape != (3,) or not np.all(np.isfinite(c)):
        raise ValueError(f"centre_m must be a finite (3,) vector, got shape {c.shape}")
    q = np.asarray(quat_xyzw, dtype=float)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or not np.linalg.norm(q) > 0.0:
        raise ValueError(f"quat_xyzw must be a finite, non-zero (4,) quaternion, got {q}")
    s = np.asarray(size_m, dtype=float)
    if s.shape != (3,) or not np.all(s > 0.0):
        raise ValueError(f"size_m must be three positive lengths, got {s}")
    R = _quat_to_matrix(q / np.linalg.norm(q))
    return c + (_SIGNS * (0.5 * s)) @ R.T


def to_knife_frame(points_world, knife_T_world):
    """The points (n, 3) in the knife frame: the inverse of the knife prim's world pose applied to each point.

    Args:
        points_world: (n, 3) world points (m).
        knife_T_world: the knife prim's 4x4 world pose (rigid).

    Returns:
        (n, 3) knife-frame points, R^T (p - t) for each point.
    """
    T = _pose(knife_T_world, "knife_T_world")
    P = _points(points_world, "points_world")
    return (P - T[:3, 3]) @ T[:3, :3]


def bolster_clearance_mm(vertices_k, bolster_face_x_m=0.0):
    """1000 x (the smallest knife-frame x of the tofu's corners - the bolster face's x); positive when the tofu is past the face, toward the tip.

    Args:
        vertices_k: the tofu's corners in the knife frame, (n, 3) (see to_knife_frame).
        bolster_face_x_m: the bolster face's knife-frame x (the layout's knife.bolster_face_knife_x_m, 0 there).
    """
    V = _points(vertices_k, "vertices_k")
    return 1000.0 * (float(V[:, 0].min()) - float(bolster_face_x_m))


def tip_reference_x_m(geometry, height_m=TIP_REFERENCE_HEIGHT_M):
    """The knife-frame x where the blade's edge stands height_m above its straight part, by bisection on KnifeGeometry.edge_height.

    The edge rises monotonically on the belly, from 0 at x = half_length - belly_length to tip_rise at x = 2 half_length, so bisection finds
    the crossing. The curve is KnifeGeometry's own, and no second copy of it is kept here, so the blade's shape cannot drift from the
    simulator's. With the blade's values (half_length 0.08, belly_length 0.064, tip_rise 0.016) and 0.5 mm, the result is 0.107314 m.

    Raises:
        ValueError: when the blade has no belly (its edge stays straight) or height_m is not between 0 and tip_rise.
    """
    half = float(geometry.half_length)
    belly = float(geometry.belly_length)
    rise = float(geometry.tip_rise)
    if not belly > 0.0 or not rise > 0.0:
        raise ValueError("the blade has no belly, so its edge never rises")
    if not 0.0 < height_m < rise:
        raise ValueError(f"height_m must be between 0 and the tip rise {rise} m, got {height_m}")
    lo, hi = half - belly, half  # the edge height is 0 at lo and the tip rise at hi
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if float(geometry.edge_height(mid)) < height_m:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) + half


def tip_clearance_mm(vertices_k, geometry):
    """1000 x (x_0.5 - the largest knife-frame x of the tofu's corners); recorded only (research 2)."""
    V = _points(vertices_k, "vertices_k")
    return 1000.0 * (tip_reference_x_m(geometry) - float(V[:, 0].max()))


def edge_lift_at_tofu_tip_mm(vertices_k, geometry):
    """1000 x the edge's height above its straight part at the tofu's far end: edge_height(largest corner x - half_length). Recorded only."""
    V = _points(vertices_k, "vertices_k")
    u = float(V[:, 0].max()) - float(geometry.half_length)
    return 1000.0 * float(geometry.edge_height(u))


def bolster_path_gap_mm(knife_T_world_seq, tofu_vertices_world, boxes_knife_m):
    """The exact distance (mm) from the tofu box to the bolster box and to the handle box at each tick, with the smaller one and its part.

    Args:
        knife_T_world_seq: the knife prim's 4x4 world pose at each tick (a sequence of rigid 4x4 transforms).
        tofu_vertices_world: the tofu's corners in the world, (8, 3) when the tofu does not move along the path, or (ticks, 8, 3).
        boxes_knife_m: {"bolster": box, "handle": box} in the knife frame, each box {"x": [lo, hi], "y": [lo, hi], "z": [lo, hi]} in metres
            (the layout's knife.bolster_box_knife_m and knife.handle_box_knife_m).

    Returns:
        dict with "per_tick_mm" (ticks,), the smaller distance at each tick; "part" (list of str), the part that gives it; "min_mm", the
        smallest over the ticks; and "min_tick", the first tick where it occurs. A value of 0 means the tofu touches or overlaps the part.

    Raises:
        ValueError: for no ticks, a tofu sequence of the wrong length, or a malformed box.
    """
    poses = [_pose(T, f"knife_T_world_seq[{i}]") for i, T in enumerate(knife_T_world_seq)]
    if not poses:
        raise ValueError("knife_T_world_seq has no ticks")
    tofu = np.asarray(tofu_vertices_world, dtype=float)
    static = tofu.ndim == 2
    if not static and (tofu.ndim != 3 or tofu.shape[0] != len(poses)):
        raise ValueError(f"tofu_vertices_world must be (8, 3) or ({len(poses)}, 8, 3), got shape {tofu.shape}")
    boxes = {name: box_corners(boxes_knife_m[name]) for name in ("bolster", "handle")}
    per_tick, part = [], []
    for i, T in enumerate(poses):
        Vk = to_knife_frame(tofu if static else tofu[i], T)
        best_name, best = None, np.inf
        for name in ("bolster", "handle"):
            d = gjk_distance(boxes[name], Vk)[0]  # exact, and 0 when the boxes touch or overlap
            if d < best:
                best_name, best = name, d
        per_tick.append(1000.0 * best)
        part.append(best_name)
    per_tick = np.asarray(per_tick)
    k = int(np.argmin(per_tick))
    return {"per_tick_mm": per_tick, "part": part, "min_mm": float(per_tick[k]), "min_tick": k}


def blade_axis_deviation_mm(planned_knife_pos, actual_knife_pos, axis_world):
    """The largest deviation (mm) of the knife's actual position from its planned position along the blade's axis, and the tick it occurs at.

    Args:
        planned_knife_pos, actual_knife_pos: (ticks, 3) knife positions in the world (m), one row per tick.
        axis_world: the blade's axis in the world, a unit vector (the tofu frame's u axis, as the caller states it).

    Returns:
        (max_abs_mm, tick): the largest absolute projection of (actual - planned) onto the axis, and the first tick where it occurs. The
        offset perpendicular to the axis does not count.

    Raises:
        ValueError: for mismatched shapes, or an axis that is not a unit vector.
    """
    P = _points(planned_knife_pos, "planned_knife_pos")
    A = _points(actual_knife_pos, "actual_knife_pos")
    if P.shape != A.shape:
        raise ValueError(f"the planned and actual positions differ in shape: {P.shape} and {A.shape}")
    a = np.asarray(axis_world, dtype=float)
    if a.shape != (3,) or not np.all(np.isfinite(a)) or abs(np.linalg.norm(a) - 1.0) > AXIS_NORM_TOL:
        raise ValueError(f"axis_world must be a unit (3,) vector, got {a}")
    dev = (A - P) @ a
    k = int(np.argmax(np.abs(dev)))
    return 1000.0 * float(abs(dev[k])), k
