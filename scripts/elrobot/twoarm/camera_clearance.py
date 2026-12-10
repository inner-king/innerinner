# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The wrist camera's guard (coder 1, 2026-11-14; the coordinator's camera rule, and research 1's ACCEPTANCE K1): a camera's ten points, the
eye and the nine points of its near clipping plane, their unsigned distance to the static surfaces and to the arms, and the check over the
physics steps. A camera passes when every one of its points is at least CAMERA_CLEARANCE_MM from every surface at every step.

Pure: numpy and trimesh only. No Isaac, OmniGibson or pxr. The static surfaces come from scene_surfaces.read_surfaces, and the arms' distances
from the runner's ExactClearance; both are passed in.

The distance is unsigned. A point inside a closed solid still reads its distance to the nearest surface, not a sign: the rule needs no sign,
because a path into a solid must pass through the clearance band around its surface on the way in. The step limit (STEP_LIMIT_FRACTION)
checks that between two steps the eye does not move far enough to jump over that band. It looks at the eye only; the near-plane points move
with the eye and with the rotation, which the limit does not bound.
"""

import math

import numpy as np
import trimesh

#: Every camera point at least this far from every surface (the coordinator, 11-14; research 1's ACCEPTANCE K1).
CAMERA_CLEARANCE_MM = 20.0
#: The runner's near clipping plane (its clipping_range is [0.01, 20.0]).
NEAR_CLIP_M = 0.01
#: The eye may move at most this share of the clearance between two steps (5 mm of 20 mm). A larger move is not trusted, and the check fails.
STEP_LIMIT_FRACTION = 0.25
#: The physics steps whose points one query of the static surfaces takes (50 steps of 10 points: 500 points). A whole path at once (1896 steps,
#: 18,960 points) cost about 5 MB a point in the 0663a3e run: ~90 GB and the OOM kill (oom_probe_0663a3e/README_ko.md). On the kitchen mesh, 50-step
#: blocks measured 17 s and 1.7 GB and 200-step blocks 85 s and 8.8 GB, so the block stays at 50.
STATIC_CHUNK_STEPS = 50
#: The margin (m) each block's surface is cropped to: a triangle within it of a point of the block is kept, so a distance up to it is exact.
#: CAMERA_CLEARANCE_MM plus 50 mm, so the crop is well clear of the rule's threshold.
STATIC_PAD_M = CAMERA_CLEARANCE_MM / 1000.0 + 0.05


def camera_points(eye, R_cam, focal_px, width, height, near_m=NEAR_CLIP_M):
    """The camera's ten points in metres: row 0 is the eye, and rows 1 to 9 are the near clipping plane's points.

    The plane's centre is eye - near * z (the camera looks along its -z). Its half sizes are near * (width / 2) / focal_px and
    near * (height / 2) / focal_px. The points run over sx and sy, each (-1, 0, 1): sx is the outer loop and sy the inner one, along the
    camera's x and y columns, so row 5 is the centre. This is left_wrist_eye_geometry.patch_points' order.
    """
    eye = np.asarray(eye, dtype=float).reshape(3)
    R = np.asarray(R_cam, dtype=float).reshape(3, 3)
    x_axis, y_axis, z_axis = R[:, 0], R[:, 1], R[:, 2]
    hw = near_m * (width / 2.0) / focal_px
    hh = near_m * (height / 2.0) / focal_px
    centre = eye - near_m * z_axis
    pts = [eye]
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            pts.append(centre + hw * sx * x_axis + hh * sy * y_axis)
    return np.array(pts)


class StaticSurfaces:
    """The static surfaces as triangles. Each point's unsigned distance to the nearest triangle, and the name of that triangle's surface.

    Args:
        soups: {surface name: (n, 3, 3) world triangles, float64}. A surface with no triangles is allowed.
    """

    def __init__(self, soups):
        self.names = list(soups)
        tris = [np.asarray(T, dtype=float).reshape(-1, 3, 3) for T in soups.values()]
        self._tris = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
        self._owner = np.concatenate([np.full(len(T), i) for i, T in enumerate(tris)]) if tris else np.zeros(0, dtype=int)
        self._mesh = None
        if len(self._tris):
            verts = self._tris.reshape(-1, 3)
            faces = np.arange(len(verts)).reshape(-1, 3)  # a triangle soup: no vertices are merged, so the faces are the triangles
            self._mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    def clearance_m(self, points):
        """The unsigned distance (m) from each point to the nearest triangle, and the name of the surface that triangle belongs to."""
        P = np.asarray(points, dtype=float).reshape(-1, 3)
        if self._mesh is None or len(P) == 0:
            return np.full(len(P), np.inf), np.array([None] * len(P), dtype=object)
        _, dist, tri = trimesh.proximity.closest_point(self._mesh, P)
        names = np.array(self.names, dtype=object)[self._owner[np.asarray(tri, dtype=int)]]
        return np.asarray(dist, dtype=float), names

    def cropped_to(self, points, pad_m=STATIC_PAD_M):
        """A copy that keeps only the triangles whose box overlaps the points' box, padded by pad_m.

        Any triangle within pad_m of a point is kept, since the point lies in the box. So a distance up to pad_m reads the same as before
        cropping. A farther one reads the distance to the nearest kept triangle, which is larger than the true one: an upper bound, not a
        lower one. A point with no triangle left in its box and pad reads inf.
        """
        P = np.asarray(points, dtype=float).reshape(-1, 3)
        lo, hi = P.min(axis=0) - pad_m, P.max(axis=0) + pad_m
        soups = {}
        for i, name in enumerate(self.names):
            T = self._tris[self._owner == i]
            if len(T):
                keep = np.all((T.max(axis=1) >= lo) & (T.min(axis=1) <= hi), axis=1)
                T = T[keep]
            soups[name] = T
        return StaticSurfaces(soups)


def _static_distances(static, A, chunk_steps, pad_m):
    """The distance (mm) and the surface name of every point in A (rows, then points), against the static surfaces.

    A moving camera's rows (steps) are queried in blocks of chunk_steps, each against the surfaces cropped to the block's box plus pad_m, so no
    query holds the whole surface for a long path (the 0663a3e OOM). A distance up to pad_m is exact; a farther one is an upper bound, and inf
    when no triangle is left. A fixed camera (one row, its k points) is queried against the whole surface: k points are small (10 for a
    camera, about 50 MB), so no crop is made.
    """
    shape = A.shape[:2]
    if static is None:
        return np.full(shape, np.inf), np.full(shape, None, dtype=object)
    if A.shape[0] == 1:
        dd, nn = static.clearance_m(A.reshape(-1, 3))
        return (np.asarray(dd, dtype=float) * 1000.0).reshape(shape), np.asarray(nn, dtype=object).reshape(shape)
    step = max(1, int(chunk_steps))
    dist = np.empty(shape)
    names = np.empty(shape, dtype=object)
    for a in range(0, A.shape[0], step):
        Q = A[a:a + step].reshape(-1, 3)
        dd, nn = static.cropped_to(Q, pad_m).clearance_m(Q)
        dist[a:a + step] = (np.asarray(dd, dtype=float) * 1000.0).reshape(-1, shape[1])
        names[a:a + step] = np.asarray(nn, dtype=object).reshape(-1, shape[1])
    return dist, names


#: The three statuses of a distance in the check's records (see check_steps).
WITHIN, BEYOND, NO_SURFACE = "within_pad", "beyond_pad", "no_surface"


def _has_surface(static):
    """Whether there is a surface to measure against: a static surface with triangles (a fake with no triangle list counts as one)."""
    if static is None:
        return False
    tris = getattr(static, "_tris", None)
    return tris is None or len(tris) > 0


def _status(mm, pad_mm, has_surface):
    """WITHIN when the distance is exact (at most pad_mm, or with no pad, the arms' distance); BEYOND when it is above the pad, or no finite
    distance was found although the surface has triangles; NO_SURFACE when there is nothing to measure against."""
    if math.isfinite(mm):
        return WITHIN if pad_mm is None or mm <= pad_mm else BEYOND
    return BEYOND if has_surface else NO_SURFACE


def _exact_or_none(mm, pad_mm, has_surface):
    """The distance in mm when it is exact (within the pad), else None: a value beyond the pad is an upper bound, not a measurement."""
    return mm if _status(mm, pad_mm, has_surface) == WITHIN else None


def _record(entry, pad_mm, has_surface):
    """A point's record: its clearance_mm exact only when within the pad, and its status."""
    status = _status(entry["clearance_mm"], pad_mm, has_surface)
    return {**entry, "clearance_mm": _exact_or_none(entry["clearance_mm"], pad_mm, has_surface), "status": status}


def check_steps(points_by_camera, phases, static=None, arm_distance=None, *, required_mm=CAMERA_CLEARANCE_MM, steps_per_tick=12,
                static_chunk_steps=STATIC_CHUNK_STEPS, static_pad_m=STATIC_PAD_M):
    """The clearance of every camera point at every physics step, against the static surfaces and the arms.

    Args:
        points_by_camera: {camera: (S, k, 3) points per physics step, in metres}, or (1, k, 3) for a fixed camera (the same at every step).
            S = len(phases) * steps_per_tick.
        phases: the stage name of each tick.
        static: a StaticSurfaces, or None.
        arm_distance: a callable (step, camera, points) -> (distance_m, who), or None when no arm is near, or None for no arms. The distance
            is the least over the given points; who names the arm or the knife. Zero is an overlap.
        required_mm: the clearance every point must keep (CAMERA_CLEARANCE_MM by default).
        steps_per_tick: physics steps per tick (12).
        static_chunk_steps: the steps per query of the static surfaces (STATIC_CHUNK_STEPS). Each block is queried against the surfaces
            cropped to its box plus static_pad_m, so no query holds the whole surface (the 0663a3e OOM).
        static_pad_m: the crop margin (STATIC_PAD_M). A distance up to it is exact; see the returned min_exact.

    Returns:
        {"ok", "reason" ("step_too_large", "clearance", or None), "required_mm",
        "min_clearance_mm" (the least over all points and steps, when it is within pad_mm: then it is exact; None otherwise, see min_status),
        "min_status" ("within_pad", "beyond_pad" or "no_surface"), "min_exact" (True exactly when min_status is "within_pad"),
        "pad_mm" (the crop margin in mm; None without static surfaces), "static_chunk_steps" (the steps per static query; None without static
        surfaces), "argmin" (the least point: camera, phase, tick, step_in_tick (from 1), clearance_mm (None unless within_pad), status, surface,
        point (its row; 0 is the eye, None for an arm)), "first_bad" (the first point below required_mm, in step order, in the same shape as argmin;
        None when none), "steps", "steps_below" (the steps at which some camera has a point below required_mm; counted over the whole path, not per
        block), "per_camera_min_mm" (each camera's least, exact only when within_pad; None otherwise), "per_camera_status" (each camera's status,
        the same three values), "static_argmin" (the least distance to the static surfaces alone, over all cameras and steps, in argmin's
        shape: camera, phase, tick, step_in_tick, clearance_mm (exact only within_pad), surface (the surface's name), point, status),
        "per_camera_static_min_mm" and "per_camera_static_status" (each camera's least to the static surfaces alone, the same meaning as
        per_camera_min_mm), "arm_argmin" (the least distance to the arms and the knife alone, in the same shape with the arm's or knife's name as
        surface and point None; exact; None when no arm distance was reported), "per_camera_arm_min_mm" (each camera's least to the arms alone;
        None when none), "max_eye_step_mm" (the largest move of an eye between two steps over the whole path), "surfaces" (the static
        surfaces' names)}. The step of a row s is tick s // steps_per_tick and step_in_tick s % steps_per_tick + 1. The combined fields
        (min_clearance_mm, argmin, per_camera_min_mm) are the least of the static and the arm distance at each point; the static and arm fields
        show each one alone, so a static clearance can be read without an arm's distance.

    The statuses: "within_pad" is an exact distance (at most pad_mm; with no static surface the arms' distances are exact, and then pad_mm is
    None and everything is within_pad). "beyond_pad" is a distance above pad_mm, or no finite distance although the static surface has triangles
    (the crop left none near the block); its value is an upper bound and is not printed. "no_surface" is nothing to measure against: no static
    surface with triangles, and no arm near. A camera's record therefore never states a distance it does not know.

    The verdict is exact in every case: a point below required_mm (at most pad_mm) reads its true distance, and a point beyond pad_mm is far
    above required_mm, so it cannot fail either way.

    Raises:
        ValueError: when there is nothing to measure against, no phase, no camera, or the points are not (1 or S, k >= 1, 3) and finite.
    """
    phases = list(phases)
    n_steps = len(phases) * steps_per_tick
    if static is None and arm_distance is None:
        raise ValueError("nothing to measure the cameras against: give the static surfaces, the arms, or both")
    if n_steps == 0:
        raise ValueError("no phases, so no steps to check")
    cams = list(points_by_camera)
    if not cams:
        raise ValueError("no camera points to check")
    pts = {}
    for cam in cams:
        A = np.asarray(points_by_camera[cam], dtype=float)
        if A.ndim != 3 or A.shape[2] != 3 or A.shape[1] < 1 or A.shape[0] not in (1, n_steps):
            raise ValueError(f"{cam}: the points must be shaped (1 or {n_steps}, k >= 1, 3), not {A.shape}")
        if not np.all(np.isfinite(A)):
            raise ValueError(f"{cam}: the points hold a value that is not finite")
        pts[cam] = A

    # the static distances of every point, in blocks of steps, each against the surfaces cropped to the block (see _static_distances)
    dist_mm, who_static = {}, {}
    for cam in cams:
        dist_mm[cam], who_static[cam] = _static_distances(static, pts[cam], static_chunk_steps, static_pad_m)

    max_eye_m = 0.0
    for cam in cams:
        A = pts[cam]
        if A.shape[0] > 1:
            eye = A[:, 0]
            max_eye_m = max(max_eye_m, float(np.linalg.norm(np.diff(eye, axis=0), axis=1).max()))

    best, first_bad, below_steps = None, None, 0
    per_camera_min = {cam: math.inf for cam in cams}
    # the static-only and the arm-only least distances, beside the combined one: each camera's, and over all cameras
    static_cam, arm_cam = {cam: None for cam in cams}, {cam: None for cam in cams}
    static_all, arm_all = None, None
    for s in range(n_steps):
        tick, step_in_tick = s // steps_per_tick, s % steps_per_tick + 1
        phase = phases[tick]
        step_below = False
        for cam in cams:
            row = s if pts[cam].shape[0] == n_steps else 0
            d = dist_mm[cam][row]
            j = int(np.argmin(d))
            static_here = {"camera": cam, "phase": phase, "tick": tick, "step_in_tick": step_in_tick, "clearance_mm": float(d[j]),
                           "surface": None if who_static[cam][row][j] is None else str(who_static[cam][row][j]), "point": j}
            if static_cam[cam] is None or static_here["clearance_mm"] < static_cam[cam]["clearance_mm"]:
                static_cam[cam] = static_here
            if static_all is None or static_here["clearance_mm"] < static_all["clearance_mm"]:
                static_all = static_here
            mm, surface, point = static_here["clearance_mm"], static_here["surface"], j
            if arm_distance is not None:
                res = arm_distance(s, cam, pts[cam][row])
                if res is not None:
                    arm_here = {"camera": cam, "phase": phase, "tick": tick, "step_in_tick": step_in_tick,
                                "clearance_mm": float(res[0]) * 1000.0, "surface": str(res[1]), "point": None}
                    if arm_cam[cam] is None or arm_here["clearance_mm"] < arm_cam[cam]["clearance_mm"]:
                        arm_cam[cam] = arm_here
                    if arm_all is None or arm_here["clearance_mm"] < arm_all["clearance_mm"]:
                        arm_all = arm_here
                    if arm_here["clearance_mm"] < mm:
                        mm, surface, point = arm_here["clearance_mm"], arm_here["surface"], None
            here = {"camera": cam, "phase": phase, "tick": tick, "step_in_tick": step_in_tick, "clearance_mm": mm,
                    "surface": None if surface is None else str(surface), "point": point}
            per_camera_min[cam] = min(per_camera_min[cam], mm)
            if best is None or mm < best["clearance_mm"]:
                best = here
            if mm < required_mm:
                step_below = True
                if first_bad is None:
                    first_bad = here
        below_steps += int(step_below)

    eye_step_mm = max_eye_m * 1000.0
    if eye_step_mm > required_mm * STEP_LIMIT_FRACTION:
        reason = "step_too_large"
    elif first_bad is not None:
        reason = "clearance"
    else:
        reason = None
    pad_mm = float(static_pad_m) * 1000.0 if static is not None else None
    has_surface = _has_surface(static)
    best_status = _status(best["clearance_mm"], pad_mm, has_surface)
    min_mm = best["clearance_mm"] if best_status == WITHIN else None
    return {"ok": reason is None, "reason": reason, "required_mm": float(required_mm),
            "min_clearance_mm": min_mm, "min_status": best_status, "min_exact": best_status == WITHIN,
            "pad_mm": pad_mm, "static_chunk_steps": None if static is None else int(static_chunk_steps),
            "argmin": _record(best, pad_mm, has_surface),
            "first_bad": None if first_bad is None else _record(first_bad, pad_mm, has_surface),
            "steps": n_steps, "steps_below": below_steps,
            "per_camera_min_mm": {cam: _exact_or_none(per_camera_min[cam], pad_mm, has_surface) for cam in cams},
            "per_camera_status": {cam: _status(per_camera_min[cam], pad_mm, has_surface) for cam in cams},
            # the static surfaces alone, and the arms alone (the combined fields above take the least of both): the static surfaces'
            # distance is the one a surface's clearance means; the arms' distances are exact (no pad), and None when no arm was reported
            "static_argmin": _record(static_all, pad_mm, has_surface),
            "per_camera_static_min_mm": {cam: _exact_or_none(static_cam[cam]["clearance_mm"], pad_mm, has_surface) for cam in cams},
            "per_camera_static_status": {cam: _status(static_cam[cam]["clearance_mm"], pad_mm, has_surface) for cam in cams},
            "arm_argmin": None if arm_all is None else dict(arm_all),
            "per_camera_arm_min_mm": {cam: (None if arm_cam[cam] is None else arm_cam[cam]["clearance_mm"]) for cam in cams},
            "max_eye_step_mm": eye_step_mm, "surfaces": list(static.names) if static is not None else []}
