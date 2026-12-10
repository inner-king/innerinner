# SPDX-License-Identifier: Apache-2.0
"""The board's collider against the MPM plane under the knife's path (6c; the prereg 7판 3e, coder 1's judge reads the value).

The rule (EPISODE_T2_SCENE_APPLY.md 5.4): under the footprint F, the PhysX board collider's top must not be above the MPM plane (one way).
  * F: the union, over every physics step of R3b and R4 (the lift), of the blade's xy projection inflated by RADIUS_M, sampled on a GRID_M grid.
  * the collider's top over (x, y): the upper envelope of the collider's convex hull (exact: the upper facets), NaN outside its projection.
  * the value (mm): the largest (collider top - plane) over the grid points of F that the collider covers; <= 0 passes. Rounded to 1 nm, because
    the hull's facet equations carry about 1e-17 m of noise, and an exact 0.0 must pass.

Also here, as records (not judged): the AABB top minus the plane, the gap (plane - top) over F, and the least distance between the knife's
bracket boxes and the collider (convex polytopes, a small quadratic program).

Pure functions. The runner feeds the knife's world samples and the collider; nothing here starts a simulator.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, Delaunay, cKDTree

RADIUS_M = 0.002  # the footprint's inflation, around each blade sample's xy projection
GRID_M = 0.0005  # the grid of F
VALUE_ROUND_MM = 1e-6  # 1 nm: the facet noise (about 1e-17 m) must not turn an exact 0.0 into a failure


def footprint(blade_xy, radius_m=RADIUS_M, grid_m=GRID_M):
    """The grid points (M, 2) of F: those within radius_m of some blade sample's xy projection (the union of the disks).

    Args:
        blade_xy: (N, 2) the blade samples' xy over every step (world, metres).

    Returns:
        (M, 2) the grid points inside F.
    """
    P = np.asarray(blade_xy, dtype=float).reshape(-1, 2)
    P = np.unique(np.round(P / 1e-4) * 1e-4, axis=0)  # 0.1 mm: enough for a 2 mm disk
    lo = P.min(axis=0) - radius_m
    hi = P.max(axis=0) + radius_m
    xs = np.arange(lo[0], hi[0] + grid_m, grid_m)
    ys = np.arange(lo[1], hi[1] + grid_m, grid_m)
    G = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
    d, _ = cKDTree(P).query(G, distance_upper_bound=radius_m)
    return G[np.isfinite(d) & (d <= radius_m)]


class UpperEnvelope:
    """The top of a convex solid over the xy plane: height(xy) is its highest point above (x, y); NaN where its projection does not reach."""

    def __init__(self, points3d):
        P = np.asarray(points3d, dtype=float).reshape(-1, 3)
        eq = ConvexHull(P).equations  # rows (nx, ny, nz, d): inside is n.x + d <= 0
        up = eq[eq[:, 2] > 1e-12]  # the upper facets: n_z > 0
        self._nx, self._ny, self._nz, self._d = up[:, 0], up[:, 1], up[:, 2], up[:, 3]
        self._tri = Delaunay(P[:, :2])  # the projection's triangulation: the inside test

    def heights(self, xy, chunk=20000):
        """The top z over each (x, y) of xy (M, 2); NaN outside the solid's projection."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = np.full(len(xy), np.nan)
        inside = self._tri.find_simplex(xy) >= 0
        idx = np.flatnonzero(inside)
        for s in range(0, len(idx), chunk):
            sel = idx[s:s + chunk]
            x, y = xy[sel, 0:1], xy[sel, 1:2]
            tops = (-self._d[None, :] - self._nx[None, :] * x - self._ny[None, :] * y) / self._nz[None, :]
            out[sel] = tops.min(axis=1)
        return out


def top_margin_mm(F_xy, env, plane_z):
    """The value of the rule: the largest (collider top - plane) over the grid points of F the collider covers, in mm (rounded to 1 nm).

    Returns:
        the value (float), or None when F has no point under the collider (the reading is INCONCLUSIVE then, not a pass).
    """
    h = env.heights(F_xy)
    ok = np.isfinite(h)
    if not ok.any():
        return None
    return float(np.round(1e3 * float(np.max(h[ok] - plane_z)) / VALUE_ROUND_MM) * VALUE_ROUND_MM)


def gap_stats_mm(F_xy, env, plane_z):
    """The gap (plane - collider top) over the covered points of F, in mm: (minimum, median, maximum). None when no point is covered."""
    h = env.heights(F_xy)
    ok = np.isfinite(h)
    if not ok.any():
        return None
    g = 1e3 * (plane_z - h[ok])
    return float(g.min()), float(np.median(g)), float(g.max())


def aabb_top_minus_plane_mm(points3d, plane_z):
    """The highest point of the collider minus the plane, in mm (the record's 'board highest point', not judged)."""
    return float(1e3 * (np.max(np.asarray(points3d, dtype=float)[:, 2]) - plane_z))


def convex_distance_mm(A, B):
    """The least distance between the convex hulls of two point sets (boxes' corners, a collider's points), in mm: a quadratic programme over the
    convex weights (SLSQP). Exact for polytopes up to the solver's tolerance."""
    A = np.asarray(A, dtype=float).reshape(-1, 3)
    B = np.asarray(B, dtype=float).reshape(-1, 3)
    na, nb = len(A), len(B)

    def f(w):
        diff = w[:na] @ A - w[na:] @ B
        return float(diff @ diff)

    cons = [{"type": "eq", "fun": lambda w: float(np.sum(w[:na]) - 1.0)},
            {"type": "eq", "fun": lambda w: float(np.sum(w[na:]) - 1.0)}]
    x0 = np.r_[np.full(na, 1.0 / na), np.full(nb, 1.0 / nb)]
    res = minimize(f, x0, method="SLSQP", bounds=[(0.0, 1.0)] * (na + nb), constraints=cons,
                   options={"ftol": 1e-16, "maxiter": 1000})
    return float(np.sqrt(max(res.fun, 0.0)) * 1e3)


def box_corners(lo, hi):
    """The eight corners of an axis-aligned box given by its low and high corners (in the box's own frame)."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], dtype=float)


def rect_footprint(centre_xy, yaw_rad, half_u, half_v, grid_m=GRID_M):
    """The grid points (M, 2) inside a rectangle centred at centre_xy, turned by yaw_rad, with half sides half_u (along the turned x) and
    half_v (along the turned y): the tofu's footprint on the board (the block's u and v sides, t2_mpm_tofu.TOFU_BLOCK_UVH_M)."""
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    xs = np.arange(-half_u, half_u + grid_m / 2, grid_m)
    ys = np.arange(-half_v, half_v + grid_m / 2, grid_m)
    U, V = np.meshgrid(xs, ys, indexing="ij")
    x = centre_xy[0] + c * U - s * V
    y = centre_xy[1] + s * U + c * V
    return np.stack([x.ravel(), y.ravel()], axis=1)


def _finite(v):
    return v is not None and np.isfinite(v)


def _gap_block(stats):
    lo, med, hi = stats
    return {"min": lo, "median": med, "max": hi}


def board_geometry(F_xy, footprint_xy, collider_world, visual_world, plane_z, bracket_clearance_mm=None, bracket_plan_mm=None):
    """The record's board geometry (coder 1's keys; b044379, the 7판 3e절): only the finite values are written, and a key with no value is left out.

    collider_above_plane_under_path_max_mm: the judged value (top - plane, the largest over F; <= 0 passes).
    footprint_gap_mm / path_gap_mm: the gap (plane - top) over the tofu footprint and over F, for the collider.
    visible_footprint_gap_mm / visible_path_gap_mm: the same for the visual mesh.
    bolster_handle_clearance_mm / bolster_handle_plan_mm: the least distance between the knife's brackets and the collider over R3b and R4, and
    the plan's value (research 1's, passed in).
    """
    env_c = UpperEnvelope(collider_world)
    env_v = UpperEnvelope(visual_world)
    out = {}
    value = top_margin_mm(F_xy, env_c, plane_z)
    if _finite(value):
        out["collider_above_plane_under_path_max_mm"] = value
    for key, pts, env in (("footprint_gap_mm", footprint_xy, env_c), ("path_gap_mm", F_xy, env_c),
                          ("visible_footprint_gap_mm", footprint_xy, env_v), ("visible_path_gap_mm", F_xy, env_v)):
        stats = gap_stats_mm(pts, env, plane_z)
        if stats is not None and all(_finite(v) for v in stats):
            out[key] = _gap_block(stats)
    if _finite(bracket_clearance_mm):
        out["bolster_handle_clearance_mm"] = float(bracket_clearance_mm)
    if _finite(bracket_plan_mm):
        out["bolster_handle_plan_mm"] = float(bracket_plan_mm)
    return out


def least_bracket_distance_mm(bracket_worlds_per_step, collider_world, best_so_far=np.inf):
    """The least distance between the knife's bracket boxes and the collider over the given steps, in mm. bracket_worlds_per_step: an iterable of
    (K, 3) corner arrays, one per box per step. A step whose boxes are farther than the best so far by their boxes' bounding-box gap is skipped
    (the bounding boxes bound the distance from below), so the least value is exact."""
    C = np.asarray(collider_world, dtype=float).reshape(-1, 3)
    c_lo, c_hi = C.min(axis=0), C.max(axis=0)
    best = float(best_so_far)
    for corners in bracket_worlds_per_step:
        B = np.asarray(corners, dtype=float).reshape(-1, 3)
        b_lo, b_hi = B.min(axis=0), B.max(axis=0)
        gap = np.maximum(0.0, np.maximum(b_lo - c_hi, c_lo - b_hi))
        if 1e3 * float(np.linalg.norm(gap)) >= best:
            continue
        best = min(best, convex_distance_mm(B, C))
    return best
