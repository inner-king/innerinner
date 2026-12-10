# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact distance between two convex hulls given as point sets, by GJK (pure numpy; coder 1, 2026-11-14, for design 5.13).

The two arms' clearance must be the exact distance between their collider hulls, not a distance between samples: a sampled distance
overestimates the gap by about the sample spacing (2–4 mm in clearance_points.npz), and the design's 10 mm bound is checked at every
physics step. GJK needs only the support function of the Minkowski difference M = conv(A) - conv(B), which is argmax over the points of
P · d, so it works on the hull of any point set, flat or not, with no facet structure.

Algorithm: Ericson, Real-Time Collision Detection (2005), section 9.5 (the distance between a point and a simplex by its sub-simplices),
and van den Bergen, "A Fast and Robust GJK Implementation for Collision Detection of Convex Objects" (2000). The simplex holds at most four
vertices w = a - b of M, each with its witnesses a on A and b on B. v is the point of the simplex nearest the origin. Each step adds the
support point of M in the direction -v and reduces the simplex to the smallest subset whose convex hull still holds the nearest point. The
reduction enumerates only the subsets that contain the new point, because the nearest point of the grown simplex must use it, and keeps the
valid subset with the smallest norm. That is Ericson's sub-simplex logic written without his region tests, which are easy to get wrong for
degenerate sets.

Stopping. Let w be the support point in direction -v and delta = |v|^2 - v·w. Every point x of M satisfies v·x >= v·w, so the origin is at
least (v·w)/|v| from M, and |v| - d <= delta / |v| for the true distance d. A stop at delta <= tol |v| is therefore an absolute guarantee
of tol metres. Gilbert's relative form, delta <= eps^2 |v|^2, cannot be met with eps = tol = 1e-9 in float64: the rounding noise of delta is
about 1e-16 |v| |w|, far above the threshold 1e-18 |v|^2. A gap of at most tol is reported as overlap, distance 0.
"""

import itertools

import numpy as np

BARY_TOL = 1e-12  # a weight this far below zero still counts as inside: rounding in the nearest point, not a real exit
RANK_REL = 1e-12  # a subset is affinely dependent when its smallest edge singular value is below this share of its largest
KEEP_WEIGHT = 1e-14  # a vertex with a weight this small leaves the simplex, so the simplex stays minimal (at most three when apart)
SAME_POINT = 1e-15  # metres: a support point this close to a vertex already in the simplex is that vertex (a guard against stalls)


def _points(P, name):
    arr = np.asarray(P, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 1:
        raise ValueError(f"{name} must be an (n, 3) array with n >= 1, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} has a non-finite coordinate")
    return arr


def _affine_min_norm(Q):
    """The point nearest the origin in the affine hull of the rows of Q, with its affine weights; None when the rows are affinely dependent.

    A dependent subset is never the minimal support of a nearest point (a smaller subset holds it), so skipping it loses nothing. The rank
    test is what keeps the solve well posed: lstsq on a rank-deficient edge matrix would return an arbitrary point of the hull."""
    p0 = Q[0]
    if len(Q) == 1:
        return p0.copy(), np.ones(1)
    D = (Q[1:] - p0).T  # (3, m): the edges from the first row
    s = np.linalg.svd(D, compute_uv=False)  # descending
    if not s[-1] > RANK_REL * s[0]:
        return None
    t = np.linalg.lstsq(D, -p0, rcond=None)[0]
    return p0 + D @ t, np.concatenate(([1.0 - t.sum()], t))


def _reduce(W):
    """The smallest subset of the simplex W (k x 3; its last row is the new support point) whose hull holds the nearest point to the origin.

    Returns:
        (keep, lam, v): the kept row indices, their weights (summing to one) and the nearest point lam @ W[keep].
    """
    last = len(W) - 1
    best = None
    for r in range(last + 1):
        for others in itertools.combinations(range(last), r):
            idx = list(others) + [last]
            cand = _affine_min_norm(W[idx])
            if cand is None:
                continue
            p, mu = cand
            if np.all(mu >= -BARY_TOL):
                n2 = float(p @ p)
                # strict: when two subsets reach the same point, the smaller one, enumerated first, is kept
                if best is None or n2 < best[0]:
                    best = (n2, idx, mu)
    _, idx, mu = best  # the subset {new point} is always valid, so best is never None
    mu = np.clip(mu, 0.0, None)
    sel = mu > KEEP_WEIGHT
    keep = [i for i, s in zip(idx, sel) if s]
    lam = mu[sel] / mu[sel].sum()
    return keep, lam, lam @ W[keep]


def _gjk(A, B, tol, max_iter):
    W = (A[0] - B[0])[None, :]  # the simplex in M, its witnesses, and the weights of its nearest point
    SA, SB = A[:1].copy(), B[:1].copy()
    lam = np.ones(1)
    v = W[0].copy()
    iters = 0
    while True:
        nv = float(np.sqrt(v @ v))
        if nv <= tol:  # overlap, or a gap within the accuracy asked for
            return 0.0, lam @ SA, lam @ SB, iters
        if iters >= max_iter:
            raise RuntimeError(f"gjk_distance: no convergence in {max_iter} support evaluations (gap so far {nv:.3e} m)")
        iters += 1
        ia = int(np.argmax(A @ (-v)))  # the support of M in direction -v: a maximises a·(-v), b maximises b·v
        ib = int(np.argmax(B @ v))
        w = A[ia] - B[ib]
        if v @ v - v @ w <= tol * nv:  # delta <= tol |v|: the absolute gap bound (see the module docstring)
            return nv, lam @ SA, lam @ SB, iters
        if np.any(np.all(np.abs(W - w) <= SAME_POINT, axis=1)):
            raise RuntimeError("gjk_distance: a support point repeats a vertex of the simplex with the gap still open (rounding stall)")
        W = np.vstack([W, w])
        SA = np.vstack([SA, A[ia]])
        SB = np.vstack([SB, B[ib]])
        keep, lam, v = _reduce(W)
        W, SA, SB = W[keep], SA[keep], SB[keep]


def gjk_detail(A, B, tol=1e-9, max_iter=100):
    """As gjk_distance, and also the number of support evaluations (the iteration count the timing and the tests report).

    Args:
        A, B: (n, 3) point sets in metres.
        tol: the absolute accuracy of the distance, in metres.
        max_iter: the support evaluations allowed.

    Returns:
        (dist, point_on_A, point_on_B, iterations).

    Raises:
        ValueError: for a malformed point set or a non-positive tol or max_iter.
        RuntimeError: when the iteration does not converge within max_iter (it never returns a bound in its place).
    """
    A = _points(A, "A")
    B = _points(B, "B")
    if not float(tol) > 0.0:
        raise ValueError(f"tol must be positive (metres), got {tol}")
    if int(max_iter) < 1:
        raise ValueError(f"max_iter must be at least 1, got {max_iter}")
    return _gjk(A, B, float(tol), int(max_iter))


def gjk_distance(A, B, tol=1e-9, max_iter=100):
    """The exact distance (m) between conv(A) and conv(B), with the nearest point on each.

    Args:
        A, B: (n, 3) point sets in metres; the bodies are their convex hulls. Duplicates and flat or collinear sets are allowed.
        tol: the absolute accuracy of the distance, in metres. A gap of at most tol is reported as 0, which is touching or overlap.
        max_iter: the support evaluations allowed; the call raises RuntimeError rather than return an unconverged bound.

    Returns:
        (dist, point_on_A, point_on_B): dist >= 0 (zero for touching or overlapping bodies); the two points are the nearest pair, which
        coincide when the bodies overlap.
    """
    d, pa, pb, _ = gjk_detail(A, B, tol, max_iter)
    return d, pa, pb


def _seg_many(p, X, Y):
    """Distance from the point p to each segment X[i]–Y[i]."""
    XY = Y - X
    L2 = np.einsum("ij,ij->i", XY, XY)
    safe = np.where(L2 > 0, L2, 1.0)
    t = np.where(L2 > 0, np.einsum("ij,ij->i", p - X, XY) / safe, 0.0)
    closest = X + np.clip(t, 0.0, 1.0)[:, None] * XY
    return np.linalg.norm(p - closest, axis=1)


def _point_triangles(p, T):
    """Distance from the point p to each triangle T[m] (3 x 3): the nearest point is on the plane, inside the triangle, or on an edge."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    n = np.cross(b - a, c - a)
    nn = np.einsum("ij,ij->i", n, n)
    ok = nn > 0
    h = np.einsum("ij,ij->i", p - a, n) / np.where(ok, nn, 1.0)  # the offset along n, in units of n
    proj = p - h[:, None] * n
    v0, v1, v2 = b - a, c - a, proj - a
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    den = d00 * d11 - d01 * d01
    den = np.where(den != 0, den, 1.0)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    inside = ok & (v >= -1e-12) & (w >= -1e-12) & (v + w <= 1 + 1e-12)
    best = np.where(inside, np.abs(h) * np.sqrt(nn), np.inf)  # |p - proj| = |h| |n|
    for X, Y in ((a, b), (b, c), (c, a)):
        best = np.minimum(best, _seg_many(p, X, Y))
    return best


def _hull_vertices_or_all(P):
    """The vertices of P's hull, or all of P when P is not full-dimensional (a flat set has no hull to take vertices of)."""
    from scipy.spatial import ConvexHull, QhullError  # imported here, so the GJK path above needs no scipy

    try:
        return P[np.sort(ConvexHull(P).vertices)]
    except QhullError:
        return P


def minkowski_hull_distance(A, B):
    """The distance (m) between conv(A) and conv(B) from the hull of the difference set: the slow, exact fallback for gjk_distance.

    The difference set {a - b} has the hull conv(A) - conv(B). The origin lies in that hull (the distance is 0), or the distance is the least
    distance from the origin to one of its facets. Only the distance is returned, not the nearest points.

    Args:
        A, B: (n, 3) point sets in metres.

    Returns:
        The distance (m), zero for touching or overlapping bodies.

    Raises:
        RuntimeError: when the difference set is flat, which happens when A and B lie in parallel planes: it has no hull.
    """
    from scipy.spatial import ConvexHull, QhullError

    A = _points(A, "A")
    B = _points(B, "B")
    VA = _hull_vertices_or_all(A)
    VB = _hull_vertices_or_all(B)
    D = (VA[:, None, :] - VB[None, :, :]).reshape(-1, 3)
    try:
        H = ConvexHull(D)
    except QhullError as exc:
        raise RuntimeError("minkowski_hull_distance: the difference set is flat (the sets lie in parallel planes), so it has no hull") from exc
    if np.all(H.equations[:, 3] <= 1e-12):  # every facet has the origin on its inner side
        return 0.0
    return float(_point_triangles(np.zeros(3), D[H.simplices]).min())
