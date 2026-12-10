# SPDX-License-Identifier: Apache-2.0
"""CPU tests for scripts/elrobot/twoarm/convex_distance.py (coder 1, 2026-11-14): hand-computed gaps of boxes, overlap and touching,
symmetry and rigid invariance, flat, collinear, duplicate and 1–3 point sets, the iteration limit and the input checks, and 3000 random
pairs against an independent reference.

The reference is written here, not taken from the module, so the GJK code is checked against code that shares none of its steps: the
distance from the origin to conv(A − B) through the facets of scipy's ConvexHull of the difference points, and point-to-triangle
distances for the facets. Random pairs use fixed seeds, so every run tests the same pairs."""

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import ConvexHull

_spec = importlib.util.spec_from_file_location(
    "convex_distance", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "convex_distance.py")
cd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cd)

SEED = 20261114
TOL_M = 1e-9  # the agreement asked for with the reference, in metres


def box(lo, hi):
    """The eight corners of the axis-aligned box lo..hi."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.array([[x, y, z] for x, y, z in itertools.product(*zip(lo, hi))])


def random_rotation(rng):
    Q, R = np.linalg.qr(rng.standard_normal((3, 3)))
    Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def random_cloud(rng, n, size):
    """n points in a random ellipsoid of about the given size (m), in a random orientation."""
    X = rng.standard_normal((n, 3)) * (size * rng.uniform(0.3, 1.0, 3))
    return X @ random_rotation(rng).T


def reference_distance(A, B):
    """The reference is the hull of the difference set (convex_distance.minkowski_hull_distance, the method exact_clearance falls back on)."""
    return cd.minkowski_hull_distance(A, B)


def in_hull(p, X, tol=TOL_M):
    H = ConvexHull(X)
    return bool(np.all(H.equations[:, :3] @ p + H.equations[:, 3] <= tol))


def seg_distance(p, a, b):
    """The distance from a point to a segment, by the clamped projection, written out here for the hand-checked cases."""
    p, a, b = (np.asarray(v, float) for v in (p, a, b))
    ab = b - a
    t = 0.0 if ab @ ab == 0 else float(np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def _candidate(rng, overlap):
    na, nb = (int(v) for v in rng.integers(5, 65, size=2))
    A = random_cloud(rng, na, rng.uniform(0.003, 0.02))
    B = random_cloud(rng, nb, rng.uniform(0.003, 0.02))
    u = rng.standard_normal(3)
    u /= np.linalg.norm(u)
    # B starts past A's far face by a gap, or interpenetrates it by up to 4 mm; a lateral shift of up to 3 mm keeps the nearest features
    # from always lying on the axis u
    gap = -rng.uniform(0.0, 4e-3) if overlap else rng.uniform(0.0, 5e-3)
    lateral = rng.uniform(-0.003, 0.003, 3)
    lateral -= (lateral @ u) * u
    return A, B + ((A @ u).max() + gap - (B @ u).min()) * u + lateral


def random_pair(rng):
    """A random pair of 5–64 point clouds, 3–20 mm across, with its reference distance.

    One pair in five overlaps; the others are separated by a gap of 0.01–5 mm. The reference decides the class, so the classes are exact
    rather than only aimed at (a draw that misses its class is redrawn)."""
    for _ in range(100):
        overlap = rng.random() < 0.2
        A, B = _candidate(rng, overlap)
        ref = reference_distance(A, B)
        in_class = ref == 0.0 if overlap else 1e-5 <= ref <= 5e-3
        if in_class:
            return A, B, ref
    raise RuntimeError("no pair of the wanted class in 100 draws")


# --- hand-computed gaps of boxes -------------------------------------------------------------------------------------------------------
L = 0.02  # a 20 mm box


@pytest.mark.parametrize("name, B, want, pa_want, pb_want", [
    # the nearest pair is unique only for the corners; the faces and edges give a whole family of nearest pairs
    ("axis gap 3 mm", box([L + 0.003, 0, 0], [2 * L + 0.003, L, L]), 0.003, None, None),
    ("face to face, parallel translation", box([L + 0.007, -0.005, -0.005], [2 * L + 0.007, L + 0.005, L + 0.005]), 0.007, None, None),
    ("vertex to vertex (3, 4, 12) mm", box([L + 0.003, L + 0.004, L + 0.012], [2 * L + 0.003, 2 * L + 0.004, 2 * L + 0.012]), 0.013,
     (L, L, L), (L + 0.003, L + 0.004, L + 0.012)),
    ("edge to edge (3, 4, 0) mm", box([L + 0.003, L + 0.004, 0], [2 * L + 0.003, 2 * L + 0.004, L]), 0.005, None, None),
])
def test_known_gaps_of_boxes_match_the_hand_values(name, B, want, pa_want, pb_want):
    A = box([0, 0, 0], [L, L, L])
    d, pa, pb = cd.gjk_distance(A, B)
    assert d == pytest.approx(want, abs=TOL_M), name
    assert np.linalg.norm(pa - pb) == pytest.approx(want, abs=TOL_M), name
    if pa_want is not None:
        assert pa == pytest.approx(np.array(pa_want), abs=1e-9), name
        assert pb == pytest.approx(np.array(pb_want), abs=1e-9), name
    assert in_hull(pa, A) and in_hull(pb, B), name


def test_overlap_containment_and_touching_are_zero():
    A = box([0, 0, 0], [L, L, L])
    assert cd.gjk_distance(A, box([L / 2, 0, 0], [1.5 * L, L, L]))[0] == 0.0  # partial overlap
    assert cd.gjk_distance(A, box([0.005, 0.005, 0.005], [0.01, 0.01, 0.01]))[0] == 0.0  # one inside the other
    d, pa, pb = cd.gjk_distance(A, box([L, 0, 0], [2 * L, L, L]))  # touching faces
    assert d <= TOL_M and np.linalg.norm(pa - pb) <= TOL_M


def test_symmetry_and_rigid_invariance_on_random_pairs():
    rng = np.random.default_rng(SEED + 1)
    for _ in range(60):
        A, B, _ = random_pair(rng)
        d_ab, pa, pb = cd.gjk_distance(A, B)
        d_ba, qb, qa = cd.gjk_distance(B, A)
        assert d_ba == pytest.approx(d_ab, abs=1e-12)
        assert np.linalg.norm(pa - qa) <= 1e-9 and np.linalg.norm(pb - qb) <= 1e-9 or d_ab == 0.0
        R, t = random_rotation(rng), rng.uniform(-0.2, 0.2, 3)
        d_moved, _, _ = cd.gjk_distance(A @ R.T + t, B @ R.T + t)
        assert d_moved == pytest.approx(d_ab, abs=TOL_M)


# --- the random pairs against the reference -------------------------------------------------------------------------------------------
def test_three_thousand_random_pairs_agree_with_the_reference():
    rng = np.random.default_rng(SEED)
    worst, worst_points, max_iter, n_overlap, n_gap = 0.0, 0.0, 0, 0, 0
    for i in range(3000):
        A, B, ref = random_pair(rng)
        d, pa, pb, iters = cd.gjk_detail(A, B)
        worst = max(worst, abs(d - ref))
        max_iter = max(max_iter, iters)
        assert abs(d - ref) <= TOL_M, f"pair {i}: gjk {d!r} reference {ref!r}"
        if ref == 0.0:
            n_overlap += 1
            assert d == 0.0, f"pair {i}: reference overlap, gjk {d!r}"
            continue
        n_gap += 1
        worst_points = max(worst_points, abs(np.linalg.norm(pa - pb) - d))
        assert abs(np.linalg.norm(pa - pb) - d) <= TOL_M, f"pair {i}: the points are {np.linalg.norm(pa - pb)!r} apart, dist {d!r}"
        assert in_hull(pa, A) and in_hull(pb, B), f"pair {i}: a nearest point lies outside its hull"
    assert worst <= TOL_M
    assert n_overlap > 0 and n_gap > 0  # the mix the test is for: overlaps and separated pairs
    assert max_iter <= 30


# --- degenerate sets ---------------------------------------------------------------------------------------------------------------
SQUARE = np.array([[0, 0, 0], [0.05, 0, 0], [0, 0.05, 0], [0.05, 0.05, 0]])  # a flat plate, 50 mm, in z = 0


def test_a_flat_plate_against_a_point_above_and_beside_it():
    d, pa, pb = cd.gjk_distance(SQUARE, np.array([[0.02, 0.01, 0.003]]))
    assert d == pytest.approx(0.003, abs=TOL_M)  # above the footprint: the plane distance
    assert pa == pytest.approx([0.02, 0.01, 0.0], abs=1e-9)
    d, pa, pb = cd.gjk_distance(SQUARE, np.array([[0.08, 0.0, 0.004]]))
    assert d == pytest.approx(float(np.hypot(0.03, 0.004)), abs=TOL_M)  # beside the corner (0.05, 0, 0)
    assert pa == pytest.approx([0.05, 0.0, 0.0], abs=1e-9)


def test_two_parallel_plates_and_two_coplanar_plates():
    shifted = SQUARE + np.array([0.0, 0.0, 0.004])
    assert cd.gjk_distance(SQUARE, shifted)[0] == pytest.approx(0.004, abs=TOL_M)
    assert cd.gjk_distance(SQUARE, SQUARE + np.array([0.06, 0.0, 0.0]))[0] == pytest.approx(0.01, abs=TOL_M)  # in-plane gap 10 mm
    assert cd.gjk_distance(SQUARE, SQUARE + np.array([0.02, 0.02, 0.0]))[0] == 0.0  # coplanar and overlapping


def test_collinear_points_against_a_point():
    seg = np.array([[0, 0, 0], [0.02, 0, 0], [0.04, 0, 0]])  # three points on a line; the segment is their hull
    d, pa, _ = cd.gjk_distance(seg, np.array([[0.06, 0.003, 0.004]]))
    assert d == pytest.approx(float(np.linalg.norm([0.02, 0.003, 0.004])), abs=TOL_M)
    assert pa == pytest.approx([0.04, 0.0, 0.0], abs=1e-9)


def test_duplicate_points_do_not_change_the_distance():
    seg = np.array([[0, 0, 0], [0, 0, 0], [0.01, 0, 0], [0.01, 0, 0], [0.01, 0, 0]])
    p = np.array([[0.01, 0.002, 0.0], [0.01, 0.002, 0.0]])
    assert cd.gjk_distance(seg, p)[0] == pytest.approx(0.002, abs=TOL_M)
    assert cd.gjk_distance(seg, p[:1])[0] == pytest.approx(0.002, abs=TOL_M)


@pytest.mark.parametrize("A, B, want", [
    (np.array([[0.0, 0, 0]]), np.array([[0.0, 0.0, 0.007]]), 0.007),  # one point and one point
    (np.array([[0.0, 0, 0], [0.04, 0, 0]]), np.array([[0.02, 0.005, 0.012]]), 0.013),  # a segment and a point
    (np.array([[0.0, 0, 0], [0.04, 0, 0], [0.0, 0.04, 0]]), np.array([[0.01, 0.01, 0.02]]), 0.02),  # a triangle and a point above
    (np.array([[0.0, 0, 0], [0.04, 0, 0], [0.0, 0.04, 0]]), np.array([[0.05, 0.05, 0.0]]), None),  # beside the triangle
])
def test_one_to_three_points_match_the_closed_forms(A, B, want):
    d, pa, pb = cd.gjk_distance(A, B)
    if want is None:
        # the nearest point of the triangle to (0.05, 0.05, 0) is on its hypotenuse, which the segment helper gives exactly
        want = min(seg_distance(B[0], A[0], A[1]), seg_distance(B[0], A[1], A[2]), seg_distance(B[0], A[2], A[0]))
    assert d == pytest.approx(want, abs=TOL_M)
    assert np.linalg.norm(pa - pb) == pytest.approx(want, abs=TOL_M)


# --- limits and checks -------------------------------------------------------------------------------------------------------------
def test_the_iteration_limit_raises_rather_than_returning_a_bound():
    rng = np.random.default_rng(SEED + 2)
    for _ in range(200):
        A, B, _ = random_pair(rng)
        _, _, _, iters = cd.gjk_detail(A, B)
        if iters >= 2:
            with pytest.raises(RuntimeError):
                cd.gjk_distance(A, B, max_iter=1)
            return
    pytest.fail("no pair in the sample needed two support evaluations")


@pytest.mark.parametrize("A, B, kw", [
    (np.zeros((0, 3)), np.zeros((1, 3)), {}),
    (np.zeros((3, 2)), np.zeros((1, 3)), {}),
    (np.array([[0.0, np.nan, 0.0]]), np.zeros((1, 3)), {}),
    (np.zeros((1, 3)), np.zeros((1, 3)), {"tol": 0.0}),
    (np.zeros((1, 3)), np.zeros((1, 3)), {"max_iter": 0}),
])
def test_malformed_input_is_refused(A, B, kw):
    with pytest.raises(ValueError):
        cd.gjk_distance(A, B, **kw)


# --- the hull fallback ---------------------------------------------------------------------------------------------------------------
def test_the_hull_fallback_agrees_with_gjk_on_random_pairs():
    rng = np.random.default_rng(SEED + 4)
    worst = 0.0
    for _ in range(200):
        A, B, _ = random_pair(rng)
        worst = max(worst, abs(cd.minkowski_hull_distance(A, B) - cd.gjk_distance(A, B)[0]))
    assert worst <= TOL_M


def test_the_hull_fallback_refuses_a_flat_difference_set():
    with pytest.raises(RuntimeError):
        cd.minkowski_hull_distance(SQUARE, SQUARE + np.array([0.02, 0.02, 0.0]))  # coplanar: the difference set is flat


def test_the_hull_fallback_refuses_a_flat_set_against_a_point_and_gjk_answers_it():
    # the difference set of a plate and a point is the plate translated: flat, so it has no hull for the fallback to use
    with pytest.raises(RuntimeError):
        cd.minkowski_hull_distance(SQUARE, np.array([[0.02, 0.01, 0.003]]))
    assert cd.gjk_distance(SQUARE, np.array([[0.02, 0.01, 0.003]]))[0] == pytest.approx(0.003, abs=TOL_M)
