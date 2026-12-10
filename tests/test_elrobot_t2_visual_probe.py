# SPDX-License-Identifier: Apache-2.0
"""The particle probe's planes method and its pruned form (scripts/elrobot/twoarm/t2_visual_probe.py) on CPU, with synthetic convex parts and
particles: the pruned probe gives the reference's values and parts at every step of a moving sequence, the lists are reused and rebuilt at the
slack, a point on a facet has value zero, a point at the band is the band, the least value names its part (the first one on a tie), the parts'
poses in the solver frame give the same local points as in the rig frame, and the step time is recorded with the read inside it.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_visual_probe as V  # noqa: E402


def _rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _pose(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _cube(a):
    """The eight corners of an axis-aligned cube of half-width a (metres)."""
    return np.array([[x, y, z] for x in (-a, a) for y in (-a, a) for z in (-a, a)], dtype=float)


@pytest.mark.parametrize("seed", [0, 1])
def test_the_pruned_probe_gives_the_reference_values_and_parts_at_every_step(seed):
    rng = np.random.default_rng(seed)
    parts = [V.PartPlanes(rng.normal(size=(40, 3)) * np.array([0.03, 0.01, 0.02])) for _ in range(2)]
    P0 = rng.uniform(-0.08, 0.08, size=(4000, 3))
    R0 = [_rotation(rng) for _ in range(3)]
    t0 = [rng.uniform(-0.02, 0.02, 3) for _ in range(3)]
    v = [rng.normal(size=3) * 0.0005 for _ in range(3)]
    which = [0, 1, 0]  # part 0 twice, part 1 once
    cache = V.Cache()
    steps = 40
    for s in range(steps):
        placed = []
        for k in range(3):
            t = t0[k] + v[k] * s + (np.array([0.02, 0.0, 0.0]) if (s >= 20 and k == 1) else 0.0)  # a jump forces a rebuild
            placed.append((which[k], _pose(R0[k] @ _rot_z(0.003 * s), t)))
        P = P0 + rng.normal(scale=3e-4, size=P0.shape)  # the particles jitter independently each step
        ref_b, ref_p = V.probe_step_unpruned_clamped(parts, placed, P)
        pb, pp, _ = V.probe_step_pruned(parts, placed, P, cache)
        assert np.max(np.abs(pb - ref_b)) <= 1e-12
        inside = ref_b < V.BAND_M
        assert np.array_equal(pp[inside], ref_p[inside])
    assert 1 < cache.rebuilds < steps  # the list is built once and reused, and rebuilt when the motion reaches the slack


def test_the_parts_poses_in_the_solver_frame_give_the_same_local_points_as_in_the_rig_frame():
    rng = np.random.default_rng(3)
    # the rig-to-solver map: a yaw about z, a translation, and the rig shift (x_rig = A x_solver + b)
    A = _rot_z(0.7)
    b = np.array([0.31, -0.12, -0.06])
    rig_from_solver = np.eye(4)
    rig_from_solver[:3, :3], rig_from_solver[:3, 3] = A, b
    T_rig = _pose(_rotation(rng), rng.uniform(-0.1, 0.1, 3))
    T_sol = V.solver_pose(T_rig, rig_from_solver)
    P_sol = rng.uniform(-0.2, 0.2, size=(500, 3))
    P_rig = P_sol @ A.T + b
    L_rig = (P_rig - T_rig[:3, 3]) @ T_rig[:3, :3]
    L_sol = (P_sol - T_sol[:3, 3]) @ T_sol[:3, :3]
    assert np.max(np.abs(L_rig - L_sol)) <= 1e-12
    assert np.allclose(T_sol[:3, :3] @ T_sol[:3, :3].T, np.eye(3), atol=1e-12)


def test_the_rejection_planes_are_distinct_facet_normals():
    rng = np.random.default_rng(2)
    part = V.PartPlanes(rng.normal(size=(60, 3)))
    idx = V.spread_normals(part.n, 12)
    assert len(set(idx.tolist())) == min(12, part.n.shape[0])
    assert np.array_equal(part.n_sub, part.n[idx])


def test_a_point_on_a_facet_has_value_zero_and_the_pruned_probe_agrees():
    part = V.PartPlanes(_cube(0.02))
    P = np.array([[0.02, 0.0, 0.0], [-0.02, 0.005, -0.01], [0.0, 0.0, 0.0]])  # on the +x face, on the -x face, at the centre
    placed = [(0, np.eye(4))]
    best, _, _ = V.probe_step_pruned([part], placed, P, V.Cache())
    ref_b, _ = V.probe_step_unpruned_clamped([part], placed, P)
    assert best[0] == pytest.approx(0.0, abs=1e-15) and best[1] == pytest.approx(0.0, abs=1e-15)
    assert best[2] == pytest.approx(-0.02, abs=1e-12)  # the depth to the nearest face
    assert np.max(np.abs(best - ref_b)) <= 1e-12


def test_a_point_exactly_at_the_band_is_the_band_with_no_part_in_both_forms():
    part = V.PartPlanes(_cube(0.02))
    P = np.array([[0.02 + V.BAND_M, 0.0, 0.0], [0.02 + 2 * V.BAND_M, 0.0, 0.0]])  # exactly at the band; beyond it
    placed = [(0, np.eye(4))]
    best, part_of, _ = V.probe_step_pruned([part], placed, P, V.Cache())
    ref_b, ref_p = V.probe_step_unpruned_clamped([part], placed, P)
    assert best[0] == pytest.approx(V.BAND_M, abs=1e-12) and best[1] == pytest.approx(V.BAND_M, abs=1e-12)
    assert np.array_equal(part_of, [-1, -1]) and np.array_equal(ref_p, [-1, -1])  # the band names no part
    assert np.max(np.abs(best - ref_b)) <= 1e-12


def test_a_particle_with_no_position_is_nan_with_no_part_and_the_others_are_as_the_reference():
    part = V.PartPlanes(_cube(0.02))
    P = np.array([[0.02 + 0.002, 0.0, 0.0], [np.nan, 0.0, 0.0], [0.0, np.inf, 0.0], [0.5, 0.5, 0.5]])
    placed = [(0, np.eye(4))]
    best, part_of, _ = V.probe_step_pruned([part], placed, P, V.Cache())
    ref_b, ref_p = V.probe_step_unpruned_clamped([part], placed, P)
    assert np.isnan(best[1]) and np.isnan(best[2]) and np.isnan(ref_b[1]) and np.isnan(ref_b[2])  # not the band, not measured
    assert part_of[1] == -1 and part_of[2] == -1 and ref_p[1] == -1 and ref_p[2] == -1
    assert best[0] == pytest.approx(0.002, abs=1e-12) and part_of[0] == 0  # a finite particle near the part, measured
    assert best[3] == pytest.approx(V.BAND_M) and part_of[3] == -1  # finite and far: the band, no part
    ok = np.isfinite(ref_b)
    assert np.max(np.abs(best[ok] - ref_b[ok])) <= 1e-12 and np.array_equal(part_of[ok], ref_p[ok])


def test_a_particle_that_gains_a_position_is_found_at_once_and_a_nan_motion_does_not_break_the_list():
    part = V.PartPlanes(_cube(0.02))
    rng = np.random.default_rng(6)
    P = rng.uniform(-0.1, 0.1, size=(2000, 3))
    P[7] = np.nan  # no position at the build: it is not in the lists
    placed = [(0, np.eye(4))]
    cache = V.Cache()
    V.probe_step_pruned([part], placed, P, cache)
    # the same pattern, the others move by 0.1 mm: the NaN motion must not force a rebuild, and nothing may be read from a stale list
    P1 = P + np.where(np.isnan(P), 0.0, 1e-4)
    best1, part1, rebuilt1 = V.probe_step_pruned([part], placed, P1, cache)
    assert rebuilt1 is False and np.isnan(best1[7])
    ref1, _ = V.probe_step_unpruned_clamped([part], placed, P1)
    ok = np.isfinite(ref1)
    assert np.max(np.abs(best1[ok] - ref1[ok])) <= 1e-12
    # particle 7 gets a position right beside the part: it must be found, so the list is rebuilt
    P2 = P1.copy()
    P2[7] = [0.02 + 0.001, 0.0, 0.0]
    best2, part2, rebuilt2 = V.probe_step_pruned([part], placed, P2, cache)
    ref2, ref_p2 = V.probe_step_unpruned_clamped([part], placed, P2)
    assert rebuilt2 is True and best2[7] == pytest.approx(0.001, abs=1e-12) and part2[7] == 0
    assert np.max(np.abs(best2 - ref2)) <= 1e-12 and np.array_equal(part2, ref_p2)


@pytest.mark.parametrize("delta, rebuilt", [(0.5 * V.SLACK_M - 1e-9, False), (0.5 * V.SLACK_M + 1e-9, False),
                                            (V.SLACK_M - 1e-9, False), (V.SLACK_M + 1e-9, True)])  # 1e-9 keeps float rounding out of the boundary
@pytest.mark.parametrize("moving", ["part", "particles"])
def test_the_list_is_reused_below_the_slack_and_rebuilt_at_it(delta, rebuilt, moving):
    rng = np.random.default_rng(4)
    part = V.PartPlanes(_cube(0.02))
    P0 = rng.uniform(-0.1, 0.1, size=(3000, 3))
    cache = V.Cache()
    placed0 = [(0, np.eye(4))]
    V.probe_step_pruned([part], placed0, P0, cache)  # the build
    shift = np.array([delta, 0.0, 0.0])
    if moving == "part":
        placed1, P1 = [(0, _pose(np.eye(3), shift))], P0
    else:
        placed1, P1 = placed0, P0 + shift
    ref_b, ref_p = V.probe_step_unpruned_clamped([part], placed1, P1)
    pb, pp, was_rebuilt = V.probe_step_pruned([part], placed1, P1, cache)
    assert was_rebuilt is rebuilt
    assert np.max(np.abs(pb - ref_b)) <= 1e-12
    inside = ref_b < V.BAND_M
    assert np.array_equal(pp[inside], ref_p[inside])


def test_the_least_value_names_its_part_and_a_tie_takes_the_first():
    parts = [V.PartPlanes(_cube(0.02)), V.PartPlanes(_cube(0.02))]
    # particle 0: 2 mm from part 1 only (part 1 sits 0.2 m along x); particle 1: a tie, 1 mm from both parts placed at the same pose
    P = np.array([[0.2 + 0.02 + 0.002, 0.0, 0.0], [0.0 + 0.02 + 0.001, 0.0, 0.0]])
    placed = [(0, np.eye(4)), (1, _pose(np.eye(3), [0.2, 0.0, 0.0]))]
    best, part_of, _ = V.probe_step_pruned(parts, placed, P, V.Cache())
    ref_b, ref_p = V.probe_step_unpruned_clamped(parts, placed, P)
    assert part_of[0] == 1 and ref_p[0] == 1
    assert best[0] == pytest.approx(0.002, abs=1e-12)
    tie = [(0, np.eye(4)), (1, np.eye(4))]
    best_t, part_t, _ = V.probe_step_pruned(parts, tie, P[1:], V.Cache())
    ref_tb, ref_tp = V.probe_step_unpruned_clamped(parts, tie, P[1:])
    assert part_t[0] == 0 and ref_tp[0] == 0
    assert best_t[0] == pytest.approx(0.001, abs=1e-12) and np.max(np.abs(best_t - ref_tb)) <= 1e-12


def test_the_step_time_includes_the_read_and_is_summarised():
    part = V.PartPlanes(_cube(0.02))
    rng = np.random.default_rng(5)
    P = rng.uniform(-0.1, 0.1, size=(2000, 3)).astype(np.float32)
    reads = []

    def read():
        reads.append(1)
        return P

    seconds, cache = [], V.Cache()
    best, part_of, rebuilt = V.probe_step_timed(read, [part], [(0, np.eye(4))], cache, seconds)
    assert reads == [1] and len(seconds) == 1 and seconds[0] > 0.0 and rebuilt
    summary = V.step_time_summary(seconds, cache)
    assert summary["vis_particle_probe_steps"] == 1
    assert summary["vis_particle_probe_median_ms"] == pytest.approx(seconds[0] * 1000.0)
    assert summary["vis_particle_probe_max_ms"] == pytest.approx(seconds[0] * 1000.0)
    assert summary["vis_particle_probe_rebuilds"] == 1  # the build of this one step
    assert V.step_time_summary([]) == {}
    assert "vis_particle_probe_rebuilds" not in V.step_time_summary(seconds)  # without the cache, no rebuild count


def test_a_change_in_the_placed_parts_rebuilds_and_gives_the_reference_values():
    """The list of a placed entry is only that entry's: when the parts placed change (grown, shrunk, or swapped), the values must still be those of
    the reference, and a grown set must rebuild (its new entry has no list)."""
    parts = [V.PartPlanes(_cube(0.01)), V.PartPlanes(_cube(0.05))]
    rng = np.random.default_rng(7)
    P = rng.uniform(-0.12, 0.12, size=(3000, 3))
    cache = V.Cache()
    first = [(0, np.eye(4))]
    V.probe_step_pruned(parts, first, P, cache)
    grown = [(0, np.eye(4)), (1, np.eye(4))]
    best, part_of, rebuilt = V.probe_step_pruned(parts, grown, P, cache)
    ref_b, ref_p = V.probe_step_unpruned_clamped(parts, grown, P)
    assert rebuilt is True
    assert np.max(np.abs(best - ref_b)) <= 1e-12 and np.array_equal(part_of, ref_p)
    shrunk = [(1, np.eye(4))]  # the first entry removed
    best, part_of, _ = V.probe_step_pruned(parts, shrunk, P, cache)
    ref_b, ref_p = V.probe_step_unpruned_clamped(parts, shrunk, P)
    assert np.max(np.abs(best - ref_b)) <= 1e-12 and np.array_equal(part_of, ref_p)
    swapped = [(1, np.eye(4)), (0, np.eye(4))]  # the same two parts in the other order
    best, part_of, _ = V.probe_step_pruned(parts, swapped, P, cache)
    ref_b, ref_p = V.probe_step_unpruned_clamped(parts, swapped, P)
    assert np.max(np.abs(best - ref_b)) <= 1e-12 and np.array_equal(part_of, ref_p)


def test_the_list_rebuilds_when_one_particle_moves_past_the_slack_and_not_for_half_a_millimetre():
    """The particle motion is the largest one: a single particle that moves past the slack (it was outside every list and is now a near one) must
    rebuild, while one particle moving half a millimetre must not, and the values match the reference in both cases."""
    part = V.PartPlanes(_cube(0.02))
    rng = np.random.default_rng(8)
    P = rng.uniform(-0.03, 0.03, size=(2000, 3))
    P[0] = [0.2, 0.0, 0.0]  # far outside the part's box: not in the list at the build
    placed = [(0, np.eye(4))]
    cache = V.Cache()
    V.probe_step_pruned([part], placed, P, cache)
    P1 = P.copy()
    P1[0] = [0.021, 0.0, 0.0]  # moved 179 mm; now 1 mm outside the part, inside the band
    best, part_of, rebuilt = V.probe_step_pruned([part], placed, P1, cache)
    ref_b, ref_p = V.probe_step_unpruned_clamped([part], placed, P1)
    assert rebuilt is True
    assert best[0] == pytest.approx(0.001, abs=1e-12) and part_of[0] == 0
    assert np.max(np.abs(best - ref_b)) <= 1e-12 and np.array_equal(part_of, ref_p)
    cache2 = V.Cache()
    V.probe_step_pruned([part], placed, P, cache2)
    P2 = P.copy()
    P2[1] += [0.0005, 0.0, 0.0]  # one particle moves half a millimetre: inside the slack
    best, part_of, rebuilt = V.probe_step_pruned([part], placed, P2, cache2)
    ref_b, ref_p = V.probe_step_unpruned_clamped([part], placed, P2)
    assert rebuilt is False
    assert np.max(np.abs(best - ref_b)) <= 1e-12 and np.array_equal(part_of, ref_p)


def test_the_step_time_summary_gives_the_median_not_the_mean():
    s = V.step_time_summary([0.001, 0.001, 0.010])  # the median is 1 ms; the mean would be 4 ms
    assert s["vis_particle_probe_median_ms"] == pytest.approx(1.0)
    assert s["vis_particle_probe_max_ms"] == pytest.approx(10.0)
    assert s["vis_particle_probe_steps"] == 3


def test_the_band_is_12_mm_and_a_value_inside_it_is_kept():
    assert V.BAND_M == pytest.approx(0.012)
    part = V.PartPlanes(_cube(0.02))
    P = np.array([[0.02 + 0.009, 0.0, 0.0]])  # 9 mm outside: inside the 12 mm band, so its value is kept, not clamped
    best, part_of, _ = V.probe_step_pruned([part], [(0, np.eye(4))], P, V.Cache())
    assert best[0] == pytest.approx(0.009, abs=1e-12) and part_of[0] == 0


def test_a_placed_pose_that_is_not_finite_makes_the_step_unmeasured_and_the_next_finite_step_rebuilds():
    part = V.PartPlanes(_cube(0.02))
    rng = np.random.default_rng(9)
    P = rng.uniform(-0.05, 0.05, size=(1000, 3))
    cache = V.Cache()
    V.probe_step_pruned([part], [(0, np.eye(4))], P, cache)
    bad = np.eye(4)
    bad[0, 3] = np.nan
    best, part_of, rebuilt = V.probe_step_pruned([part], [(0, bad)], P, cache)
    assert rebuilt is False and np.isnan(best).all() and (part_of == -1).all()  # not the band: unmeasured
    rb, rp = V.probe_step_unpruned_clamped([part], [(0, bad)], P)
    assert np.isnan(rb).all() and (rp == -1).all()
    assert cache.lists is None  # the lists built at the earlier pose are dropped
    best2, part2, rebuilt2 = V.probe_step_pruned([part], [(0, np.eye(4))], P, cache)
    ref2, refp2 = V.probe_step_unpruned_clamped([part], [(0, np.eye(4))], P)
    assert rebuilt2 is True
    assert np.max(np.abs(best2 - ref2)) <= 1e-12 and np.array_equal(part2, refp2)


def test_one_placed_pose_that_is_not_finite_among_two_makes_the_whole_step_unmeasured():
    """With two placed parts and only one pose not finite, the step is still unmeasured: the other part's finite values must not be reported."""
    parts = [V.PartPlanes(_cube(0.02)), V.PartPlanes(_cube(0.02))]
    rng = np.random.default_rng(10)
    P = rng.uniform(-0.05, 0.05, size=(1000, 3))
    bad = np.eye(4)
    bad[2, 3] = np.inf
    placed = [(0, np.eye(4)), (1, bad)]
    best, part_of, rebuilt = V.probe_step_pruned(parts, placed, P, V.Cache())
    assert np.isnan(best).all() and (part_of == -1).all() and rebuilt is False
    rb, rp = V.probe_step_unpruned_clamped(parts, placed, P)
    assert np.isnan(rb).all() and (rp == -1).all()
    swapped = [(1, bad), (0, np.eye(4))]  # the bad pose first
    best2, part2, _ = V.probe_step_pruned(parts, swapped, P, V.Cache())
    assert np.isnan(best2).all() and (part2 == -1).all()
