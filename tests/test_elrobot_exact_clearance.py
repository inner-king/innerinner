# SPDX-License-Identifier: Apache-2.0
"""CPU tests for scripts/elrobot/twoarm/exact_clearance.py (coder 1, 2026-11-14): the exact clearance on synthetic boxes with known gaps, the
_left cache contract that dart_plan.gap_functions reads, the skipping of missing poses, the knife mount against an explicit knife_pose, the
sphere pre-filter against the all-pairs search on 300 random pose pairs, exact <= sampled, the one-step motion bound, and on the real
collider_hulls.npz: its link names against the sampled clearance's, exact <= sampled for every link pair on real arm poses, and the time of
one call."""

import sys, os
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import ConvexHull

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import convex_distance as cd  # noqa: E402
import exact_clearance as ec  # noqa: E402

HULLS = TWOARM / "collider_hulls.npz"
URDF = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_src/elrobot_follower.urdf'))  # the same file elrobot_kin reads by default
SEED = 20261114
GEAR_CLOSED = 2.2028  # the closed jaws' gear angle, as the runner uses it
PRESS_Q = [-0.898796, -0.16013, 0.29472, 0.587819, 0.023079, 0.836364, 0.897149]  # research 1's left press pose (its JSON)


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def pose(t=(0.0, 0.0, 0.0), R=None):
    M = np.eye(4)
    M[:3, :3] = np.eye(3) if R is None else R
    M[:3, 3] = t
    return M


def random_pose(rng, spread):
    Q, Rr = np.linalg.qr(rng.standard_normal((3, 3)))
    Q = Q * np.sign(np.diag(Rr))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return pose(rng.uniform(-spread, spread, 3), Q)


@pytest.fixture
def synthetic(tmp_path):
    """Boxes standing for two links, the mount's link and the knife's three parts (the knife in its own frame)."""
    parts = {
        "L1": box([0, 0, 0], [0.02, 0.02, 0.02]),
        "L2": box([0, 0, 0], [0.03, 0.01, 0.04]),
        "Gripper_Base_v1_1": box([-0.01, -0.01, -0.01], [0.01, 0.01, 0.01]),
        "knife_blade": box([0, -0.002, -0.01], [0.10, 0.002, 0.01]),
        "knife_bolster": box([-0.005, -0.005, -0.005], [0.005, 0.005, 0.005]),
        "knife_handle": box([-0.02, -0.01, -0.01], [0.0, 0.01, 0.01]),
    }
    path = tmp_path / "boxes.npz"
    ec.write_hulls(path, {n: {"usd": P, "stl": P[:0], "union": P} for n, P in parts.items()}, {"units": "m"})
    return path


def brute_force(c, left, right, knife_pose=None, upper_m=None):
    """Every pair by its exact distance in the same order and with the same tie rule, and no spheres: what the pre-filter must reproduce."""
    L = c._arm(left)
    R = c._arm(right)
    K = c._knife_pose(right, knife_pose)
    if K is not None:
        R += [ec._place(part, K) for part in c.knife.values()]
    limit = np.inf if upper_m is None else float(upper_m)
    best = (np.inf, None, None)
    for r in R:
        for l in L:
            d = cd.gjk_distance(r.points, l.points)[0]
            if d < limit and (best[1] is None or d < best[0] - ec.TIE_M):
                best = (d, r.name, l.name)
    return best


# --- the cache that dart_plan reads ----------------------------------------------------------------------------------------------------
def test_left_is_none_until_set_left_and_a_new_object_after_each_call(synthetic):
    c = ec.ExactClearance(synthetic)
    assert c._left is None
    c.set_left({"L1": pose()})
    first = c._left
    c.set_left({"L1": pose()})
    assert first is not None and c._left is not first
    before = c._left
    c.min_distance({"L1": pose()}, {"L1": pose((0.5, 0, 0))})
    assert c._left is not before


def test_min_distance_right_needs_set_left_first(synthetic):
    c = ec.ExactClearance(synthetic)
    with pytest.raises(RuntimeError):
        c.min_distance_right({"L1": pose()})


# --- known gaps --------------------------------------------------------------------------------------------------------------------
def test_the_exact_gap_between_two_boxes_is_the_hand_value(synthetic):
    c = ec.ExactClearance(synthetic, T_G_knife=pose())  # the right Gripper link is in the dict, so the knife is placed on it too
    left = {"L1": pose(), "L2": pose((0.1, 0, 0))}  # L1 is x in [0, 0.02]; L2 is x in [0.1, 0.13]
    right = {"L1": pose((0.03, 0, 0)), "L2": pose((0.0, 0.5, 0.0)), "Gripper_Base_v1_1": pose((0, 0, 0.5))}
    d, rp, lp = c.min_distance(left, right)
    assert d == pytest.approx(0.01, abs=1e-9)  # the right L1 is 10 mm past the left L1 along x
    assert (rp, lp) == ("L1", "L1")


def test_the_knife_gap_is_the_hand_value_on_the_mount_and_on_an_explicit_pose(synthetic):
    c = ec.ExactClearance(synthetic, T_G_knife=pose())
    left = {"L2": pose((0.1, 0, 0))}
    right = {"Gripper_Base_v1_1": pose((0.2, 0, 0))}  # the knife's handle is x in [0.18, 0.2]: 50 mm past L2's face at x = 0.13
    d, rp, lp = c.min_distance(left, right)
    assert d == pytest.approx(0.05, abs=1e-9)
    assert (rp, lp) == ("knife_handle", "L2")
    assert c.min_distance(left, right, knife_pose=right["Gripper_Base_v1_1"] @ pose()) == (d, rp, lp)
    # an explicit pose replaces the mount; with no Gripper link in the dict, the knife alone is the right arm
    d2, rp2, lp2 = c.min_distance(left, {}, knife_pose=pose((0.25, 0, 0)))
    assert d2 == pytest.approx(0.10, abs=1e-9) and (rp2, lp2) == ("knife_handle", "L2")
    # with the Gripper link present it is a right part too; at 60 mm from L2 it is then the nearest
    d3, rp3, lp3 = c.min_distance(left, {"Gripper_Base_v1_1": pose((0.2, 0, 0))}, knife_pose=pose((0.25, 0, 0)))
    assert d3 == pytest.approx(0.06, abs=1e-9) and (rp3, lp3) == ("Gripper_Base_v1_1", "L2")


def test_a_mounted_knife_needs_T_G_knife_but_an_explicit_pose_does_not(synthetic):
    c = ec.ExactClearance(synthetic)
    with pytest.raises(ValueError):
        c.min_distance({"L2": pose()}, {"Gripper_Base_v1_1": pose()})
    c.min_distance({"L2": pose()}, {"Gripper_Base_v1_1": pose()}, knife_pose=pose((0.5, 0, 0)))


def test_overlapping_parts_are_at_distance_zero(synthetic):
    c = ec.ExactClearance(synthetic)
    assert c.min_distance({"L1": pose()}, {"L1": pose((0.01, 0.005, 0.0))})[:1] == (0.0,)


def test_upper_m_reports_nothing_beyond_it(synthetic):
    c = ec.ExactClearance(synthetic)
    left, right = {"L1": pose()}, {"L1": pose((0.03, 0, 0))}  # a gap of 10 mm
    assert c.min_distance(left, right, upper_m=0.005) == (float("inf"), None, None)
    assert c.min_distance(left, right, upper_m=0.02)[0] == pytest.approx(0.01, abs=1e-9)


def test_links_without_a_pose_are_skipped_and_extra_keys_ignored(synthetic):
    c = ec.ExactClearance(synthetic)
    left = {"L1": pose(), "tool_frame": pose((9, 9, 9))}  # no L2 pose; a key the hulls do not hold
    right = {"L1": pose((0.03, 0, 0))}
    assert c.min_distance(left, right)[0] == pytest.approx(0.01, abs=1e-9)


def test_a_pose_must_be_a_4x4_transform(synthetic):
    c = ec.ExactClearance(synthetic)
    with pytest.raises(ValueError):
        c.min_distance({"L1": np.eye(3)}, {"L1": pose()})


# --- the pre-filter, exact <= sampled, the motion bound ----------------------------------------------------------------------------
def test_the_sphere_prefilter_gives_the_all_pairs_answer_on_300_random_poses(synthetic):
    c = ec.ExactClearance(synthetic, T_G_knife=pose((0, 0, 0.01)))
    rng = np.random.default_rng(SEED)
    names = ("L1", "L2", "Gripper_Base_v1_1")
    for i in range(300):
        left = {n: random_pose(rng, 0.12) for n in names}
        right = {n: random_pose(rng, 0.12) for n in names}
        upper = None if i % 2 == 0 else float(rng.uniform(0.0, 0.06))
        got = c.min_distance(left, right, upper_m=upper)
        want = brute_force(c, left, right, upper_m=upper)
        assert got[0] == want[0] or abs(got[0] - want[0]) <= 1e-9, (i, got, want)
        assert got[1:] == want[1:], (i, got, want)


def _samples(P, rng, n=200):
    W = rng.dirichlet(np.full(len(P), 0.3), size=n)
    return np.vstack([W @ P, P])  # random points of the hull, and the vertices


def test_the_exact_distance_never_exceeds_one_built_from_samples(synthetic):
    c = ec.ExactClearance(synthetic)
    rng = np.random.default_rng(SEED + 1)
    for _ in range(40):
        a = c.links["L2"]
        b = c.links["L1"]
        P = ec._place(a, random_pose(rng, 0.05)).points
        Q = ec._place(b, random_pose(rng, 0.05)).points
        exact = cd.gjk_distance(P, Q)[0]
        SP, SQ = _samples(P, rng), _samples(Q, rng)
        sampled = float(np.min(np.linalg.norm(SP[:, None, :] - SQ[None, :, :], axis=2)))
        assert exact <= sampled + 1e-9


def test_the_step_motion_bound_adds_the_left_move_to_the_larger_right_move(synthetic):
    c = ec.ExactClearance(synthetic, T_G_knife=pose())
    left_a = {"L1": pose(), "L2": pose((0.1, 0, 0))}
    left_b = {"L1": pose((0.001, 0, 0)), "L2": pose((0.1, 0, 0))}  # L1 moves 1 mm
    right_a = {"L1": pose((0.03, 0, 0)), "Gripper_Base_v1_1": pose((0.2, 0, 0))}
    right_b = {"L1": pose((0.032, 0, 0)), "Gripper_Base_v1_1": pose((0.203, 0, 0))}  # L1 moves 2 mm, the knife 3 mm
    assert c.max_vertex_displacement_mm(left_a, left_b) == pytest.approx(1.0, abs=1e-9)
    assert c.max_vertex_displacement_mm(left_a, left_a) == 0.0
    assert c.relative_step_motion_mm(left_a, left_b, right_a, right_b) == pytest.approx(1.0 + 3.0, abs=1e-9)


# --- the real hulls ------------------------------------------------------------------------------------------------------------------
def test_the_hulls_hold_the_same_links_as_the_sampled_clearance():
    c = ec.ExactClearance(HULLS)
    names = {str(n) for n in np.load(TWOARM / "clearance_points.npz", allow_pickle=True)["dense_names"]}
    assert set(c.links) == names | {"Gripper_Gear_v1_1"} and set(c.knife) == set(ec.KNIFE_PARTS)


@pytest.fixture(scope="module")
def robot():
    if not URDF.exists():
        pytest.skip(f"{URDF} is not on this machine")
    import elrobot_kin as K  # noqa: E402
    return K.Robot()


def _poses(robot, q, side):
    import arm_ik as ik  # noqa: E402
    import arm_poses  # noqa: E402
    return arm_poses.arm_link_poses(robot, np.asarray(q, float), GEAR_CLOSED, ik.BASE_WORLD_M[side])


def test_on_real_poses_every_link_pair_has_an_exact_distance_below_its_sampled_one(robot):
    """The samples are drawn from the same hulls the exact distance uses (60 random points of each hull, and its vertices), so the
    comparison tests the exact distance on real geometry. It does not compare with PairClearance: its samples come from the URDF meshes, which
    the USD jaw colliders do not cover (up to 39 mm of a jaw lies outside its USD hull), so the two disagree by design of the inputs."""
    c = ec.ExactClearance(HULLS)
    rng = np.random.default_rng(SEED + 2)
    names = sorted(c.links)
    for _ in range(5):
        left = _poses(robot, rng.uniform(-0.8, 0.8, 7), "left")
        right = _poses(robot, rng.uniform(-0.8, 0.8, 7), "right")
        for a in names:
            P = ec._place(c.links[a], left[a]).points
            for b in names:
                Q = ec._place(c.links[b], right[b]).points
                exact = cd.gjk_distance(P, Q)[0]
                SP, SQ = _samples(P, rng, 60), _samples(Q, rng, 60)
                sampled = float(np.min(np.linalg.norm(SP[:, None, :] - SQ[None, :, :], axis=2)))
                assert exact <= sampled + 1e-9, (a, b, exact, sampled)


def test_one_min_distance_call_on_the_real_hulls_is_quick(robot):
    c = ec.ExactClearance(HULLS, T_G_knife=np.eye(4))  # the knife on the right Gripper link, as a runner's mount would place it
    rng = np.random.default_rng(SEED + 3)
    left = _poses(robot, PRESS_Q, "left")
    times = []
    for _ in range(30):
        right = _poses(robot, rng.uniform(-0.8, 0.8, 7), "right")
        t0 = time.perf_counter()
        c.min_distance(left, right, upper_m=0.03)
        times.append(time.perf_counter() - t0)
    assert float(np.median(times)) < 0.020  # a loose bound: it catches a search that exacts every pair, not a slow machine


def test_a_gjk_failure_is_answered_by_the_hull_fallback_and_counted(synthetic, monkeypatch):
    c = ec.ExactClearance(synthetic, T_G_knife=pose())
    left = {"L1": pose(), "L2": pose((0.1, 0, 0))}
    right = {"L1": pose((0.03, 0, 0)), "L2": pose((0.0, 0.5, 0.0)), "Gripper_Base_v1_1": pose((0, 0, 0.5))}
    real = ec.gjk_distance
    calls = {"n": 0}

    def fails_on_the_first_call(P, Q, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("forced GJK failure")
        return real(P, Q, *args, **kwargs)

    monkeypatch.setattr(ec, "gjk_distance", fails_on_the_first_call)
    d, rp, lp = c.min_distance(left, right)
    assert d == pytest.approx(0.01, abs=1e-9) and (rp, lp) == ("L1", "L1")
    assert c.fallbacks == 1  # the first pair the search takes is the nearest by its bound, so the search stops after it


def test_without_a_gjk_failure_no_pair_uses_the_fallback(synthetic):
    c = ec.ExactClearance(synthetic)
    c.min_distance({"L1": pose(), "L2": pose((0.1, 0, 0))}, {"L1": pose((0.03, 0, 0))})
    assert c.fallbacks == 0


def test_a_pair_that_both_methods_cannot_handle_names_both_parts(tmp_path, monkeypatch):
    plate = np.array([[0.0, 0, 0], [0.05, 0, 0], [0.0, 0.05, 0], [0.05, 0.05, 0]])  # a plate in the plane z = 0
    path = tmp_path / "plates.npz"
    ec.write_hulls(path, {"PlateA": {"usd": plate, "stl": plate[:0], "union": plate},
                          "PlateB": {"usd": plate, "stl": plate[:0], "union": plate}}, {"units": "m"})
    c = ec.ExactClearance(path)

    def always_fails(*args, **kwargs):
        raise RuntimeError("forced GJK failure")

    monkeypatch.setattr(ec, "gjk_distance", always_fails)
    with pytest.raises(RuntimeError, match="PlateA.*PlateB|PlateB.*PlateA"):
        c.min_distance({"PlateA": pose()}, {"PlateB": pose((0.2, 0, 0))})
    assert c.fallbacks == 1


# --- the union hulls, the shapes, and distance_to_convex -----------------------------------------------------------------------------
def test_the_union_hull_of_each_part_holds_its_usd_and_stl_points():
    z = np.load(HULLS, allow_pickle=False)
    for name in (str(n) for n in z["part_names"]):
        H = ConvexHull(z[f"{name}__points"])
        for suffix in ("usd_points", "stl_points"):
            P = z[f"{name}__{suffix}"]
            if len(P):
                assert np.all(P @ H.equations[:, :3].T + H.equations[:, 3] <= 1e-9), (name, suffix)


def test_the_gripper_gear_is_in_the_union_and_the_visible_shapes_but_not_the_collider_shape():
    assert "Gripper_Gear_v1_1" in ec.ExactClearance(HULLS, shape="union").links
    assert "Gripper_Gear_v1_1" in ec.ExactClearance(HULLS, shape="stl").links
    assert "Gripper_Gear_v1_1" not in ec.ExactClearance(HULLS, shape="usd").links
    with pytest.raises(ValueError):
        ec.ExactClearance(HULLS, shape="bogus")


def test_on_random_arm_poses_the_union_distance_is_no_more_than_the_collider_or_the_visible_one(robot):
    rng = np.random.default_rng(SEED + 6)
    objs = {s: ec.ExactClearance(HULLS, T_G_knife=np.eye(4), shape=s) for s in ec.SHAPES}
    for _ in range(5):
        left = _poses(robot, rng.uniform(-0.8, 0.8, 7), "left")
        right = _poses(robot, rng.uniform(-0.8, 0.8, 7), "right")
        d = {s: objs[s].min_distance(left, right)[0] for s in ec.SHAPES}
        assert d["union"] <= d["usd"] + 1e-9 and d["union"] <= d["stl"] + 1e-9, d


def test_distance_to_convex_is_the_hand_distance_to_the_nearest_link(synthetic):
    c = ec.ExactClearance(synthetic)
    body = box([0.0, 0.0, 0.0], [0.02, 0.02, 0.02])  # a body the size of L1, at the origin
    poses = {"L1": pose((0.03, 0, 0)), "L2": pose((0.2, 0, 0))}  # L1 starts 10 mm past the body's x face; L2 starts 180 mm past it
    d, nearest, dists = c.distance_to_convex(poses, body)
    assert d == pytest.approx(0.01, abs=1e-9) and nearest == "L1"
    assert dists["L1"] == pytest.approx(0.01, abs=1e-9) and dists["L2"] == pytest.approx(0.18, abs=1e-9)


def test_distance_to_convex_is_zero_for_an_overlapping_body_and_takes_named_parts(synthetic):
    c = ec.ExactClearance(synthetic)
    body = box([0.01, 0.0, 0.0], [0.05, 0.02, 0.02])  # overlaps L1 at the origin
    d, nearest, dists = c.distance_to_convex({"L1": pose(), "L2": pose((0.2, 0, 0))}, body, parts=["L1"])
    assert d == 0.0 and nearest == "L1" and dists == {"L1": 0.0}
    with pytest.raises(ValueError):
        c.distance_to_convex({"L1": pose()}, body, parts=["no_such_link"])


def test_distance_to_convex_names_the_nearest_of_all_links_on_random_poses(synthetic):
    c = ec.ExactClearance(synthetic)
    rng = np.random.default_rng(SEED + 7)
    body = box([-0.01, -0.01, -0.01], [0.02, 0.03, 0.02])
    for _ in range(50):
        poses = {n: random_pose(rng, 0.12) for n in ("L1", "L2", "Gripper_Base_v1_1")}
        d, nearest, dists = c.distance_to_convex(poses, body)
        want = {n: cd.gjk_distance(ec._place(c.links[n], poses[n]).points, body)[0] for n in c.links}
        assert dists == pytest.approx(want, abs=1e-9)
        assert d == pytest.approx(min(want.values()), abs=1e-9) and dists[nearest] == pytest.approx(d, abs=1e-9)
