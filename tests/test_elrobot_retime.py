# SPDX-License-Identifier: Apache-2.0
"""The ElRobot's joint-speed retiming (scripts/cutting/elrobot_retime.py) on the CPU, in the API research 3 and the generator share.

What is checked: a synthetic speed peak comes down to f times the limit with steps added and the order kept; each piece lies on its straight
line and on the shortest turn; the same path gives the same bytes; one pass adds the window rule's count; an IK branch jump and the time cap
are refused; a bottom (frozen) is never retimed; each bottom starts on a tick boundary from a hover at least 10 mm up (research 3's first
bottom, hover at pose 495, not the pose before it), and the 10 Hz samples reproduce its poses; the candidates of a turn are taken in order,
the cap covers all phases of a turn, and a turn no candidate passes is rejected; and the positive
control: research 3's v6 first turn (a small copy of its 120 Hz fixture, tests/fixtures/elrobot_v6_turn_120hz.npz, from
fixture_v6_spot73_120hz_20261128_223936.npz, md5 47bf646c...) solved by the generator's solve_tool_pose comes down to 0.85 x 4.71 after
retiming. The mutants must fail a check.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "cutting")]

import elrobot_retime as R  # noqa: E402

DT = 1.0 / 120.0
F = R.F_DEFAULT
LIMIT = R.JOINT_SPEED_LIMIT_RAD_S
FIXTURE = ROOT / "tests" / "fixtures" / "elrobot_v6_turn_120hz.npz"
SOURCE_MD5 = "47bf646ce61111cd7a1f147752ece29e"  # research 3's fixture the small copies were taken from
FIRST_BOTTOM = ROOT / "tests" / "fixtures" / "elrobot_v6_first_bottom_120hz.npz"  # poses 0..699 of that source: the first bottom is at 597
K0, EVERY = 5, 12  # the physics step of pose 0, and the tick: the policy samples every 12 steps at 120 Hz
HOVER_M = R.HOVER_CLEARANCE_M


def _linear_ik(K):
    """An IK linear in the hand's position (joint j = K[j] . position): no branch, so the warm start does not matter."""
    return lambda q_prev, pose: K @ np.asarray(pose)[:3, 3]


def _path(n=10, jump_m=0.02, jump_at=5, jump_turn_deg=0.0):
    """n still poses, then a jump of jump_m (and jump_turn_deg about z) at step jump_at."""
    poses, x, yaw = [], 0.0, 0.0
    for i in range(n):
        if i >= jump_at:
            x += jump_m
            yaw += np.radians(jump_turn_deg)
        P = np.eye(4)
        P[:3, :3] = Rotation.from_rotvec([0, 0, yaw]).as_matrix()
        P[0, 3] = x
        poses.append(P)
    return np.asarray(poses)


def _k_for_peak(peak_rad_s, jump_m=0.02):
    """K so that joint 0 moves at peak_rad_s on a jump_m step at the physics rate."""
    K = np.zeros((7, 3))
    K[0, 0] = peak_rad_s / (jump_m / DT)
    return K


def _bottom_path(every=12):
    """A hover, a descent to a bottom at -s/2 (1 tick of rest, a slide of 1 tick, 1 tick of rest at +s/2), then the ascent to a hover."""
    def pose(x, z):
        P = np.eye(4)
        P[0, 3], P[2, 3] = x, z
        return P
    hover, lo, hi = pose(0.0, 0.10), pose(-0.005, 0.0), pose(0.005, 0.0)
    slide = [R._piece(lo, hi, j / every) for j in range(every)]  # from lo at the tick to hi at the next tick, straight
    ascent = [R._piece(hi, hover, j / every) for j in range(every)]  # from the bottom's end (hi) straight up (not frozen)
    poses = [hover] * 7 + [lo] * every + slide + [hi] * every + ascent + [hover] * 5
    frozen = [False] * 7 + [True] * (3 * every) + [False] * (every + 5)
    return np.asarray(poses), np.asarray(frozen, dtype=bool)


# ---- the peak: f times the limit, with steps added, the order kept ----

def test_a_speed_peak_comes_down_to_f_times_the_limit_with_steps_added():
    res = R.retime_segment(_path(), np.zeros(7), _linear_ik(_k_for_peak(8.0)), DT, LIMIT)
    assert res.ok and res.added_s > 0.0
    assert np.all(res.max_speed_after <= F * LIMIT + 1e-9), res.max_speed_after
    assert res.max_speed_before[0] > F * LIMIT, "the synthetic path must need the retiming"


def test_the_original_poses_keep_their_order_and_each_appears():
    orig = _path(jump_turn_deg=30.0)
    res = R.retime_segment(orig, np.zeros(7), _linear_ik(_k_for_peak(8.0)), DT, LIMIT)
    assert res.ok
    assert np.all(np.diff(res.index) >= 0), "the original index must not go back"
    assert set(res.index.tolist()) == set(range(len(orig)))
    assert np.allclose(res.poses[-1], orig[-1])


def test_each_piece_lies_on_its_straight_line_and_on_the_shortest_turn():
    orig = _path(jump_turn_deg=30.0)
    res = R.retime_segment(orig, np.zeros(7), _linear_ik(_k_for_peak(8.0)), DT, LIMIT)
    assert res.ok
    checked = 0
    for i in sorted(set(res.index.tolist())):
        if i == 0:
            continue
        P0, P1 = orig[i - 1], orig[i]
        for k in np.where(res.index == i)[0]:
            P = res.poses[k]
            d01 = np.linalg.norm(P1[:3, 3] - P0[:3, 3])
            if d01 > 0:
                t = np.dot(P[:3, 3] - P0[:3, 3], P1[:3, 3] - P0[:3, 3]) / d01 ** 2
                assert np.linalg.norm(P[:3, 3] - (P0[:3, 3] + t * (P1[:3, 3] - P0[:3, 3]))) < 1e-12
            ang = lambda A, B: Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude()  # noqa: E731
            assert abs(ang(P0, P) + ang(P, P1) - ang(P0, P1)) < 1e-9
            checked += 1
    assert checked > 0


def test_the_same_path_gives_the_same_bytes_twice():
    a = R.retime_segment(_path(jump_turn_deg=20.0), np.zeros(7), _linear_ik(_k_for_peak(8.0)), DT, LIMIT)
    b = R.retime_segment(_path(jump_turn_deg=20.0), np.zeros(7), _linear_ik(_k_for_peak(8.0)), DT, LIMIT)
    assert a.poses.tobytes() == b.poses.tobytes() and a.q.tobytes() == b.q.tobytes() and a.index.tobytes() == b.index.tobytes()


def test_one_pass_adds_exactly_the_window_rules_count():
    orig, K = _path(), _k_for_peak(8.0)
    q = np.array([K @ p[:3, 3] for p in orig])
    r = R._ratios(q, DT, F, np.broadcast_to(LIMIT, (7,)))
    expected = int(np.sum(R._pieces(r, R.WINDOW_DEFAULT, np.zeros(len(orig), dtype=bool))[1:] - 1))
    res = R.retime_segment(orig, np.zeros(7), _linear_ik(K), DT, LIMIT)
    assert res.passes == 1 and round(res.added_s / DT) == expected


# ---- the refusals ----

def test_an_ik_branch_jump_is_refused_and_the_loop_ends():
    def jumping(q_prev, pose):
        q = np.zeros(7)
        q[0] = 5.0 if pose[0, 3] > 0.005 else 0.0  # a 5 rad jump in one step: no subdivision makes it slow
        return q

    res = R.retime_segment(_path(), np.zeros(7), jumping, DT, LIMIT, max_passes=8, cap_s=1.0)
    assert not res.ok and res.reason in ("ik_discontinuity", "added_time")
    assert res.passes <= R.MAX_PASSES and res.added_s <= 1.0 + 1e-9


def test_a_phase_over_the_time_cap_is_refused_and_adds_no_more_than_the_cap():
    res = R.retime_segment(_path(), np.zeros(7), _linear_ik(_k_for_peak(300.0)), DT, LIMIT, cap_s=0.05)
    assert not res.ok and res.reason == "added_time"
    assert res.added_s <= 0.05 + 1e-9


def test_a_frozen_bottom_is_never_retimed_and_its_violation_is_refused():
    orig = _path()
    frozen = np.zeros(len(orig), dtype=bool)
    frozen[5:] = True  # the peak is on the bottom: it must not be retimed
    res = R.retime_segment(orig, np.zeros(7), _linear_ik(_k_for_peak(8.0)), DT, LIMIT, frozen=frozen)
    assert not res.ok and res.reason == "bottom_speed"
    assert res.added_s == 0.0 and len(res.poses) == len(orig)


def test_a_violation_five_steps_before_a_bottom_does_not_grow_the_bottom():
    """The transition into a bottom is never subdivided, even when a violation sits inside its window: the bottom keeps its poses.
    Pose 10 is a 2 cm step (8 rad/s on joint 0); the bottom starts at pose 15, five steps later, and the window of the transition into it
    reaches the step."""
    n, j, b = 30, 10, 15
    poses = np.repeat(np.eye(4)[None], n, axis=0)
    poses[j:, 0, 3] = 0.02
    frozen = np.zeros(n, dtype=bool)
    frozen[b:] = True
    res = R.retime_segment(poses, np.zeros(7), _linear_ik(_k_for_peak(8.0)), DT, LIMIT, frozen=frozen)
    assert res.ok, res.reason
    assert int(np.sum(res.frozen)) == int(np.sum(frozen)), "the bottom grew: its entry transition was subdivided"
    assert np.all(res.max_speed_after <= F * LIMIT + 1e-9)


# ---- the bottoms and the tick ----

def test_each_bottom_starts_on_a_tick_boundary_from_a_hover_10_mm_up_with_a_hold_under_one_tick():
    every, k0 = 12, 6  # k0 = 5 would put the bottom (pose 7) on a tick already: no hold, nothing exercised
    poses, frozen = _bottom_path(every)  # the hover is pose 6, 100 mm up; the bottom starts at pose 7
    padded_poses, padded = R.pad_to_tick(poses, frozen, k0, every, [6])
    assert padded, "the hold path must be exercised"
    new_frozen = R.extend_frozen(frozen, padded)
    assert len(new_frozen) == len(padded_poses)
    starts = [i for i in range(1, len(new_frozen)) if new_frozen[i] and not new_frozen[i - 1]]
    assert len(starts) == 1
    assert (k0 + starts[0]) % every == 0, "the bottom must start on a tick boundary"
    for _, count in padded:
        assert 0 < count < every, "a hold is under one tick"
    assert min(_hold_drops(padded_poses, new_frozen, padded)) >= HOVER_M, "a hold is the hover, not the pose before the bottom"


def test_the_10_hz_samples_reproduce_the_bottom_poses_exactly():
    """The policy's samples are at tick boundaries; linear interpolation between them (position linear, rotation by slerp) returns
    every bottom pose exactly, because the bottom starts and ends on a tick (the record and the replay agree at the bottom)."""
    every, k0 = 12, 6
    poses, frozen = _bottom_path(every)
    padded_poses, padded = R.pad_to_tick(poses, frozen, k0, every, [6])
    new_frozen = R.extend_frozen(frozen, padded)
    samples = [i for i in range(len(padded_poses)) if (k0 + i) % every == 0]
    worst = 0.0
    for j in np.where(new_frozen)[0]:
        below = max([s for s in samples if s <= j], default=None)
        above = min([s for s in samples if s >= j], default=None)
        if below is None or above is None:
            continue  # outside the samples' span: nothing to interpolate
        s = 0.0 if above == below else (j - below) / (above - below)
        rebuilt = R._piece(padded_poses[below], padded_poses[above], s)
        worst = max(worst, float(np.max(np.abs(rebuilt - padded_poses[j]))))
    assert worst <= 1e-12, f"the 10 Hz samples do not reproduce the bottom: {worst}"


def test_extend_frozen_marks_the_holds_as_not_frozen():
    frozen = np.array([False, True, True, False])
    padded = [(1, 2)]  # two holds before index 1 of the new path
    assert R.extend_frozen(frozen, padded).tolist() == [False, False, False, True, True, False]


def _hold_drops(padded_poses, new_frozen, padded):
    """The height of each hold above the next frozen pose, the bottom it leads to [m]."""
    drops = []
    for at, count in padded:
        nxt = at + count
        while not new_frozen[nxt]:
            nxt += 1
        drops.append(float(padded_poses[at][2, 3] - padded_poses[nxt][2, 3]))
    return drops


def _first_bottom():
    z = np.load(FIRST_BOTTOM, allow_pickle=True)
    assert str(z["source_md5"]) == SOURCE_MD5
    return z["poses_world"], z["bottom_mask"]


def _held_from_a_hover_10_mm_up(mod, poses, frozen, hover):
    """True when mod holds every bottom from a hover at least HOVER_M up; a refusal or a low hold gives False."""
    try:
        padded_poses, padded = mod.pad_to_tick(poses, frozen, K0, EVERY, [hover])
    except mod.PadError:
        return False
    return min(_hold_drops(padded_poses, R.extend_frozen(frozen, padded), padded)) >= HOVER_M


def test_the_v6_first_bottom_is_held_from_its_hover_10_mm_up_and_starts_on_a_tick():
    """Research 3's first bottom (source pose 597). The descent starts from pose 495, 33.95 mm above the bottom; pose 596, the one before
    the bottom, is only 0.29 mm up. The holds must be copies of the hover (495), and the bottom must start on a tick."""
    poses, bm = _first_bottom()
    assert R.bottom_starts(bm)[0] == [597]
    hover = 495
    assert float(poses[hover][2, 3] - poses[597][2, 3]) >= HOVER_M
    padded_poses, padded = R.pad_to_tick(poses, bm, K0, EVERY, [hover])
    new_frozen = R.extend_frozen(bm, padded)
    starts = R.bottom_starts(new_frozen)[0]
    assert len(starts) == 1 and (K0 + starts[0]) % EVERY == 0, "the bottom must start on a tick boundary"
    assert len(padded) == 1
    at, count = padded[0]
    assert 0 < count < EVERY
    assert all(np.array_equal(padded_poses[j], poses[hover]) for j in range(at, at + count)), "the holds are copies of the hover"
    assert min(_hold_drops(padded_poses, new_frozen, padded)) >= HOVER_M


def test_a_hover_low_or_not_before_its_bottom_is_refused_and_two_bottoms_each_get_their_own_hover():
    poses, frozen = _bottom_path(EVERY)  # the hover is pose 6, 100 mm up; the bottom is poses 7..42
    with pytest.raises(R.PadError):
        R.pad_to_tick(poses, frozen, K0, EVERY, [7])  # the bottom itself, not a pose before it
    with pytest.raises(R.PadError):
        R.pad_to_tick(poses, frozen, K0, EVERY, [])  # no hover for the one bottom
    low = poses.copy()
    low[6][2, 3] = 0.005  # 5 mm above the bottom: a descent begun from there is not a descent
    with pytest.raises(R.PadError):
        R.pad_to_tick(low, frozen, K0, EVERY, [6])
    at_zero = frozen.copy()
    at_zero[0] = True
    with pytest.raises(R.PadError):
        R.pad_to_tick(poses, at_zero, K0, EVERY, [6, 6])  # a bottom at the first pose has no hover before it
    gap = np.repeat(poses[:1], 3, axis=0)
    two = np.concatenate([poses, gap, poses])
    two_f = np.concatenate([frozen, np.zeros(3, dtype=bool), frozen])
    with pytest.raises(R.PadError):
        R.pad_to_tick(two, two_f, 6, EVERY, [6, 6])  # the second hover is before the first bottom ends
    padded_poses, padded = R.pad_to_tick(two, two_f, 6, EVERY, [6, 69])
    new_frozen = R.extend_frozen(two_f, padded)
    starts = R.bottom_starts(new_frozen)[0]
    assert len(starts) == 2 and all((6 + s) % EVERY == 0 for s in starts)
    assert len(padded) == 2 and all(0 < c < EVERY for _, c in padded)


# ---- the candidates of a turn: their order, and the first within the cap ----

def test_the_turn_candidates_come_in_the_order_direct_lift_split():
    start, end = np.eye(4), np.eye(4)
    end[:3, :3] = Rotation.from_rotvec([0, 0, np.radians(90)]).as_matrix()
    cands = R.turn_candidates(start, end, lift_m=0.03, dt=DT, speed_m_s=0.1, ang_speed_rad_s=0.8)
    assert [name for name, _ in cands] == ["direct", "lift_turn", "split45"]
    assert [len(phases) for _, phases in cands] == [1, 1, 3]
    assert np.allclose(cands[0][1][0][1][-1], end, atol=1e-9)  # each candidate ends at the turn's end pose
    assert np.allclose(cands[1][1][0][1][-1], end, atol=1e-9)
    assert np.allclose(cands[2][1][-1][1][-1], end, atol=1e-9)


def test_a_turn_takes_the_first_candidate_within_the_cap_and_names_it():
    gentle = [("turn", _path(jump_m=0.0001))]
    slow = [("turn", _path(jump_m=0.02))]
    name, results = R.retime_turn([("direct", slow), ("lift_turn", gentle), ("split45", gentle)], np.zeros(7),
                                  _linear_ik(_k_for_peak(300.0)), DT, LIMIT, cap_s=0.05)
    assert name == "lift_turn" and results is not None and all(r.ok for r in results)


def test_a_turn_no_candidate_passes_is_rejected():
    slow = [("turn", _path(jump_m=0.2))]
    name, results = R.retime_turn([("direct", slow), ("lift_turn", slow)], np.zeros(7), _linear_ik(_k_for_peak(300.0)), DT, LIMIT,
                                  cap_s=0.05)
    assert name is None and results is None


def test_the_cap_covers_all_phases_of_a_turn_together():
    """Each phase alone adds about 0.075 s at this speed; two of them need about 0.15 s, over a 0.1 s cap: the turn is rejected."""
    phase = _path(jump_m=0.02)
    name, _ = R.retime_turn([("split45", [("a", phase), ("b", phase)])], np.zeros(7), _linear_ik(_k_for_peak(8.0)), DT, LIMIT,
                            cap_s=0.1)
    assert name is None


# ---- the positive control: research 3's v6 first turn, solved by the generator's solve_tool_pose, comes down to 0.85 x 4.71 ----

def test_the_v6_first_turn_at_120_hz_is_within_0_85_of_the_limit_after_retiming():
    import elrobot_onearm as EO

    assert FIXTURE.is_file(), "the small copy of research 3's fixture is in tests/fixtures"
    z = np.load(FIXTURE, allow_pickle=True)
    K_in_E = EO.knife_in_tool(z["mount_T"])
    base_T = EO.base_pose(z["base_pos_m"], float(z["base_yaw_rad"]))
    dt, vlim = float(z["dt"]), float(z["vel_limit_rad_s"][0])
    assert vlim == LIMIT

    def solve(q_prev, K):  # the generator's own step: the hand target is the knife target through the tool
        return EO.solve_tool_pose(q_prev, base_T, K @ np.linalg.inv(K_in_E))[0]

    poses, bm = z["poses_world"], z["bottom_mask"]
    a, b = (int(v) for v in z["turn_run"])
    assert z["turn_mask"][a:b].all() and not bm[a:b].any()
    q = z["q_home0"].astype(float)
    for k in range(a):
        q = solve(q, poses[k])
    res = R.retime_segment(poses[a:b], q, solve, dt, vlim, frozen=bm[a:b], cap_s=1.0)
    assert res.max_speed_before.max() > vlim, "the v6 turn is over the limit before retiming (5.16 rad/s on research 3's record)"
    assert res.ok, res.reason
    assert np.all(res.max_speed_after <= F * vlim + 1e-9), res.max_speed_after
    assert res.added_s <= 1.0


# ---- mutants: each defect must fail one of the checks above ----

def _mutant(tmp_path, *pairs):
    src = (ROOT / "scripts" / "cutting" / "elrobot_retime.py").read_text(encoding="utf-8")
    for old, new in pairs:
        assert src.count(old) == 1, f"the mutant's anchor is not unique: {old!r}"
        src = src.replace(old, new)
    path = tmp_path / "elrobot_retime_mutant.py"
    path.write_text(src, encoding="utf-8")
    import importlib.util

    spec = importlib.util.spec_from_file_location("elrobot_retime_mutant", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mutant_the_safety_factor_ignored_is_caught_by_the_f_check(tmp_path):
    mut = _mutant(tmp_path, ("np.abs(np.diff(q, axis=0)) / (float(dt) * float(f) * v), axis=1)",
                             "np.abs(np.diff(q, axis=0)) / (float(dt) * 1.0 * v), axis=1)"))
    orig, K = _path(), _k_for_peak(4.5)  # 4.5 rad/s: under the limit, over f times it
    assert np.all(R.retime_segment(orig, np.zeros(7), _linear_ik(K), DT, LIMIT).max_speed_after <= F * LIMIT + 1e-9)
    assert not np.all(mut.retime_segment(orig, np.zeros(7), _linear_ik(K), DT, LIMIT).max_speed_after <= F * LIMIT + 1e-9)


def test_mutant_no_window_is_caught_by_the_window_rule_check(tmp_path):
    mut = _mutant(tmp_path, ("        lo, hi = max(0, t - window), min(len(r), t + window + 1)", "        lo, hi = t, t + 1"))
    orig, K = _path(), _k_for_peak(8.0)
    res = mut.retime_segment(orig, np.zeros(7), _linear_ik(K), DT, LIMIT)
    q = np.array([K @ p[:3, 3] for p in orig])
    expected = int(np.sum(R._pieces(R._ratios(q, DT, F, np.broadcast_to(LIMIT, (7,))), R.WINDOW_DEFAULT,
                                    np.zeros(len(orig), dtype=bool))[1:] - 1))
    assert round(res.added_s / DT) != expected


def test_mutant_no_recheck_is_caught_by_the_speed_check(tmp_path):
    mut = _mutant(tmp_path, ("        if r.size == 0 or float(np.max(r)) <= 1.0:\n            break", "        if True:\n            break"))
    res = mut.retime_segment(_path(), np.zeros(7), _linear_ik(_k_for_peak(8.0)), DT, LIMIT)
    assert not np.all(res.max_speed_after <= F * LIMIT + 1e-9)


def test_mutant_the_time_cap_ignored_is_caught_by_the_cap_check(tmp_path):
    mut = _mutant(tmp_path, ("        if added > cap_s:", "        if False:"))
    res = mut.retime_segment(_path(), np.zeros(7), _linear_ik(_k_for_peak(300.0)), DT, LIMIT, cap_s=0.05)
    assert not (not res.ok and res.reason == "added_time" and res.added_s <= 0.05 + 1e-9)


def test_mutant_a_bottom_retimed_is_caught_by_the_frozen_check(tmp_path):
    mut = _mutant(tmp_path, ("    if np.any(cur_frz[violating] | cur_frz[violating + 1]):", "    if False:"))
    orig = _path()
    frozen = np.zeros(len(orig), dtype=bool)
    frozen[5:] = True
    res = mut.retime_segment(orig, np.zeros(7), _linear_ik(_k_for_peak(8.0)), DT, LIMIT, frozen=frozen)
    assert not (not res.ok and res.reason == "bottom_speed")


def test_mutant_no_tick_alignment_is_caught_by_the_tick_check(tmp_path):
    mut = _mutant(tmp_path, ("        count = (-(int(k0) + b + inserted)) % int(every)", "        count = 0"))
    poses, frozen = _bottom_path(12)
    _, padded = mut.pad_to_tick(poses, frozen, 6, 12, [6])  # 6 + 7 = 13: the bottom is off the tick without the hold
    new_frozen = R.extend_frozen(frozen, padded)
    assert (6 + int(np.where(new_frozen)[0][0])) % 12 != 0, "the mutant leaves the bottom off the tick (the good code's hold fixes it)"


def test_mutant_the_candidates_reversed_is_caught_by_the_order_check(tmp_path):
    mut = _mutant(tmp_path, ("    for name, phases in candidates:", "    for name, phases in reversed(list(candidates)):"))
    gentle = [("turn", _path(jump_m=0.0001))]
    name, _ = mut.retime_turn([("direct", gentle), ("lift_turn", gentle)], np.zeros(7), _linear_ik(_k_for_peak(300.0)), DT, LIMIT,
                              cap_s=0.05)
    assert name != "direct", "the mutant takes the last candidate first: the order check (direct first) fails on it"


def test_mutant_the_bottom_entry_subdivided_is_caught_by_the_bottom_count_check(tmp_path):
    mut = _mutant(tmp_path, ("        if frozen[t] or frozen[t + 1]:\n            continue", "        if False:\n            continue"))
    n, j, b = 30, 10, 15
    poses = np.repeat(np.eye(4)[None], n, axis=0)
    poses[j:, 0, 3] = 0.02
    frozen = np.zeros(n, dtype=bool)
    frozen[b:] = True
    res = mut.retime_segment(poses, np.zeros(7), _linear_ik(_k_for_peak(8.0)), DT, LIMIT, frozen=frozen)
    assert not (res.ok and int(np.sum(res.frozen)) == int(np.sum(frozen))), "the mutant grows the bottom: the count check must fail it"


_I_MINUS_1 = ("    hover_at = [int(h) for h in np.atleast_1d(hover_at)]", "    hover_at = [b - 1 for b in bottom_starts(frz)[0]]")


def test_mutant_the_pose_before_the_bottom_is_caught_by_the_hover_check(tmp_path):
    """The old choice (the pose before each bottom, 0.29 mm up on research 3's record) must not pass the 10 mm rule."""
    mut = _mutant(tmp_path, _I_MINUS_1)
    poses, bm = _first_bottom()
    assert _held_from_a_hover_10_mm_up(R, poses, bm, 495)
    assert not _held_from_a_hover_10_mm_up(mut, poses, bm, 495), "the mutant holds from pose 596 (0.29 mm up): it must fail"


def test_mutant_the_pose_before_the_bottom_without_the_refusal_is_caught_by_the_hold_height_check(tmp_path):
    """With the refusal removed, the hold itself is still checked: the holds sit on pose 596 and must fail the 10 mm height."""
    mut = _mutant(tmp_path, _I_MINUS_1, ("        if drop < clearance_m:", "        if False:"))
    poses, bm = _first_bottom()
    assert not _held_from_a_hover_10_mm_up(mut, poses, bm, 495), "the mutant's holds are 0.29 mm up: the height check must fail it"


def test_mutant_the_cap_not_shared_across_phases_is_caught_by_the_turn_check(tmp_path):
    mut = _mutant(tmp_path,
                  ("                                 cap_s=cap_s - total)", "                                 cap_s=1e9)"),
                  ("        if results is not None and total <= cap_s + 1e-12:", "        if results is not None:"))
    phase = _path(jump_m=0.02)
    name, _ = mut.retime_turn([("split45", [("a", phase), ("b", phase)])], np.zeros(7), _linear_ik(_k_for_peak(8.0)), DT, LIMIT,
                              cap_s=0.1)
    assert name is not None, "the mutant accepts the turn over the shared cap (the good code rejects it: the cap test above)"
