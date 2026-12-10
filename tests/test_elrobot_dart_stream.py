# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the DART stems (scripts/elrobot/twoarm/dart_stream.py; C14c-1, design 5.20): 12 points per tick straight between tick commands;
the stem seeds; the IK residual check at 1 mm and 0.005 rad, and the command motion check at 21 deg per tick (design 4.3); the exact gap check
at 10 mm at every physics step, with the search radius of 60 mm; redraws and the refusal after 50 draws; the planned and actual records; the
planned knife pose against the clearance archive's knife; and the provenance of the copied research-1 files. The archive check is skipped
when the knife mount file is not on this machine."""

import hashlib, os
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import dart_stream as ds  # noqa: E402

ARCHIVE = TWOARM / "clearance_points.npz"
PAIR_CLEARANCE = TWOARM / "pair_clearance.py"
REAL_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json'))


def _plan(q_fn, n_ticks=3, res_mm=0.0, res_rad=0.0):
    """A plan_fn returning joints from q_fn(offsets) and constant residuals."""
    return lambda offsets: (q_fn(offsets), np.full(n_ticks, res_mm), np.full(n_ticks, res_rad))


def _constant(value):
    return lambda q_steps: np.full(len(q_steps), value)


def _pairs(records):
    """(attempt, reason, index) of each refused check: where each draw first failed, without the value and the limit."""
    return [(r["attempt"], r["reason"], r["index"]) for r in records]


def test_points_are_twelve_per_tick_and_straight_between_tick_commands():
    q = np.array([[0.0, 1.0], [0.12, 1.24], [0.24, 1.0]])
    s = ds.steps_from_ticks(q)
    assert s.shape == (36, 2)
    assert np.allclose(s[0], [0.01, 1.02])  # tick 0, point 1: q0 + (q1 - q0) / 12
    assert np.allclose(s[11], q[1])  # tick 0, point 12: the tick 1 command
    assert np.allclose(s[12], q[1] + (q[2] - q[1]) / 12)  # tick 1, point 1


def test_the_last_tick_holds_its_command():
    q = np.array([[0.0, 0.0], [0.5, -0.5]])
    assert np.allclose(ds.steps_from_ticks(q)[12:], q[1])


def test_a_single_tick_is_twelve_copies_of_its_command():
    s = ds.steps_from_ticks(np.array([[0.3, 0.4]]))
    assert s.shape == (12, 2) and np.allclose(s, [0.3, 0.4])


def test_a_vector_is_not_a_tick_plan():
    with pytest.raises(ValueError):
        ds.steps_from_ticks(np.zeros(7))


def test_stem_seeds_depend_on_seed_arm_and_attempt_and_repeat():
    a = ds.stem_seed(1, 0, 0)
    assert a == ds.stem_seed(1, 0, 0)
    assert len({a, ds.stem_seed(1, 0, 1), ds.stem_seed(1, 1, 0), ds.stem_seed(2, 0, 0)}) == 4


def test_a_stem_starts_at_zero_repeats_for_the_same_draw_and_differs_by_draw():
    o1 = ds.draw_stem(1, 1, 0, 30, 0.01, 0.3, 0.025, 0.1)
    o2 = ds.draw_stem(1, 1, 0, 30, 0.01, 0.3, 0.025, 0.1)
    assert o1.shape == (30, 2) and np.allclose(o1[0], 0.0) and np.array_equal(o1, o2)
    assert not np.array_equal(o1, ds.draw_stem(1, 1, 1, 30, 0.01, 0.3, 0.025, 0.1))


def test_the_threshold_is_ten_mm_and_the_search_radius_is_sixty_mm():
    assert ds.THRESHOLD_MM == 10.0 and ds.GAP_UPPER_M == 0.06
    assert not hasattr(ds, "COARSE_OK_MM")  # the two-stage check is gone


def test_a_clear_stem_passes_the_gap_check_and_records_its_minimum():
    c = ds.check_stem(np.zeros((10, 2)), _constant(30.0))
    assert c.ok and c.first_bad_step is None and c.steps_checked == 10 and c.steps_below_threshold == 0
    assert c.min_gap_mm == 30.0


def test_a_gap_below_ten_mm_fails_at_its_step():
    gaps = np.full(10, 13.0)
    gaps[5] = 9.0

    c = ds.check_stem(np.zeros((10, 2)), lambda q: gaps.copy())
    assert not c.ok and c.first_bad_step == 5 and c.steps_checked == 10 and c.steps_below_threshold == 1 and c.min_gap_mm == 9.0


def test_a_gap_of_exactly_ten_mm_passes():
    assert ds.check_stem(np.zeros((3, 2)), lambda q: np.array([10.0, 12.0, 10.0])).ok


def test_every_physics_step_is_checked_once_in_one_call():
    seen = []

    def gap(q):
        seen.append(len(q))
        return np.full(len(q), 20.0)

    c = ds.check_stem(np.zeros((36, 2)), gap)
    assert seen == [36] and c.steps_checked == 36


def test_a_gap_function_must_return_one_gap_per_step():
    with pytest.raises(ValueError):
        ds.check_stem(np.zeros((3, 2)), lambda q: np.zeros(2))


def test_no_gap_within_the_search_radius_is_infinite_and_passes():
    c = ds.check_stem(np.zeros((4, 2)), _constant(np.inf))
    assert c.ok and c.min_gap_mm == float("inf") and c.steps_below_threshold == 0


def test_the_first_bad_step_is_the_earliest_one():
    c = ds.check_stem(np.zeros((3, 2)), lambda q: np.array([15.0, 9.0, 9.5]))
    assert not c.ok and c.first_bad_step == 1 and c.steps_below_threshold == 2


def test_a_stem_that_fails_the_gap_is_drawn_again(monkeypatch):
    draws = iter([np.full((4, 2), 0.03), np.zeros((4, 2))])
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: next(draws))

    def plan(offsets):  # the joint follows the offset: 0.03 gives 0.75 rad at every tick
        return (np.zeros((4, 1)) + 25.0 * offsets[:, :1], np.zeros(4), np.zeros(4))

    def gap(q):  # 30 - 40 * |q| falls below 10 mm once |q| passes 0.5 rad, so the first draw's 0.75 rad fails at 0 mm
        return 30.0 - 40.0 * np.abs(q[:, 0])

    r = ds.search_stem(1, 1, 4, 0.01, 0.3, 0.025, 0.1, plan, gap)
    assert r.attempt == 1 and _pairs(r.rejected) == [(0, "gap", 0)] and r.check.ok


def test_an_ik_residual_above_one_mm_draws_the_stem_again(monkeypatch):
    draws = iter([np.zeros((3, 2)), np.zeros((3, 2))])
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: next(draws))
    plans = iter([(np.zeros((3, 1)), np.array([0.2, 1.5, 0.2]), np.zeros(3)), (np.zeros((3, 1)), np.zeros(3), np.zeros(3))])
    r = ds.search_stem(1, 1, 3, 0.01, 0.3, 0.025, 0.1, lambda o: next(plans), _constant(30.0))
    assert r.attempt == 1 and _pairs(r.rejected) == [(0, "ik_residual", 1)]


def test_an_ik_rotation_residual_above_0_005_rad_draws_the_stem_again(monkeypatch):
    draws = iter([np.zeros((3, 2)), np.zeros((3, 2))])
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: next(draws))
    plans = iter([(np.zeros((3, 1)), np.zeros(3), np.array([0.0, 0.0, 0.006])), (np.zeros((3, 1)), np.zeros(3), np.zeros(3))])
    r = ds.search_stem(1, 1, 3, 0.01, 0.3, 0.025, 0.1, lambda o: next(plans), _constant(30.0))
    assert r.attempt == 1 and _pairs(r.rejected) == [(0, "ik_residual", 2)]


def test_residuals_exactly_at_the_limits_are_accepted(monkeypatch):
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((2, 2)))
    r = ds.search_stem(1, 1, 2, 0.01, 0.3, 0.025, 0.1, _plan(lambda o: np.zeros((2, 1)), 2, ds.IK_RESIDUAL_MM, ds.IK_RESIDUAL_RAD),
                       _constant(30.0))
    assert r.attempt == 0 and r.rejected == []


def test_the_ik_check_comes_before_the_gap_check(monkeypatch):
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((2, 2)))
    gap_calls = []

    def gap(q):
        gap_calls.append(1)
        return np.full(len(q), 5.0)

    plan = _plan(lambda o: np.zeros((2, 1)), 2, res_mm=6.0, res_rad=0.0)
    with pytest.raises(ds.DartInfeasible):
        ds.search_stem(1, 1, 2, 0.01, 0.3, 0.025, 0.1, plan, gap, max_attempts=3)
    assert gap_calls == []  # the gap was never checked: every draw failed the IK first


def test_the_accepted_stem_keeps_its_ik_residual_record(monkeypatch):
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((3, 2)))
    plan = lambda o: (np.zeros((3, 1)), np.array([0.1, 0.4, 0.2]), np.array([0.0, 0.001, 0.0]))
    r = ds.search_stem(1, 1, 3, 0.01, 0.3, 0.025, 0.1, plan, _constant(30.0))
    assert r.ik_residual["max_mm"] == pytest.approx(0.4) and r.ik_residual["max_mm_tick"] == 1
    assert r.ik_residual["max_rad"] == pytest.approx(0.001) and r.ik_residual["max_rad_tick"] == 1


def test_no_passing_stem_in_the_attempts_refuses_the_episode(monkeypatch):
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((3, 2)))
    with pytest.raises(ds.DartInfeasible, match="dart_infeasible"):
        ds.search_stem(1, 0, 3, 0.01, 0.3, 0.025, 0.1, _plan(lambda o: np.zeros((3, 1))), _constant(5.0), max_attempts=5)


def test_the_refusal_names_the_checks_that_rejected_the_draws(monkeypatch):
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((3, 2)))
    with pytest.raises(ds.DartInfeasible, match="IK residual rejected 5 draws"):
        ds.search_stem(1, 0, 3, 0.01, 0.3, 0.025, 0.1, _plan(lambda o: np.zeros((3, 1)), 3, res_mm=6.0), _constant(30.0), max_attempts=5)


def test_the_default_is_fifty_draws(monkeypatch):
    calls = []

    def draw(*a, **k):
        calls.append(1)
        return np.zeros((3, 2))

    monkeypatch.setattr(ds, "draw_stem", draw)
    with pytest.raises(ds.DartInfeasible):
        ds.search_stem(1, 0, 3, 0.01, 0.3, 0.025, 0.1, _plan(lambda o: np.zeros((3, 1))), _constant(5.0))
    assert len(calls) == 50 == ds.MAX_ATTEMPTS


def test_the_summary_gives_the_smallest_value_with_its_step_and_tick():
    g = np.full(30, 40.0)
    g[13] = 9.5
    s = ds.gap_summary(g)
    assert s["min_mm"] == 9.5 and s["min_step"] == 13 and s["min_tick"] == 1 and s["steps"] == 30


def test_planned_and_actual_records_give_the_largest_difference_and_each_minimum():
    p = np.full(30, 30.0)
    a = np.full(30, 30.0)
    p[3] = 15.0
    a[3] = 22.5  # 7.5 mm from the plan at step 3: less than the 8 mm at step 20
    a[20] = 22.0  # 8 mm below the plan at step 20 (tick 1), and the smallest actual gap
    r = ds.planned_actual_record(p, a)
    assert r["planned"]["min_mm"] == 15.0 and r["planned"]["min_tick"] == 0
    assert r["actual"]["min_mm"] == 22.0 and r["actual"]["min_tick"] == 1
    assert r["largest_difference_mm"] == pytest.approx(8.0) and r["largest_difference_tick"] == 1


def test_planned_and_actual_records_need_the_same_length():
    with pytest.raises(ValueError):
        ds.planned_actual_record(np.zeros(3), np.zeros(4))


def test_command_motion_gives_the_largest_tick_change_and_the_largest_difference_from_clean():
    clean = np.zeros((5, 1))
    q = np.array([[0.0], [0.0], [np.radians(5.0)], [np.radians(5.0)], [np.radians(5.0)]])
    r = ds.command_motion_record(q, clean)
    assert r["max_tick_change_deg"] == pytest.approx(5.0) and r["max_tick_change_tick"] == 2
    assert r["max_diff_from_clean_deg"] == pytest.approx(5.0) and r["max_diff_tick"] == 2


def test_command_motion_needs_plans_of_the_same_shape():
    with pytest.raises(ValueError):
        ds.command_motion_record(np.zeros((3, 2)), np.zeros((4, 2)))


def test_the_ik_residual_record_gives_both_maxima_with_their_ticks():
    r = ds.ik_residual_record([0.1, 2.3, 0.4], [1e-4, 2e-5, 9e-4])
    assert r["max_mm"] == 2.3 and r["max_mm_tick"] == 1
    assert r["max_rad"] == pytest.approx(9e-4) and r["max_rad_tick"] == 2


def test_the_planned_knife_pose_is_gripper_base_times_the_mount():
    G = np.eye(4)
    G[:3, 3] = [0.1, 0.2, 0.3]
    M = np.eye(4)
    M[:3, 3] = [0.0, 0.0, 0.05]
    assert np.allclose(ds.planned_knife_pose(G, M)[:3, 3], [0.1, 0.2, 0.35])


def test_the_copied_research_1_files_are_the_recorded_ones():
    # pair_clearance.py is research 1's copy; C14c-1 changed only its first docstring line (the 5.20 note). The archive is untouched.
    assert hashlib.sha256(PAIR_CLEARANCE.read_bytes()).hexdigest().startswith("ce05e45852132007")
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest().startswith("1c82c57fa7d2124d")


@pytest.mark.skipif(not REAL_FILE.exists(), reason="the knife mount file is not on this machine")
def test_the_planned_knife_at_the_mount_gives_the_same_distance_as_the_archive_knife():
    import knife_mount  # noqa: E402
    import pair_clearance  # noqa: E402

    T = knife_mount.load_knife_mount(str(REAL_FILE))["T"]
    pc = pair_clearance.PairClearance(str(ARCHIVE), density="dense")
    G = np.eye(4)
    G[:3, 3] = [0.10, 0.02, 0.05]
    L = np.eye(4)
    L[:3, 3] = [-0.05, 0.25, 0.10]
    default_d, _, _ = pc.min_distance({"Joint_01_1": L}, {"Gripper_Base_v1_1": G})  # the archive's own knife (built with the mount)
    planned_d, _, _ = pc.min_distance({"Joint_01_1": L}, {"Gripper_Base_v1_1": G}, knife_pose=ds.planned_knife_pose(G, T))
    # Measured on 2026-11-14: the planned knife and the archive's own knife differ by 7.2 nm at this pose, far inside a micrometre.
    assert np.isfinite(default_d) and abs(default_d - planned_d) < 1e-6


def test_a_zero_sigma_draw_is_the_zero_stem_and_the_search_accepts_it_first():
    # the zero-noise episodes (sigma 0): no generator is built, the draw is the zero stem, and the clean plan passes at attempt 0
    o = ds.draw_stem(1, 1, 0, 30, 0.0, 0.5, 0.025, 0.1)
    assert o.shape == (30, 2) and np.all(o == 0.0)
    clean = np.stack([np.linspace(0.0, 0.3, 30)] * 7, axis=1)  # 0.01 rad per tick on every joint: well under the 21 deg bound
    r = ds.search_stem(1, 1, 30, 0.0, 0.5, 0.025, 0.1, lambda offsets: (clean.copy(), np.zeros(30), np.zeros(30)), _constant(30.0))
    assert r.attempt == 0 and r.rejected == []


def test_the_design_limits_are_one_mm_point_oh_oh_five_rad_and_21_degrees():
    assert ds.IK_RESIDUAL_MM == 1.0 and ds.IK_RESIDUAL_RAD == 0.005 and ds.MOTION_BOUND_DEG == 21.0


def test_the_motion_bound_is_inclusive_at_21_degrees_and_fails_just_above():
    q = np.array([[0.0], [np.radians(21.0)], [np.radians(21.0)]])
    c = ds.check_stem_motion(q)
    assert c.ok and c.first_bad_tick is None and c.transitions == 2
    assert c.worst_deg == pytest.approx(21.0)
    over = np.array([[0.0], [np.radians(21.0) + 1e-6], [np.radians(21.0)]])
    o = ds.check_stem_motion(over)
    assert not o.ok and o.first_bad_tick == 0


def test_r1_and_r2_give_24_transitions_and_a_start_posture_adds_one():
    q = np.zeros((25, 7))
    assert ds.check_stem_motion(q).transitions == 24
    assert ds.check_stem_motion(q, q_start=np.zeros(7)).transitions == 25


def test_a_start_posture_jump_counts_when_given_and_one_command_alone_is_refused():
    q = np.array([[0.0]])
    with pytest.raises(ValueError):
        ds.check_stem_motion(q)
    c = ds.check_stem_motion(q, q_start=np.array([0.5]))  # 0.5 rad, 28.6 deg, into the first command
    assert not c.ok and c.first_bad_tick == 0 and c.worst_deg == pytest.approx(np.degrees(0.5))


def test_the_motion_check_refuses_a_bad_bound_a_bad_shape_and_a_bad_start():
    with pytest.raises(ValueError):
        ds.check_stem_motion(np.zeros((3, 7)), bound_deg=0.0)
    with pytest.raises(ValueError):
        ds.check_stem_motion(np.zeros(7))
    with pytest.raises(ValueError):
        ds.check_stem_motion(np.zeros((3, 7)), q_start=np.zeros(6))


def test_each_check_rejects_its_own_draw_and_the_refusal_counts_each(monkeypatch):
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((3, 2)))
    plans = iter([
        (np.zeros((3, 1)), np.array([0.0, 1.5, 0.0]), np.zeros(3)),  # criterion (ii): 1.5 mm at tick 1
        (np.array([[0.0], [np.radians(25.0)], [np.radians(25.0)]]), np.zeros(3), np.zeros(3)),  # criterion (i): 25 deg into tick 1
        (np.zeros((3, 1)), np.zeros(3), np.zeros(3)),  # the gap: 5 mm at every step
    ])
    gap_sizes = []

    def gap(q):
        gap_sizes.append(len(q))
        return np.full(len(q), 5.0)

    with pytest.raises(ds.DartInfeasible) as err:
        ds.search_stem(1, 1, 3, 0.01, 0.3, 0.025, 0.1, lambda o: next(plans), gap, max_attempts=3)
    msg = str(err.value)
    assert "IK residual rejected 1 draws" in msg
    assert "the command motion 1 (above 21.0 deg per tick)" in msg
    assert "the gap 1 (below 10 mm)" in msg
    assert gap_sizes == [36]  # only the third draw reached the gap check: 3 ticks of 12 steps


def test_the_search_records_every_failed_check_per_draw_and_keeps_the_accepted_stems_numbers(monkeypatch):
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((3, 2)))
    plans = iter([
        (np.zeros((3, 1)), np.array([0.0, 1.5, 0.0]), np.zeros(3)),
        (np.array([[0.0], [np.radians(25.0)], [np.radians(25.0)]]), np.zeros(3), np.zeros(3)),
        (np.full((3, 1), 0.9), np.zeros(3), np.zeros(3)),
        (np.full((3, 1), 0.1), np.array([0.2, 0.4, 0.1]), np.zeros(3)),
    ])

    def gap(q):
        return np.where(np.isclose(q[:, 0], 0.9), 5.0, 30.0)

    r = ds.search_stem(1, 1, 3, 0.01, 0.3, 0.025, 0.1, lambda o: next(plans), gap, max_attempts=4)
    assert r.attempt == 3
    assert _pairs(r.rejected) == [(0, "ik_residual", 1), (1, "motion", 0), (2, "gap", 0)]
    assert r.motion.ok and r.motion.worst_deg == pytest.approx(0.0) and r.motion.transitions == 2
    assert r.ik_residual["max_mm"] == pytest.approx(0.4) and r.ik_residual["max_mm_tick"] == 1


def test_the_bound_argument_changes_the_motion_verdict(monkeypatch):
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((3, 2)))
    jump = np.array([[0.0], [np.radians(22.0)], [np.radians(22.0)]])
    with pytest.raises(ds.DartInfeasible):
        ds.search_stem(1, 1, 3, 0.01, 0.3, 0.025, 0.1, lambda o: (jump, np.zeros(3), np.zeros(3)), _constant(30.0), max_attempts=2)
    r = ds.search_stem(1, 1, 3, 0.01, 0.3, 0.025, 0.1, lambda o: (jump, np.zeros(3), np.zeros(3)), _constant(30.0), bound_deg=25.0)
    assert r.attempt == 0 and r.rejected == [] and r.motion.bound_deg == 25.0


def test_the_ik_limits_can_be_passed_in(monkeypatch):
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((2, 2)))
    plan = _plan(lambda o: np.zeros((2, 1)), 2, res_mm=1.5)
    with pytest.raises(ds.DartInfeasible):
        ds.search_stem(1, 1, 2, 0.01, 0.3, 0.025, 0.1, plan, _constant(30.0), max_attempts=1)
    r = ds.search_stem(1, 1, 2, 0.01, 0.3, 0.025, 0.1, plan, _constant(30.0), ik_limit_mm=2.0)
    assert r.attempt == 0 and r.rejected == []


def test_the_same_seed_gives_the_same_accepted_stem_and_the_same_rejections():
    def plan(offsets):
        q = 2.0 * offsets[:, :1] + 0.01 * np.arange(len(offsets))[:, None]
        return q, np.zeros(len(offsets)), np.zeros(len(offsets))

    def gap(q):  # a joint beyond 0.03 rad drops the gap to 5 mm, so some draws are refused at the gap and the records are compared
        return np.where(np.abs(q[:, 0]) > 0.03, 5.0, 30.0)

    a = ds.search_stem(7, 0, 6, 0.01, 0.5, 0.025, 0.1, plan, gap)
    b = ds.search_stem(7, 0, 6, 0.01, 0.5, 0.025, 0.1, plan, gap)
    assert a.attempt == b.attempt and a.rejected == b.rejected and np.array_equal(a.offsets, b.offsets)
    assert len(a.rejected) >= 1  # the rejections were exercised, not only the accepted draw


def _counting(fn):
    """fn with a call counter: calls[] gets one entry per call, for the attempt counts."""
    calls = []

    def wrapped(*args, **kwargs):
        calls.append(1)
        return fn(*args, **kwargs)

    return wrapped, calls


def test_a_zero_noise_search_makes_one_attempt_and_names_the_check_that_fails_its_clean_plan(monkeypatch):
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((3, 2)))
    cases = [
        ("clean_plan_ik_residual", _plan(lambda o: np.zeros((3, 1)), 3, res_mm=6.0), _constant(30.0)),
        ("clean_plan_motion", _plan(lambda o: np.array([[0.0], [np.radians(25.0)], [np.radians(25.0)]])), _constant(30.0)),
        ("clean_plan_gap", _plan(lambda o: np.zeros((3, 1))), _constant(5.0)),
    ]
    for expected, plan_fn, gap in cases:
        plan, plan_calls = _counting(plan_fn)
        with pytest.raises(ds.DartInfeasible) as err:
            ds.search_stem(1, 1, 3, 0.0, 0.5, 0.025, 0.1, plan, gap, max_attempts=50)
        assert err.value.reason == expected, expected
        assert len(plan_calls) == 1, expected  # the zero stem is the one draw, whatever max_attempts says
        assert "dart_infeasible" not in str(err.value)
        if expected == "clean_plan_gap":
            assert "below 10 mm" in str(err.value)  # the threshold is written as its value, 10 mm


def test_a_noisy_search_that_finds_no_stem_is_dart_infeasible_after_every_draw(monkeypatch):
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((3, 2)))
    plan, plan_calls = _counting(_plan(lambda o: np.zeros((3, 1))))
    with pytest.raises(ds.DartInfeasible) as err:
        ds.search_stem(1, 1, 3, 0.01, 0.3, 0.025, 0.1, plan, _constant(5.0), max_attempts=5)
    assert err.value.reason == "dart_infeasible" and len(plan_calls) == 5


def test_no_attempt_at_all_is_refused():
    with pytest.raises(ValueError):
        ds.search_stem(1, 1, 3, 0.01, 0.3, 0.025, 0.1, lambda o: None, _constant(30.0), max_attempts=0)


# ----------------------------------------------------------------- the value of each refusal (design 4; the code lead's request)
def test_a_gap_refusal_records_its_step_tick_gap_and_the_ten_mm_limit(monkeypatch):
    # three ticks, 36 steps: the gap is 7.5 mm at step 14 (tick 1); the stem passes on its second draw
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((3, 2)))
    gaps = iter([np.where(np.arange(36) == 14, 7.5, 30.0), np.full(36, 30.0)])
    r = ds.search_stem(1, 1, 3, 0.01, 0.3, 0.025, 0.1, _plan(lambda o: np.zeros((3, 1))), lambda q: next(gaps), max_attempts=2)
    assert r.attempt == 1
    assert r.rejected == [{"attempt": 0, "reason": "gap", "index": 14, "tick": 1, "value": 7.5, "unit": "mm", "limit": 10.0}]


def test_a_motion_refusal_records_its_transition_tick_change_and_the_21_degree_bound(monkeypatch):
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((3, 2)))
    jump = np.array([[0.0], [0.0], [np.radians(25.0)]])  # the change between ticks 1 and 2 (transition 1)
    plans = iter([(jump, np.zeros(3), np.zeros(3)), (np.zeros((3, 1)), np.zeros(3), np.zeros(3))])
    r = ds.search_stem(1, 1, 3, 0.01, 0.3, 0.025, 0.1, lambda o: next(plans), _constant(30.0), max_attempts=2)
    rec = r.rejected[0]
    assert (rec["reason"], rec["index"], rec["tick"], rec["unit"]) == ("motion", 1, 2, "deg per tick")
    assert rec["value"] == pytest.approx(25.0) and rec["limit"] == pytest.approx(21.0)


def test_an_ik_refusal_records_the_worst_residuals_their_tick_and_both_limits(monkeypatch):
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((3, 2)))
    bad = (np.zeros((3, 1)), np.array([0.0, 1.5, 0.2]), np.array([0.0, 0.0, 0.006]))  # 1.5 mm at tick 1, 0.006 rad at tick 2
    plans = iter([bad, (np.zeros((3, 1)), np.zeros(3), np.zeros(3))])
    r = ds.search_stem(1, 1, 3, 0.01, 0.3, 0.025, 0.1, lambda o: next(plans), _constant(30.0), max_attempts=2)
    rec = r.rejected[0]
    assert (rec["reason"], rec["index"], rec["tick"], rec["unit"]) == ("ik_residual", 1, 1, "mm, rad")
    assert rec["value"] == {"mm": pytest.approx(1.5), "rad": pytest.approx(0.006)}
    assert rec["limit"] == {"mm": 1.0, "rad": 0.005}


def test_the_zero_noise_refusal_names_the_failing_check_with_its_value(monkeypatch):
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((3, 2)))
    with pytest.raises(ds.DartInfeasible, match=r"clean_plan_gap: .* a gap of 5 mm, below 10 mm"):
        ds.search_stem(1, 1, 3, 0.0, 0.5, 0.025, 0.1, _plan(lambda o: np.zeros((3, 1))), _constant(5.0))
