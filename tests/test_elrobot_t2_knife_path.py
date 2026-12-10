# SPDX-License-Identifier: Apache-2.0
"""The T2 knife path (scripts/elrobot/twoarm/t2_knife_path.py) on the pinned kitchen dump of this batch.

The dump's right arm at corner 0 gives the poses (h60, h30, h0, h30_up, h60_up). The checks: the T1 legs of the dump (R3b, R4a) come back
from the module; the 'both' knife rows equal plan_both.json's knife rows; the 0.075 m/s run changes only R3b's tick count; the R3b motion is
one straight line with even ticks; the knife link poses agree with the edge. The real-data tests skip when the pinned files are absent.
"""

import hashlib, os
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_knife_path as K  # noqa: E402

DUMP = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout_kitchen/stage2_board80_y0102_20261115/y0102_D020_psi180_lat30_lean20_d22/dump.json'
))
DUMP_SHA256 = "8ecb724d6fa144946883ee101a60858d1f7a66393df121c5f8aca30da8d120be"
META = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout_kitchen/stage2_cart_20261114/y0172_D020_psi180_lean20_d22_lat24/checks/plans/plan_variants_meta.json'
))
KNIFE_NAMES = ("R1side", "R2a", "R2b", "R2c", "R3", "R3b", "R4a", "R4b", "R4c", "R4d", "L5")

needs_dump = pytest.mark.skipif(not DUMP.exists(), reason="the pinned kitchen dump is not on this machine")
needs_plan = pytest.mark.skipif(not K.KNIFE_FRAME or not Path(K.KNIFE_FRAME).exists() or not DUMP.exists(),
                                reason="the pinned knife frame or dump is not on this machine")


def _load_dump_corner0():
    import t2_layout as L
    if not DUMP.exists():
        pytest.skip("the dump is not here")
    if hashlib.sha256(DUMP.read_bytes()).hexdigest() != DUMP_SHA256:
        pytest.fail("the dump's sha256 is not the pinned one")
    corner = json.loads(DUMP.read_text())[0]
    top = corner["variants"]["top"]
    rows = np.asarray(top["rows"], dtype=float)
    names = list(top["names"])
    return rows, names, L


@pytest.fixture(scope="module")
def world():
    import elrobot_kin as ek
    rows, names, L = _load_dump_corner0()
    idx = {}
    for i, n in enumerate(names):
        idx.setdefault(n, []).append(i)
    poses = dict(h60=rows[idx["R1"][-1]][8:15], h30=rows[idx["R2"][-1]][8:15], h0=rows[idx["R3b"][-1]][8:15],
                 h30_up=rows[idx["R4"][9]][8:15], h60_up=rows[idx["R4"][-1]][8:15])
    left_first, left_last = rows[idx["R1"][0]][:8], rows[idx["R1"][-1]][:8]
    return dict(robot=ek.Robot(), T=K.load_t_knife(), poses=poses, rows=rows, names=names, idx=idx, left=left_first,
                left_last=left_last, L=L)


# ---- pure checks (no robot, no pinned files)

def test_the_cut_ticks_are_the_ceiling_of_the_distance_over_the_speed():
    assert K.cut_ticks(0.030) == 10  # 30 mm at 30 mm/s: the T1 R3b
    assert K.cut_ticks(0.075) == 4  # 30 mm at 0.075 m/s: 7.5 mm a tick
    assert K.cut_ticks(0.070) == 5  # 30 / 7 = 4.29 rounds up, not down
    assert K.cut_ticks(0.100) == 3  # an exact quotient is not pushed up


def test_the_tick_guard_keeps_an_exact_quotient_from_rounding_up():
    import math
    # 0.029 m at 0.145 m/s is exactly 2 ticks, but the float quotient is 2.0000000000000004: plain ceil would give 3
    assert math.ceil(0.029 / (0.145 * K.DT_S)) == 3
    assert K.cut_ticks(0.145, 0.029) == 2


def test_a_non_positive_cut_speed_stops_the_path():
    for v in (0.0, -0.03):
        with pytest.raises(K.KnifePathError):
            K.cut_ticks(v)


def test_a_knife_frame_with_another_sha256_stops_the_run(tmp_path):
    f = tmp_path / "knife_frame.json"
    f.write_text("{}")
    with pytest.raises(K.KnifePathError):
        K.load_t_knife(path=str(f), sha256="0" * 64)


def test_the_kitchen_constants_are_the_plan_meta_of_the_pinned_run():
    if not META.exists():
        pytest.skip("the plan meta is not on this machine")
    raw = META.read_bytes()
    assert hashlib.sha256(raw).hexdigest().startswith("fed8410f5e11")
    meta = json.loads(raw)["meta"]
    assert meta["delta_mm"] == pytest.approx(1000 * K.DELTA_M) and meta["low_mm"] == pytest.approx(1000 * K.LOW_M)
    assert meta["speed_mm_per_tick"] == pytest.approx(K.SIDE_MM_PER_TICK)


def test_the_steps_per_tick_are_the_record_s_knife_steps():
    try:
        import tofu_record
    except Exception as err:  # the record module needs its own deps in some envs
        pytest.skip(f"tofu_record does not import here: {err}")
    assert K.STEPS_PER_TICK == tofu_record.KNIFE_STEPS_PER_TICK


# ---- the pinned dump and plan (robot needed)

@needs_plan
def test_the_knife_frame_is_the_pinned_file(world):
    assert world["T"].shape == (4, 4)


@needs_dump
def test_the_left_arm_holds_through_r1_in_the_pinned_dump(world):
    assert np.array_equal(world["left"], world["left_last"])


@needs_dump
def test_the_cut_leg_at_30_mm_per_s_is_the_t1_r3b_motion_of_the_dump(world):
    r3b = world["rows"][world["idx"]["R3b"]][:, 8:15]
    cut = K.cut_leg(world["robot"], world["poses"]["h30"], world["poses"]["h0"], world["T"], K.V_CUT_DEFAULT_M_S)
    assert cut.shape == (10, 7)
    assert np.allclose(cut, r3b[:10], atol=1e-9, rtol=0.0), float(np.max(np.abs(cut - r3b[:10])))


@needs_dump
def test_the_both_way_knife_rows_reproduce_plan_both_for_corner_0(world):
    L = world["L"]
    plan = json.loads(Path(L.PLAN_BOTH).read_text())[0]["variants"]
    segs = K.knife_segments(world["robot"], world["T"], world["poses"], world["left"][:7], world["left"][7])
    rows, names = K.right_sequence(segs)
    for variant in ("top", "bound"):
        v = plan[variant]
        mask = [s in KNIFE_NAMES for s in v["sub"]]
        assert [s for s, m in zip(v["sub"], mask) if m] == names
        got = np.asarray(v["rows"], dtype=float)[np.asarray(mask), 8:15]
        assert np.allclose(got, rows, atol=1e-9, rtol=0.0), (variant, float(np.max(np.abs(got - rows))))


@needs_dump
def test_the_second_run_changes_only_the_r3b_tick_count(world):
    args = (world["robot"], world["T"], world["poses"], world["left"][:7], world["left"][7])
    default = K.knife_segments(*args, v_cut_m_s=K.V_CUT_DEFAULT_M_S)
    second = K.knife_segments(*args, v_cut_m_s=K.V_CUT_SECOND_RUN_M_S)
    assert [n for n, _ in default] == [n for n, _ in second]
    for (name, a), (_, b) in zip(default, second):
        if name != "R3b":
            assert np.array_equal(a, b), name
    r3b_d, r3b_s = dict(default)["R3b"], dict(second)["R3b"]
    assert len(r3b_d) == 10 + K.R3B_HOLD_TICKS and len(r3b_s) == 4 + K.R3B_HOLD_TICKS
    assert np.array_equal(r3b_s[3], world["poses"]["h0"]) and np.array_equal(r3b_d[9], world["poses"]["h0"])  # the same end pose
    assert np.array_equal(dict(second)["R3"][-1], world["poses"]["h30"])  # the same start pose
    assert np.array_equal(r3b_s[4:], np.repeat(world["poses"]["h0"][None, :], K.R3B_HOLD_TICKS, axis=0))


@needs_dump
def test_the_cut_motion_is_one_straight_line_with_even_ticks(world):
    robot, T, poses = world["robot"], world["T"], world["poses"]
    start = K._edge(robot, poses["h30"], T)[0]
    end = K._edge(robot, poses["h0"], T)[0]
    span_mm = 1000 * float(np.linalg.norm(end - start))
    assert span_mm == pytest.approx(29.948, abs=0.01), span_mm  # the pinned layout's measured span (not the nominal 30 mm)
    assert K.cut_span_m(robot, poses["h30"], poses["h0"], T) == pytest.approx(span_mm / 1000, abs=1e-12)
    axis = (end - start) / np.linalg.norm(end - start)
    for v in (K.V_CUT_DEFAULT_M_S, K.V_CUT_SECOND_RUN_M_S):
        motion = K.cut_leg(robot, poses["h30"], poses["h0"], T, v)
        edges = np.array([K._edge(robot, q, T)[0] for q in motion])
        pts = np.vstack([start, edges])
        off = pts - start
        dist_line = np.linalg.norm(off - np.outer(off @ axis, axis), axis=1) * 1000
        assert float(np.max(dist_line[1:])) < 0.12, (v, float(np.max(dist_line[1:])))
        steps = np.linalg.norm(np.diff(pts, axis=0), axis=1) * 1000
        want = span_mm / len(motion)
        assert np.allclose(steps, want, atol=0.2), (v, steps)


@needs_dump
def test_the_measured_span_gives_the_same_tick_counts_as_the_nominal_30_mm(world):
    robot, T, poses = world["robot"], world["T"], world["poses"]
    span = K.cut_span_m(robot, poses["h30"], poses["h0"], T)
    assert K.cut_ticks(K.V_CUT_DEFAULT_M_S, span) == K.cut_ticks(K.V_CUT_DEFAULT_M_S) == 10
    assert K.cut_ticks(K.V_CUT_SECOND_RUN_M_S, span) == K.cut_ticks(K.V_CUT_SECOND_RUN_M_S) == 4


@needs_dump
def test_the_knife_link_poses_agree_with_the_edge_and_the_steps(world):
    robot, T, poses = world["robot"], world["T"], world["poses"]
    segs = K.knife_segments(robot, T, poses, world["left"][:7], world["left"][7])
    rows, _ = K.right_sequence(segs)
    rows = rows[:20]
    out = K.knife_link_poses(robot, T, rows)
    assert out["tick"].shape == (20, 4, 4) and out["step"].shape == (20, K.STEPS_PER_TICK, 4, 4)
    edge_in_knife = np.array([K.ik.KNIFE_EDGE_X, 0.0, 0.0, 1.0])
    for t in range(20):
        p_world = (out["tick"][t] @ edge_in_knife)[:3]
        assert np.allclose(p_world, K._edge(robot, rows[t], T)[0], atol=1e-9), t
    assert np.allclose(out["step"][:, -1], out["tick"], atol=1e-9)
    R = out["tick"][:, :3, :3]
    assert np.allclose(R @ np.transpose(R, (0, 2, 1)), np.eye(3), atol=1e-9)


# ---- the record's step numbers (pure)

def test_a_phase_s_physics_steps_are_counted_from_one_and_include_both_ends():
    names = ["S0"] * 3 + ["R3"] * 3 + ["R3b"] * 7 + ["L5"] * 2  # R3b is ticks 6..12
    assert K.phase_steps(names, "R3b") == (6 * 12 + 1, 13 * 12) == (73, 156)  # the record's physics_step (1-based, inclusive)
    assert K.phase_steps(names, "S0", steps_per_tick=10) == (1, 30)


def test_a_missing_or_split_phase_stops_the_step_count():
    with pytest.raises(K.KnifePathError):
        K.phase_steps(["S0", "R3"], "R3b")
    with pytest.raises(K.KnifePathError):
        K.phase_steps(["R3b", "R3", "R3b"], "R3b")


@needs_dump
def test_the_knife_gripper_pose_does_not_depend_on_the_gear(world):
    import arm_poses
    import arm_ik as ik
    q = world["poses"]["h30"]
    base = np.array([0.10, 0.0, 0.0])
    a = arm_poses.arm_link_poses(world["robot"], q, 0.0, base)[ik.GRIPPER_LINK]
    b = arm_poses.arm_link_poses(world["robot"], q, K.GC, base)[ik.GRIPPER_LINK]
    assert np.allclose(a, b, atol=1e-12, rtol=0.0)  # the gear moves the jaws only


# ---- the begin_cut flag on the plan (pure on names; the 97 corners of plan_both)

def test_begin_cut_is_true_once_at_the_first_r3b_step_and_false_elsewhere():
    names = ["S0"] * 3 + ["R3"] * 3 + ["R3b"] * 7 + ["L5"] * 2
    flags = K.begin_cut_flags(names)
    assert len(flags) == len(names) * 12
    assert all(type(f) is bool for f in flags)  # never None: None would leave the start to the auto rule
    assert [i + 1 for i, f in enumerate(flags) if f] == [73]


@needs_dump
def test_the_plan_replay_begins_the_cut_once_on_every_corner_at_the_first_r3b_step():
    L = _load_plan_names()
    for corner, names in enumerate(L):
        flags = K.begin_cut_flags(names)
        assert all(type(f) is bool for f in flags), corner
        starts = [i + 1 for i, f in enumerate(flags) if f]
        assert starts == [K.phase_steps(names, "R3b")[0]] == [1105], (corner, starts)
        assert K.phase_steps(names, "R3b")[1] == 1260, corner


def _load_plan_names():
    import t2_layout as L
    if not Path(L.PLAN_BOTH).exists():
        pytest.skip("plan_both is not here")
    plan = json.loads(Path(L.PLAN_BOTH).read_text())
    return [c["variants"]["top"]["names"] for c in plan]


# ---- the run's own flags: tick by tick, from the names actually run (the press's tick count is the run's, not the plan's)

def _plan_names():
    import t2_layout as L
    if not Path(L.PLAN_BOTH).exists():
        pytest.skip("plan_both is not here")
    return [c["variants"]["top"]["names"] for c in json.loads(Path(L.PLAN_BOTH).read_text())]


def _press_run(names, extra):
    """The plan's names with ``extra`` more P2b ticks before P4 (negative: that many fewer), the press taking the run's own tick count."""
    i = names.index("P4")
    if extra >= 0:
        return names[:i] + ["P2b"] * extra + names[i:]
    p2b = [k for k, n in enumerate(names[:i]) if n == "P2b"]
    drop = set(p2b[-(-extra):])
    return [n for k, n in enumerate(names) if k not in drop]


@needs_plan
def test_the_tick_by_tick_flags_equal_begin_cut_flags_on_every_corner_of_the_plan():
    for corner, names in enumerate(_plan_names()):
        assert K.flags_for_run(names) == K.begin_cut_flags(names), corner


@needs_plan
def test_a_press_seven_ticks_longer_begins_the_cut_once_at_its_own_first_r3b_step():
    names = _press_run(_plan_names()[0], 7)
    flags = K.flags_for_run(names)
    assert sum(flags) == 1 and all(type(f) is bool for f in flags)
    first = K.r3b_first_step(names)
    assert K.commanded_begin_step(flags) == first == K.phase_steps(names, "R3b")[0]
    assert flags.index(True) + 1 == first


@needs_plan
def test_a_press_three_ticks_shorter_begins_the_cut_once_at_its_own_first_r3b_step():
    names = _press_run(_plan_names()[0], -3)
    flags = K.flags_for_run(names)
    assert sum(flags) == 1 and K.commanded_begin_step(flags) == K.r3b_first_step(names) == K.phase_steps(names, "R3b")[0]


def test_a_run_that_stops_before_r3b_never_begins_the_cut():
    names = ["S0"] * 3 + ["P1"] * 15 + ["P2a"] * 10 + ["P2s"] * 3 + ["P2b"] * 50  # the contact never comes
    flags = K.flags_for_run(names)
    assert not any(flags) and all(type(f) is bool for f in flags)
    assert K.commanded_begin_step(flags) is None and K.r3b_first_step(names) is None


def test_once_r3b_has_begun_no_later_tick_gets_a_true_flag():
    assert K.tick_flags(["R3b"], "R3b") == [False] * 12
    assert K.tick_flags(["R3b", "R3b"], "R3b") == [False] * 12
    assert K.tick_flags([], "S0") == [False] * 12
    assert K.tick_flags([], "R3b") == [True] + [False] * 11


# ---- the R3b cut window: the descent's steps, not the phase's (the record's r3b.first_step / last_step)

def _r3b_run(before, r3b_ticks):
    """A run of ``before`` ticks that are not R3b, then ``r3b_ticks`` R3b ticks: R3b starts at tick ``before`` (step 12 x before + 1)."""
    return ["P"] * before + ["R3b"] * r3b_ticks


def test_the_cut_window_at_30_mm_per_s_is_the_120_descent_steps_from_the_first_r3b_step():
    # 10 descent ticks and the 3 hold ticks: the window is the descent (120 steps), not the phase (156)
    w = K.r3b_cut_window(_r3b_run(92, 13), 0.030)
    assert (w.first, w.last, w.complete) == (1105, 1224, True)
    assert w.last - w.first + 1 == 12 * K.cut_ticks(0.030) == 120


def test_the_cut_window_at_75_mm_per_s_is_the_48_descent_steps_from_the_first_r3b_step():
    # 4 descent ticks of 7.5 mm and the 3 hold ticks
    w = K.r3b_cut_window(_r3b_run(92, 7), 0.075)
    assert (w.first, w.last, w.complete) == (1105, 1152, True)
    assert w.last - w.first + 1 == 48


def test_the_window_ends_before_the_phase_does():
    names = _r3b_run(92, 13)
    assert K.phase_steps(names, "R3b") == (1105, 1260)
    assert K.r3b_cut_window(names, 0.030).last == 1224 != K.phase_steps(names, "R3b")[1]


def test_a_press_seven_ticks_longer_moves_the_window_by_84_steps():
    w = K.r3b_cut_window(_r3b_run(99, 13), 0.030)
    assert (w.first, w.last, w.complete) == (1189, 1308, True)


def test_a_press_three_ticks_shorter_moves_the_window_by_minus_36_steps():
    w = K.r3b_cut_window(_r3b_run(89, 13), 0.030)
    assert (w.first, w.last, w.complete) == (1069, 1188, True)


def test_a_run_that_stops_inside_the_descent_is_cut_at_its_last_executed_tick():
    w = K.r3b_cut_window(_r3b_run(92, 4), 0.030)
    assert (w.first, w.last, w.complete) == (1105, 1152, False)  # 4 of the 10 descent ticks ran


def test_the_descent_is_complete_on_its_last_tick_and_not_one_tick_before():
    assert tuple(K.r3b_cut_window(_r3b_run(92, 10), 0.030)) == (1105, 1224, True)
    w = K.r3b_cut_window(_r3b_run(92, 9), 0.030)
    assert (w.last, w.complete) == (1212, False)  # 9 ticks: 1105 + 108 - 1


def test_a_run_that_stops_inside_the_hold_keeps_the_whole_descent_window():
    w = K.r3b_cut_window(_r3b_run(92, 12), 0.030)  # the descent's 10 ticks and 2 of the hold's 3
    assert (w.first, w.last, w.complete) == (1105, 1224, True)


def test_a_run_without_r3b_has_no_cut_window():
    assert K.r3b_cut_window(["P"] * 5, 0.030) is None


def test_the_window_depends_on_the_cut_speed():
    names = _r3b_run(92, 13)
    assert K.r3b_cut_window(names, 0.030).last != K.r3b_cut_window(names, 0.075).last  # 1224 against 1152


def test_a_non_positive_cut_speed_stops_the_window():
    with pytest.raises(K.KnifePathError):
        K.r3b_cut_window(_r3b_run(92, 13), 0.0)


def test_a_split_r3b_stops_the_window():
    with pytest.raises(K.KnifePathError):
        K.r3b_cut_window(["R3b", "R3", "R3b"], 0.030)


def test_the_window_begins_at_the_cut_flag_and_lies_inside_the_phase():
    names = _r3b_run(92, 13)
    w = K.r3b_cut_window(names, 0.030)
    flags = K.begin_cut_flags(names)
    assert flags.index(True) + 1 == w.first
    assert K.phase_steps(names, "R3b")[0] <= w.first <= w.last <= K.phase_steps(names, "R3b")[1]


@needs_plan
def test_every_corner_of_plan_both_has_its_cut_window_at_1105_to_1224():
    for corner, names in enumerate(_plan_names()):
        w = K.r3b_cut_window(names, 0.030)
        assert (w.first, w.last, w.complete) == (1105, 1224, True), corner


# ---- the R3b speed on the plan: 30 mm/s returns the plan; another speed rebuilds only R3b's leg

def _plan_for_speed():
    import elrobot_kin as ek
    import t2_layout as L
    if not Path(L.PLAN_BOTH).exists():
        pytest.skip("plan_both is not here")
    if not Path(K.KNIFE_FRAME).exists():
        pytest.skip("the pinned knife frame is not here")
    rows, names = L.load_plan_rows(64, "top")
    return rows, names, ek.Robot(), K.load_t_knife()


def test_at_30_mm_per_s_the_plan_comes_back_unchanged():
    rows, names, robot, T = _plan_for_speed()
    rows2, names2 = K.plan_rows_for_speed(rows, names, 0.030, robot=robot, T_knife=T)
    assert np.array_equal(rows2, rows) and names2 == names


def test_at_75_mm_per_s_only_r3b_changes_and_it_is_4_descent_and_3_hold_ticks():
    rows, names, robot, T = _plan_for_speed()
    rows2, names2 = K.plan_rows_for_speed(rows, names, 0.075, robot=robot, T_knife=T)
    first = names.index("R3b")
    last = len(names) - 1 - names[::-1].index("R3b")
    assert names2.count("R3b") == 7 and len(names2) == len(names) - 13 + 7 == 152
    assert names2[:first] == names[:first] and names2[first + 7:] == names[last + 1:]
    assert np.array_equal(rows2[:first], rows[:first]) and np.array_equal(rows2[first + 7:], rows[last + 1:])  # the other phases
    assert K.r3b_cut_window(names2, 0.075) == (1105, 1152, True)  # the cut's first step stays at 1105; 4 descent ticks


def test_the_new_r3b_block_keeps_the_plan_s_left_arm_and_gear_and_ends_on_h0():
    rows, names, robot, T = _plan_for_speed()
    rows2, names2 = K.plan_rows_for_speed(rows, names, 0.075, robot=robot, T_knife=T)
    first = names.index("R3b")
    block, old = rows2[first:first + 7], rows[first:first + 13]
    assert np.array_equal(block[:, 0:8], np.repeat(old[:1, 0:8], 7, axis=0))  # the left arm and its gear: the plan's
    assert np.array_equal(block[:, 15], np.full(7, old[0, 15]))  # the right gear: the plan's
    h0 = old[9, 8:15]
    assert np.allclose(block[3, 8:15], h0, rtol=0.0, atol=1e-6)  # the 4th descent tick is h0
    assert np.allclose(block[4:, 8:15], h0, rtol=0.0, atol=1e-12)  # the hold at h0


def test_a_plan_without_r3b_or_with_a_bad_speed_is_refused():
    rows, names, robot, T = _plan_for_speed()
    with pytest.raises(K.KnifePathError):
        K.plan_rows_for_speed(rows, [n if n != "R3b" else "R3" for n in names], 0.075, robot=robot, T_knife=T)
    with pytest.raises(K.KnifePathError):
        K.plan_rows_for_speed(rows, names, 0.0, robot=robot, T_knife=T)
