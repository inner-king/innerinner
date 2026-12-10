# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the decided DART stems (scripts/elrobot/twoarm/dart_plan.py; C4b, design section 4; C14c-1, design 5.20): the right arm's R1
and R2 segment and the base weights; a segment whose stems cannot pass is refused; the right arm's gap function sets its own left arm, and
reads the exact gap whatever another caller set last; and, when the layout, the knife mount and the Monte-Carlo's stored stems are on this
machine, the stem decided for the right arm at each end slice keeps the Monte-Carlo's IK and motion decisions."""

import json, os
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import dart_plan as dp  # noqa: E402
import dart_stream as ds  # noqa: E402
import elrobot_kin as K  # noqa: E402
import knife_mount as km  # noqa: E402
import plan_gap as pg  # noqa: E402
import tofu_dart  # noqa: E402
import tofu_layout  # noqa: E402
from exact_clearance import ExactClearance  # noqa: E402

LAYOUT_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/layout_tofu.json'))
KNIFE_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json'))
MC_DIR = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/dart_check/v3'))  # the Monte-Carlo's stored stems (research 3's dart_check, v3)
HULLS = TWOARM / "collider_hulls.npz"
SIGMA_M, TAU_S, CLIP_M, DT_S = 0.010, 0.5, 0.025, 0.1
GEAR_CLOSED = dp.GEAR_CLOSED


def test_the_right_segment_is_r1_then_r2_and_the_weights_are_the_base_curve():
    q_h60 = np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7])
    q_h30 = np.array([0.2, -0.1, 0.0, 0.5, -0.4, 0.3, 0.9])
    seg, w = dp.right_segment(q_h60, q_h30)
    assert seg.shape == (25, 7) and w.shape == (25,)
    assert np.allclose(seg[0], q_h60 / 15) and np.allclose(seg[14], q_h60) and np.allclose(seg[24], q_h30)
    assert np.all(w[:15] == 1.0)
    assert np.allclose(w[15:], [1.0 - tofu_dart.min_jerk((j + 1) / 10) for j in range(10)])
    assert w[24] == pytest.approx(0.0)  # the R2 weight runs down to zero at h30


def test_a_segment_whose_stems_can_never_pass_is_refused():
    robot = K.Robot()
    seg = dp.lerp(dp.ZERO, np.array([0.0, 0.2, 0.0, 0.4, 0.0, 0.2, 0.0]), 15)
    seg = np.vstack([seg, dp.lerp(seg[-1], seg[-1] + 0.01, 10)])
    w = dp.base_weights()
    never_gap = lambda q_steps: np.full(len(q_steps), 99.0)  # noqa: E731  (the gap is never the cause: the motion bound is)
    with pytest.raises(ds.DartInfeasible):
        dp.decide_arm_stem(1, "left", seg, w, robot, None, never_gap, sigma_m=SIGMA_M, tau_s=TAU_S, clip_m=CLIP_M, dt_s=DT_S,
                           max_attempts=2, bound_deg=1e-9)


# The Monte-Carlo's base stems at the two end slices, 22 and 30 mm. Their poses are the layout's and did not change in the rebase (0.000000 deg),
# so the stored stems are this runner's reference. The 26 mm file is not used: it was drawn at the 26 mm poses of the earlier layout, and the
# layout's 26 mm poses are now the interpolation of the ends (the code lead's rule, 2026-11-14), so it is not this runner's input.
@pytest.mark.slow
@pytest.mark.skipif(not (LAYOUT_FILE.exists() and KNIFE_FILE.exists() and HULLS.exists()),
                    reason="the layout, the knife mount or the collider hulls are not on this machine")
@pytest.mark.parametrize("slice_mm", [22, 30])
def test_the_stem_decided_for_the_right_arm_at_an_end_slice_keeps_the_monte_carlo_ik_and_motion_decisions(slice_mm):
    path = MC_DIR / f"right_t{slice_mm}_tau0.5_base.npz"
    if not path.exists():
        pytest.skip(f"{path} is not on this machine")
    lay, _ = tofu_layout.load_layout(LAYOUT_FILE)
    poses = {step: q for step, t, q in tofu_layout.right_pose_list(lay) if t == slice_mm}
    q_press, _ = tofu_layout.left_press_q(lay)
    T_knife = km.load_knife_mount(str(KNIFE_FILE))["T"]
    robot = K.Robot()
    clearance = ExactClearance(str(HULLS), T_G_knife=T_knife)
    gap = dp.gap_functions(clearance, robot, "right", q_press, T_knife)
    seg, w = dp.right_segment(poses["h60"], poses["h30"])
    d = np.load(path)
    # the stored segment must be this layout's: a changed end-slice pose fails here; it is neither skipped nor passed over
    assert np.allclose(d["seg"], seg, atol=1e-9, rtol=0.0), (
        f"the layout's {slice_mm} mm poses no longer match the Monte-Carlo's stored segment")
    result = dp.decide_arm_stem(1, "right", seg, w, robot, T_knife, gap, sigma_m=SIGMA_M, tau_s=TAU_S, clip_m=CLIP_M, dt_s=DT_S)
    # The Monte-Carlo's gap was the old sample check, so only its IK and motion decisions carry over. Every draw before the accepted one
    # failed the IK or the motion check, or passed both and failed the exact gap; the accepted draw's joints are the stored ones.
    ik_ok = np.asarray(d["ik1"], dtype=bool)
    motion_ok = d["dq_stem"].max(axis=(1, 2)) <= ds.MOTION_BOUND_DEG
    expected_non_gap = []
    for k in range(result.attempt + 1):
        if not ik_ok[k]:
            expected_non_gap.append((k, "ik_residual"))
        if not motion_ok[k]:
            expected_non_gap.append((k, "motion"))
    assert [(d["attempt"], d["reason"]) for d in result.rejected if d["reason"] != "gap"] == expected_non_gap
    assert [d["attempt"] for d in result.rejected if d["reason"] == "gap"] == [k for k in range(result.attempt) if ik_ok[k] and motion_ok[k]]
    assert np.allclose(result.q_ticks, d["q_cmd"][result.attempt], atol=1e-9)
    record = dp.stem_record(result, "right", 1, SIGMA_M, TAU_S, CLIP_M, DT_S)
    assert record["attempt"] == result.attempt and record["arm"] == "right"
    json.dumps(record)  # every field is plain JSON


def test_the_stem_record_keeps_each_refusal_as_the_same_plain_json_record(monkeypatch):
    # one draw refused at the gap (7.5 mm at step 14) and an accepted draw: the json holds the stem's records, unchanged by a round trip
    monkeypatch.setattr(ds, "draw_stem", lambda *a, **k: np.zeros((3, 2)))
    gaps = iter([np.where(np.arange(36) == 14, 7.5, 30.0), np.full(36, 30.0)])
    result = ds.search_stem(1, 1, 3, 0.01, 0.3, 0.025, 0.1, lambda o: (np.zeros((3, 1)), np.zeros(3), np.zeros(3)), lambda q: next(gaps),
                            max_attempts=2)
    record = dp.stem_record(result, "right", 1, 0.01, 0.3, 0.025, 0.1)
    expected = [{"attempt": 0, "reason": "gap", "index": 14, "tick": 1, "value": 7.5, "unit": "mm", "limit": 10.0}]
    assert record["rejected"] == expected
    assert json.loads(json.dumps(record))["rejected"] == expected


def _right_steps():
    q_static = np.array([0.4, -0.3, 0.2, 0.1, -0.2, 0.5, 0.3])  # the left arm, held while the right arm's stem is decided
    q_steps = np.array([[0.0] * 7, [0.2, 0.1, -0.3, 0.2, 0.4, -0.1, 0.1]])  # two right-arm steps
    return q_static, q_steps


@pytest.mark.skipif(not (KNIFE_FILE.exists() and HULLS.exists()), reason="the knife mount or the collider hulls are not on this machine")
def test_a_right_gap_function_still_reads_its_own_left_arm_after_another_caller_has_set_the_clearance():
    # the code lead's review (C4b): check_plan sets the same clearance object with the left arm of its plan. The right arm's gap function
    # must set its own left arm again before it reads, and its values must match a freshly made gap function's.
    robot = K.Robot()
    T_knife = km.load_knife_mount(str(KNIFE_FILE))["T"]
    clearance = ExactClearance(str(HULLS), T_G_knife=T_knife)
    q_static, q_steps = _right_steps()
    gap = dp.gap_functions(clearance, robot, "right", q_static, T_knife)
    before = gap(q_steps)
    other_left = [0.9, -0.6, 0.5, 0.3, -0.4, 0.8, -0.2]  # a plan whose left arm is far from q_static
    plan = np.array([[*other_left, GEAR_CLOSED, *q_steps[k], GEAR_CLOSED] for k in range(2)])
    pg.check_plan(robot, clearance, T_knife, plan, ["A", "B"], with_motion=False)
    after = gap(q_steps)
    fresh = dp.gap_functions(ExactClearance(str(HULLS), T_G_knife=T_knife), robot, "right", q_static, T_knife)
    assert np.allclose(after, before, atol=1e-9, rtol=0.0), (after, before)
    assert np.allclose(after, fresh(q_steps), atol=1e-9, rtol=0.0)


@pytest.mark.skipif(not (KNIFE_FILE.exists() and HULLS.exists()), reason="the knife mount or the collider hulls are not on this machine")
def test_the_right_gap_function_sets_its_left_arm_once_and_again_only_after_another_caller_has_set_it(monkeypatch):
    robot = K.Robot()
    T_knife = km.load_knife_mount(str(KNIFE_FILE))["T"]
    clearance = ExactClearance(str(HULLS), T_G_knife=T_knife)
    q_static, q_steps = _right_steps()
    calls = []
    original_set_left = ExactClearance.set_left

    def counted(self, left_poses):
        calls.append(1)
        original_set_left(self, left_poses)

    monkeypatch.setattr(ExactClearance, "set_left", counted)
    gap = dp.gap_functions(clearance, robot, "right", q_static, T_knife)
    gap(q_steps)
    gap(q_steps)
    assert len(calls) == 1  # set once: the second call finds its own entry still in place
    other_row = np.concatenate([[0.9, -0.6, 0.5, 0.3, -0.4, 0.8, -0.2], [GEAR_CLOSED], np.zeros(7), [GEAR_CLOSED]])
    PL, _, _ = pg.arm_poses_and_knife(robot, other_row, T_knife)
    clearance.set_left(PL)  # another caller replaces the entry
    assert len(calls) == 2
    gap(q_steps)
    assert len(calls) == 3  # so this call sets its own left arm again
