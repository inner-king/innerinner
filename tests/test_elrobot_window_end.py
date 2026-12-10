# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the visual window's end event (scripts/elrobot/twoarm/tofu_record.py, coder 2, 2026-11-14; OUTCOME spec 2, 4 and 6 test 10).
A second accepted cut ends the visual window before its first step: the kind is judged on the steps before it, and the steps from it on are
not reached, not unchecked. The chain runs a sequence of tofu states (the box, one cut, two cuts) through visual_gap_by_step and
visual_penetration_record, the facts, the evaluator and the batch's record_problem. A fake distance stands in for the STL hulls, so what is
tested is the window, the counts and the batch's rule. One cut is the clean run: the whole window, window_ended_by None, steps_not_reached 0."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
DATA = Path(__file__).resolve().parent / "data"
sys.path.insert(0, str(TWOARM))
import tofu_batch as tb  # noqa: E402
import tofu_outcome as to  # noqa: E402
import tofu_record as tr  # noqa: E402

SPT = 12  # physics steps per tick
SIZE = (0.096315, 0.091836, 0.030)
PIECES = ["half_tofu_box_0", "half_tofu_box_1"]
LABELS = ["P2a", "P2b", "P3"]  # the tick labels of a 30-step test run: ticks 0 to 2
# crash check 4's cut record (tofu_crashchecks/_crashcheck_4/episode.json, cut_log[0]), the fields the box states need
CUT = {
    "plane_origin": [-0.03328492896542179, 0.1752207646001212, -0.009610442241287254],
    "plane_normal": [-0.008946586271686815, -0.9999505651589622, -0.004338874549364689],
    "half_gap_m": 0.0015999999940395355,
    "parent_pos": [0.018666435033082962, 0.15172581374645233, -0.04499940574169159],
    "parent_quat": [-3.801271304837428e-06, 6.706062549710623e-08, 0.7036780118942261, 0.7105190753936768],
    "parent_scale": [1.0, 1.0, 1.0],
    "pieces": PIECES,
}
FACT_NAMES = ("stopped", "stop_source", "press_stage_reached", "phases_run", "gate", "after_gate", "arm_collision", "visual_penetration",
              "knife_mount_drift", "bolster", "torque_at_cap", "joint_limit", "cut_log", "pieces_in_scene_at_end", "tofu_size_m",
              "slice_thickness_mm", "knife_not_down", "blade_edge_min_mm", "board", "record_errors", "camera_frames")
CLEAN = json.loads((DATA / "outcome_facts_crashcheck4.json").read_text(encoding="utf-8"))
CLEAN["camera_frames"] = json.loads((DATA / "outcome_camera_crashcheck4.json").read_text(encoding="utf-8"))["camera_frames"]  # the camera record
WINDOW = list(range(5, 30))  # the visual window of a 30-step run: from step 5 (the P2b tick's first step) to the end


class _FakeVisual:
    """Stands in for exact_clearance.ExactClearance: every link of either arm is 4 mm from every body."""

    def distance_to_convex(self, poses, points):
        return 0.004, "Gripper_Jaw_01_v1_1", None


def _states(n_box, n_one, n_two=0):
    """The tofu's per-step records: the box before the cut, the pieces after one cut, then the pieces after a second cut."""
    M = tr.cut_pose_matrix(CUT)
    return ([{"box": M} for _ in range(n_box)] + [{"pieces": PIECES, "mats": [M, M], "cut_count": 1} for _ in range(n_one)]
            + [{"pieces": PIECES, "mats": [M, M], "cut_count": 2} for _ in range(n_two)])


def _visual_record(states, end_event=True):
    """The visual record the runner makes for these states: the window cut at its end event (or not), the bodies, the gaps, the record."""
    if end_event:
        kept, ended, not_reached = tr.visual_window_end(states, WINDOW, SPT)
    else:
        kept, ended, not_reached = WINDOW, None, 0
    bodies = tr.visual_bodies_by_step(states, CUT, SIZE)
    gaps, parts, unmeasured, failed, first = tr.visual_gap_by_step(_FakeVisual(), [{}] * len(states), [{}] * len(states), bodies, kept)
    step_ticks = [s // SPT for s in range(len(states))]
    rec, _per_tick_mm, _per_tick_link = tr.visual_penetration_record(gaps, parts, kept, step_ticks, LABELS, unmeasured, failed, first,
                                                                     planned_min_mm=None, planned_failed=0, window_ended_by=ended,
                                                                     steps_not_reached=not_reached)
    return rec


def _facts(visual_rec, cuts=2):
    """The facts of a clean crash-check-4 run with the visual record given; with two cuts, a second accepted cut and a third piece."""
    facts = {name: CLEAN.get(name) for name in FACT_NAMES}
    facts["visual_penetration"] = visual_rec
    if cuts == 2:
        first = CLEAN["cut_log"][0]
        facts["cut_log"] = [first, dict(first, pieces=["half_tofu_box_2", "half_tofu_box_3"])]
        facts["pieces_in_scene_at_end"] = PIECES + ["half_tofu_box_2"]
    return tr.outcome_facts(**facts)


def test_a_second_cut_ends_the_window_before_its_first_step_and_counts_the_steps_not_reached():
    kept, ended, not_reached = tr.visual_window_end(_states(10, 10, 10), WINDOW, SPT)
    assert kept == list(range(5, 20))
    assert ended == {"event": "second_cut", "step": 20, "tick": 1} and not_reached == 10


def test_the_end_is_the_first_window_step_with_two_cuts_and_the_steps_before_the_window_do_not_count():
    states = _states(10, 10, 10)
    states[2] = {"pieces": PIECES, "mats": [tr.cut_pose_matrix(CUT)] * 2, "cut_count": 2}  # a second cut before the window starts
    _kept, ended, _not_reached = tr.visual_window_end(states, WINDOW, SPT)
    assert ended["step"] == 20


def test_the_end_tick_is_the_end_step_over_the_steps_per_tick():
    _kept, ended, _not_reached = tr.visual_window_end(_states(25, 0, 5), WINDOW, SPT)
    assert ended == {"event": "second_cut", "step": 25, "tick": 2}


def test_a_second_cut_on_the_first_window_step_leaves_nothing_measured_and_every_step_not_reached():
    kept, ended, not_reached = tr.visual_window_end(_states(5, 0, 25), WINDOW, SPT)
    assert kept == [] and ended == {"event": "second_cut", "step": 5, "tick": 0} and not_reached == 25


def test_a_missing_tofu_record_counts_as_no_cut_and_no_window_end_is_the_window_itself():
    states = _states(10, 10, 10)
    states[20] = None  # no record at step 20: no cut is read there, so the end is the next step with two cuts
    _kept, ended, _not_reached = tr.visual_window_end(states, WINDOW, SPT)
    assert ended["step"] == 21
    kept, ended, not_reached = tr.visual_window_end(_states(10, 20), WINDOW, SPT)
    assert kept == WINDOW and ended is None and not_reached == 0


def test_the_chain_with_a_second_cut_judges_the_visual_kind_before_it_and_the_batch_goes_on():
    rec = _visual_record(_states(10, 10, 10), end_event=True)
    assert rec["window_ended_by"] == {"event": "second_cut", "step": 20, "tick": 1} and rec["steps_not_reached"] == 10
    assert rec["unmeasured_steps"] == 0 and rec["steps"] == 15 and rec["min_mm"] == pytest.approx(4.0)
    out = to.evaluate_outcome(_facts(rec, cuts=2))
    assert out["failures"] == ["extra_cut"] and out["unchecked"] == {} and "visual_penetration" in out["judged"]
    assert tb.record_problem({"record_errors": {}, "outcome": out}) is None


def test_the_old_shape_with_steps_unmeasured_after_a_second_cut_is_still_a_batch_problem():
    rec = _visual_record(_states(10, 10, 10), end_event=False)
    assert rec["window_ended_by"] is None and rec["unmeasured_steps"] == 10 and rec["min_mm"] is None
    out = to.evaluate_outcome(_facts(rec, cuts=2))
    assert "visual_penetration" in out["unchecked"]
    problem = tb.record_problem({"record_errors": {}, "outcome": out})
    assert problem is not None and "visual_penetration" in problem


def test_a_second_cut_on_the_first_window_step_is_not_reached_and_does_not_stop_the_batch():
    rec = _visual_record(_states(5, 0, 25), end_event=True)
    assert rec["steps"] == 0 and rec["window_ended_by"]["step"] == 5 and rec["steps_not_reached"] == 25
    out = to.evaluate_outcome(_facts(rec, cuts=2))
    assert "visual_penetration" in out["not_reached"] and "visual_penetration" not in out["unchecked"]
    assert tb.record_problem({"record_errors": {}, "outcome": out}) is None


def test_a_single_cut_run_keeps_the_whole_window_and_its_verdict_is_unchanged():
    states = _states(10, 20)
    rec = _visual_record(states, end_event=True)
    assert rec["window_ended_by"] is None and rec["steps_not_reached"] == 0
    assert rec["steps"] == 25 and rec["unmeasured_steps"] == 0 and rec["min_mm"] == pytest.approx(4.0)
    out = to.evaluate_outcome(_facts(rec, cuts=1))
    assert out["success"] is True and out["failures"] == [] and out["unchecked"] == {} and out["not_reached"] == {}
    assert tb.record_problem({"record_errors": {}, "outcome": out}) is None


def test_an_end_event_record_without_an_unmeasured_count_is_unchecked_as_a_missing_cell():
    # the evaluator reads unmeasured_steps whenever the record names an end event: a record without it is a missing cell, not a zero
    rec = _visual_record(_states(10, 10, 10), end_event=True)
    del rec["unmeasured_steps"]
    out = to.evaluate_outcome(_facts(rec, cuts=2))
    assert "visual_penetration" in out["unchecked"] and "unmeasured_steps" in out["unchecked"]["visual_penetration"]
    assert tb.record_problem({"record_errors": {}, "outcome": out}) is not None


def test_an_unmeasured_step_inside_the_kept_window_is_a_batch_problem_though_the_window_ended_before_the_second_cut():
    # only the steps the window keeps are counted: step 12 is not read and is counted; the ten steps after the second cut are not counted at all
    states = _states(10, 10, 10)
    states[12] = None
    rec = _visual_record(states, end_event=True)
    assert rec["unmeasured_steps"] == 1 and rec["steps"] == 14 and rec["steps_not_reached"] == 10
    assert rec["window_ended_by"]["step"] == 20
    out = to.evaluate_outcome(_facts(rec, cuts=2))
    assert "visual_penetration" in out["unchecked"] and "1 steps" in out["unchecked"]["visual_penetration"]
    problem = tb.record_problem({"record_errors": {}, "outcome": out})
    assert problem is not None and "visual_penetration" in problem
