# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the outcome's facts (scripts/elrobot/twoarm/tofu_record.py, coder 2, 2026-11-14; OUTCOME spec 4 and 8): the helpers that make
the facts the runner's records do not hold, and outcome_facts, which names them for the evaluator. A stopped episode takes the stop fields of
crash checks 1 to 3 (tests/data/outcome_stops_crashchecks_1_3.json); the records of the physics steps it ran are the runner's shapes with
numbers in them. Every kind a stop reaches is then judged, and every kind it did not reach is not_reached: none is unchecked."""

import json
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
DATA = Path(__file__).resolve().parent / "data"
sys.path.insert(0, str(TWOARM))
import numpy as np  # noqa: E402
import tofu_outcome as to  # noqa: E402
import tofu_record as tr  # noqa: E402

FACT_NAMES = ("stopped", "stop_source", "press_stage_reached", "phases_run", "gate", "after_gate", "arm_collision", "visual_penetration",
              "knife_mount_drift", "bolster", "torque_at_cap", "joint_limit", "cut_log", "pieces_in_scene_at_end", "tofu_size_m",
              "slice_thickness_mm", "knife_not_down", "blade_edge_min_mm", "board", "record_errors", "camera_frames")
SIZE = [0.096315, 0.091836, 0.03]  # the tofu's asset size, the record's tofu_size_m (L_perp first: the 96.3 mm side)
PRESS_STEPS = ["S0", "P1", "P2a", "PRESS"]
VISUAL_NOT_REACHED = {"min_mm": None, "steps": 0, "window_steps": 0, "tick": None, "part": None, "phase": None, "planned_min_mm": None,
                      "unmeasured_steps": 0, "failed_steps": 0, "planned_failed_steps": 0, "first_error": None, "window_first_tick": None}
VISUAL_RAN = {"min_mm": 3.0, "steps": 300, "window_steps": 300, "tick": 120, "part": "Gripper_Jaw_01_v1_1 vs half tofu",
              "phase": "P2b", "planned_min_mm": -1.2, "unmeasured_steps": 0, "failed_steps": 0, "planned_failed_steps": 0,
              "first_error": None, "window_first_tick": 100}
DRIFT = {"max_mm": 0.12, "max_deg": 0.03, "step": 40, "tick": 3, "phase": "P1", "steps": 150, "deg_step": 40, "deg_tick": 3,
         "deg_phase": "P1"}
BOLSTER_NO_TOUCH = {"clearance_mm": None, "first_touch_tick": None, "other_shape_touch": False, "touch_names": [], "axis_offset_mm": None}
TORQUE_NONE = {"max_run_steps": 0, "arm": None, "joint": None, "start_stage": None, "end_stage": None, "first_step": None,
               "total_steps_at_cap": 0, "cap_Nm": 2.94}
JOINT_OK = {"left": {"failed": False}, "right": {"failed": False}}
BOARD_STILL = {"max_move_mm": 0.0, "max_turn_deg": 0.0}
STOPS = json.loads((DATA / "outcome_stops_crashchecks_1_3.json").read_text(encoding="utf-8"))
CLEAN = json.loads((DATA / "outcome_facts_crashcheck4.json").read_text(encoding="utf-8"))
CAMERA = json.loads((DATA / "outcome_camera_crashcheck4.json").read_text(encoding="utf-8"))["camera_frames"]  # the fixture's camera record
CLEAN["camera_frames"] = CAMERA  # the fixture predates the camera record (tests/data/outcome_camera_crashcheck4.json)


def _partition(out):
    """Every kind is in exactly one of failures, judged, not_reached and unchecked (OUTCOME spec 1)."""
    buckets = [set(out["failures"]), set(out["judged"]), set(out["not_reached"]), set(out["unchecked"])]
    assert set().union(*buckets) == set(to.KINDS)
    assert sum(len(b) for b in buckets) == len(to.KINDS)


def _stop_facts(stopped, source, stage, gate=None, reached_p2b=False, phases=PRESS_STEPS):
    """The facts a runner gives a stopped episode: the stop's own fields, and the records of the physics steps the episode ran."""
    return tr.outcome_facts(
        stopped=stopped, stop_source=source, press_stage_reached=stage, phases_run=list(phases), gate=gate, after_gate=None,
        arm_collision=False, visual_penetration=dict(VISUAL_RAN if reached_p2b else VISUAL_NOT_REACHED), knife_mount_drift=dict(DRIFT),
        bolster=dict(BOLSTER_NO_TOUCH), torque_at_cap=dict(TORQUE_NONE), joint_limit=dict(JOINT_OK), cut_log=[], pieces_in_scene_at_end=[],
        tofu_size_m=list(SIZE), slice_thickness_mm=25.172, knife_not_down=None, blade_edge_min_mm=0.5, board=dict(BOARD_STILL),
        record_errors={}, camera_frames=dict(CAMERA))


# --- the clean run and the stops, through the assembler -----------------------------------------------------------------------------------------

def test_the_clean_run_of_crash_check_4_judges_every_kind_and_succeeds():
    facts = tr.outcome_facts(**{name: CLEAN.get(name) for name in FACT_NAMES})
    out = to.evaluate_outcome(facts)
    assert out["success"] is True and out["failures"] == [] and out["unchecked"] == {} and out["not_reached"] == {}
    assert len(out["judged"]) == len(to.KINDS) and out["basic_success"] is True
    _partition(out)


def test_the_assembled_facts_give_the_same_verdict_as_the_fixture_dict():
    fixture = {name: CLEAN[name] for name in FACT_NAMES if name in CLEAN}
    assembled = tr.outcome_facts(**{name: CLEAN.get(name) for name in FACT_NAMES})
    assert to.evaluate_outcome(assembled) == to.evaluate_outcome(fixture)


def test_a_stop_at_p2a_judges_what_it_ran_and_leaves_the_rest_not_reached_and_never_unchecked():
    c1 = STOPS["_crashcheck_1"]
    facts = _stop_facts(c1["stopped"], "controller", c1["press_stage_reached"], phases=["S0", "P1", "P2a"])
    out = to.evaluate_outcome(facts)
    assert out["failures"] == ["press_early_contact"] and out["failure_where"]["press_early_contact"] == "P2a"
    assert out["unchecked"] == {} and out["outcome_incomplete"] is False and out["success"] is False
    # the camera record is judged too: its frames were recorded up to the stop, and the kind is judged whatever stopped the episode
    assert set(out["judged"]) == {"arm_collision", "knife_mount_drift", "torque_saturation", "joint_limit", "board_moved", "camera_invalid"}
    assert "visual_penetration" in out["not_reached"]  # no physics step from P2b on
    _partition(out)


def test_a_stop_at_p3_judges_the_visual_record_it_ran_and_names_the_cap():
    c2 = STOPS["_crashcheck_2"]
    facts = _stop_facts(c2["stopped"], "controller", c2["press_stage_reached"], reached_p2b=True)
    out = to.evaluate_outcome(facts)
    assert out["failures"] == ["press_force_out_of_range"] and out["failure_where"]["press_force_out_of_range"] == "P3_cap"
    assert out["unchecked"] == {} and "visual_penetration" in out["judged"] and "press_slip" in out["not_reached"]
    _partition(out)


def test_a_gate_stop_judges_the_gate_conditions_it_ran_and_names_the_failed_one():
    c3 = STOPS["_crashcheck_3"]
    facts = _stop_facts(c3["stopped"], "gate", c3["press_stage_reached"], gate=c3["gate"], reached_p2b=True)
    out = to.evaluate_outcome(facts)
    assert out["failures"] == ["press_off_face"] and out["failure_where"]["press_off_face"] == "gate4"
    assert out["unchecked"] == {} and "press_slip" in out["judged"] and "bolster_risk" in out["not_reached"]
    assert "knife_not_down" in out["not_reached"] and out["success"] is False
    _partition(out)


def test_a_record_that_failed_leaves_its_kind_unchecked_and_names_the_record_in_the_reason():
    c1 = STOPS["_crashcheck_1"]
    facts = _stop_facts(c1["stopped"], "controller", c1["press_stage_reached"], phases=["S0", "P1", "P2a"])
    facts["visual_penetration"] = None
    facts["record_errors"] = {"visual_penetration": {"first_error": "ValueError: no link pose at step 7", "count": 1}}
    out = to.evaluate_outcome(facts)
    assert "visual_penetration" in out["unchecked"] and "no link pose at step 7" in out["unchecked"]["visual_penetration"]
    assert out["outcome_incomplete"] is True and out["success"] is False
    _partition(out)


def test_outcome_facts_names_every_fact_of_spec_4_and_takes_them_by_keyword_only():
    facts = tr.outcome_facts(**{name: None for name in FACT_NAMES})
    assert set(facts) == set(FACT_NAMES)
    assert all(v is None for v in facts.values())
    with pytest.raises(TypeError):
        tr.outcome_facts(None, None)  # positional arguments could trade places; they are refused


# --- the helpers ----------------------------------------------------------------------------------------------------------------------------------

def test_the_push_after_the_gate_stops_at_the_cut_and_measures_the_move_from_the_first_tick():
    ee = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (10, 1))
    stand = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (10, 1))
    stand[5:8, 0] = 0.0005  # the tofu moves 0.5 mm in the hand's frame from tick 5
    stand[8:] = np.nan  # and is cut at tick 8: the stand-in is NaN from there on
    rec = tr.after_gate_record(ee, stand, first_tick=2)
    assert rec["first_tick"] == 2 and rec["last_tick"] == 7 and rec["ticks"] == 6
    assert rec["max_push_mm"] == pytest.approx(0.5, abs=1e-9) and rec["max_push_deg"] == pytest.approx(0.0, abs=1e-9)


def test_the_turn_after_the_gate_is_the_whole_rotation_from_the_first_tick():
    ee = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (8, 1))
    stand = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (8, 1))
    theta = np.radians(0.02)
    stand[6:, 3:7] = [0.0, 0.0, np.sin(theta / 2), np.cos(theta / 2)]  # a turn of 0.02 deg about z from tick 6
    rec = tr.after_gate_record(ee, stand, first_tick=2)
    assert rec["max_push_mm"] == pytest.approx(0.0, abs=1e-9) and rec["max_push_deg"] == pytest.approx(0.02, rel=1e-6)


def test_the_push_after_the_gate_refuses_a_first_tick_outside_the_record_or_with_no_tofu():
    ee = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (5, 1))
    stand = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (5, 1))
    with pytest.raises(ValueError):
        tr.after_gate_record(ee, stand, first_tick=5)
    stand[2] = np.nan  # the tofu is not there at the first tick
    with pytest.raises(ValueError):
        tr.after_gate_record(ee, stand, first_tick=2)
    with pytest.raises(ValueError):
        tr.after_gate_record(ee[:4], stand, first_tick=0)  # two records of different lengths


def test_the_torque_run_counts_across_a_stage_border_and_names_the_arm_joint_and_the_first_step():
    S = 20
    D = np.zeros((S, 14))
    D[6:17, 2] = 2.94  # the left arm's joint 3, steps 6 to 16 (across the border at step 10)
    D[0:5, 9] = 2.94  # the right arm's joint 3, steps 0 to 4
    stages = ["R3b"] * 10 + ["R4"] * 10
    rec = tr.torque_at_cap_record(D, stages, first_step=100)
    assert rec["max_run_steps"] == 11 and rec["arm"] == "left" and rec["joint"] == 3
    assert rec["start_stage"] == "R3b" and rec["end_stage"] == "R4" and rec["first_step"] == 106
    assert rec["total_steps_at_cap"] == 16 and rec["cap_Nm"] == 2.94


def test_the_torque_run_below_the_cap_by_more_than_the_tolerance_is_not_at_the_cap():
    D = np.zeros((6, 14))
    D[:, 0] = 2.94 - 1e-4  # below the cap by 0.1 mN m: not at the cap
    assert tr.torque_at_cap_record(D, ["PRESS"] * 6)["max_run_steps"] == 0


def test_an_episode_with_no_physics_step_has_no_torque_run():
    rec = tr.torque_at_cap_record(np.zeros((0, 14)), [])
    assert rec["max_run_steps"] == 0 and rec["total_steps_at_cap"] == 0 and tr.torque_at_cap_record([], [])["max_run_steps"] == 0


def test_the_board_moves_and_turns_from_its_first_tick_and_a_row_that_is_not_finite_refuses():
    rows = np.zeros((6, 7))
    rows[:, 6] = 1.0  # identity orientation (xyzw)
    rows[3, 1] = 0.001  # 1 mm in y at tick 3
    turn = np.radians(0.5) / 2
    rows[4, 3:7] = [np.sin(turn), 0.0, 0.0, np.cos(turn)]  # 0.5 deg about x at tick 4
    rec = tr.board_record(rows)
    assert rec["max_move_mm"] == pytest.approx(1.0) and rec["max_turn_deg"] == pytest.approx(0.5, rel=1e-6)
    rows[5, 0] = np.nan
    with pytest.raises(ValueError):
        tr.board_record(rows)


def test_the_lowest_blade_sample_ignores_nan_and_is_none_when_no_sample_is_finite():
    assert tr.lowest_blade_sample_mm([[0.5, np.nan], [0.2, 0.3]]) == pytest.approx(0.2)
    assert tr.lowest_blade_sample_mm([[np.nan, np.nan]]) is None
    assert tr.lowest_blade_sample_mm(np.zeros((0, 12))) is None
