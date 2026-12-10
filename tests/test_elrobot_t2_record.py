# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the T2 episode records (scripts/elrobot/twoarm/t2_record.py, W6, coder 1, 2026-11-15).

The end-to-end tests build a synthetic record, make its facts with facts_from_record, and judge them with the real
tofu_outcome_t2.evaluate_outcome_t2. No simulator, no GPU.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_record as R  # noqa: E402
import tofu_outcome_t2 as judge  # noqa: E402

NAN = float("nan")
GATE = tuple(R.GATE_NAMES)


def normal_record():
    """An episode that passes every judge: the cut went through, nothing fired, and the R3b window is given."""
    return {
        "head": {"cut_force_basis": "P3 MPM (G_c 3 J/m², estimate)"},
        "stopped": None, "stop_source": None, "press_stage_reached": "GATE",
        "phases_run": ["P2a", "P2b", "P3", "P4", "R3b", "R4"],
        "gate": {"conditions": {name: {"passed": True} for name in GATE}},
        "arm_collision": False, "arm_scene_contact": False, "sim_blown": False,
        "visual_penetration": {"shell_min_mm": 3.0, "particle_min_mm": 2.0, "part": "arm", "phase": "P2b", "tick": 10,
                               "steps": 120, "unmeasured_steps": 0},
        "knife_mount_drift": {"max_mm": 0.1, "max_deg": 0.1, "phase": "R3b", "tick": 5},
        "bolster": {"clearance_mm": 4.0, "first_touch_tick": None, "axis_offset_mm": 0.5},
        "torque_at_cap": {"max_run_steps": 3, "arm": "left", "joint": "j1", "start_stage": "P2a", "end_stage": "P2a",
                          "first_step": 1, "total_steps_at_cap": 3},
        "joint_limit": {"left": {"failed": False}, "right": {"failed": False}},
        "after_gate": {"centroid_move_mm": 0.2, "axis_turn_deg": 0.1, "first_tick": 40, "last_tick": 50},
        "ligament_mm": 0.0, "n_cuts": 1, "knife_not_down": {"min_mm": 0.5}, "connected_pieces": 2,
        "small_piece_thickness_mm": 5.0, "slice_thickness_mm": 5.2, "smallest_piece_frac": 0.3,
        "blade_edge_min_mm": -0.2, "board": {"max_move_mm": 0.1, "max_turn_deg": 0.1},
        "camera_frames": {c: {"frames": 100, "bad_frames": 0} for c in ("front", "wrist_left", "wrist_right")},
        "record_errors": {}, "bottom_layer_height_mm": 1.0, "floating_count": 0,
        "r3b": {"first_step": 100, "last_step": 200, "ticks": 8, "max_force_N": 0.2},
        "force_whole_max_N": 0.3, "v_cut_m_s": 0.03, "ticks": 60,
        "margins": {"A3": {"threshold_mm": 3.0, "measured_mm": 3.063, "sense": "min", "margin_mm": 0.063}},
    }


def pose_error_record():
    return {"tool": "plate", "tools": ["plate"], "t": 0.5, "after_steps": 60, "count": 2}


def _judge(rec):
    return judge.evaluate_outcome_t2(R.facts_from_record(rec))


# -- tick_stats ---------------------------------------------------------------------------------


def test_tick_stats_takes_the_mean_min_and_max_of_the_twelve_steps():
    s = R.tick_stats(list(range(1, 13)))
    assert s == {"mean": 6.5, "min": 1.0, "max": 12.0}


def test_tick_stats_leaves_out_nan_steps_and_never_turns_one_into_zero():
    values = [NAN, 2.0, NAN, 4.0] + [3.0] * 8
    s = R.tick_stats(values)
    assert s["min"] == 2.0 and s["max"] == 4.0
    assert s["mean"] == pytest.approx((2.0 + 4.0 + 3.0 * 8) / 10)  # ten measured steps, not twelve with zeros


def test_tick_stats_of_an_all_nan_tick_is_nan_in_all_three():
    s = R.tick_stats([NAN] * 12)
    assert all(np.isnan(v) for v in s.values())


def test_tick_stats_refuses_a_tick_that_is_not_twelve_steps():
    with pytest.raises(ValueError, match="12 steps"):
        R.tick_stats([1.0] * 11)


# -- the R3b window ---------------------------------------------------------------------------------


def test_the_window_max_includes_both_end_steps():
    force = np.zeros(20)
    force[4] = 0.7  # physics step 5, the first step of the window 5..10
    force[9] = 0.9  # physics step 10, the last step of the window
    assert R.window_max_force(force, 5, 10) == pytest.approx(0.9)
    assert R.window_max_force(force, 5, 5) == pytest.approx(0.7)
    assert R.window_max_force(force, 6, 9) == pytest.approx(0.0)


def test_a_spike_outside_the_window_does_not_change_its_maximum():
    """The flick and the pull-out after the window (the bottom hold, the draw) are outside the R3b window and do not count."""
    force = np.full(40, 0.1)
    force[9] = 0.2  # physics step 10, the window's first step... the window is 11..20
    force[10:20] = 0.15
    force[5] = 9.0  # before the window: a big push
    force[25] = 9.0  # after the window: the flick
    assert R.window_max_force(force, 11, 20) == pytest.approx(0.15)
    assert R.window_max_force(force, 1, 40) == pytest.approx(9.0)


def test_a_vector_force_is_its_magnitude():
    vec = np.zeros((10, 3))
    vec[3] = [0.0, 3.0, 4.0]  # |F| = 5
    assert R.window_max_force(vec, 1, 10) == pytest.approx(5.0)


def test_a_nan_inside_the_window_gives_no_maximum_at_all():
    force = np.full(10, 0.1)
    force[4] = NAN
    assert R.window_max_force(force, 1, 10) is None
    assert R.window_max_force(force, 6, 10) == pytest.approx(0.1)  # the NaN is outside this window


def test_the_window_must_be_inside_the_steps_with_int_numbers():
    force = np.zeros(10)
    with pytest.raises(ValueError, match="not inside"):
        R.window_max_force(force, 0, 5)
    with pytest.raises(ValueError, match="not inside"):
        R.window_max_force(force, 5, 11)
    with pytest.raises(ValueError, match="not inside"):
        R.window_max_force(force, 6, 5)
    with pytest.raises(ValueError, match="int"):
        R.window_max_force(force, 1.0, 5)
    with pytest.raises(ValueError, match="int"):
        R.window_max_force(force, True, 5)


def test_whole_episode_max_counts_finite_steps_only_and_is_none_without_one():
    assert R.whole_episode_max([0.1, NAN, 0.4, 0.2]) == pytest.approx(0.4)
    assert R.whole_episode_max([NAN, NAN]) is None


# -- facts ------------------------------------------------------------------------------------------


def test_the_facts_keep_the_record_s_names_and_formats_and_leave_out_what_is_not_there():
    rec = normal_record()
    del rec["ligament_mm"]
    facts = R.facts_from_record(rec)
    assert "ligament_mm" not in facts  # a missing fact is left out, not filled
    assert facts["n_cuts"] == 1 and facts["knife_not_down"] == {"min_mm": 0.5}
    assert facts["gate"] == {"conditions": {name: {"passed": True} for name in GATE}}
    assert facts["sim_blown"] is False
    assert facts["cut_force_basis"] == "P3 MPM (G_c 3 J/m², estimate)"


def test_the_gate_keeps_only_the_six_conditions():
    rec = normal_record()
    rec["gate"]["conditions"]["7_extra"] = {"passed": False}
    assert set(R.facts_from_record(rec)["gate"]["conditions"]) == set(GATE)


def test_the_facts_are_copies_of_the_record():
    rec = normal_record()
    facts = R.facts_from_record(rec)
    facts["visual_penetration"]["steps"] = -1
    assert rec["visual_penetration"]["steps"] == 120


def test_a_pose_error_makes_the_facts_sim_blown_with_the_reason_and_the_coupler_s_record():
    rec = normal_record()
    rec["pose_error"] = pose_error_record()
    facts = R.facts_from_record(rec)
    assert facts["sim_blown"] is True and facts["sim_blown_reason"] == "pose_error"
    assert facts["pose_error"] == {"tool": "plate", "tools": ["plate"], "t": 0.5, "after_steps": 60, "count": 2}


def test_a_record_without_sim_blown_gives_facts_without_it():
    rec = normal_record()
    del rec["sim_blown"]
    assert "sim_blown" not in R.facts_from_record(rec)


def test_a_pose_error_without_an_int_count_is_refused():
    rec = normal_record()
    rec["pose_error"] = {"tool": "knife", "tools": ["knife"], "t": 0.5, "after_steps": 60, "count": 1.0}
    with pytest.raises(ValueError, match="count"):
        R.facts_from_record(rec)


# -- end to end with the judge ----------------------------------------------------------------------


def test_a_normal_episode_has_no_failure_and_nothing_unchecked():
    out = _judge(normal_record())
    assert out["failures"] == []
    assert out["unchecked"] == {}
    assert out["success"] is True and out["basic_success"] is True


def test_a_pose_error_is_a_sim_blown_head_failure_and_the_mpm_kinds_after_it_are_unchecked():
    rec = normal_record()
    rec["pose_error"] = pose_error_record()
    out = _judge(rec)
    assert out["failure"] == "sim_blown"
    assert out["failures"] == ["sim_blown"]
    for kind in ("cut_incomplete", "knife_not_down", "board_dig", "wrong_piece_count"):
        assert out["unchecked"][kind].startswith("sim_blown"), kind
    assert "visual_penetration" in out["unchecked"]  # the first MPM kind after sim_blown
    assert out["success"] is False


def test_a_record_without_sim_blown_leaves_every_mpm_kind_unchecked_with_the_reason():
    rec = normal_record()
    del rec["sim_blown"]
    out = _judge(rec)
    assert "sim_blown" in out["unchecked"]
    for kind in ("cut_incomplete", "board_dig", "extra_cut"):
        assert out["unchecked"][kind].startswith("sim_blown unknown"), kind
    assert out["success"] is False


def test_a_gate_condition_that_failed_gives_its_kind():
    rec = normal_record()
    rec["gate"]["conditions"]["3_normal"] = {"passed": False}
    out = _judge(rec)
    assert "press_off_face" in out["failures"]
    assert out["failure_where"]["press_off_face"] == "gate3"


def test_a_nan_ligament_and_a_bool_cut_count_are_unchecked_not_passed():
    rec = normal_record()
    rec["ligament_mm"] = NAN
    rec["n_cuts"] = True
    out = _judge(rec)
    assert "cut_incomplete" in out["unchecked"]
    assert "extra_cut" in out["unchecked"] and "wrong_piece_count" not in out["failures"]
    assert out["success"] is False


def test_an_infinite_knife_not_down_is_unchecked():
    rec = normal_record()
    rec["knife_not_down"] = {"min_mm": float("inf")}
    assert "knife_not_down" in _judge(rec)["unchecked"]


def test_the_facts_hold_only_the_contract_s_keys_and_the_judge_takes_them():
    facts = R.facts_from_record(normal_record())
    allowed = set(R.FACT_KEYS) | set(R.RECORDED_ONLY_KEYS) | {"cut_force_basis", "sim_blown", "sim_blown_reason", "pose_error"}
    assert set(facts) <= allowed
    json.dumps(facts, allow_nan=False)  # no NaN in a normal record's facts
    assert judge.evaluate_outcome_t2(facts)["failures"] == []


def test_the_facts_of_a_pose_error_still_write_as_json():
    rec = normal_record()
    rec["pose_error"] = pose_error_record()
    json.dumps(R.facts_from_record(rec), allow_nan=False)


def test_the_judge_reads_the_window_maximum_of_a_record_built_with_a_spike_outside_it():
    force = np.full(300, 0.2)
    force[250:260] = 5.0  # the flick, after the R3b window 100..200
    rec = normal_record()
    rec["r3b"]["max_force_N"] = R.window_max_force(force, 100, 200)
    rec["force_whole_max_N"] = R.whole_episode_max(force)
    assert rec["r3b"]["max_force_N"] == pytest.approx(0.2)
    assert rec["force_whole_max_N"] == pytest.approx(5.0)


# -- the batch line -----------------------------------------------------------------------------------


def _with_force(value, whole=0.3, speed=0.03):
    rec = normal_record()
    rec["r3b"]["max_force_N"] = value
    rec["force_whole_max_N"] = whole
    rec["v_cut_m_s"] = speed
    return rec


def test_the_batch_line_counts_the_episodes_above_the_limit_and_lists_each_value():
    line = R.batch_force_line([_with_force(0.2), _with_force(0.3), _with_force(0.1)])
    assert [v["r3b_max_force_N"] for v in line["values"]] == [0.2, 0.3, 0.1]
    assert line["over"] == 1 and line["unchecked"] == 0 and line["limit_N"] == R.N3_HIGH_N
    assert "over 0.235 N: 1" in line["line"]


def test_a_value_exactly_at_the_limit_is_not_over_and_one_just_above_is():
    line = R.batch_force_line([_with_force(0.235), _with_force(0.2350001)])
    assert [v["over_limit"] for v in line["values"]] == [False, True]
    assert line["over"] == 1


def test_an_episode_with_no_finite_r3b_maximum_is_counted_as_unchecked_and_listed():
    no_window = _with_force(0.1)
    del no_window["r3b"]
    line = R.batch_force_line([_with_force(NAN), _with_force(float("inf")), _with_force(True), no_window,
                               _with_force(0.1), "not a record"])
    assert line["unchecked"] == 5 and line["over"] == 0
    assert len(line["values"]) == 6  # nothing disappears from the line
    assert line["values"][0]["over_limit"] is None and line["values"][5]["r3b_max_force_N"] is None
    assert "unchecked (no finite R3b maximum): 5" in line["line"]


def test_the_batch_line_keeps_the_whole_episode_maximum_and_the_speed_for_each_episode():
    line = R.batch_force_line([_with_force(0.2, whole=1.5, speed=0.075)])
    assert line["values"][0]["force_whole_max_N"] == pytest.approx(1.5)
    assert line["values"][0]["v_cut_m_s"] == pytest.approx(0.075)


# -- episode columns --------------------------------------------------------------------------------


def test_the_episode_columns_name_the_failure_and_the_margins_and_leave_missing_values_none():
    rec = normal_record()
    rec["pose_error"] = pose_error_record()
    out = _judge(rec)
    cols = R.episode_columns(rec, out)
    assert cols["t2_failure"] == "sim_blown"
    assert cols["t2_pose_error_tool"] == "plate"
    assert cols["t2_sim_blown"] is True
    assert cols["t2_r3b_max_force_N"] == pytest.approx(0.2)
    assert cols["t2_margin_A3_mm"] == pytest.approx(0.063)
    assert cols["t2_success"] is False
    assert set(R.COLUMN_NAMES) <= set(cols)


def test_two_failures_are_joined_with_a_bar_in_judging_order():
    rec = normal_record()
    rec["pose_error"] = pose_error_record()  # sim_blown fires
    rec["gate"]["conditions"]["3_normal"] = {"passed": False}  # press_off_face fires, and is judged before sim_blown
    out = _judge(rec)
    assert out["failures"] == ["press_off_face", "sim_blown"]
    assert R.episode_columns(rec, out)["t2_failures"] == "press_off_face|sim_blown"


def test_two_unchecked_kinds_are_joined_with_a_bar_in_sorted_order():
    rec = normal_record()
    del rec["knife_mount_drift"]  # unchecked
    del rec["camera_frames"]  # unchecked
    out = _judge(rec)
    assert set(out["unchecked"]) == {"camera_invalid", "knife_mount_drift"}
    assert R.episode_columns(rec, out)["t2_unchecked"] == "camera_invalid|knife_mount_drift"


def test_the_failure_where_column_is_the_first_failure_s_where():
    rec = normal_record()
    rec["pose_error"] = pose_error_record()
    rec["gate"]["conditions"]["3_normal"] = {"passed": False}
    out = _judge(rec)
    assert out["failure"] == "press_off_face"
    assert R.episode_columns(rec, out)["t2_failure_where"] == "gate3"


def test_a_missing_record_value_is_none_in_its_column():
    rec = normal_record()
    del rec["v_cut_m_s"]
    del rec["r3b"]["max_force_N"]
    cols = R.episode_columns(rec, _judge(rec))
    assert cols["t2_v_cut_m_s"] is None and cols["t2_r3b_max_force_N"] is None
    assert cols["t2_failure"] is None and cols["t2_failures"] == ""


def test_the_recorded_only_facts_pass_through_in_their_own_format_and_never_reach_a_judge():
    rec = normal_record()
    rec["blade_force_N"] = {"mean": 0.05, "max": 0.2}
    rec["solver_steps"] = 1200
    rec["idle_steps"] = 300
    facts = R.facts_from_record(rec)
    assert facts["blade_force_N"] == {"mean": 0.05, "max": 0.2}
    assert facts["solver_steps"] == 1200 and facts["idle_steps"] == 300
    assert judge.evaluate_outcome_t2(facts)["failures"] == []


# -- the cut's start: the command, the observed start and the R3b window ----------------------------


def _start(commanded, observed, first=1105):
    rec = normal_record()
    rec["begin_cut_commanded_step"] = commanded
    rec["begin_cut_observed_step"] = observed
    rec["r3b"]["first_step"] = first
    return R.cut_start_check(rec)["status"]


def test_a_cut_that_began_on_its_command_at_the_r3b_first_step_is_ok():
    assert _start(1105, 1105) == "ok"


def test_a_cut_that_began_before_the_command_is_auto():
    assert _start(1105, 1100) == "auto"


def test_a_cut_that_began_with_no_command_is_auto():
    assert _start(None, 1100) == "auto"


def test_a_command_with_no_cut_is_not_began():
    assert _start(1105, None) == "not_began"


def test_neither_a_command_nor_a_cut_is_none():
    assert _start(None, None) == "none"


def test_a_command_that_is_not_the_r3b_first_step_is_an_r3b_mismatch():
    assert _start(1105, 1105, first=1106) == "r3b_mismatch"


def test_a_missing_r3b_first_step_is_no_r3b_and_not_a_guess():
    rec = normal_record()
    rec["begin_cut_commanded_step"] = 1105
    rec["begin_cut_observed_step"] = 1105
    del rec["r3b"]["first_step"]
    assert R.cut_start_check(rec)["status"] == "no_r3b"


@pytest.mark.parametrize("bad", [0, -3, 1.0, True, "1105"])
def test_a_value_that_is_not_a_step_number_is_invalid(bad):
    assert _start(bad, 1105) == "invalid"
    assert _start(1105, bad) == "invalid"


def test_the_check_keeps_its_three_numbers_for_the_log():
    rec = normal_record()
    rec["begin_cut_commanded_step"] = 1105
    rec["begin_cut_observed_step"] = 1100
    rec["r3b"]["first_step"] = 1105
    out = R.cut_start_check(rec)
    assert (out["commanded"], out["observed"], out["r3b_first"]) == (1105, 1100, 1105)


def test_the_episode_columns_name_the_cut_start_and_its_steps():
    rec = normal_record()
    rec["begin_cut_commanded_step"] = 1105
    rec["begin_cut_observed_step"] = 1105
    rec["r3b"]["first_step"] = 1105
    cols = R.episode_columns(rec, _judge(rec))
    assert cols["t2_begin_cut_commanded_step"] == 1105
    assert cols["t2_begin_cut_observed_step"] == 1105
    assert cols["t2_cut_start_status"] == "ok"
    assert {"t2_begin_cut_commanded_step", "t2_begin_cut_observed_step", "t2_cut_start_status"} <= set(R.COLUMN_NAMES)


def test_a_bad_step_value_is_none_in_its_column_and_the_status_says_invalid():
    rec = normal_record()
    rec["begin_cut_commanded_step"] = True
    cols = R.episode_columns(rec, _judge(rec))
    assert cols["t2_begin_cut_commanded_step"] is None
    assert cols["t2_cut_start_status"] == "invalid"


# -- the press plate's sideways force: solver frame to the kitchen frame -------------------------------


def _solver_map(yaw_deg):
    import math

    import t2_runtime as rt

    centre = np.array([-0.2, 0.15, 0.026])
    block_min = np.array([0.03, 0.03, 0.016])
    block_size = np.array([0.091836, 0.096315, 0.03])
    return rt.solver_frame(centre, math.radians(yaw_deg), block_size, block_min)


@pytest.mark.parametrize("yaw_deg", [0.0, 30.0, -10.0])
def test_the_solver_x_axis_is_the_tofu_u_axis_in_the_kitchen_at_any_yaw(yaw_deg):
    import math

    S = _solver_map(yaw_deg)
    yaw = math.radians(yaw_deg)
    world = R.tangential_to_world(np.array([1.0, 0.0]), S)
    assert np.allclose(world, [math.cos(yaw), math.sin(yaw)], atol=1e-12)


@pytest.mark.parametrize("yaw_deg", [0.0, 30.0, -10.0])
def test_the_solver_y_axis_is_the_tofu_v_axis_in_the_kitchen_at_any_yaw(yaw_deg):
    import math

    S = _solver_map(yaw_deg)
    yaw = math.radians(yaw_deg)
    world = R.tangential_to_world(np.array([0.0, 1.0]), S)
    assert np.allclose(world, [-math.sin(yaw), math.cos(yaw)], atol=1e-12)


def test_the_length_of_a_sideways_force_is_kept_and_its_shape_too():
    S = _solver_map(30.0)
    v = np.array([[0.3, -0.4], [1.0, 2.0], [0.0, 0.0]])
    world = R.tangential_to_world(v, S)
    assert world.shape == (3, 2)
    assert np.allclose(np.linalg.norm(world, axis=1), np.linalg.norm(v, axis=1), atol=1e-12)
    assert R.tangential_to_world(np.array([0.3, -0.4]), S).shape == (2,)


def test_a_sideways_force_turns_back_to_the_solver_frame_by_the_inverse_map():
    S = _solver_map(-10.0)
    v = np.array([[0.2, 0.7], [-1.1, 0.4]])
    world = R.tangential_to_world(v, S)
    world3 = np.column_stack([world, np.zeros(2)])
    back = (world3 @ S[:3, :3].T)[:, :2]  # solver = R world, row by row
    assert np.allclose(back, v, atol=1e-12)


def test_a_map_that_is_not_a_turn_about_z_is_refused():
    S = _solver_map(0.0)
    S[2, 2] = 0.0
    with pytest.raises(ValueError, match="z"):
        R.tangential_to_world(np.array([1.0, 0.0]), S)
