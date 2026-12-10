# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the outcome's pure helpers in tofu_checks (OUTCOME spec section 4): the thickness error of the cut (18), the board's
displacement (21), the tofu's push after the gate (13), and the torque run at the cap (11). The numbers of crash check 4 are the
spec's (0.1972 mm for the thickness; the summary of its facts); the synthetic inputs are written here, with their expected values.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))  # tofu_checks imports tofu_bolster, which lives beside it
_spec = importlib.util.spec_from_file_location("tofu_checks", TWOARM / "tofu_checks.py")
tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tc)

IDENTITY = [0.0, 0.0, 0.0, 1.0]


def _yaw_quat(deg):
    h = np.radians(deg) / 2.0
    return [0.0, 0.0, float(np.sin(h)), float(np.cos(h))]


# ----------------------------------------------------------------------------------------------- thickness (spec 18, crash check 4)
def test_the_thickness_error_of_crash_check_4_is_the_spec_value():
    # the facts of crash check 4 (outcome_facts_crashcheck4.json): the small fraction, the tofu's 96.315 mm side, t and the half gap
    e = tc.thickness_error_mm(0.2426911537620227, 96.315, 25.172044847626765, 1.5999999940395355)
    assert e == pytest.approx(0.1972, abs=1e-4)


def test_the_slice_thickness_is_not_the_box_height():
    # t = 30 (the box's height) would give 5.03 mm: the rule must not read the height as the slice thickness
    assert tc.thickness_error_mm(0.2426911537620227, 96.315, 30.0, 1.6) == pytest.approx(5.03, abs=5e-3)


def test_the_thickness_error_is_an_absolute_difference():
    assert tc.thickness_error_mm(0.2, 100.0, 21.6, 1.6) == pytest.approx(0.0, abs=1e-12)
    assert tc.thickness_error_mm(0.2, 100.0, 19.6, 1.6) == pytest.approx(2.0, abs=1e-12)  # a slab 2 mm thinner gives 2 mm


# ----------------------------------------------------------------------------------------------------- board displacement (spec 21)
def test_the_board_move_is_the_largest_distance_from_its_first_tick():
    P = np.array([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0025, 0.0]])
    Q = np.array([IDENTITY] * 4)
    out = tc.board_displacement(P, Q)
    assert out["max_move_mm"] == pytest.approx(2.5, abs=1e-9)
    assert out["max_turn_deg"] == pytest.approx(0.0, abs=1e-9)


def test_the_board_turn_is_the_whole_rotation_angle_from_the_first_tick():
    P = np.zeros((3, 3))
    Q = np.array([_yaw_quat(0.0), _yaw_quat(0.5), _yaw_quat(-0.25)])
    assert tc.board_displacement(P, Q)["max_turn_deg"] == pytest.approx(0.5, abs=1e-9)


def test_a_board_pose_with_a_non_finite_value_is_refused_not_guessed():
    with pytest.raises(ValueError):
        tc.board_displacement(np.array([[0.0, 0.0, np.nan]]), np.array([IDENTITY]))


# ------------------------------------------------------------------------------------------------- the push after the gate (spec 13)
def test_the_push_is_measured_from_the_first_tick_inside_the_window_only():
    n = 12
    ee_pos = np.zeros((n, 3))
    ee_quat = np.array([IDENTITY] * n)
    # before the window a big move that must not count; the window (ticks 4 to 8) holds the tofu still
    tofu_pos = np.zeros((n, 3))
    tofu_pos[0] = [0.5, 0.0, 0.0]
    tofu_quat = np.array([IDENTITY] * n)
    still = tc.after_gate_push(ee_pos, ee_quat, tofu_pos, tofu_quat, first_tick=4, last_tick=8)
    assert still["max_push_mm"] == pytest.approx(0.0, abs=1e-12)
    assert still["max_push_deg"] == pytest.approx(0.0, abs=1e-12)
    assert (still["first_tick"], still["last_tick"], still["ticks"]) == (4, 8, 5)
    # the tofu moves 2 mm from the window's first tick at tick 6 and holds: the push is 2 mm
    tofu_pos[6:] = [0.002, 0.0, 0.0]
    moved = tc.after_gate_push(ee_pos, ee_quat, tofu_pos, tofu_quat, first_tick=4, last_tick=8)
    assert moved["max_push_mm"] == pytest.approx(2.0, abs=1e-9)
    assert moved["ticks"] == 5


def test_the_push_is_relative_to_the_left_hand_so_a_moving_hand_with_the_tofu_does_not_push():
    n = 4
    ee_pos = np.array([[0.1 * t, 0.0, 0.0] for t in range(n)])  # the hand moves 10 cm a tick
    ee_quat = np.array([IDENTITY] * n)
    tofu_pos = ee_pos + np.array([0.0, 0.05, 0.0])  # the tofu stays in the hand's frame
    tofu_quat = np.array([IDENTITY] * n)
    out = tc.after_gate_push(ee_pos, ee_quat, tofu_pos, tofu_quat, first_tick=0, last_tick=3)
    assert out["max_push_mm"] == pytest.approx(0.0, abs=1e-9)


def test_the_push_turn_is_the_whole_angle_of_the_relative_rotation():
    n = 3
    ee_pos = np.zeros((n, 3))
    ee_quat = np.array([IDENTITY] * n)
    tofu_pos = np.zeros((n, 3))
    tofu_quat = np.array([IDENTITY, _yaw_quat(0.25), _yaw_quat(0.25)])
    out = tc.after_gate_push(ee_pos, ee_quat, tofu_pos, tofu_quat, first_tick=0, last_tick=2)
    assert out["max_push_deg"] == pytest.approx(0.25, abs=1e-9)


def _crash_check_4_like_arrays(n=140):
    """Ticks of the crash check 4 record: the arrays run to tick 139, and the stand-in is NaN from tick 129 on (the tofu is cut)."""
    ee_pos, ee_quat = np.zeros((n, 3)), np.array([IDENTITY] * n)
    tofu_pos, tofu_quat = np.zeros((n, 3)), np.array([IDENTITY] * n)
    tofu_pos[129:], tofu_quat[129:] = np.nan, np.nan
    return ee_pos, ee_quat, tofu_pos, tofu_quat


def test_the_push_reads_only_its_window_so_values_after_the_cut_are_not_needed():
    ee_pos, ee_quat, tofu_pos, tofu_quat = _crash_check_4_like_arrays()
    out = tc.after_gate_push(ee_pos, ee_quat, tofu_pos, tofu_quat, first_tick=100, last_tick=128)
    assert out["ticks"] == 29 and out["first_tick"] == 100 and out["last_tick"] == 128
    assert out["max_push_mm"] == pytest.approx(0.0, abs=1e-12) and out["max_push_deg"] == pytest.approx(0.0, abs=1e-12)


def test_a_nan_inside_the_window_is_still_refused():
    ee_pos, ee_quat, tofu_pos, tofu_quat = _crash_check_4_like_arrays()
    tofu_pos[110] = np.nan  # inside ticks 100 to 128
    with pytest.raises(ValueError, match="inside ticks 100..128"):
        tc.after_gate_push(ee_pos, ee_quat, tofu_pos, tofu_quat, first_tick=100, last_tick=128)


def test_the_push_window_must_lie_inside_the_record():
    z = np.zeros((4, 3))
    q = np.array([IDENTITY] * 4)
    with pytest.raises(ValueError):
        tc.after_gate_push(z, q, z, q, first_tick=3, last_tick=2)
    with pytest.raises(ValueError):
        tc.after_gate_push(z, q, z, q, first_tick=0, last_tick=4)
    with pytest.raises(ValueError):
        tc.after_gate_push(z, q, z[:3], q[:3], first_tick=0, last_tick=2)


# ------------------------------------------------------------------------------------------------ the torque run at the cap (spec 11)
CAP = 2.94
KEYS = {"max_run_steps", "arm", "joint", "start_stage", "end_stage", "first_step", "total_steps_at_cap", "cap_Nm"}


def _demand(S):
    return np.zeros((S, 14))


def test_a_run_of_thirteen_steps_across_a_stage_border_counts_as_one_run():
    D = _demand(30)
    D[10:23, 2] = CAP  # the left arm's third joint ('L3'), steps 10 to 22: thirteen steps
    stages = ["B"] * 16 + ["C"] * 14  # the border falls at step 16
    out = tc.torque_at_cap_runs(D, stages, first_step=100, cap_Nm=CAP, eps=1e-6)
    assert set(out) == KEYS
    assert out["max_run_steps"] == 13 and out["arm"] == "left" and out["joint"] == 3  # the left arm's third joint
    assert out["start_stage"] == "B" and out["end_stage"] == "C"
    assert out["first_step"] == 110 and out["total_steps_at_cap"] == 13 and out["cap_Nm"] == CAP


def test_a_twelve_step_run_is_not_above_the_twelve_step_limit():
    D = _demand(30)
    D[0:12, 9] = -CAP  # column 9 is the right arm's third joint ('R3'), at the negative cap: the magnitude counts
    stages = ["R3b"] * 7 + ["R4"] * 23
    out = tc.torque_at_cap_runs(D, stages, first_step=0, cap_Nm=CAP)
    assert out["max_run_steps"] == 12 and out["arm"] == "right" and out["joint"] == 3  # the right arm's third joint
    assert out["start_stage"] == "R3b" and out["end_stage"] == "R4"


def test_a_demand_just_below_the_cap_is_not_at_it():
    D = _demand(20)
    D[:, 0] = CAP - 2e-6  # below the cap by more than eps
    out = tc.torque_at_cap_runs(D, ["S0"] * 20, cap_Nm=CAP, eps=1e-6)
    assert out["max_run_steps"] == 0 and out["arm"] is None and out["joint"] is None and out["first_step"] is None
    assert out["total_steps_at_cap"] == 0


def test_ties_go_to_the_run_that_starts_first():
    D = _demand(20)
    D[2:5, 0] = CAP
    D[10:13, 8] = CAP
    out = tc.torque_at_cap_runs(D, ["P1"] * 20, first_step=0, cap_Nm=CAP)
    assert out["max_run_steps"] == 3 and out["arm"] == "left" and out["joint"] == 1 and out["first_step"] == 2


def test_the_torque_run_refuses_a_bad_shape_or_a_stage_list_of_the_wrong_length():
    with pytest.raises(ValueError):
        tc.torque_at_cap_runs(np.zeros((5, 13)), ["S0"] * 5)
    with pytest.raises(ValueError):
        tc.torque_at_cap_runs(np.zeros((5, 14)), ["S0"] * 4)
    bad = np.zeros((2, 14))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        tc.torque_at_cap_runs(bad, ["S0", "S0"])
