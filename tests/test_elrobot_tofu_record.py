# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the end-of-run records of the two-arm tofu runner (scripts/elrobot/twoarm/tofu_record.py, coder 2, 2026-11-14; the code lead's
review of C6, item 2): an episode that stopped early must still produce its arrays and its json, with each phase it did not reach null and
explained. The runner's block is run here as a pure function on synthetic records of 0, 1, 25 and 60 ticks (stops in the approach, in the press,
and at the gate), and on a full run with R3b. The outcome labels are checked for each kind of stop."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import tofu_plan  # noqa: E402
import tofu_record as tr  # noqa: E402

IMG = 4
MONTAGE = ("S0", "P1", "PRESS", "R3", "L5")
ARM = [f"rev_motor_0{i}" for i in range(1, 8)]


def _ticks_of(phase_codes):
    """The synthetic record of the ticks: one entry per tick for every list the runner appends (the values are plausible, not physical)."""
    T = len(phase_codes)
    rec = {k: [] for k in ("front", "wrist_left", "wrist_right", "state", "action", "action_exec", "ee_left", "ee_right", "knife",
                           "ff_gravity_torque", "torque_model_clipped_mean", "torque_demand_absmax", "phase", "blade_force_N", "stand_in",
                           "jaw_touch", "dart_offset", "knife_edge_min_mm", "knife_edge_step_mm", "piece_pose", "board_pose", "press_stage", "press_force_N", "press_contact",
                           "press_contact_report", "press_face_m", "press_h_mm", "press_side_xy_mm", "press_force_1b_N")}
    for t, code in enumerate(phase_codes):
        rec["front"].append(np.zeros((IMG, IMG, 3), np.uint8))
        rec["wrist_left"].append(np.zeros((IMG, IMG, 3), np.uint8))
        rec["wrist_right"].append(np.zeros((IMG, IMG, 3), np.uint8))
        rec["state"].append(np.full(16, float(t)))
        rec["action"].append(np.full(16, 0.1))
        rec["action_exec"].append(np.full(16, 0.2))
        rec["ee_left"].append(np.zeros(7))
        rec["ee_right"].append(np.zeros(7))
        rec["knife"].append(np.zeros(7))
        rec["ff_gravity_torque"].append(np.zeros(16))
        rec["torque_model_clipped_mean"].append(np.zeros(16))
        rec["torque_demand_absmax"].append(np.zeros(16))
        rec["phase"].append(int(code))
        rec["blade_force_N"].append(0.0)
        rec["stand_in"].append(np.zeros(7))
        rec["jaw_touch"].append(np.array([False, False]))
        rec["dart_offset"].append(np.zeros((2, 2)))
        rec["knife_edge_min_mm"].append(5.0 if code == 8 else float("nan"))
        rec["knife_edge_step_mm"].append(list(np.full(12, 5.0 if code == 8 else np.nan)))
        rec["piece_pose"].append(np.full((2, 7), np.nan))
        rec["board_pose"].append(np.full(7, np.nan))
        rec["press_stage"].append("P1" if code == 1 else "")
        rec["press_force_N"].append(0.3 if code == 12 else float("nan"))
        rec["press_contact"].append(bool(code == 12))
        rec["press_contact_report"].append(bool(code == 12))
        rec["press_face_m"].append(np.zeros(3))
        rec["press_h_mm"].append(1.0 if code == 12 else float("nan"))
        rec["press_side_xy_mm"].append(np.zeros(2))
        rec["press_force_1b_N"].append(0.3 if code == 12 else float("nan"))
    return rec


def _phase_codes(*runs):
    """The phase code of each tick, from (code, ticks) runs."""
    out = []
    for code, n in runs:
        out += [code] * n
    return out


def _record(phase_codes, stopped):
    rec = _ticks_of(phase_codes)
    T = len(phase_codes)
    steps = T * 12  # twelve physics steps per tick
    demand = np.full((steps, 14), 0.5)
    clipped = np.full((steps, 14), 0.0)
    settle = np.full((60, 14), 0.1)
    phase_start, phases_run = {}, []
    for t, code in enumerate(phase_codes):
        for _c, name, _n in tofu_plan.PHASES:
            if _c == code and name not in phase_start:
                phase_start[name] = t
                phases_run.append(name)
    return tr.episode_record(rec, demand, clipped, settle, 12, 1.0 / 120.0, tofu_plan.PHASES, phase_start, phases_run, stopped, ARM, IMG,
                             8, 10, 3, "the R3b end pose h0", MONTAGE)


SCENARIOS = {
    "tick0_no_tick_ran": ((), "press_no_contact"),
    "tick1_one_approach_tick": (_phase_codes((0, 1)), "press_early_contact"),
    "tick25_in_the_approach": (_phase_codes((0, 3), (1, 15), (2, 7)), "press_early_contact"),
    "tick60_in_the_press": (_phase_codes((0, 3), (1, 15), (2, 10), (12, 32)), "press_slip"),
}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_a_stopped_episode_writes_its_arrays_and_a_json_with_every_phase_explained(name):
    codes, stopped = SCENARIOS[name]
    result = _record(list(codes), stopped)
    T = len(codes)
    assert result["T"] == T
    arrays = result["arrays"]
    assert arrays["state"].shape == (T, 16) and arrays["phase"].shape == (T,)
    assert arrays["images_front"].shape == (T, IMG, IMG, 3)
    assert arrays["torque_demand_steps"].shape == (T * 12, 14)
    assert arrays["press_force_1b_N"].shape == (T,)
    assert arrays["press_contact_report"].shape == (T,) and arrays["press_contact_report"].dtype == bool
    assert len(result["montage_ticks"]) == (0 if T == 0 else len(MONTAGE))
    assert all(0 <= t < max(T, 1) for t in result["montage_ticks"])
    json.dumps({k: v for k, v in result.items() if k != "arrays"}, default=str)  # the json of the stopped episode is written
    reached = {p["name"]: p for p in result["phases"]}
    for p in result["phases"]:
        if p["name"] not in result["phases_run"]:
            assert p["start_tick"] is None and p["reason"], p  # a phase that did not run is null and says why
    if stopped:
        assert reached["R3b"]["start_tick"] is None and "stopped" in reached["R3b"]["reason"]
    assert result["knife_not_down"] is None and result["knife_not_down_reason"]  # R3b did not run
    assert result["r3b_hold"]["first_tick"] is None and result["r3b_hold"]["reason"]
    assert result["effort_over_time"]["left"]["rev_motor_01"]["output_at_limit_s"] == pytest.approx(0.0)


def test_an_episode_with_no_tick_has_empty_arrays_and_zero_effort_and_no_montage():
    result = _record([], "press_no_contact")
    assert result["T"] == 0 and result["montage_ticks"] == [] and result["montage"] == {}
    assert result["arrays"]["state"].shape == (0, 16)
    assert result["arrays"]["dart_offset"].shape == (0, 2, 3)
    assert result["effort_by_stage"] == {}
    assert all(v == 0.0 for v in result["effort_over_time"]["left"]["rev_motor_01"].values() if isinstance(v, float))


def test_a_full_run_reaches_r3b_and_its_verdict_is_a_number():
    codes = _phase_codes((0, 3), (1, 15), (2, 10), (12, 10), (5, 15), (6, 10), (7, 3), (8, 13), (9, 15), (11, 15))
    result = _record(codes, None)
    assert result["knife_not_down"] is not None and result["knife_not_down_reason"] is None
    assert result["r3b_hold"]["first_tick"] is not None and result["r3b_hold"]["reason"] is None
    assert all(p["start_tick"] is not None for p in result["phases"] if p["code"] in (0, 1, 2, 12, 5, 6, 7, 8, 9, 11))
    json.dumps({k: v for k, v in result.items() if k != "arrays"}, default=str)


def test_the_outcome_names_the_stop_and_keeps_every_label():
    assert tr.episode_outcome("press_slip", False, False, False) == ("press_slip", ["press_slip"])
    assert tr.episode_outcome("time_out", True, True, False) == ("time_out", ["time_out", "arm_collision", "joint_limit"])
    assert tr.episode_outcome(None, False, True, True) == ("joint_limit", ["joint_limit"])
    assert tr.episode_outcome(None, False, False, False) == ("force_below_threshold", ["force_below_threshold"])
    assert tr.episode_outcome(None, False, False, True) == (None, [])


def test_the_one_b_force_window_numbers_are_recorded_for_the_gate_window_only():
    steps = np.concatenate([np.full(10, 9.0), np.full(59, 0.5), np.array([0.7])])  # the window is the last 60 samples
    numbers = tr.press_force_1b_window(steps, 60)
    assert numbers["samples"] == 60 and numbers["mean_N"] == pytest.approx((59 * 0.5 + 0.7) / 60, abs=1e-4) and numbers["max_N"] == pytest.approx(0.7)
    assert tr.press_force_1b_window([], 60) == {"mean_N": None, "max_N": None, "samples": 0}


def test_the_runner_guard_is_above_the_controllers_own_longest_press():
    """Two presses through the state machine: one with no contact (it ends by its distance limit, press_no_contact) and one that makes contact at
    F_lo, holds in the window and reaches the gate. Both end within max_press_ticks, so the runner's guard never fires first."""
    import press_control as pc  # noqa: E402

    plan = pc.PressPlan.first_episode()
    limit = pc.max_press_ticks(plan, 1.0)
    st, n = pc.PressState(), 0
    while st.failure is None and st.stage != "GATE":
        st, _ = pc.step(st, pc.Observation(reached=True, side_error_mm=(0.0, 0.0), force_n=0.0, contact=False, vertical_error_mm=0.0), plan)
        n += 1
        assert n <= 10000
    assert st.failure == "press_no_contact" and n <= limit, (n, limit)
    st, n = pc.PressState(), 0
    while st.failure is None and st.stage != "GATE":
        force = 0.35 if st.stage in ("P3", "P4") else (0.25 if st.stage == "P2b" else 0.0)
        st, _ = pc.step(st, pc.Observation(reached=True, side_error_mm=(0.0, 0.0), force_n=force, contact=force > 0.0,
                                           vertical_error_mm=0.0), plan)
        n += 1
        assert n <= 10000
    assert st.stage == "GATE" and n <= limit, (n, limit)


def test_the_knife_step_row_keeps_the_step_order_and_pads_a_short_tick_with_nan():
    row = tr.knife_edge_step_row([3.0, 2.0, 1.0])
    assert len(row) == tr.KNIFE_STEPS_PER_TICK == 12
    assert row[:3] == [3.0, 2.0, 1.0] and all(np.isnan(v) for v in row[3:])
    full = [float(v) for v in range(12)]
    assert tr.knife_edge_step_row(full) == full
    assert all(np.isnan(v) for v in tr.knife_edge_step_row([]))
    with pytest.raises(ValueError):
        tr.knife_edge_step_row(list(range(13)))


def test_the_step_record_has_twelve_columns_and_zero_rows_for_an_episode_with_no_tick():
    assert _record([], "press_no_contact")["arrays"]["knife_edge_step_mm"].shape == (0, 12)
    assert _record(_phase_codes((0, 3), (1, 15), (2, 7)), "press_early_contact")["arrays"]["knife_edge_step_mm"].shape == (25, 12)


def test_the_step_record_agrees_with_the_per_tick_minimum_the_record_already_keeps():
    result = _record(_phase_codes((0, 3), (8, 2)), "press_early_contact")
    steps, per_tick = result["arrays"]["knife_edge_step_mm"], result["arrays"]["knife_edge_min_mm"]
    assert steps.shape == (5, 12) and steps.dtype == np.float32
    assert np.all(np.isnan(steps[:3])) and np.all(steps[3:] == 5.0)  # the R3b ticks hold their twelve steps, the others NaN
    assert per_tick[3] == pytest.approx(5.0) and np.isnan(per_tick[0])


def test_the_runner_writes_one_step_row_per_tick_beside_the_per_tick_minimum():
    src = (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")
    assert 'rec["knife_edge_step_mm"] = []' in src
    assert 'rec["knife_edge_step_mm"].append(tofu_record.knife_edge_step_row(cur["blade_low"]))' in src


def test_the_piece_and_board_pose_arrays_have_their_shapes_and_zero_rows_for_no_tick():
    assert _record([], "press_no_contact")["arrays"]["piece_pose"].shape == (0, 2, 7)
    assert _record([], "press_no_contact")["arrays"]["board_pose"].shape == (0, 7)
    arrays = _record(_phase_codes((0, 3), (12, 2)), "press_slip")["arrays"]
    assert arrays["piece_pose"].shape == (5, 2, 7) and arrays["board_pose"].shape == (5, 7)
    assert np.all(np.isnan(arrays["piece_pose"])) and np.all(np.isnan(arrays["board_pose"]))


def test_the_board_reaction_arrays_have_one_row_per_tick_and_nan_where_the_runner_recorded_nothing():
    arrays = _record(_phase_codes((0, 3), (8, 2)), "press_slip")["arrays"]
    assert arrays["board_force_step_N"].shape == (5, 12, 3) and arrays["board_reaction_N"].shape == (5, 2)
    assert np.all(np.isnan(arrays["board_force_step_N"])) and np.all(np.isnan(arrays["board_reaction_N"]))
    assert _record([], "press_no_contact")["arrays"]["board_force_step_N"].shape == (0, 12, 3)
