# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-text checks of the runner's C10 wiring (scripts/elrobot/twoarm/episode_tofu.py, coder 2, 2026-11-14; the code lead's 5.16–5.17): the
press summary takes the episode's own stiffness from its samples (k_measured_N_mm), the planning stiffness of the batch (PRESS_K_NMM) is
recorded beside it as k_planning_N_mm and is not used by any record, the flat stretches' slope is the second column, and the left kp this run
used is recorded (the kp rule is retired, design 5.30). No CPU test boots the runner, so the call sites and the json keys are checked here; the numbers are checked in
tests/test_elrobot_press_stiffness.py."""

from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"


def _src():
    return (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")


def test_the_summary_takes_the_episodes_own_stiffness_and_the_planning_one_is_only_recorded():
    src = _src()
    assert 'press_control.summary(press["state"], press["plan"], k_planning_nmm=press_k)' in src
    assert "k_measured_nmm=" not in src  # the old keyword meant the planning stiffness; it is gone from the runner
    assert '"k_planning_N_mm": press_k' in src  # the batch's stiffness, beside the measured one
    assert '"k_measured_N_mm": press_summary["k_measured_N_mm"]' in src


def test_the_flat_stretch_slope_is_the_second_column_of_the_press_record():
    src = _src()
    assert 'press_summary["flat_slope"] = press_control.flat_slope_record(list(rec["press_stage"]), list(rec["press_h_mm"]),' in src
    assert "list(rec[\"press_force_N\"])," in src
    assert 'press["plan"].f_lo_n' in src


def test_the_left_kp_this_run_used_is_recorded_and_no_kp_rule_remains_in_the_code():
    src = _src()
    assert 'press_summary["left_kp_N_m_per_rad"] = LEFT_KP' in src  # the value in force, not the default constant
    code = [line for line in src.splitlines() if not line.lstrip().startswith("#")]
    assert not any("kp_rule" in line for line in code)  # the retired rule's record is gone from the code (the comments may name it)


def test_the_plan_is_the_two_speed_press_with_or_without_a_batch_stiffness_and_the_record_names_its_source():
    src = _src()
    assert "press_control.PressPlan.v2(press_k) if press_k is not None else press_control.PressPlan.v2_first_episode()" in src
    assert src.count('("measured_v2" if press_k is not None else "first_episode_v2")') == 2  # the press record and the first look


def test_the_press_step_record_is_guarded_and_is_not_made_from_a_contact_record_that_was_cut():
    # the contact record keeps its first ROW_CAP rows: a cut record has no window at its end, so the check comes before the call, and the error
    # names the row count and the cap (research 3's conditions 2 to 4 are then not read from a wrong record)
    src = _src()
    block = src[src.index("    def press_step_block():"):src.index('    meta["record_errors"] = record_errors')]
    assert 'tofu_record.guarded_record(record_errors, "press_step_record", press_step_block, default=None)' in src
    assert 'meta["press"]["step_record"] =' in src
    assert block.index('if contact_info["truncated"]:') < block.index("tofu_record.press_step_record(")
    assert 'raise ValueError(f"the contact record kept' in block and "contact_info['cap']" in block


def test_the_camera_frames_are_guarded_read_with_the_limits_of_tofu_thresholds_and_reach_the_facts_and_the_record():
    src = _src()
    assert 'tofu_record.guarded_record(record_errors, "camera_frames", camera_frames_block, default=None)' in src
    for key in ("camera_black_mean", "camera_flat_std", "camera_occluded_channel_max", "camera_occluded_fraction"):
        assert f'tofu_thresholds.THRESHOLDS["{key}"]' in src
    assert "record_errors=record_errors, camera_frames=camera_frames_out)" in src
    assert 'meta["camera_frames"] = camera_frames_out' in src
    assert "np.zeros((0, IMG, IMG, 3), dtype=np.uint8)" in src  # an episode with no tick has no frame: the counts are zero


def test_the_runner_says_22_kinds_where_it_counts_them():
    src = _src()
    assert "21 kinds" not in src and "21 names" not in src
    assert "the 22 kinds in the evaluator's judging order" in src


def test_the_step_record_binds_to_the_real_contact_columns_and_an_empty_episode_is_a_result_not_an_error():
    import sys

    import numpy as np

    sys.path.insert(0, str(TWOARM))
    import press_contact  # noqa: E402
    import tofu_record  # noqa: E402

    assert set(tofu_record.PRESS_READ_COLUMNS) <= set(press_contact.ROW_COLUMNS)
    rows = np.zeros((0, len(press_contact.ROW_COLUMNS)), dtype=np.float32)
    empty = tofu_record.press_step_record([], rows, press_contact.ROW_COLUMNS, {"Gripper_Jaw_01_v1_1": 1, "Gripper_Jaw_02_v1_1": 2})
    assert empty["available"] is False and "P4" in empty["reason"]
