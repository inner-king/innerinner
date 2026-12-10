# SPDX-License-Identifier: Apache-2.0
"""Source-text checks of the runner's record blocks (scripts/elrobot/twoarm/episode_tofu.py, coder 2, 2026-11-14). No CPU test boots the runner,
so the blocks are checked by their call sites and json keys, as the gate-4 runner checks are: each record goes through its own guard, the
per-step geometry carries the measured gripper angles, the piece and board poses are read per tick, and the json names the record errors."""

from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"


def _src():
    return (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")


def test_the_gap_and_the_motion_have_their_own_guards_behind_one_shared_pose_step():
    src = _src()
    assert 'tofu_record.guarded_record(record_errors, "link_poses", link_poses_by_step' in src
    assert 'guarded_record(record_errors, "actual_gap", lambda: actual_gap_of(gap_poses)' in src
    assert 'guarded_record(record_errors, "step_motion", lambda: step_motion_of(gap_poses)' in src
    assert "physics steps for" in src  # the step count is checked against the ticks before the map is used


def test_the_json_names_the_gap_the_motion_the_pieces_and_the_record_errors():
    src = _src()
    assert 'meta["actual_gap"] = gap_out' in src and 'meta["step_motion"] = motion_out' in src
    assert 'meta["pieces"] = pieces_out' in src
    assert 'meta["record_errors"] = record_errors' in src and 'meta["outcome_incomplete"] = outcome["outcome_incomplete"]' in src


def test_the_piece_and_board_poses_are_read_per_tick_through_the_guard():
    src = _src()
    assert 'rec["board_pose"].append(tofu_record.guarded_record(record_errors, "board_pose"' in src
    assert 'rec["piece_pose"].append(tofu_record.guarded_record(record_errors, "piece_pose", piece_rows_now' in src
    assert "rec[\"piece_pose\"] = []" in src and "rec[\"board_pose\"] = []" in src


def test_the_per_step_geometry_carries_the_measured_gripper_angles():
    src = _src()
    assert '"gears": gears' in src and "gears = [float(jl[dL[JAW_2]]) / GEAR_M_PER_RAD" in src


def test_the_cucumber_range_label_is_replaced_by_the_t1_range():
    src = _src()
    # the copy table's header quotes the removed 1b line in a comment, so only code lines are checked
    assert not any(line.strip().startswith('"threshold_range_n_per_mm"') for line in src.splitlines())
    assert '"force_per_mm_range_N_mm": list(tofu["force_per_mm_range_N_mm"])' in src
