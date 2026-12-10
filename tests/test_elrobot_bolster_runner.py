# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-text checks of the runner's bolster path (scripts/elrobot/twoarm/episode_tofu.py, coder 2, 2026-11-14; the code lead's (c), records row 8):
the block reads the layout's bolster and handle boxes, pairs the actual R3b and R4 ticks with the top variant's planned rows of the same phases,
takes the planned clearance at the actual first touch, measures the blade-axis deviation along the declared edge, and writes meta["bolster_path"].
The numbers are checked in tests/test_elrobot_bolster_path.py."""

from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"


def _src():
    return (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")


def _block(src):
    begin = src.index("# --- 두부 전용 begin: bolster path record ---")
    return src[begin:src.index("# --- 두부 전용 end: bolster path record ---")]


def test_the_block_reads_the_layout_boxes_and_measures_the_actual_and_the_planned_paths_at_r3b_and_r4():
    block = _block(_src())
    assert 'lay["knife"]["bolster_box_knife_m"]' in block and 'lay["knife"]["handle_box_knife_m"]' in block
    assert 'phase_name_of_code.get(rec["phase"][t]) in ("R3b", "R4")' in block
    assert 'top = press_plan["variants"]["top"]' in block and 'nm in ("R3b", "R4")' in block
    assert "tofu_record.bolster_path_series(a_mats, a_bodies, boxes)" in block
    assert "tofu_record.bolster_path_series(p_mats, p_bodies, boxes)" in block


def test_the_planned_clearance_is_taken_at_the_actual_first_touch_or_the_least_planned_distance():
    block = _block(_src())
    assert 'knife_out[1]["first_touch_tick"]' in block
    assert "ticks.index(touch_tick)" in block
    assert "the least planned distance" in block  # the fallback when nothing touches on R3b and R4
    assert "tofu_record.bolster_clearance_at(box_p, p_mats[k_clear], face_x)" in block


def test_the_blade_axis_is_the_declared_edge_in_the_first_actual_knife_frame():
    block = _block(_src())
    assert 'edge = cut_rule.edge_fields(knife)["edge_axis"]' in block
    assert "np.asarray(a_mats[0], dtype=float)[:3, :3] @ np.asarray(edge, dtype=float)" in block
    assert "tofu_record.blade_axis_record(p_mats, a_mats, axis, ticks, phases)" in block


def test_the_record_is_guarded_and_written_to_the_json():
    src = _src()
    assert '"bolster_path", bolster_path_block, default=None' in src
    assert 'meta["bolster_path"] = bolster_path_out' in src
