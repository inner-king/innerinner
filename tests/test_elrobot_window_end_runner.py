# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-text checks of the runner's visual window end (scripts/elrobot/twoarm/episode_tofu.py, coder 2, 2026-11-14; OUTCOME spec 2 and 4): the
visual block cuts the window at the end event before any gap is read, passes the end event to the record, and the json note names it. The
GPU run is not here; the record's arithmetic is in tests/test_elrobot_window_end.py."""

from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"


def _src():
    return (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")


def _visual_block(src):
    begin = src.index("    def visual_block():")
    return src[begin:src.index('    visual_out = tofu_record.guarded_record(record_errors, "visual_penetration", visual_block, default=None)')]


def test_the_visual_block_cuts_the_window_at_the_end_event_before_any_gap_is_read():
    block = _visual_block(_src())
    cut = block.index('window, window_ended_by, not_reached = tofu_record.visual_window_end([g["tofu"] for g in geom_steps], window, steps_per_tick)')
    gaps = block.index('gaps, parts, unmeasured, failed, first = tofu_record.visual_gap_by_step(visual, gap_poses["left"], gap_poses["right"], bodies, window)')
    assert block.index("window = [] if p2b is None") < cut < gaps  # unmeasured counts the steps inside the window only, never the ones after the end


def test_the_record_names_the_end_event_and_the_json_says_the_window_stops_at_the_second_accepted_cut():
    src = _src()
    assert "window_ended_by=window_ended_by, steps_not_reached=not_reached)" in _visual_block(src)
    assert "from the first P2b tick to the end, or to the second accepted cut (window_ended_by) when there is one" in src
