# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the bolster path (scripts/elrobot/twoarm/tofu_record.py, coder 2, 2026-11-14; the code lead's (c), records row 8): the tofu's
bodies against the layout's bolster and handle boxes in the knife frame, at each R3b and R4 tick, planned and actual; the bolster clearance at
a pose; and the blade-axis deviation of the actual knife from the planned one. The boxes are the crash-check layout's knife.bolster_box_knife_m
and knife.handle_box_knife_m (in metres, embedded here so the test does not read the layout file)."""

import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import tofu_bolster as tb  # noqa: E402
import tofu_record as tr  # noqa: E402

BOXES = {"bolster": {"x": [-0.012, 0.0], "y": [-0.006, 0.006], "z": [0.012, 0.045]},
         "handle": {"x": [-0.122, -0.012], "y": [-0.008, 0.008], "z": [0.021, 0.045]}}
IDENTITY = np.eye(4)


def _box(x, y, z):
    return tb.box_corners({"x": list(x), "y": list(y), "z": list(z)})


def _translation(t):
    M = np.eye(4)
    M[:3, 3] = t
    return M


def test_a_body_a_centimetre_past_the_bolster_face_is_8_cm_from_the_bolster_and_the_bolster_is_the_part():
    body = _box([0.08, 0.10], [-0.05, 0.05], [0.0, 0.03])  # the bolster face is at x = 0; the body's near face at x = 0.08
    series = tr.bolster_path_series([IDENTITY], [[("tofu box", body)]], BOXES)
    mm, part, label = series[0]
    assert mm == pytest.approx(80.0, abs=1e-6) and part == "bolster" and label == "tofu box"


def test_a_body_that_overlaps_the_bolster_is_at_distance_zero():
    body = _box([-0.005, 0.02], [-0.02, 0.02], [0.0, 0.03])  # its x range reaches into the bolster's, and y and z overlap
    series = tr.bolster_path_series([IDENTITY], [[("tofu box", body)]], BOXES)
    assert series[0][0] == pytest.approx(0.0, abs=1e-9) and series[0][1] == "bolster"


def test_the_least_over_the_bodies_is_taken_with_its_body_label():
    far = _box([0.10, 0.12], [-0.05, 0.05], [0.0, 0.03])
    near = _box([0.03, 0.05], [-0.05, 0.05], [0.0, 0.03])
    series = tr.bolster_path_series([IDENTITY], [[("tofu box", far), ("piece 1", near)]], BOXES)
    assert series[0][0] == pytest.approx(30.0, abs=1e-6) and series[0][2] == "piece 1"


def test_an_index_with_no_knife_pose_or_no_body_is_none():
    body = _box([0.08, 0.10], [-0.05, 0.05], [0.0, 0.03])
    assert tr.bolster_path_series([None, IDENTITY], [[("tofu box", body)], None], BOXES) == [None, None]


def test_the_handle_is_measured_too_and_the_nearer_box_is_the_part():
    body = _box([-0.18, -0.152], [-0.02, 0.02], [0.0, 0.03])  # on the handle's side: its far face is 30 mm from the handle's near face at -0.122
    series = tr.bolster_path_series([IDENTITY], [[("tofu box", body)]], BOXES)
    assert series[0][1] == "handle" and series[0][0] == pytest.approx(30.0, abs=1e-6)  # the bolster is 138 mm away, so the handle is the part


def test_the_path_record_gives_the_least_distance_with_its_tick_phase_and_counts():
    series = [None, (5.0, "bolster", "tofu box"), (2.0, "handle", "piece 0")]
    rec = tr.bolster_path_record(series, [30, 31, 32], ["R3b", "R3b", "R4"])
    assert rec == {"min_mm": 2.0, "tick": 32, "phase": "R4", "part": "handle", "body": "piece 0", "measured": 2, "unmeasured": 1}
    empty = tr.bolster_path_record([None, None], [30, 31], ["R3b", "R3b"])
    assert empty["min_mm"] is None and empty["tick"] is None and empty["unmeasured"] == 2


def test_the_clearance_at_a_pose_is_the_smallest_knife_frame_x_past_the_face():
    before = _box([-0.003, 0.05], [-0.02, 0.02], [0.0, 0.03])
    past = _box([0.004, 0.05], [-0.02, 0.02], [0.0, 0.03])
    assert tr.bolster_clearance_at(before, IDENTITY, 0.0) == pytest.approx(-3.0, abs=1e-9)
    assert tr.bolster_clearance_at(past, IDENTITY, 0.0) == pytest.approx(4.0, abs=1e-9)


def test_the_blade_axis_deviation_counts_only_the_motion_along_the_axis():
    planned = [_translation([0.0, 0.0, 0.1]), _translation([0.0, 0.0, 0.2]), _translation([0.0, 0.0, 0.3])]
    actual = [_translation([0.0, 0.0, 0.1]), _translation([0.003, 0.0, 0.2]), _translation([0.0, 0.0, 0.3])]
    rec = tr.blade_axis_record(planned, actual, np.array([1.0, 0.0, 0.0]), [30, 31, 32], ["R3b", "R3b", "R4"])
    assert rec == {"max_mm": pytest.approx(3.0), "tick": 31, "phase": "R3b"}
    off_axis = tr.blade_axis_record(planned, actual, np.array([0.0, 1.0, 0.0]), [30, 31, 32], ["R3b", "R3b", "R4"])
    assert off_axis["max_mm"] == pytest.approx(0.0, abs=1e-12)


def test_the_blade_axis_record_is_none_while_a_pair_has_no_pose():
    planned = [_translation([0.0, 0.0, 0.1]), _translation([0.0, 0.0, 0.2])]
    actual = [_translation([0.0, 0.0, 0.1]), None]
    assert tr.blade_axis_record(planned, actual, np.array([1.0, 0.0, 0.0]), [30, 31], ["R3b", "R3b"]) is None
    assert tr.blade_axis_record(planned, actual[:1], np.array([1.0, 0.0, 0.0]), [30], ["R3b"]) is None  # lengths differ
