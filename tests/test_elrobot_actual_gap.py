# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the actual two-arm gap and the step motion (scripts/elrobot/twoarm/tofu_record.py, coder 2, 2026-11-14; the code lead's request):
the exact gap between two boxes with a known separation, the summaries of a run with steps below 10 mm, an empty run and a run of one step, the
per-step motion bound and its half, and the record-only guard that keeps a failing record from stopping the episode."""

import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import exact_clearance as ec  # noqa: E402
import tofu_record as tr  # noqa: E402


def _box(lo, hi):
    """The eight corners of an axis-aligned box [m]."""
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], dtype=float)


def _pose(dx=0.0):
    """A world pose that moves a link by dx metres along x."""
    T = np.eye(4)
    T[0, 3] = dx
    return T


@pytest.fixture
def exact(tmp_path):
    """Two links, both 2 cm cubes in their own frames: LinkL spans x in [-0.06, -0.04] and LinkR spans x in [0.04, 0.06] at identity poses, so
    their gap is 80 mm."""
    left = _box((-0.06, -0.01, -0.01), (-0.04, 0.01, 0.01))
    right = _box((0.04, -0.01, -0.01), (0.06, 0.01, 0.01))
    path = tmp_path / "hulls.npz"
    ec.write_hulls(path, {"LinkL": {"usd": left, "stl": left[:0], "union": left},
                          "LinkR": {"usd": right, "stl": right[:0], "union": right}}, {"units": "m"})
    return ec.ExactClearance(path, shape="union")


def test_the_gap_between_two_boxes_is_exact_and_names_the_parts_that_realise_it(exact):
    gaps, failed, first = tr.pair_gap_by_step(exact, [{"LinkL": _pose()}], [{"LinkR": _pose()}])
    d, right_part, left_part = gaps[0]
    assert d == pytest.approx(0.08, abs=1e-9) and right_part == "LinkR" and left_part == "LinkL"
    assert failed == 0 and first is None


class _Flaky:
    """Stands in for ExactClearance: one pose set is a flat pair it cannot measure, one raises an error that is not a step's failure."""

    def min_distance(self, left, right, upper_m=None):
        if left == "flat":
            raise RuntimeError("no distance between LinkR and LinkL")
        if left == "bad":
            raise ValueError("a pose with the wrong shape")
        return (0.05, "R", "L")


def test_a_pair_that_cannot_be_measured_is_nan_and_counted_while_other_errors_propagate():
    gaps, failed, first = tr.pair_gap_by_step(_Flaky(), ["ok", "flat", "ok"], ["r", "r", "r"])
    assert failed == 1 and first == "RuntimeError: no distance between LinkR and LinkL"
    assert gaps[0] == (0.05, "R", "L") and np.isnan(gaps[1][0]) and gaps[1][1:] == (None, None)
    with pytest.raises(ValueError):
        tr.pair_gap_by_step(_Flaky(), ["bad"], ["r"])


def test_the_gap_record_names_the_surface_the_hulls_file_and_the_steps_that_failed():
    rec = tr.actual_gap_record([(0.03, "R", "L"), (float("nan"), None, None)], [0, 0], 0.1, steps_failed=1,
                               first_error="RuntimeError: x", hulls_sha256="abc", shape="union")
    assert rec["min_mm"] == pytest.approx(30.0) and rec["tick"] == 0
    assert rec["basis"]["hulls_sha256"] == "abc" and rec["basis"]["shape"] == "union" and rec["basis"]["hulls_file"] == "collider_hulls.npz"
    assert rec["steps_failed"] == 1 and rec["first_error"] == "RuntimeError: x"


def test_the_piece_rows_hold_the_named_pieces_and_nan_for_a_missing_or_uncut_one():
    rows = tr.piece_pose_rows({"a": np.arange(7.0), "c": np.arange(7.0) + 1}, ["a", "b"])
    assert rows.shape == (2, 7) and rows[0] == pytest.approx(np.arange(7.0))
    assert np.all(np.isnan(rows[1]))
    assert np.all(np.isnan(tr.piece_pose_rows({}, [])))  # before the cut there are no names


def test_the_pressing_piece_is_the_largest_by_volume_and_none_without_a_matching_piece():
    assert tr.pressing_piece(["half_0", "half_1"], [1.92e-4, 6.4e-5]) == "half_0"
    assert tr.pressing_piece(["half_0", "half_1"], [1e-5, 6.4e-5]) == "half_1"
    assert tr.pressing_piece([], []) is None and tr.pressing_piece(["a"], [1.0, 2.0]) is None


def test_the_grip_piece_is_the_piece_the_jaws_touch_with_a_positive_impulse_most_often():
    def report(link, body, impulse):
        return {"link": link, "body0": "Gripper/body", "body1": body, "impulse": impulse}

    jaws = ("Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1")
    steps = [[report(jaws[0], "half_tofu_box_0/base", [0.1, 0.0, 0.0])],
             [report(jaws[1], "half_tofu_box_1/base", [0.0, 0.2, 0.0]), report(jaws[1], "half_tofu_box_1/base", [0.0, 0.2, 0.0]),
              report(jaws[1], "half_tofu_box_0/base", [0.0, 0.0, 0.0])],  # a zero impulse does not count
             [report("elbow", "half_tofu_box_0/base", [0.3, 0.0, 0.0])]]  # a link that is not a jaw does not count
    rec = tr.grip_piece_record(steps, jaws, ["half_tofu_box_0", "half_tofu_box_1"])
    assert rec["left_grip_piece"] == "half_tofu_box_1"
    assert rec["reports_by_piece"] == {"half_tofu_box_0": 1, "half_tofu_box_1": 2}
    assert tr.grip_piece_record([], jaws, ["half_tofu_box_0"])["left_grip_piece"] is None


def test_the_gap_record_keeps_the_minimum_its_tick_its_parts_and_the_steps_below_ten_millimetres():
    gaps = [(0.080, "LinkR", "LinkL"), (0.0098, "LinkR", "LinkL"), (0.060, "LinkR", "LinkL")]
    rec = tr.actual_gap_record(gaps, [0, 0, 1], elapsed_s=0.25)
    assert rec["min_mm"] == pytest.approx(9.8) and rec["tick"] == 0
    assert rec["right_part"] == "LinkR" and rec["left_part"] == "LinkL"
    assert rec["steps"] == 3 and rec["steps_below_10mm"] == 1 and rec["elapsed_s"] == pytest.approx(0.25) and rec["hull_fallbacks"] == 0


def test_the_gap_record_of_an_empty_run_and_of_steps_with_no_distance_is_null():
    rec = tr.actual_gap_record([], [], elapsed_s=0.0)
    assert rec["min_mm"] is None and rec["tick"] is None and rec["steps"] == 0 and rec["steps_below_10mm"] == 0
    rec = tr.actual_gap_record([(float("inf"), None, None)], [4], elapsed_s=0.0)
    assert rec["min_mm"] is None and rec["tick"] is None and rec["steps_below_10mm"] == 0


def test_the_gap_record_refuses_a_mismatch_between_steps_and_ticks():
    with pytest.raises(ValueError):
        tr.actual_gap_record([(0.1, "a", "b")], [0, 1], elapsed_s=0.0)


def test_the_step_motion_is_the_left_arms_vertex_move_per_step_and_the_first_step_has_none(exact):
    lefts = [{"LinkL": _pose(0.001 * k)} for k in range(4)]  # the left arm moves 1 mm along x each step
    rights = [{"LinkR": _pose()} for _ in range(4)]
    motion = tr.step_motion_by_step(exact, lefts, rights)
    assert np.isnan(motion[0]) and motion[1:] == pytest.approx([1.0, 1.0, 1.0], abs=1e-9)


def test_the_step_motion_record_gives_the_largest_step_its_tick_and_whether_half_of_it_is_below_two_millimetres():
    rec = tr.step_motion_record([float("nan"), 1.0, 6.0, 2.0], [0, 1, 2, 3])
    assert rec["max_mm"] == pytest.approx(6.0) and rec["tick"] == 2
    assert rec["half_mm"] == pytest.approx(3.0) and rec["half_below_2mm"] is False
    rec = tr.step_motion_record([float("nan"), 1.0, 1.0], [0, 0, 0])
    assert rec["max_mm"] == pytest.approx(1.0) and rec["tick"] == 0
    assert rec["half_mm"] == pytest.approx(0.5) and rec["half_below_2mm"] is True


def test_the_step_motion_record_of_a_run_with_no_step_is_null():
    rec = tr.step_motion_record([float("nan")], [0])
    assert rec["max_mm"] is None and rec["tick"] is None and rec["half_below_2mm"] is None


def test_the_pair_gap_refuses_arms_with_different_numbers_of_steps(exact):
    with pytest.raises(ValueError):
        tr.pair_gap_by_step(exact, [{"LinkL": _pose()}], [])


def test_a_failing_record_takes_its_default_and_is_named_once_per_kind_with_a_count():
    errors = {}
    assert tr.guarded_record(errors, "gap", lambda: 1 / 0, default="none") == "none"
    assert tr.guarded_record(errors, "gap", lambda: 1 / 0, default="none") == "none"
    assert errors == {"gap": {"first_error": "ZeroDivisionError: division by zero", "count": 2}}
    assert tr.guarded_record(errors, "ok", lambda: 3) == 3 and "ok" not in errors
