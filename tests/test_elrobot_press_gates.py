# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the press gate and the joint-limit record (scripts/elrobot/twoarm/press_gates.py, coder 2, 2026-11-14; C7 and C8): each of the
gate's six conditions as a passing and a failing case, the tofu's move and turn, the joint-limit run boundary (12 steps pass, 13 fail), the order
of the verdict, and the failure kinds named in the design. Condition 4 is the jaws' footprints (design 5.15): its own tests are in
test_elrobot_gate4_footprints.py. The old face spot's geometry is kept with its test, though the gate no longer uses it."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import press_gates as pg  # noqa: E402

#: A stand-in footprint for these tests: a 10 mm square around the press point (mm, tofu frame). The real footprints are tested apart.
SQUARE = {"square": np.array([[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]])}


def _ok_gate(**over):
    """A gate that passes on every condition, with the keyword overrides applied."""
    args = dict(force_window_N=np.full(60, 0.35), f_lo_N=0.2, f_hi_N=0.5, move_mm=0.2, yaw_deg=0.1,
                contact_normals=[[0.0, 0.0, 1.0]] * 3, contact_points=[[0.0, 0.0, 0.0]] * 3, face_centre=[0.0, 0.0, 0.0], face_yaw_deg=0.0,
                other_link_touch=False, arm_hit=False, footprints=SQUARE)
    args.update(over)
    return pg.evaluate_gate(**args)


def test_the_gate_passes_when_every_condition_holds():
    gate = _ok_gate()
    assert gate["passed"] and gate["failure"] is None
    assert all(c["passed"] for c in gate["conditions"].values())


def test_the_force_condition_needs_the_mean_in_range_and_ninety_percent_of_the_samples():
    assert _ok_gate(force_window_N=np.full(60, 0.6))["failure"] == "press_force_out_of_range"  # the mean above F_hi
    low = np.full(60, 0.35)
    low[:7] = 0.1  # 53 of 60 samples in range: 88 % < 90 %
    assert _ok_gate(force_window_N=low)["failure"] == "press_force_out_of_range"
    edge = np.full(60, 0.35)
    edge[:6] = 0.1  # 54 of 60: 90 %, the mean stays in range
    assert _ok_gate(force_window_N=edge)["passed"]


def test_the_tofu_must_stay_within_one_millimetre_and_one_degree():
    assert _ok_gate(move_mm=1.2)["failure"] == "press_slip"
    assert _ok_gate(yaw_deg=1.5)["failure"] == "press_slip"
    assert _ok_gate(move_mm=1.0, yaw_deg=1.0)["passed"]


def test_a_contact_normal_must_be_within_twenty_degrees_of_vertical():
    tilted = np.radians(25.0)
    side = [[np.sin(tilted), 0.0, np.cos(tilted)]]
    assert _ok_gate(contact_normals=side)["failure"] == "press_off_face"
    assert _ok_gate(contact_normals=[[np.sin(np.radians(18.0)), 0.0, np.cos(np.radians(18.0))]])["passed"]
    assert _ok_gate(contact_normals=[[0.0, 0.0, -1.0]])["passed"]  # the sign is not used


def test_a_contact_point_must_lie_within_a_millimetre_of_the_footprints():
    assert _ok_gate(contact_points=[[0.0059, 0.0, 0.0]])["passed"]  # 0.9 mm outside the square's 5 mm half side: within 1 mm
    assert _ok_gate(contact_points=[[0.0060, 0.0, 0.0]])["passed"]  # exactly 1 mm outside: passes
    assert _ok_gate(contact_points=[[0.0061, 0.0, 0.0]])["failure"] == "press_off_face"  # 1.1 mm outside
    assert _ok_gate(contact_points=[[0.0065, 0.0, 0.0]])["failure"] == "press_off_face"  # 1.5 mm outside


def test_the_old_spot_geometry_is_kept_for_its_record():
    """The planned end-face spot of the old condition 4 (6 x 18.8 mm, turned with the tofu's yaw). The gate does not use it any more; its
    geometry stays with its test."""
    point_x = [[0.009, 0.0, 0.0]]
    point_y = [[0.0, 0.009, 0.0]]
    assert pg.outside_face_mm(point_y, [0.0, 0.0, 0.0], 90.0)[0] == pytest.approx(6.0, abs=1e-6)
    assert pg.outside_face_mm(point_x, [0.0, 0.0, 0.0], 90.0)[0] == pytest.approx(0.0, abs=1e-9)
    assert pg.outside_face_mm(point_x, [0.0, 0.0, 0.0], 0.0)[0] == pytest.approx(6.0, abs=1e-6)


def test_no_other_left_link_and_no_two_arm_contact():
    assert _ok_gate(other_link_touch=True)["failure"] == "press_off_face"
    assert _ok_gate(arm_hit=True)["failure"] == "arm_collision"


def test_the_first_failing_condition_gives_the_verdict():
    gate = _ok_gate(force_window_N=np.full(60, 0.6), move_mm=5.0, arm_hit=True)
    assert gate["failure"] == "press_force_out_of_range"  # condition 1 comes before 2 and 6
    gate = _ok_gate(move_mm=5.0, other_link_touch=True)
    assert gate["failure"] == "press_slip"


def test_track_extent_measures_the_move_and_the_turn_from_the_reference_pose():
    centres = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.002, 0.0, 0.0], [0.002, 0.0, 0.0]])
    quats = np.array([Rot.identity().as_quat()] * 4)
    move, yaw = pg.track_extent(centres, quats, ref=0)
    assert move == pytest.approx(2.0) and yaw == pytest.approx(0.0, abs=1e-9)
    turned = [Rot.from_euler("z", a, degrees=True).as_quat() for a in (0.0, 0.5, 2.0)]
    move, yaw = pg.track_extent(np.zeros((3, 3)), np.array(turned), ref=0)
    assert move == pytest.approx(0.0) and yaw == pytest.approx(2.0, abs=1e-6)
    assert pg.track_extent(centres, quats, ref=2) == (0.0, 0.0)  # the reference is the last tick: nothing after it moves


def test_the_tilt_is_measured_from_vertical_without_a_sign():
    assert pg.tilt_from_vertical_deg([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]) == pytest.approx([0.0, 0.0])
    assert pg.tilt_from_vertical_deg([[1.0, 0.0, 0.0]]) == pytest.approx([90.0])
    assert pg.tilt_from_vertical_deg(np.zeros((0, 3))).size == 0


def test_the_joint_limit_fails_on_thirteen_steps_at_the_limit_and_not_on_twelve():
    lo, hi = np.full(7, -1.0), np.full(7, 1.0)
    run12 = np.zeros((40, 7))
    run12[5:17, 2] = 1.0 - 0.0005  # twelve steps within 0.001 rad of the upper limit
    assert not pg.joint_limit_record(run12, lo, hi)["failed"]
    run13 = np.zeros((40, 7))
    run13[5:18, 2] = 1.0 - 0.0005
    rec = pg.joint_limit_record(run13, lo, hi)
    assert rec["failed"] and rec["longest_run_steps"][2] == 13 and rec["total_steps"][2] == 13


def test_the_joint_limit_counts_both_limits_and_the_total_near_a_limit():
    lo, hi = np.full(7, -1.0), np.full(7, 1.0)
    q = np.zeros((30, 7))
    q[0:4, 0] = -1.0  # the lower limit, four steps
    q[10:12, 0] = -1.0  # a second run of two: the longest stays four
    q[20:30, 6] = 0.99  # ten steps, 0.01 rad from the limit: not within 0.001 rad, not a run
    rec = pg.joint_limit_record(q, lo, hi)
    assert rec["longest_run_steps"][0] == 4 and rec["total_steps"][0] == 6
    assert rec["longest_run_steps"][6] == 0 and not rec["failed"]


def test_the_gate_needs_its_force_window():
    with pytest.raises(ValueError):
        pg.evaluate_gate([], 0.2, 0.5, 0.0, 0.0, [], [], [0, 0, 0], 0.0, False, False, SQUARE)


def test_the_outcome_names_the_twenty_two_failure_kinds_and_the_gate_uses_only_those_names():
    import tofu_outcome
    assert len(pg.FAILURE_KINDS) == 22 and len(set(pg.FAILURE_KINDS)) == 22
    assert set(pg.FAILURE_KINDS) == set(tofu_outcome.KINDS)
    used = {"press_force_out_of_range", "press_slip", "press_off_face", "arm_collision", "joint_limit"}
    assert used <= set(pg.FAILURE_KINDS)
    gate = _ok_gate(force_window_N=np.full(60, 0.6))
    assert gate["failure"] in pg.FAILURE_KINDS
