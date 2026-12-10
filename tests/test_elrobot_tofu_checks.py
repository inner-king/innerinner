# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the tofu's simulator checks (scripts/elrobot/twoarm/tofu_checks.py, coder 2, 2026-11-14): the blade's alignment
with the tofu's long side, the blade-axis offset, the bolster clearance, the other-shape contact, and the bolster-risk reasons."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))  # tofu_checks imports tofu_bolster, which lives beside it
_spec = importlib.util.spec_from_file_location("tofu_checks", TWOARM / "tofu_checks.py")
tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tc)

SIZE = (0.09631534906748102, 0.09183567831794304, 0.030)  # the asset's local x, y, z (tofu_spec's size; the test's own copy)
CUT = ((-0.0209, 0.1743), (0.0709, 0.1743))  # a horizontal cut on the board: the blade normal is world +y
C_TOFU = [0.025, 0.150, -0.045]
ASSET_YAW_90 = [0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]  # local x -> world +y: the 96.3 mm side along the blade's normal


def yaw_quat(deg):
    """A rotation of deg about world z, xyzw (scalar last)."""
    return [0.0, 0.0, math.sin(math.radians(deg) / 2), math.cos(math.radians(deg) / 2)]


# the knife frame: 180 deg about z, so its x axis is world -x (the blade's tip toward -x); origin placed so the tofu centre is at knife x 0.05
KNIFE_Q = [0.0, 0.0, 1.0, 0.0]
KNIFE_P = [0.075, 0.170, -0.060]


def test_the_quaternion_is_xyzw_scalar_last():
    r = tc.quat_matrix([0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)])  # 90 deg about z
    assert np.allclose(r[:, 0], [0.0, 1.0, 0.0], atol=1e-12)
    scalar_first = [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]  # the same rotation written w, x, y, z
    assert not np.allclose(tc.axis_x_world(scalar_first), [0.0, 1.0, 0.0])


def test_a_zero_quaternion_is_refused():
    with pytest.raises(ValueError):
        tc.quat_matrix([0.0, 0.0, 0.0, 0.0])


def test_the_long_side_of_the_nominal_placement_is_world_y():
    assert np.allclose(tc.long_side_xy(ASSET_YAW_90), [0.0, 1.0], atol=1e-9)


def test_blade_alignment_passes_at_nominal_and_at_0_8_deg_and_fails_at_1_2_deg():
    a0 = tc.blade_alignment(ASSET_YAW_90, *CUT)
    assert a0["pass"] and a0["angle_deg"] == pytest.approx(0.0, abs=1e-6)
    a08 = tc.blade_alignment(yaw_quat(90.8), *CUT)
    assert a08["pass"] and a08["angle_deg"] == pytest.approx(0.8, abs=1e-6)
    a12 = tc.blade_alignment(yaw_quat(91.2), *CUT)
    assert not a12["pass"] and a12["angle_deg"] == pytest.approx(1.2, abs=1e-6)


def test_the_alignment_is_by_lines_so_a_flipped_tofu_or_a_reversed_cut_still_passes():
    assert tc.blade_alignment(yaw_quat(270.0), *CUT)["angle_deg"] == pytest.approx(0.0, abs=1e-6)
    assert tc.blade_alignment(ASSET_YAW_90, (0.0709, 0.1743), (-0.0209, 0.1743))["pass"]


def test_the_blade_axis_offset_is_zero_at_the_cut_point_and_signed_in_mm():
    centre = C_TOFU
    assert tc.blade_axis_offset_mm(KNIFE_P, KNIFE_Q, centre, 0.0500) == pytest.approx(0.0, abs=1e-9)
    assert tc.blade_axis_offset_mm(KNIFE_P, KNIFE_Q, centre, 0.0425) == pytest.approx(7.5, abs=1e-9)
    assert tc.blade_axis_offset_mm(KNIFE_P, KNIFE_Q, centre, 0.0500 + 0.0065) == pytest.approx(-6.5, abs=1e-9)


def test_the_blade_axis_offset_is_recorded_and_is_not_a_bolster_risk_reason():
    # design 5.24: two reasons only. The offset is recorded in the outcome's details (axis_offset_mm), not judged here.
    assert tc.bolster_risk_reasons(5.0, [], ["knife_blade"]) == []


def test_the_bolster_clearance_is_the_nearest_corner_minus_the_face_with_sign():
    x_min = 0.05 - SIZE[1] / 2  # independent: the asset's y half-extent is the world x half-extent at this yaw
    face_plus_5 = x_min - 0.005
    assert tc.bolster_clearance_mm(KNIFE_P, KNIFE_Q, C_TOFU, ASSET_YAW_90, SIZE, face_plus_5) == pytest.approx(5.0, abs=1e-6)
    assert tc.bolster_clearance_mm(KNIFE_P, KNIFE_Q, C_TOFU, ASSET_YAW_90, SIZE, x_min) == pytest.approx(0.0, abs=1e-6)
    face_minus_2 = x_min + 0.002
    assert tc.bolster_clearance_mm(KNIFE_P, KNIFE_Q, C_TOFU, ASSET_YAW_90, SIZE, face_minus_2) == pytest.approx(-2.0, abs=1e-6)


def test_the_corner_that_matters_follows_the_yaw():
    hx, hy = SIZE[0] / 2, SIZE[1] / 2
    theta = 45.0
    x_min = 0.05 - (hx * abs(math.cos(math.radians(theta))) + hy * abs(math.sin(math.radians(theta))))
    got = tc.bolster_clearance_mm(KNIFE_P, KNIFE_Q, C_TOFU, yaw_quat(theta), SIZE, 0.0)
    assert got == pytest.approx(x_min * 1000.0, abs=1e-6)


def test_a_knife_mesh_other_than_the_blade_touching_the_tofu_is_a_bolster_risk():
    blades = ["knife_blade", "knife_blade_edge"]
    assert tc.other_shape_touch(["knife_blade"], blades) is False
    assert tc.other_shape_touch([], blades) is False
    assert tc.other_shape_touch(["knife_blade", "knife_bolster"], blades) is True
    assert "other_shape_touch" in tc.bolster_risk_reasons(5.0, ["knife_handle"], blades)
    assert tc.bolster_risk_reasons(5.0, ["knife_blade"], blades) == []


def test_a_negative_bolster_clearance_is_a_bolster_risk_reason():
    assert tc.bolster_risk_reasons(-0.5, [], ["knife_blade"]) == ["bolster_clearance_negative"]


def test_the_bolster_clearance_refuses_a_face_that_the_layout_does_not_give():
    with pytest.raises(ValueError, match="research 1"):
        tc.bolster_clearance_mm(KNIFE_P, KNIFE_Q, C_TOFU, ASSET_YAW_90, SIZE, None)
