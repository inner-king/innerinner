# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the left hand's orientation error during P4 (scripts/elrobot/twoarm/press_gates.py orientation_error_deg, coder 2, 2026-11-14;
the code lead's request): a known small rotation reads back in the tofu's own frame (about u, about v, about the vertical), the reading does not
depend on the tofu's yaw, and a plan held exactly reads zero."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import press_gates as pg  # noqa: E402


def _rx(a):
    return Rot.from_rotvec([a, 0.0, 0.0]).as_matrix()


def _ry(a):
    return Rot.from_rotvec([0.0, a, 0.0]).as_matrix()


def _rz(a):
    return Rot.from_rotvec([0.0, 0.0, a]).as_matrix()


def test_a_plan_held_exactly_reads_zero():
    R = Rot.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    assert pg.orientation_error_deg(R, R, 33.0) == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)


def test_a_known_tilt_about_the_tofu_u_axis_reads_back_in_the_u_component():
    R_plan = Rot.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    R_meas = _rx(0.01) @ R_plan  # a 0.01 rad tilt about the world x axis, with yaw 0 the tofu's u axis
    assert pg.orientation_error_deg(R_meas, R_plan, 0.0) == pytest.approx([np.degrees(0.01), 0.0, 0.0], abs=1e-9)


def test_a_known_tilt_about_the_tofu_v_axis_reads_back_in_the_v_component():
    R_plan = np.eye(3)
    assert pg.orientation_error_deg(_ry(0.02) @ R_plan, R_plan, 0.0) == pytest.approx([0.0, np.degrees(0.02), 0.0], abs=1e-9)


@pytest.mark.parametrize("yaw", [0.0, 17.0, 40.107])
def test_the_reading_does_not_depend_on_the_tofu_yaw(yaw):
    """A tilt about the tofu's own u axis is a tilt about u whatever the tofu's yaw: the error is read in the tofu's frame."""
    th = np.radians(yaw)
    R_plan = _rz(th) @ _ry(0.3)
    tilt_about_u = _rz(th) @ _rx(0.01) @ _rz(th).T  # the tofu's u axis is the world x axis turned by the yaw
    assert pg.orientation_error_deg(tilt_about_u @ R_plan, R_plan, yaw) == pytest.approx([np.degrees(0.01), 0.0, 0.0], abs=1e-9)


def test_a_turn_about_the_vertical_reads_in_the_third_component():
    R_plan = np.eye(3)
    assert pg.orientation_error_deg(_rz(0.02) @ R_plan, R_plan, 25.0) == pytest.approx([0.0, 0.0, np.degrees(0.02)], abs=1e-9)
