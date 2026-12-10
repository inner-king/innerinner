# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the modelled arm torque (scripts/elrobot/twoarm/effort_model.py, coder 2, 2026-11-13)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "effort_model", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "effort_model.py")
em = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(em)


def test_demand_is_the_drive_model_and_the_output_is_clipped():
    out, dem = em.modelled_torque(q_target=0.10, q=0.0, qdot=0.5, ff=0.2)
    assert dem == pytest.approx(80.0 * 0.10 - 5.0 * 0.5 + 0.2)  # 7.7 N·m
    assert out == pytest.approx(2.94)  # clipped to the stall torque
    out2, dem2 = em.modelled_torque(q_target=0.0, q=0.001, qdot=0.0, ff=-0.5)
    assert dem2 == pytest.approx(-0.58) and out2 == pytest.approx(-0.58)


def test_finite_difference_is_zero_before_the_first_step():
    assert np.allclose(em.finite_difference([1.0, 2.0], None, 1 / 120), [0.0, 0.0])
    assert em.finite_difference([0.012], [0.0], 1 / 120) == pytest.approx([1.44])


def test_over_time_counts_steps_above_each_level():
    dt = 1 / 120
    v = np.zeros((240, 2))
    v[:60, 0] = 1.0  # 0.5 s above 0.98 only
    v[:12, 1] = 3.0  # 0.1 s above all three levels
    t = em.over_time_s(v, dt)
    assert t[0.98][0] == pytest.approx(0.5) and t[1.96][0] == pytest.approx(0.0)
    assert t[0.98][1] == pytest.approx(0.1) and t[2.94][1] == pytest.approx(0.1)


def test_at_limit_counts_the_saturated_output():
    dt = 1 / 120
    out = np.array([[2.94, 1.0], [-2.94, 1.0], [2.0, 1.0]])
    assert em.at_limit_s(out, dt)[0] == pytest.approx(2 * dt)
    assert em.at_limit_s(out, dt)[1] == pytest.approx(0.0)
