# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the start settle's convergence check (effort_model.settle_check; coder 2, 2026-11-13).

The settle no longer demands an error below a fixed bound. It is converged when the largest joint error has stopped changing
between the last three checks (every 30 physics steps), the last step's joint velocity is tiny, and the last demand is under
the stall limit. A converged start with a residual error above the bound is refused by the runner, not here.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "effort_model", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "effort_model.py")
em = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(em)

DT = 1.0 / 120.0
N_JOINTS = 14
RIGHT_J3 = 9  # the right arm's joint 3 (index 7 + 2)


def history(steps, final_deg, wobble_deg=0.0, decay=0.9, freq=0.6):
    """Positions in degrees, steps + 1 rows (row 0 is the start): joint 3 of the right arm wobbles and settles at final_deg."""
    q = np.zeros((steps + 1, N_JOINTS))
    for k in range(steps + 1):
        q[k, RIGHT_J3] = final_deg + wobble_deg * (decay ** k) * np.cos(freq * k)
    return q


def demand(value=1.0):
    return np.full(N_JOINTS, value)


def test_settle_constants_match_the_agreed_criterion():
    assert em.SETTLE_CHECK_STEPS == 30
    assert em.SETTLE_MIN_CHECKS == 3
    assert em.SETTLE_CHANGE_DEG == 0.02
    assert em.SETTLE_VELOCITY_DEG_S == 0.05
    assert em.SETTLE_RESIDUAL_BOUND_DEG == 1.0


def test_wobble_then_a_steady_offset_is_converged():
    q = history(240, final_deg=-0.354, wobble_deg=0.5, decay=0.9)
    r = em.settle_check(q, np.zeros(N_JOINTS), DT, demand())
    assert r["converged"] is True
    assert r["residual_max_deg"] == pytest_approx(0.354, 1e-3)


def test_a_wobble_that_keeps_going_is_not_converged():
    q = history(240, final_deg=0.0, wobble_deg=0.3, decay=1.0)
    r = em.settle_check(q, np.zeros(N_JOINTS), DT, demand())
    assert r["converged"] is False
    assert r["change_ok"] is False


def test_change_between_the_last_checks_must_be_under_the_bound():
    q = history(240, final_deg=0.354)
    q[200:, RIGHT_J3] = 0.384  # a 0.03 degree step between the checks at 180, 210 and 240
    r = em.settle_check(q, np.zeros(N_JOINTS), DT, demand())
    assert r["converged"] is False
    assert r["change_ok"] is False


def test_the_last_step_velocity_must_be_tiny():
    q = history(240, final_deg=0.354)
    q[-1, RIGHT_J3] = q[-2, RIGHT_J3] + 0.01  # 0.01 degree in one physics step is 1.2 deg/s
    r = em.settle_check(q, np.zeros(N_JOINTS), DT, demand())
    assert r["converged"] is False
    assert r["velocity_ok"] is False


def test_the_last_demand_must_be_under_the_stall_limit():
    q = history(240, final_deg=0.354)
    d = demand(0.5)
    d[RIGHT_J3] = 2.94
    r = em.settle_check(q, np.zeros(N_JOINTS), DT, d)
    assert r["converged"] is False
    assert r["demand_ok"] is False


def test_too_few_steps_for_three_checks_is_not_converged():
    q = history(90, final_deg=0.354)
    r = em.settle_check(q, np.zeros(N_JOINTS), DT, demand())
    assert r["converged"] is False
    assert "checks" in r["reason"]


def test_residual_is_signed_and_its_pd_torque_is_kp_times_it():
    q = history(240, final_deg=-0.354)  # the joint sits 0.354 degrees below its target
    r = em.settle_check(q, np.zeros(N_JOINTS), DT, demand())
    assert r["residual_deg"][RIGHT_J3] == pytest_approx(0.354, 1e-3)
    assert r["residual_pd_nm"][RIGHT_J3] == pytest_approx(80.0 * np.radians(0.354), 1e-3)
    assert r["residual_pd_nm"][RIGHT_J3] == pytest_approx(0.494, 1e-2)


def test_a_converged_residual_above_the_bound_is_flagged_for_the_runner():
    q = history(240, final_deg=1.5)
    r = em.settle_check(q, np.zeros(N_JOINTS), DT, demand())
    assert r["converged"] is True
    assert r["residual_max_deg"] > em.SETTLE_RESIDUAL_BOUND_DEG


def pytest_approx(value, tol):
    """pytest.approx with an absolute tolerance."""
    return pytest.approx(value, abs=tol)
