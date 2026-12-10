# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the total torque limit (effort_model.drive_target_with_ff, variant 4; coder 2, 2026-11-13).

The probe showed that the drive's clamp covers the PD term alone when the feedforward is sent as an effort. Folding the
feedforward into the drive target (q_target + ff / kp) makes the PD term carry it, so the clamp covers PD + ff together.
"""

import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "effort_model", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "effort_model.py")
em = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(em)


def test_the_shifted_target_gives_the_modelled_demand_exactly():
    q_t = np.array([0.1, -0.2, 0.05])
    ff = np.array([1.27, -0.5, 2.0])
    q = np.array([0.02, -0.25, 0.0])
    v = np.array([0.1, 0.0, -0.3])
    tgt = em.drive_target_with_ff(q_t, ff)
    pd_with_shift = em.ARM_KP_NM_PER_RAD * (tgt - q) - em.ARM_KD_NM_S_PER_RAD * v
    demand_model = em.ARM_KP_NM_PER_RAD * (q_t - q) - em.ARM_KD_NM_S_PER_RAD * v + ff
    assert np.allclose(pd_with_shift, demand_model, rtol=0, atol=1e-12)


def test_the_clamp_applies_to_the_sum_not_the_pd_term_alone():
    # PD = 2.0 N·m, ff = +2.0 N·m: the modelled demand is 4.0 and the clamp at 2.94 N·m gives 2.94 (the total limit)
    q_t, ff, q, v = 0.025, 2.0, 0.0, 0.0
    tgt = em.drive_target_with_ff(q_t, ff)
    total = em.ARM_KP_NM_PER_RAD * (tgt - q) - em.ARM_KD_NM_S_PER_RAD * v
    assert np.isclose(total, 4.0)
    assert np.isclose(np.clip(total, -em.TORQUE_LIMIT_NM, em.TORQUE_LIMIT_NM), em.TORQUE_LIMIT_NM)


def test_zero_feedforward_leaves_the_target_unchanged():
    q_t = np.array([0.3, -0.1])
    assert np.array_equal(em.drive_target_with_ff(q_t, np.zeros(2)), q_t)


def test_the_shift_is_ff_over_kp():
    assert np.isclose(em.drive_target_with_ff(0.0, 1.6), 1.6 / em.ARM_KP_NM_PER_RAD)
