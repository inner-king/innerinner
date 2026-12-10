# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the arms' drive gains and the kp 20 switch (scripts/elrobot/twoarm/effort_model.py, coder 2, 2026-11-14; the code lead's
decision on kp 20, design 1.4 and 5.9–5.10). With the switch off (no TOFU_LEFT_KP) the drive target, the modelled torque and the settle check
must give exactly the numbers they gave with the defaults: that is the bit-identity the 5th check's comparison relies on. With kp 20 the left
arm's target carries the feedforward divided by 20, its kd is 5·sqrt(20/80) = 2.5, and the right arm stays at 80."""

import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import effort_model as em  # noqa: E402


def test_the_default_is_the_assets_80_and_5_on_both_arms_and_an_empty_value_is_the_default():
    for value in (None, "", "   "):
        g = em.arm_gains(value)
        assert g["left"] == {"kp": 80.0, "kd": 5.0} and g["right"] == {"kp": 80.0, "kd": 5.0}


def test_kp_20_gives_kd_2_5_and_leaves_the_right_arm_at_80():
    for value in (20, 20.0, "20"):
        g = em.arm_gains(value)
        assert g["left"]["kp"] == 20.0 and g["left"]["kd"] == 2.5
        assert g["right"] == {"kp": 80.0, "kd": 5.0}


def test_the_gain_fields_name_each_arms_values_in_force_and_the_switch_off_names_the_defaults():
    off = em.gain_fields(em.arm_gains(None))
    assert off == {"kp_N_m_per_rad": {"left": 80.0, "right": 80.0}, "kd_N_m_s_per_rad": {"left": 5.0, "right": 5.0}}


def test_with_the_switch_on_the_gain_fields_show_the_left_arm_at_20_and_2_5_and_the_right_arm_unchanged():
    on = em.gain_fields(em.arm_gains(20))  # the synthetic input the json must reproduce when the switch is on
    assert on == {"kp_N_m_per_rad": {"left": 20.0, "right": 80.0}, "kd_N_m_s_per_rad": {"left": 2.5, "right": 5.0}}


def test_kd_scales_with_the_square_root_of_kp_so_the_damping_ratio_is_the_defaults():
    for kp in (10.0, 20.0, 40.0, 80.0, 120.0):
        g = em.arm_gains(kp)["left"]
        assert g["kd"] / np.sqrt(g["kp"]) == pytest.approx(5.0 / np.sqrt(80.0), rel=1e-12)


@pytest.mark.parametrize("bad", [0, 0.0, -20, "-20", "0", "nan", "inf", "abc", [20]])
def test_a_value_that_is_not_a_positive_finite_number_is_refused(bad):
    with pytest.raises(ValueError):
        em.arm_gains(bad)


def test_the_default_drive_target_and_torque_are_bit_identical_to_the_defaults_they_replace():
    rng = np.random.default_rng(7)
    q = rng.uniform(-0.6, 0.6, 7)
    ff = rng.uniform(-1.5, 1.5, 7)
    qdot = rng.uniform(-0.2, 0.2, 7)
    g = em.arm_gains()["left"]
    np.testing.assert_array_equal(em.drive_target_with_ff(q, ff, kp=g["kp"]), em.drive_target_with_ff(q, ff))
    out_a, dem_a = em.modelled_torque(q, q * 0.9, qdot, ff, kp=g["kp"], kd=g["kd"], clamp_covers_ff=True)
    out_b, dem_b = em.modelled_torque(q, q * 0.9, qdot, ff, clamp_covers_ff=True)
    np.testing.assert_array_equal(out_a, out_b)
    np.testing.assert_array_equal(dem_a, dem_b)


def test_with_kp_20_the_target_carries_the_feedforward_divided_by_20():
    q = np.array([0.1, -0.2, 0.3, 0.0, 0.05, -0.05, 0.2])
    ff = np.array([0.4, -0.8, 1.2, 0.0, -0.4, 0.8, -1.6])
    np.testing.assert_allclose(em.drive_target_with_ff(q, ff, kp=20.0), q + ff / 20.0, rtol=0, atol=1e-15)


def test_with_kp_20_the_modelled_demand_is_20_times_the_error_minus_the_damping_plus_the_feedforward():
    q_target = np.linspace(0.0, 0.3, 7)
    q = np.zeros(7)
    qdot = np.full(7, 0.1)
    ff = np.full(7, 0.5)
    out, dem = em.modelled_torque(q_target, q, qdot, ff, kp=20.0, kd=2.5, clamp_covers_ff=True)
    np.testing.assert_allclose(dem, 20.0 * q_target - 2.5 * qdot + ff, atol=1e-12)
    np.testing.assert_allclose(out, np.clip(dem, -em.TORQUE_LIMIT_NM, em.TORQUE_LIMIT_NM), atol=1e-12)


def test_the_settle_check_with_one_kp_per_joint_gives_the_same_record_as_the_scalar_when_every_entry_is_80():
    n = 200
    hist = np.tile(np.linspace(-20.0, 20.0, 14), (n + 1, 1))
    target = hist[0] + 0.5  # a residual of half a degree on every joint
    demand = np.full(14, 0.3)
    scalar = em.settle_check(hist, target, 1.0 / 120.0, demand, kp=80.0)
    per_joint = em.settle_check(hist, target, 1.0 / 120.0, demand, kp=np.full(14, 80.0))
    assert per_joint == scalar


def test_the_settle_check_names_each_joints_own_kp_when_the_arms_differ():
    n = 200
    hist = np.tile(np.linspace(-20.0, 20.0, 14), (n + 1, 1))
    target = hist[0] + 0.5
    kp = np.array([20.0] * 7 + [80.0] * 7)
    rec = em.settle_check(hist, target, 1.0 / 120.0, np.full(14, 0.3), kp=kp)
    left, right = np.array(rec["residual_pd_nm"][:7]), np.array(rec["residual_pd_nm"][7:])
    np.testing.assert_allclose(left, 20.0 * np.radians(0.5), atol=1e-5)
    np.testing.assert_allclose(right, 80.0 * np.radians(0.5), atol=1e-5)
