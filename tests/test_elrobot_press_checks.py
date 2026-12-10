# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the tofu press checks (scripts/elrobot/twoarm/press_checks.py, coder 2, 2026-11-13)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "press_checks", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "press_checks.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)


def test_normal_force_takes_the_normal_part_over_dt():
    n = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    j = [[0.0, 0.0, 0.002], [0.0, 0.0, 0.001]]  # two contacts, 2 mm·N·s and 1 mm·N·s of normal impulse
    assert pc.normal_force_N(n, j, dt=1.0 / 120.0) == pytest.approx(0.003 * 120.0)
    # a tangential impulse does not count
    assert pc.normal_force_N([[0.0, 0.0, 1.0]], [[0.5, 0.0, 0.0]], dt=0.01) == 0.0
    assert pc.normal_force_N([], [], dt=0.01) == 0.0


def test_displacement_is_measured_from_the_reference():
    p = np.zeros((4, 3))
    p[2] = [0.0, 0.002, 0.0]
    p[3] = [0.0, 0.0, 0.0]
    assert np.allclose(pc.displacement_mm(p, reference_index=0), [0.0, 0.0, 2.0, 0.0])
    assert pc.displacement_mm(p, reference_index=2)[3] == pytest.approx(2.0)


def test_gate_passes_when_still_and_in_range():
    g = pc.press_gate(force_N=[5.0, 5.2, 4.9, 5.1, 5.0], moves_mm=[0.0, 0.2, 0.3], force_lo_N=4.0, force_hi_N=6.0)
    assert g["passed"] and g["reason"] == "ok"
    assert g["force_mean_N"] == pytest.approx(5.04)
    assert g["in_range_fraction"] == 1.0


def test_slip_is_checked_first_even_when_the_force_is_fine():
    g = pc.press_gate(force_N=[5.0] * 5, moves_mm=[0.0, 0.4, 1.2, 0.5], force_lo_N=4.0, force_hi_N=6.0)
    assert not g["passed"] and g["reason"] == "press_slip"
    # exactly 1 mm is still allowed
    assert pc.press_gate(force_N=[5.0] * 5, moves_mm=[0.0, 1.0], force_lo_N=4.0, force_hi_N=6.0)["passed"]


def test_force_gate_uses_the_mean_and_the_in_range_share():
    low = pc.press_gate(force_N=[3.0] * 5, moves_mm=[0.0], force_lo_N=4.0, force_hi_N=6.0)
    high = pc.press_gate(force_N=[7.0] * 5, moves_mm=[0.0], force_lo_N=4.0, force_hi_N=6.0)
    assert low["reason"] == high["reason"] == "press_force_out_of_range"
    # the mean is inside but only 80 % of the samples are: 1 of 5 out
    share = pc.press_gate(force_N=[5.0, 5.0, 5.0, 5.0, 9.0], moves_mm=[0.0], force_lo_N=4.0, force_hi_N=6.0)
    assert share["reason"] == "press_force_out_of_range"
    assert share["in_range_fraction"] == pytest.approx(0.8)


def test_gate_rejects_an_empty_or_inverted_range():
    with pytest.raises(ValueError):
        pc.press_gate(force_N=[5.0], moves_mm=[0.0], force_lo_N=6.0, force_hi_N=4.0)
    with pytest.raises(ValueError):
        pc.press_gate(force_N=[], moves_mm=[0.0], force_lo_N=4.0, force_hi_N=6.0)


def test_stages_and_the_gate_window_per_physics_step():
    assert [n for n, _ in pc.stages()] == ["PA", "PP", "PH"]
    assert pc.gate_window(120, 1 / 120) == slice(60, 120)  # the last 0.5 s at 120 Hz
    assert pc.gate_window(150, 1 / 120) == slice(90, 150)
    with pytest.raises(ValueError):
        pc.gate_window(40, 1 / 120)


def test_the_gate_record_has_the_percentiles_and_the_sample_count():
    force = [5.0] * 55 + [4.0] * 5
    g = pc.press_gate(force, [0.0, 0.2], force_lo_N=3.0, force_hi_N=6.0)
    assert g["passed"] and g["n_force_samples"] == 60
    assert g["force_p05_N"] == pytest.approx(4.0) and g["force_p95_N"] == pytest.approx(5.0)


def test_draw_is_in_range_deterministic_and_varies_by_seed():
    lo, hi = pc.FORCE_PER_MM_RANGE
    draws = [pc.draw_force_per_mm(s) for s in range(20)]
    assert all(lo <= d <= hi for d in draws)
    assert pc.draw_force_per_mm(7) == pc.draw_force_per_mm(7)
    assert len(set(round(d, 9) for d in draws)) > 15


def test_threshold_range_matches_the_brief():
    lo, hi = pc.threshold_range_N()
    assert lo == pytest.approx(0.079 * 92.0) and hi == pytest.approx(0.144 * 96.3)
    assert 7.2 < lo < 7.4 and 13.8 < hi < 14.0


def test_press_waypoints_go_down_to_the_overpress_and_hold():
    start = np.array([-0.05, 0.10, 0.20])
    wps = pc.press_waypoints(start, press_xyz=[0.0, 0.12, 0.99], top_z=-0.045, overpress_m=0.002)
    assert len(wps) == pc.PA_TICKS + pc.PP_TICKS + pc.PH_TICKS
    names = [n for n, _ in wps]
    assert names[:pc.PA_TICKS] == ["PA"] * pc.PA_TICKS and names[-pc.PH_TICKS:] == ["PH"] * pc.PH_TICKS
    # the approach ends 6 cm above the top face, above the press point
    assert wps[pc.PA_TICKS - 1][1] == pytest.approx([0.0, 0.12, -0.045 + pc.PRESS_CLEARANCE_M])
    # the press ends 2 mm below the top face, held there
    assert wps[-1][1] == pytest.approx([0.0, 0.12, -0.047])
    assert all(np.allclose(p, wps[-1][1]) for _, p in wps[-pc.PH_TICKS:])
    with pytest.raises(ValueError):
        pc.press_waypoints(start, [0, 0, 0], -0.045, overpress_m=-0.001)
