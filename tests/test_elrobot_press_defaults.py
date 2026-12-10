# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the first episode's press stiffnesses (press_control's defaults; coder 2, 2026-11-14; design 2.1): K_speed = 6.98 N/mm
sets v, and K_limit = 1.887 N/mm (the press-pose Kz of probe p6 at armature 0.01 kg·m²) sets the P2b distance limit."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "press_control", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "press_control.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)


def test_the_defaults_are_the_first_episode_numbers():
    plan = pc.PressPlan()
    assert plan.k_speed_nmm == pytest.approx(6.98)
    assert plan.k_limit_nmm == pytest.approx(1.887)
    assert plan.gain_nmm == pytest.approx(6.98)  # P3's gain defaults to the speed stiffness


def test_the_first_episode_speed_and_limit_at_a_one_mm_hover():
    plan = pc.PressPlan()
    assert plan.v_mm_per_tick == pytest.approx(0.3 / (3 * 6.98), rel=1e-9)  # 0.014327 mm per tick
    assert plan.limit_mm(1.0) == pytest.approx(2.0 + 0.2 / 1.887)  # h_s + 1 mm + F_lo / K_limit with h_s = 1 mm
    assert plan.budget_ticks(1.0) == 147  # ceil(2.106 mm / 0.014327 mm)


def test_a_raised_hover_lengthens_the_budget():
    plan = pc.PressPlan()
    assert plan.budget_ticks(2.0) > plan.budget_ticks(1.0)
