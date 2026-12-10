# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the runners' time base (scripts/elrobot/twoarm/time_base.py, coder 2, 2026-11-13)."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "time_base", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "time_base.py")
tb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tb)


def test_the_build_time_base_is_recorded_from_the_simulator_values():
    rec = tb.check_time_base(1.0 / 120.0, 1.0 / 30.0)
    assert rec["steps_per_tick"] == 12 and rec["physics_hz"] == pytest.approx(120.0)
    assert rec["sim_step_dt_s"] == pytest.approx(1.0 / 30.0) and rec["tick_s"] == 0.1


def test_a_wrong_physics_rate_is_refused():
    with pytest.raises(ValueError, match="Hz"):
        tb.check_time_base(1.0 / 60.0, 1.0 / 30.0)


def test_a_wrong_simulation_step_is_refused():
    with pytest.raises(ValueError, match="simulation step"):
        tb.check_time_base(1.0 / 120.0, 1.0 / 60.0)


def test_a_tick_must_be_whole_physics_steps():
    with pytest.raises(ValueError):
        tb.check_time_base(1.0 / 125.0, 1.0 / 30.0)  # 125 Hz is refused first; a tick of 0.1 s is 12.5 steps


def test_contact_dt_falls_back_to_the_physics_step():
    assert tb.contact_dt(0.02, 1.0 / 120.0) == 0.02
    assert tb.contact_dt(0.0, 1.0 / 120.0) == pytest.approx(1.0 / 120.0)
    assert tb.contact_dt(-1.0, 1.0 / 120.0) == pytest.approx(1.0 / 120.0)
