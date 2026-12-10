# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the feedforward route (FF_ROUTE: effort_model.resolve_ff_route, FF_ROUTE_FACTS, and the scope of the clamp in
modelled_torque; coder 2, 2026-11-14). The runner's default is the effort route."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "effort_model", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "effort_model.py")
em = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(em)


def test_unset_or_blank_selects_the_effort_route():
    assert em.resolve_ff_route(None) == "effort"
    assert em.resolve_ff_route("") == "effort"
    assert em.resolve_ff_route("   ") == "effort"


def test_only_the_two_routes_are_accepted():
    assert em.resolve_ff_route("effort") == "effort"
    assert em.resolve_ff_route("target") == "target"
    for bad in ("variant4", "Target", "EFFORT", "both"):
        with pytest.raises(ValueError, match="FF_ROUTE"):
            em.resolve_ff_route(bad)


def test_the_effort_route_states_the_clamp_on_the_pd_term_alone():
    f = em.FF_ROUTE_FACTS["effort"]
    assert f["torque_limit_enforced_on"] == ("PD term clamped by the drive maxForce; the feedforward effort adds on top; "
                                              "the total is not capped")
    assert "clean target" in f["ff_route"]


def test_the_target_route_states_the_clamp_on_the_total():
    f = em.FF_ROUTE_FACTS["target"]
    assert f["torque_limit_enforced_on"].startswith("total (PD + FF)")
    assert "ff / kp" in f["ff_route"]


def test_each_route_gives_every_text_the_json_records():
    keys = {"ff_route", "torque_limit_enforced_on", "joint_effort_basis", "torque_formula"}
    for route in em.FF_ROUTES:
        assert set(em.FF_ROUTE_FACTS[route]) == keys


def test_on_the_effort_route_the_output_is_the_clamped_pd_term_and_the_feedforward_adds_on_top():
    # PD = 80 * 0.025 = 2.0 N·m, ff = +2.0 N·m: the output is the PD term alone (2.0), the demand is 4.0
    out, dem = em.modelled_torque(0.025, 0.0, 0.0, 2.0, clamp_covers_ff=False)
    assert np.isclose(out, 2.0)
    assert np.isclose(dem, 4.0)


def test_on_the_target_route_the_clamp_takes_the_whole_demand():
    out, dem = em.modelled_torque(0.025, 0.0, 0.0, 2.0, clamp_covers_ff=True)
    assert np.isclose(dem, 4.0)
    assert np.isclose(out, em.TORQUE_LIMIT_NM)


def test_the_effort_route_clamps_a_saturated_pd_term_at_the_limit():
    # PD = 80 * 0.1 = 8.0 N·m, clipped to the limit; the feedforward (1.0) is in the demand (9.0) and not in the output
    out, dem = em.modelled_torque(0.1, 0.0, 0.0, 1.0, clamp_covers_ff=False)
    assert np.isclose(out, em.TORQUE_LIMIT_NM)
    assert np.isclose(dem, 9.0)


def test_the_default_is_the_total_clamp_so_existing_callers_do_not_change():
    default = em.modelled_torque(0.025, 0.0, 0.0, 2.0)
    total = em.modelled_torque(0.025, 0.0, 0.0, 2.0, clamp_covers_ff=True)
    assert np.array_equal(default[0], total[0]) and np.array_equal(default[1], total[1])
