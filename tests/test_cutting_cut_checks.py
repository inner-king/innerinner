# SPDX-License-Identifier: Apache-2.0
"""The pure cut rules (simfoundry/cutting/cut_checks.py): threshold, blade names, sustain and start-overlap.

Tests 2 and 4 of the cutting rule request (research 2, 7203515f1c0c): one-step shocks do not cut, a sustained force does,
a sustained force that crosses the simulation's step windows does, a contact that starts overlapped does not cut, and a
later contact that starts outside does. Pure Python; no Isaac Sim or OmniGibson.
"""

import pytest

from simfoundry.cutting.cut_checks import blade_mesh_names, cut_decision, threshold_newtons

DT = 1.0 / 120.0


def test_threshold_uses_force_per_mm_times_the_section_width():
    assert threshold_newtons({"force_per_mm_n": 0.5}, 40.0, 10.0) == pytest.approx(20.0)


def test_threshold_without_the_key_keeps_min_force():
    assert threshold_newtons({"role": "cuttable"}, 40.0, 10.0) == pytest.approx(10.0)
    assert threshold_newtons(None, None, 10.0) == pytest.approx(10.0)


def test_force_per_mm_needs_a_width():
    with pytest.raises(ValueError):
        threshold_newtons({"force_per_mm_n": 0.5}, None, 10.0)


def test_blade_name_matches_exactly_and_not_as_a_prefix():
    meshes = [("knife_wrist_link", "blade"), ("knife_wrist_link", "bolster"), ("knife_wrist_link", "handle"),
              ("knife_wrist_link", "blade_support")]
    assert blade_mesh_names(meshes, "blade") == [("knife_wrist_link", "blade")]


def test_blade_name_with_a_link_matches_that_link_only():
    meshes = [("knife_wrist_link", "blade"), ("other_link", "blade")]
    assert blade_mesh_names(meshes, "knife_wrist_link/blade") == [("knife_wrist_link", "blade")]


def test_one_step_shock_does_not_cut():
    # test 2: one physics step at 100 N, nothing else
    steps = [(0.0, 0.0)] * 5 + [(100.0, 0.0)] + [(0.0, 0.0)] * 5
    assert cut_decision(steps, threshold_n=20.0, dt=DT, sustain_s=0.02)["cut"] is False


def test_threshold_plus_one_for_the_sustain_time_cuts():
    # test 2: threshold + 1 N for 0.02 s (3 steps at 1/120 s)
    steps = [(21.0, 0.0)] * 3
    result = cut_decision(steps, threshold_n=20.0, dt=DT, sustain_s=0.02)
    assert result["cut"] is True and result["step"] == 2


def test_threshold_minus_one_for_long_does_not_cut():
    # test 2: threshold - 1 N held for a second
    steps = [(19.0, 0.0)] * 120
    assert cut_decision(steps, threshold_n=20.0, dt=DT, sustain_s=0.02)["cut"] is False


def test_force_above_threshold_across_the_step_windows_cuts():
    # test 2: the history is two simulation windows; the force is above the threshold across the join
    window_a = [(0.0, 0.0)] * 4 + [(25.0, 0.0), (25.0, 0.0)]
    window_b = [(25.0, 0.0), (25.0, 0.0), (0.0, 0.0)]
    assert cut_decision(window_a + window_b, threshold_n=20.0, dt=DT, sustain_s=0.02)["cut"] is True


def test_contact_that_starts_overlapped_does_not_cut_until_it_ends():
    # test 4: first step separation -5 mm, the force stays above the threshold
    steps = [(30.0, -0.005)] * 10
    result = cut_decision(steps, threshold_n=20.0, dt=DT, sustain_s=0.02)
    assert result["cut"] is False and result["reason"] == "contact_started_overlapped"


def test_contact_that_starts_outside_after_an_overlapped_one_cuts():
    # test 4: the overlapped contact ends, then the blade touches again from outside (separation 0) and the force holds
    steps = [(30.0, -0.005)] * 10 + [(0.0, None)] + [(30.0, 0.0)] * 3
    result = cut_decision(steps, threshold_n=20.0, dt=DT, sustain_s=0.02)
    assert result["cut"] is True and result["step"] == len(steps) - 1


def test_sustain_is_never_shorter_than_three_steps():
    steps = [(30.0, 0.0)] * 2
    assert cut_decision(steps, threshold_n=20.0, dt=DT, sustain_s=0.0)["cut"] is False
    assert cut_decision([(30.0, 0.0)] * 3, threshold_n=20.0, dt=DT, sustain_s=0.0)["cut"] is True
