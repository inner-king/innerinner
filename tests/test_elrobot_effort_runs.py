# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the two columns of effort over time (effort_model.over_time_s and over_time_by_stage; coder 2,
2026-11-13; P0-8): the raw count, and the count that leaves out one-step spikes."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "effort_model", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "effort_model.py")
em = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(em)

DT = 1.0 / 120.0
LEVEL = 2.94


def col(*vals):
    """One joint's demand over physics steps, as a (steps, 1) array."""
    return np.array(vals, dtype=float).reshape(-1, 1)


def test_default_spike_threshold_is_two_steps():
    assert em.SPIKE_MIN_RUN_STEPS == 2


def test_raw_column_counts_every_step_above_the_level():
    out = em.over_time_s(col(3.0, 0.5, 3.0, 3.0, 0.0), DT, (LEVEL,), min_run_steps=1)
    assert out[LEVEL][0] == pytest.approx(3 * DT)


def test_default_min_run_is_the_raw_count():
    v = col(3.0, 0.0, 3.0, 3.0)
    assert em.over_time_s(v, DT, (LEVEL,))[LEVEL][0] == pytest.approx(em.over_time_s(v, DT, (LEVEL,), 1)[LEVEL][0])


def test_single_step_spike_is_counted_raw_but_not_in_the_second_column():
    v = col(0.0, 3.0, 0.0)
    assert em.over_time_s(v, DT, (LEVEL,), min_run_steps=1)[LEVEL][0] == pytest.approx(DT)
    assert em.over_time_s(v, DT, (LEVEL,), min_run_steps=em.SPIKE_MIN_RUN_STEPS)[LEVEL][0] == 0.0


def test_run_of_two_steps_is_counted_in_the_second_column():
    v = col(0.0, 3.0, 3.0, 0.0)
    assert em.over_time_s(v, DT, (LEVEL,), min_run_steps=2)[LEVEL][0] == pytest.approx(2 * DT)


def test_run_of_three_or_more_is_counted_in_full():
    v = col(3.0, 3.0, 3.0, 0.0, 3.0, 3.0)
    assert em.over_time_s(v, DT, (LEVEL,), min_run_steps=2)[LEVEL][0] == pytest.approx(5 * DT)


def test_mixed_spikes_and_runs():
    v = col(3.0, 0.0, 3.0, 3.0, 0.0, 3.0)  # runs of 1, 2 and 1 steps
    assert em.over_time_s(v, DT, (LEVEL,), min_run_steps=1)[LEVEL][0] == pytest.approx(4 * DT)
    assert em.over_time_s(v, DT, (LEVEL,), min_run_steps=2)[LEVEL][0] == pytest.approx(2 * DT)


def test_columns_and_levels_are_independent():
    v = np.array([[3.0, 3.0], [0.0, 3.0], [3.0, 3.0]])  # column 0: two single steps; column 1: one run of three
    raw = em.over_time_s(v, DT, (LEVEL,), min_run_steps=1)[LEVEL]
    run = em.over_time_s(v, DT, (LEVEL,), min_run_steps=2)[LEVEL]
    assert raw == pytest.approx([2 * DT, 3 * DT])
    assert run == pytest.approx([0.0, 3 * DT])
    w = np.array([[1.5], [1.5], [0.0]])
    out = em.over_time_s(w, DT, (0.98, 1.96), min_run_steps=2)
    assert out[0.98][0] == pytest.approx(2 * DT)
    assert out[1.96][0] == 0.0


def test_no_exceedance_gives_zeros():
    out = em.over_time_s(col(0.1, 0.2), DT, (0.98, 1.96, LEVEL), min_run_steps=2)
    assert all(out[lv][0] == 0.0 for lv in out)


def test_by_stage_cuts_a_run_at_the_stage_boundary():
    v = col(3.0, 3.0, 3.0, 3.0)  # one run of four steps across two stages
    stage = np.array([0, 0, 1, 1])
    st = em.over_time_by_stage(v, stage, DT, (LEVEL,), min_run_steps=2)
    assert st[0][LEVEL][0] == pytest.approx(2 * DT)
    assert st[1][LEVEL][0] == pytest.approx(2 * DT)
    assert em.over_time_s(v, DT, (LEVEL,), min_run_steps=2)[LEVEL][0] == pytest.approx(4 * DT)


def test_by_stage_drops_a_single_step_at_a_stage_end():
    v = col(3.0, 3.0, 3.0)
    stage = np.array([0, 0, 1])  # stage 1 has one step above the level: a spike within its stage
    st = em.over_time_by_stage(v, stage, DT, (LEVEL,), min_run_steps=2)
    assert st[0][LEVEL][0] == pytest.approx(2 * DT)
    assert st[1][LEVEL][0] == 0.0


def test_by_stage_keys_follow_appearance_order():
    v = col(0.0, 0.0, 3.0, 3.0, 0.0)
    stage = np.array([5, 5, 2, 2, 9])
    st = em.over_time_by_stage(v, stage, DT, (LEVEL,), min_run_steps=1)
    assert list(st.keys()) == [5, 2, 9]
    assert st[2][LEVEL][0] == pytest.approx(2 * DT)


def test_by_stage_needs_one_code_per_step():
    with pytest.raises(ValueError):
        em.over_time_by_stage(col(3.0, 3.0), np.array([0]), DT, (LEVEL,))
