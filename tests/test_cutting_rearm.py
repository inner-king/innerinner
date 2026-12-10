# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the knife's re-arm clock (cut_checks.RearmClock and rearm_step, coder 2, 2026-11-13).

The rule is looked at once per physics step (120 Hz) in the runners; the clock must count simulated time, so a knife re-arms
after rearm_s = 1.0 s however often it is looked at. A fake clock stands in for og.sim.current_time.
"""

import pytest

from simfoundry.cutting import cut_checks as cc


def _run(looks_per_s, seconds, rearm_s=1.0):
    """Look at a disarmed, untouching knife at a fixed rate; return the look index at which it re-arms (or None)."""
    clock = cc.RearmClock()
    clear, armed = 0.0, False
    n = int(round(looks_per_s * seconds))
    for k in range(n + 1):
        now = k / looks_per_s
        clear, armed = cc.rearm_step(clear, armed, False, clock.elapsed(now), rearm_s)
        if armed:
            return k, now
    return None, None


@pytest.mark.parametrize("hz", [120, 30])
def test_a_disarmed_knife_arms_after_one_simulated_second_at_any_look_rate(hz):
    k, now = _run(hz, 2.0)
    assert k == hz  # the look that brings the clear time to 1.0 s
    assert now == pytest.approx(1.0)


def test_the_old_fixed_step_per_look_would_have_armed_four_times_too_soon():
    # the bug: adding get_sim_step_dt() (1/30 s) per physics look armed after 30 looks, i.e. 0.25 s at 120 Hz
    clear, armed = 0.0, False
    for _ in range(30):
        clear, armed = cc.rearm_step(clear, armed, False, 1.0 / 30.0, 1.0)
    assert clear == pytest.approx(1.0) and armed  # this is the old arithmetic, kept only to show the difference
    k, _ = _run(120, 2.0)
    assert k > 30


def test_touching_restarts_the_clear_time():
    clear, armed = 0.0, False
    for _ in range(100):
        clear, armed = cc.rearm_step(clear, armed, False, 1 / 120, 1.0)
    clear, armed = cc.rearm_step(clear, armed, True, 1 / 120, 1.0)  # a touch
    assert clear == 0.0 and not armed
    for _ in range(119):
        clear, armed = cc.rearm_step(clear, armed, False, 1 / 120, 1.0)
    assert not armed
    clear, armed = cc.rearm_step(clear, armed, False, 1 / 120, 1.0)
    assert armed


def test_the_first_call_has_no_elapsed_time_and_time_never_runs_backwards():
    clock = cc.RearmClock()
    assert clock.elapsed(5.0) == 0.0
    assert clock.elapsed(5.0 + 1 / 120) == pytest.approx(1 / 120)
    assert clock.elapsed(4.0) == 0.0  # a clock that goes back counts nothing
