# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the T2 press's state machine (scripts/elrobot/twoarm/press_control_mpm.py; coder 1, 2026-11-14): the stage transitions
(one per test), the four failure names (each on its own), the NaN rules and their reasons (the P2a clock, the anomalies), the boundaries,
a closed loop with the request's 3.2 plant, the difference from T1 (the depth ring reads no force), a deep first contact raised back to
d_press, a contact lost before the distance limit, the gate's edges and the recorded skip. No simulator runs here.
"""

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import press_control_mpm as pm  # noqa: E402

NAN = math.nan
PLAN = pm.Plan()
V = PLAN.v_approach_mm_per_tick


def obs(reaction=0.0, depth=-1.0):
    """A tick whose 12 steps all read the same reaction and depth, with no rest reasons given."""
    return pm.Obs(reaction_steps_n=(reaction,) * pm.STEPS_PER_TICK, depth_steps_mm=(depth,) * pm.STEPS_PER_TICK)


def measured(depth, reaction=0.0):
    """A tick measured in every step, with its rest reasons (all measured)."""
    return pm.Obs((reaction,) * 12, (depth,) * 12, rest_steps=("",) * 12)


def idle(reason, depth):
    """An all-idle tick whose 12 steps all rest for one reason."""
    return pm.Obs((NAN,) * 12, (depth,) * 12, rest_steps=(reason,) * 12)


class Plant:
    """The request's 3.2 model: an elastic half-space with stress relaxation. The fast-load stiffness is k_fast, the relaxed one
    relax × k_fast, the relaxation time tau_s. A tick's depth is the command's (the arm is position controlled); its reaction is the
    model's at that depth."""

    def __init__(self, k_fast, relax=0.28, tau_s=2.0, tick_s=0.1):
        self.k_fast = k_fast
        self.k_inf = relax * k_fast
        self.decay = math.exp(-tick_s / tau_s)
        self.q = 0.0
        self.prev = 0.0

    def reaction(self, depth):
        if depth <= 0.0:
            self.q = self.prev = 0.0
            return 0.0
        self.q = self.q * self.decay + (depth - self.prev)
        self.prev = depth
        return self.k_inf * depth + (self.k_fast - self.k_inf) * self.q


def run_press(plan, plant, limit=500):
    """The press in a loop with the plant. Each observation is the tick the previous command governed, so the reaction lags one tick."""
    state, cmd = pm.initial_state(plan)
    log = []
    while True:
        reaction = plant.reaction(-cmd.h_mm)
        log.append((cmd.stage, cmd.h_mm, reaction))
        observation = pm.Obs((reaction,) * pm.STEPS_PER_TICK, (-cmd.h_mm,) * pm.STEPS_PER_TICK)
        state, cmd = pm.step(state, observation, plan)
        if cmd.done:
            return state, cmd, log
        assert len(log) < limit, "the press did not finish"


# -------------------------------------------------------------------------------------------------------- the numbers and the inputs
def test_the_defaults_are_the_request_design_and_review_numbers():
    p = pm.Plan()
    assert (p.d_press_mm, p.depth_window_mm, p.cap_depth_mm, p.hover_mm) == (1.0, 0.2, 1.5, 1.0)
    assert (p.v_p3_mm_per_tick, p.p2s_ticks, p.tick_wait_after_contact, p.p2b_tick_cap, p.p4_ticks) == (0.28, 3, 3, 50, 5)
    assert (p.f_touch_estimate_n, p.f_touch_floor_n, p.sigma_factor) == (0.05, 0.01, 3.0)
    assert p.v_approach_mm_per_tick == pytest.approx(0.2 / 0.36)  # request 3.3: about 0.56 mm a tick
    assert p.p2a_start_mm == 20.0 and p.p2a_ticks == 10 and p.gate_skip_ticks == 1
    assert (p.tick_cap("P2a"), p.tick_cap("P2s"), p.tick_cap("P4"), p.tick_cap("P3")) == (20, 6, 10, 10)


@pytest.mark.parametrize("kwargs", [dict(d_press_mm=1.3), dict(d_press_mm=0.7), dict(v_p3_mm_per_tick=0.3),
                                    dict(cap_depth_mm=1.1), dict(p4_ticks=0), dict(p2a_start_mm=0.5), dict(p3_ticks_cap=0)])
def test_a_plan_outside_the_design_is_refused(kwargs):
    with pytest.raises(ValueError):
        pm.Plan(**kwargs)


def test_an_observation_has_twelve_steps_and_finite_depths():
    with pytest.raises(ValueError):
        pm.Obs((0.0,) * 11, (-1.0,) * 12)
    with pytest.raises(ValueError):
        pm.Obs((0.0,) * 12, (NAN,) * 12)


def test_the_rest_reasons_must_match_the_steps():
    with pytest.raises(ValueError):  # a measured step with a rest reason
        pm.Obs((0.0,) * 12, (-1.0,) * 12, rest_steps=("near",) + ("",) * 11)
    with pytest.raises(ValueError):  # an unmeasured step without one
        pm.Obs((NAN,) * 12, (-1.0,) * 12, rest_steps=("",) * 12)
    with pytest.raises(ValueError):  # a reason the rule does not give
        pm.Obs((NAN,) * 12, (-1.0,) * 12, rest_steps=("sleepy",) * 12)
    with pytest.raises(ValueError):  # not twelve reasons
        pm.Obs((NAN,) * 12, (-1.0,) * 12, rest_steps=("not_near",) * 11)


def test_a_partly_idle_tick_is_the_mean_of_its_measured_steps():
    assert pm.Obs((NAN, 0.3, 0.5) + (NAN,) * 9, (-1.0,) * 12).reaction_n == pytest.approx(0.4)


def test_a_fully_idle_tick_has_no_reaction():
    assert math.isnan(pm.Obs((NAN,) * 12, (-1.0,) * 12).reaction_n)


@pytest.mark.parametrize("reactions, reasons, klass", [
    ((0.0,) * 12, None, "measured"),
    ((NAN,) * 12, None, "unknown"),
    ((NAN,) * 12, ("not_near",) * 12, "not_near"),
    ((NAN,) * 12, ("not_near",) * 11 + ("near",), "near"),
    ((NAN, 0.3) + (NAN,) * 10, ("near",) + ("",) + ("not_near",) * 10, "measured"),
])
def test_the_tick_class_reads_the_measured_steps_and_the_reasons(reactions, reasons, klass):
    assert pm.tick_class(pm.Obs(reactions, (-1.0,) * 12, rest_steps=reasons)) == klass


# ---------------------------------------------------------------------------------------------- the stage transitions, one per test
def test_p2a_hands_over_to_p2s_after_its_ticks():
    st = replace(pm.State(stage="P2a"), ticks=PLAN.p2a_ticks - 1, h_mm=PLAN.hover_mm + 0.05)
    new, cmd = pm.step(st, obs(0.0), PLAN)
    assert new.stage == "P2s" and cmd.h_mm == PLAN.hover_mm and cmd.failure is None


def test_p2s_hands_over_to_p2b_after_three_measured_ticks_with_f_touch_from_its_steps():
    st = replace(pm.State(stage="P2s", h_mm=1.0), ticks=2, hover_steps=(0.0,) * 24, hover_means=(0.0, 0.0))
    new, cmd = pm.step(st, obs(0.0), PLAN)
    assert new.stage == "P2b" and new.phase == "descend"
    assert new.f_touch_n == pytest.approx(PLAN.f_touch_floor_n) and cmd.h_mm == pytest.approx(1.0)


def test_p2b_first_contact_stops_the_descent_and_starts_the_wait():
    st = replace(pm.State(stage="P2b", h_mm=-0.1), f_touch_n=0.01)
    new, cmd = pm.step(st, obs(0.05, depth=0.1), PLAN)
    assert (new.phase, new.wait_left, new.first_contact_tick) == ("wait", 3, 1)
    assert cmd.h_mm == pytest.approx(-0.1) and new.first_contact_depth_mm == pytest.approx(0.1)


def test_the_judging_tick_at_f_touch_starts_p3_and_the_ring_moves_the_plate():
    st = replace(pm.State(stage="P2b", h_mm=-0.5), phase="judge", wait_left=0, contact_seen=True, f_touch_n=0.1)
    new, cmd = pm.step(st, obs(0.2, depth=0.5), PLAN)
    assert new.stage == "P3" and cmd.h_mm == pytest.approx(-0.5 - PLAN.v_p3_mm_per_tick)
    assert new.p3_start_depth_mm == pytest.approx(0.5)


def test_p3_hands_over_to_p4_when_the_ring_arrives():
    st = replace(pm.State(stage="P3", h_mm=-0.9), f_touch_n=0.01)
    new, cmd = pm.step(st, obs(0.05, depth=0.9), PLAN)
    assert new.stage == "P4" and cmd.h_mm == -1.0 and new.p3_reached_ticks == 1


def test_p4_hands_over_to_the_gate_after_its_ticks_and_passes_a_window_in_range():
    window = ((1.0, 0.05),) * 12 * 4
    st = replace(pm.State(stage="P4", h_mm=-1.0, ticks=4, gate_steps=window), f_touch_n=0.01)
    new, cmd = pm.step(st, obs(0.05, depth=1.0), PLAN)
    assert new.stage == "GATE" and cmd.done and cmd.failure is None


# ------------------------------------------------------------------------------------------------------------- the closed loop
@pytest.mark.parametrize("k_fast", [0.33, 0.345, 0.36])
def test_the_closed_loop_reaches_the_gate_and_holds_the_depth_while_the_reaction_relaxes(k_fast):
    state, cmd, log = run_press(PLAN, Plant(k_fast))
    assert cmd.stage == "GATE" and cmd.failure is None and cmd.done
    assert all(-h <= PLAN.d_press_mm + 1e-9 for stage, h, _ in log if stage in ("P3", "P4"))
    p4_depths = [-h for stage, h, _ in log if stage == "P4"]
    assert p4_depths and all(d == pytest.approx(PLAN.d_press_mm) for d in p4_depths)
    p4_reactions = [r for stage, _, r in log if stage == "P4"]
    assert p4_reactions[0] > p4_reactions[-1] >= state.f_touch_n  # the reaction relaxes, the gate still passes
    # the window is four ticks (0.4 s, after the one skipped) and the relaxation time is 2 s, so the reaction has not yet fallen below
    # 0.2 N here; the gate reads only the depth and F_touch, so that does not matter to it
    assert pm.gate_report(state.gate_steps, PLAN, state.f_touch_n)["passed"]
    assert 0.0 < state.first_contact_depth_mm <= PLAN.d_press_mm + PLAN.depth_window_mm


def test_the_summary_records_the_stages_and_the_gate_of_a_closed_loop_run():
    state, _, _ = run_press(PLAN, Plant(0.345))
    rec = pm.summary(state, PLAN)
    assert rec["stage_reached"] == "GATE" and rec["failure"] is None and rec["finished"]
    assert rec["gate"]["passed"] and rec["f_touch_N"] == pytest.approx(0.01)
    assert rec["p3_end_depth_mm"] == pytest.approx(1.0) and rec["first_contact_p2b_tick"] is not None
    assert rec["hover_reaction_mean_N"] == pytest.approx(0.0)
    assert rec["sigma_mov_basis"].startswith("population") and rec["anomalies"] == [] and rec["gate_window_steps"] == 48
    assert rec["p3_direction"] == "down" and rec["p3_moved_up_mm"] == 0.0
    json.dumps(rec)  # plain values only


# ----------------------------------------------------------------------------------------------------------------- the failure names
def test_press_early_contact_in_p2a_is_its_own_name_only():
    new, cmd = pm.step(replace(pm.State(stage="P2a", h_mm=5.0), ticks=2), obs(0.06), PLAN)
    assert cmd.failure == "press_early_contact" and cmd.done and new.stage == "P2a"


def test_press_early_contact_in_p2s_is_its_own_name_only():
    st = replace(pm.State(stage="P2s", h_mm=1.0), ticks=1, hover_steps=(0.0,) * 12, hover_means=(0.0,))
    new, cmd = pm.step(st, obs(0.06), PLAN)
    assert cmd.failure == "press_early_contact" and cmd.done and new.stage == "P2s"


def test_press_no_contact_when_the_descent_reaches_the_distance_limit_and_no_command_passes_it():
    st = replace(pm.State(stage="P2b", h_mm=1.0), f_touch_n=0.01)
    cmds = []
    for _ in range(5):
        st, cmd = pm.step(st, obs(0.0, depth=-st.h_mm), PLAN)
        cmds.append(cmd)
    assert [c.failure for c in cmds[:4]] == [None] * 4
    assert cmds[4].failure == "press_no_contact" and cmds[4].done
    assert min(c.h_mm for c in cmds) >= -PLAN.cap_depth_mm  # the commanded depth never passes the cap
    assert cmds[4].h_mm == pytest.approx(1.0 - 4 * V)


def test_p2b_time_out_counts_idle_ticks_too():
    st = replace(pm.State(stage="P2b", h_mm=1.0), f_touch_n=0.01)
    for _ in range(PLAN.p2b_tick_cap - 1):
        st, cmd = pm.step(st, obs(NAN), PLAN)
        assert cmd.failure is None and cmd.stage == "P2b"
    st, cmd = pm.step(st, obs(NAN), PLAN)
    assert cmd.failure == "time_out" and cmd.done


def test_p3_time_out_when_the_ring_has_not_arrived_by_its_cap():
    plan = pm.Plan(p3_ticks_cap=2)
    st = replace(pm.State(stage="P3", h_mm=0.0), f_touch_n=0.01)
    st, cmd = pm.step(st, obs(0.05, depth=0.0), plan)
    assert cmd.failure is None and cmd.h_mm == pytest.approx(-0.28)
    st, cmd = pm.step(st, obs(0.05, depth=0.28), plan)
    assert cmd.failure == "time_out" and cmd.done


def gate_case(last_depths, last_reacts):
    """The P4 window of four measured ticks at the press depth, then one last tick with the given steps."""
    st = replace(pm.State(stage="P4", h_mm=-1.0, ticks=4, gate_steps=((1.0, 0.05),) * 48), f_touch_n=0.01)
    _, cmd = pm.step(st, pm.Obs(last_reacts, last_depths), PLAN)
    return cmd


def test_the_gate_fails_on_a_step_deeper_than_the_window_with_press_force_out_of_range():
    cmd = gate_case((1.0,) * 11 + (1.3,), (0.05,) * 12)
    assert cmd.failure == "press_force_out_of_range" and cmd.done


def test_the_gate_fails_on_a_step_below_f_touch_with_press_force_out_of_range():
    cmd = gate_case((1.0,) * 12, (0.05,) * 11 + (0.005,))
    assert cmd.failure == "press_force_out_of_range" and cmd.done


def test_the_gate_fails_on_an_unmeasured_step_because_nan_is_not_at_or_above_f_touch():
    cmd = gate_case((1.0,) * 12, (0.05,) * 11 + (NAN,))
    assert cmd.failure == "press_force_out_of_range" and cmd.done


# ------------------------------------------------------ a deep first contact, and a contact lost before the distance limit
def _deep_contact_to_p4(depth=1.25):
    """A first contact at a depth past d_press + the window, then the wait, then the judging tick at or above F_touch, which starts P3."""
    st = replace(pm.State(stage="P2b", h_mm=-depth), f_touch_n=0.01)
    st, cmd = pm.step(st, obs(0.05, depth=depth), PLAN)  # the first contact
    for _ in range(3):
        st, cmd = pm.step(st, obs(0.05, depth=depth), PLAN)  # the wait
    st, cmd = pm.step(st, obs(0.05, depth=depth), PLAN)  # the judging tick: P3 raises the plate back to d_press
    return st, cmd


def test_a_deep_first_contact_is_raised_to_d_press_by_p3_and_the_gate_passes():
    st, cmd = _deep_contact_to_p4()
    assert cmd.failure is None and st.stage == "P4" and cmd.h_mm == pytest.approx(-1.0)
    rec = pm.summary(st, PLAN)
    assert rec["first_contact_depth_mm"] == pytest.approx(1.25) and rec["p3_direction"] == "up"
    assert rec["p3_moved_up_mm"] == pytest.approx(0.25) and rec["p3_moved_down_mm"] == 0.0
    for _ in range(PLAN.p4_ticks):
        st, cmd = pm.step(st, obs(0.05, depth=1.0), PLAN)
    assert cmd.stage == "GATE" and cmd.failure is None


def test_a_contact_lost_after_the_raise_fails_the_gate_with_press_force_out_of_range():
    st, _ = _deep_contact_to_p4()
    for _ in range(PLAN.p4_ticks):
        st, cmd = pm.step(st, obs(0.0, depth=1.0), PLAN)  # the plate is at d_press but the reaction is gone
    assert cmd.failure == "press_force_out_of_range" and cmd.done


def test_a_contact_lost_before_the_distance_limit_is_press_force_out_of_range_with_the_lost_tick_recorded():
    st = replace(pm.State(stage="P2b", h_mm=-0.1), f_touch_n=0.01)
    st, _ = pm.step(st, obs(0.05, depth=0.1), PLAN)  # the contact: P2b tick 1
    for _ in range(3):
        st, _ = pm.step(st, obs(0.0, depth=0.1), PLAN)  # the wait: P2b ticks 2 to 4
    st, cmd = pm.step(st, obs(0.0, depth=0.1), PLAN)  # the judging tick, P2b tick 5, loses the contact
    assert cmd.failure is None and st.lost_tick == 5 and cmd.h_mm == pytest.approx(-0.1 - V)
    while cmd.failure is None:
        st, cmd = pm.step(st, obs(0.0, depth=-cmd.h_mm), PLAN)  # the descent, with no reaction, to the limit
    assert cmd.failure == "press_force_out_of_range" and cmd.done and st.contact_seen
    assert pm.summary(st, PLAN)["lost_contact_p2b_tick"] == 5


def test_a_second_loss_keeps_the_first_lost_tick_and_the_first_contact():
    st = replace(pm.State(stage="P2b", h_mm=-0.1), f_touch_n=0.01)
    st, _ = pm.step(st, obs(0.05, depth=0.1), PLAN)  # the first contact: P2b tick 1
    for _ in range(4):
        st, _ = pm.step(st, obs(0.0, depth=0.1), PLAN)  # three wait ticks, then the judging tick 5 loses the contact
    assert st.lost_tick == 5
    st, _ = pm.step(st, obs(0.05, depth=-st.h_mm), PLAN)  # the descent regains the contact: a wait again, not a first contact
    for _ in range(4):
        st, _ = pm.step(st, obs(0.0, depth=-st.h_mm), PLAN)  # three wait ticks, then the judging tick 10 loses it a second time
    assert st.lost_tick == 5 and st.first_contact_tick == 1


def test_the_first_contact_depth_past_the_window_is_recorded_from_the_last_step():
    st = replace(pm.State(stage="P2b", h_mm=-1.0), f_touch_n=0.01)
    new, _ = pm.step(st, pm.Obs((0.05,) * 12, (1.3,) + (1.0,) * 11), PLAN)  # deep at the first step, inside at the last
    assert new.phase == "wait" and new.first_contact_depth_mm == pytest.approx(1.0)
    new, _ = pm.step(st, pm.Obs((0.05,) * 12, (1.0,) * 11 + (1.25,)), PLAN)  # inside at the first step, deep at the last
    assert new.phase == "wait" and new.first_contact_depth_mm == pytest.approx(1.25)  # recorded; P3 raises it later


# ------------------------------------------------------------------------------------------- the NaN rules and their reasons
def test_an_idle_tick_in_the_wait_holds_the_command_and_the_wait():
    st = replace(pm.State(stage="P2b", h_mm=-0.1, phase="wait", wait_left=2, contact_seen=True, first_contact_tick=1), f_touch_n=0.01)
    new, cmd = pm.step(st, obs(NAN), PLAN)
    assert (new.phase, new.wait_left, cmd.h_mm, cmd.failure) == ("wait", 2, -0.1, None)
    assert new.idle == {"P2b": 1}


def test_an_idle_tick_while_judging_delays_the_judgement():
    st = replace(pm.State(stage="P2b", h_mm=-0.1), phase="judge", wait_left=0, contact_seen=True, f_touch_n=0.1)
    st, cmd = pm.step(st, obs(NAN), PLAN)
    assert (st.stage, st.phase, cmd.h_mm) == ("P2b", "judge", -0.1)
    st, cmd = pm.step(st, obs(0.05, depth=0.1), PLAN)  # a measured tick below F_touch: the descent goes on
    assert st.phase == "descend" and cmd.h_mm == pytest.approx(-0.1 - V)


def test_an_idle_tick_in_the_descent_is_not_a_no_contact():
    new, cmd = pm.step(replace(pm.State(stage="P2b", h_mm=0.4), f_touch_n=0.01), obs(NAN), PLAN)
    assert cmd.h_mm == 0.4 and cmd.failure is None and not new.contact_seen


def test_idle_p2s_ticks_do_not_count_toward_its_three_ticks():
    st = replace(pm.State(stage="P2s", h_mm=1.0), ticks=2, hover_steps=(0.0,) * 24, hover_means=(0.0, 0.0))
    new, cmd = pm.step(st, obs(NAN), PLAN)
    assert new.stage == "P2s" and new.ticks == 2 and cmd.h_mm == 1.0


def test_idle_p4_ticks_do_not_count_toward_the_window():
    st = replace(pm.State(stage="P4", h_mm=-1.0, ticks=4, gate_steps=((1.0, 0.05),) * 48), f_touch_n=0.01)
    new, cmd = pm.step(st, obs(NAN, depth=1.0), PLAN)
    assert new.stage == "P4" and new.ticks == 4 and len(new.gate_steps) == 48 and not cmd.done


def test_a_partly_idle_tick_counts_its_measured_steps_in_the_judgement():
    st = replace(pm.State(stage="P2b", h_mm=-0.1), phase="judge", wait_left=0, contact_seen=True, f_touch_n=0.1)
    new, cmd = pm.step(st, pm.Obs((NAN, 0.3, 0.5) + (NAN,) * 9, (0.1,) * 12), PLAN)  # the mean of the measured steps is 0.4
    assert new.stage == "P3" and cmd.failure is None


def test_p2a_from_20_mm_with_the_solver_awake_takes_ten_measured_ticks_to_p2s():
    st, cmd = pm.initial_state(PLAN)
    assert cmd.stage == "P2a" and cmd.h_mm == 20.0
    for j in range(1, PLAN.p2a_ticks + 1):
        st, cmd = pm.step(st, measured(-st.h_mm), PLAN)
        if j < PLAN.p2a_ticks:
            assert st.stage == "P2a" and cmd.h_mm == pytest.approx(pm.p2a_height_mm(j, PLAN))
    assert st.stage == "P2s" and cmd.h_mm == PLAN.hover_mm and st.anomalies == ()


def test_p2a_clock_runs_over_not_near_idle_ticks_and_reads_no_contact_on_them():
    st, _ = pm.initial_state(PLAN)
    for j in range(1, 4):  # three ticks with the plate far from the tofu: the solver rests, so there is no reaction to read
        st, cmd = pm.step(st, idle("not_near", -st.h_mm), PLAN)
        assert cmd.failure is None and st.stage == "P2a" and cmd.h_mm == pytest.approx(pm.p2a_height_mm(j, PLAN))
    for _ in range(PLAN.p2a_ticks - 3):
        st, cmd = pm.step(st, measured(-st.h_mm), PLAN)
    assert st.stage == "P2s" and st.anomalies == () and cmd.failure is None


def test_p2a_reaches_p2s_when_every_tick_rests_not_near():
    st, _ = pm.initial_state(PLAN)
    for _ in range(PLAN.p2a_ticks):
        st, cmd = pm.step(st, idle("not_near", -st.h_mm), PLAN)
    assert st.stage == "P2s" and cmd.h_mm == PLAN.hover_mm and cmd.failure is None and st.anomalies == ()


@pytest.mark.parametrize("stage, start", [("P2a", pm.State(stage="P2a", h_mm=12.0)),
                                          ("P2b", pm.State(stage="P2b", h_mm=0.4)),
                                          ("P4", pm.State(stage="P4", h_mm=-1.0, f_touch_n=0.01))])
def test_a_near_idle_tick_holds_the_command_counts_the_cap_and_is_an_anomaly(stage, start):
    new, cmd = pm.step(start, idle("near", -start.h_mm), PLAN)
    assert new.stage == stage and cmd.h_mm == start.h_mm and new.ticks == start.ticks and new.total_ticks == 1
    assert new.anomalies == ((1, stage, "near"),)


def test_an_idle_tick_without_reasons_holds_counts_the_cap_and_is_an_anomaly():
    new, cmd = pm.step(pm.State(stage="P2a", h_mm=20.0), obs(NAN), PLAN)
    assert cmd.h_mm == 20.0 and new.ticks == 0 and new.anomalies == ((1, "P2a", "unknown"),)


@pytest.mark.parametrize("start", [pm.State(stage="P2s", h_mm=1.0), pm.State(stage="P2b", h_mm=0.4),
                                   pm.State(stage="P4", h_mm=-1.0, f_touch_n=0.01)], ids=["P2s", "P2b", "P4"])
def test_a_not_near_idle_tick_after_p2a_holds_and_is_an_anomaly(start):
    new, cmd = pm.step(start, idle("not_near", -start.h_mm), PLAN)
    assert cmd.h_mm == start.h_mm and new.stage == start.stage and new.anomalies == ((1, start.stage, "not_near"),)


def test_near_idle_ticks_alone_end_p2a_at_its_cap_as_time_out_and_are_all_recorded():
    st, _ = pm.initial_state(PLAN)  # the plate is within the margin, and the solver rests anyway
    cap = PLAN.tick_cap("P2a")
    for _ in range(cap - 1):
        st, cmd = pm.step(st, idle("near", -st.h_mm), PLAN)
        assert cmd.failure is None
    st, cmd = pm.step(st, idle("near", -st.h_mm), PLAN)
    assert cmd.failure == "time_out" and cmd.done and len(st.anomalies) == cap


def test_a_partly_idle_tick_is_an_ordinary_measured_tick_even_with_near_steps():
    st, _ = pm.initial_state(PLAN)
    reactions = (NAN, 0.0) + (0.0,) * 10
    reasons = ("near", "") + ("",) * 10
    st, cmd = pm.step(st, pm.Obs(reactions, (-20.0,) * 12, rest_steps=reasons), PLAN)
    assert st.ticks == 1 and st.anomalies == () and cmd.failure is None


# ------------------------------------------------------------------------------------------------------------------- the boundaries
def test_f_touch_has_the_floor_when_the_hover_is_quiet():
    st = replace(pm.State(stage="P2s", h_mm=1.0), ticks=2, hover_steps=(0.0,) * 24, hover_means=(0.0, 0.0))
    new, _ = pm.step(st, obs(0.0), PLAN)
    assert new.sigma_mov_n == pytest.approx(0.0) and new.f_touch_n == pytest.approx(0.01)


def test_three_sigma_wins_when_the_hover_is_noisy():
    st = replace(pm.State(stage="P2s", h_mm=1.0), ticks=2, hover_steps=(0.0, 0.08) * 12, hover_means=(0.04, 0.04))
    new, _ = pm.step(st, pm.Obs((0.0, 0.08) * 6, (-1.0,) * 12), PLAN)
    assert new.sigma_mov_n == pytest.approx(0.04) and new.f_touch_n == pytest.approx(0.12)


def test_a_contact_exactly_at_f_touch_counts_as_contact():
    # 0.125 is exact in binary, so the tick mean is exactly the threshold (a sum of twelve 0.1s would fall just short)
    new, _ = pm.step(replace(pm.State(stage="P2b", h_mm=-0.1), f_touch_n=0.125), obs(0.125, depth=0.1), PLAN)
    assert new.phase == "wait" and new.first_contact_tick == 1


def test_the_wait_is_three_measured_ticks_then_the_judging_tick():
    st, _ = pm.step(replace(pm.State(stage="P2b", h_mm=-0.1), f_touch_n=0.01), obs(0.05, depth=0.1), PLAN)  # the contact
    phases = []
    for _ in range(3):
        st, cmd = pm.step(st, obs(0.0, depth=0.1), PLAN)  # wait ticks: their reaction is not read
        phases.append(st.phase)
        assert cmd.h_mm == pytest.approx(-0.1)
    assert phases == ["wait", "wait", "judge"]


def test_a_failed_judgement_resumes_the_descent_at_the_approach_speed():
    st = replace(pm.State(stage="P2b", h_mm=-0.1), phase="judge", wait_left=0, contact_seen=True, f_touch_n=0.1)
    new, cmd = pm.step(st, obs(0.099, depth=0.1), PLAN)
    assert (new.stage, new.phase) == ("P2b", "descend") and cmd.h_mm == pytest.approx(-0.1 - V)


def test_the_judging_tick_exactly_at_f_touch_starts_p3():
    st = replace(pm.State(stage="P2b", h_mm=-0.5), phase="judge", wait_left=0, contact_seen=True, f_touch_n=0.125)
    new, cmd = pm.step(st, obs(0.125, depth=0.5), PLAN)  # 0.125 is exact in binary, so the tick mean is the threshold itself
    assert new.stage == "P3" and cmd.h_mm == pytest.approx(-0.5 - PLAN.v_p3_mm_per_tick)


def test_an_early_contact_exactly_at_its_threshold_is_early_contact():
    new, cmd = pm.step(replace(pm.State(stage="P2a", h_mm=5.0), ticks=2), obs(0.125), pm.Plan(f_touch_estimate_n=0.125))
    assert cmd.failure == "press_early_contact" and new.stage == "P2a"


# ---------------------------------------------------------------------------------- the difference from T1: no force in the ring
def test_the_p3_command_does_not_depend_on_the_reaction():
    st = replace(pm.State(stage="P3", h_mm=-0.5), f_touch_n=0.01)
    weak, cmd_weak = pm.step(st, obs(0.01, depth=0.5), PLAN)
    strong, cmd_strong = pm.step(st, obs(5.0, depth=0.5), PLAN)
    assert cmd_weak.h_mm == cmd_strong.h_mm and weak.stage == strong.stage


def test_the_depth_ring_never_passes_the_press_depth_even_under_a_huge_reaction():
    state, cmd, log = run_press(PLAN, Plant(k_fast=3.45))  # ten times the stiffness
    assert cmd.stage == "GATE" and cmd.failure is None
    assert all(-h <= PLAN.d_press_mm + 1e-9 for stage, h, _ in log if stage in ("P3", "P4"))


# ---------------------------------------------------------------------------------------------------------------- the gate's edges
@pytest.mark.parametrize("depth, passed", [(0.8, True), (1.2, True), (0.79, False), (1.21, False)])
def test_the_depth_window_edges_are_inclusive(depth, passed):
    assert pm.gate_report([(depth, 0.05)] * 12, PLAN, 0.01)["passed"] is passed


def test_a_reaction_exactly_at_f_touch_passes_and_nan_fails():
    assert pm.gate_report([(1.0, 0.01)], PLAN, 0.01)["passed"]
    assert not pm.gate_report([(1.0, NAN)], PLAN, 0.01)["passed"]


def test_a_step_cap_limit_is_reported_beside_the_window():
    report = pm.gate_report([(1.0, 0.05), (1.6, 0.05)], PLAN, 0.01)
    assert report["steps_out_of_window"] == 1 and report["steps_over_cap"] == 1 and report["passed"] is False


@pytest.mark.parametrize("depth, passed", [(1.25, True), (0.75, True), (1.26, False), (0.74, False), (1.0, True)])
def test_the_window_edges_are_exact_with_a_binary_window(depth, passed):
    assert pm.gate_report([(depth, 0.05)] * 12, pm.Plan(depth_window_mm=0.25), 0.01)["passed"] is passed


@pytest.mark.parametrize("skip", [0, 1])
def test_the_gate_window_leaves_out_the_first_skipped_p4_ticks(skip):
    plan = pm.Plan(gate_skip_ticks=skip)
    st, cmd = pm.State(stage="P4", h_mm=-1.0, f_touch_n=0.01), None
    for depth in (1.3, 1.0, 1.0, 1.0, 1.0):  # the first P4 tick is out of the window; the other four are inside it
        st, cmd = pm.step(st, pm.Obs((0.05,) * 12, (depth,) * 12), plan)
    assert len(st.gate_steps) == (5 - skip) * 12
    if skip == 0:
        assert cmd.failure == "press_force_out_of_range"
    else:
        assert cmd.failure is None and cmd.stage == "GATE"


def test_the_skipped_first_p4_tick_is_recorded_with_its_depth_deviation_and_reaction():
    st = pm.State(stage="P4", h_mm=-1.0, f_touch_n=0.01)
    st, _ = pm.step(st, pm.Obs((0.04,) * 12, (1.3,) * 12), PLAN)  # the first P4 tick, left out of the gate by default
    rec = pm.summary(st, PLAN)
    assert rec["gate_skip_ticks"] == 1 and rec["gate_window_steps"] == 0
    assert rec["gate_skipped"] == [{"depth_dev_max_mm": 0.3, "reaction_min_N": 0.04}]


@pytest.mark.parametrize("kwargs", [dict(gate_skip_ticks=5), dict(gate_skip_ticks=-1), dict(p2a_tick_cap=9), dict(p4_tick_cap=4)])
def test_the_gate_skip_and_the_stage_caps_are_checked(kwargs):
    with pytest.raises(ValueError):
        pm.Plan(**kwargs)


@pytest.mark.parametrize("stage, start", [("P2a", pm.State(stage="P2a", h_mm=20.0)),
                                          ("P2s", pm.State(stage="P2s", h_mm=1.0)),
                                          ("P4", pm.State(stage="P4", h_mm=-1.0, f_touch_n=0.01))])
def test_idle_ticks_alone_end_a_stage_as_time_out_at_its_cap(stage, start):
    st, cap = start, PLAN.tick_cap(stage)
    for _ in range(cap - 1):
        st, cmd = pm.step(st, obs(NAN), PLAN)
        assert cmd.failure is None and cmd.stage == stage
    st, cmd = pm.step(st, obs(NAN), PLAN)
    assert cmd.failure == "time_out" and cmd.done
