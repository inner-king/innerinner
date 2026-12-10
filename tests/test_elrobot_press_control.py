# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the press state machine (scripts/elrobot/twoarm/press_control.py, coder 2, 2026-11-14). They cover the stages and their
order, the two stiffnesses, the hover, the time-based ends of P1 and P2a with the side limit at the end of P2a, the force-only P2b with
its post-contact wait, P3's window and caps, the P4 hold, the two speeds of P2b (the v2 press, design 5.30 (A)), the solver record and the
stop rule. The spring is the simulation
check's (PRESS_rules_sim_coder1.md §1): the tip is pinned on the top once its depth is positive, so the force is K times the depth with
no lag; the tick reading is that force plus Gaussian noise of sigma / sqrt(3), the mean of three per-step samples of sigma each."""

import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "press_control.py"
_spec = importlib.util.spec_from_file_location("press_control", _PATH)
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)


def run(plan, *, top_mm=0.0, k_true=6.98, sigma=0.0, seed=0, d0=(0.0, 0.0), vert_err=0.0, max_ticks=1500, start=None):
    """Drive the machine with the spring, from P1 or from `start`. Returns the final state and, per tick, (the stage before the tick, the
    true depth, the true force). k_true may be a function of the generator, drawn at every tick."""
    rng = np.random.default_rng(seed)
    st = pc.PressState() if start is None else start
    recs = []
    for _ in range(max_ticks):
        k = k_true(rng) if callable(k_true) else k_true
        tip = st.h_mm + vert_err
        depth = max(0.0, top_mm - tip)
        f_true = k * depth
        noise = float(rng.normal(0.0, sigma / np.sqrt(3.0))) if sigma > 0 else 0.0
        obs = pc.Observation(reached=True, side_error_mm=(st.side_xy_mm[0] + d0[0], st.side_xy_mm[1] + d0[1]),
                             force_n=f_true + noise, contact=depth > 0.0, vertical_error_mm=vert_err)
        stage = st.stage
        st, cmd = pc.step(st, obs, plan)
        recs.append((stage, depth, f_true))
        if cmd.done:
            break
    return st, recs


def judge_start(k, f0):
    """The simulation check's judging start (its table 5): the tick at F0 after the wait, the tip pinned at depth F0 / K, P3 next."""
    return pc.PressState(stage="P2b", p2b_ticks=5, h_mm=-f0 / k, hover_mm=1.0, contact_seen=True, post_contact=True, wait_left=0)


def p3_ticks(recs):
    """P3 ticks as the simulation counts them: the judging tick (its record is P2b) plus every P3 record, the tick that enters P4 included."""
    return 1 + sum(1 for stage, _, _ in recs if stage == "P3")


def p4_force(recs):
    """The true force of the first P4 record. The hold is quasi-static, so this is the force of the whole hold."""
    return next(f for stage, _, f in recs if stage == "P4")


def test_v_and_the_limit_come_from_their_own_stiffness():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)
    assert plan.v_mm_per_tick == pytest.approx(0.3 / (3 * 6.98))
    assert 0.014 <= plan.v_mm_per_tick <= 0.0145
    assert plan.limit_mm(1.0) == pytest.approx(1.0 + 1.0 + 0.2 / 0.3)
    fast = pc.PressPlan(k_speed_nmm=1.9, k_limit_nmm=0.3)
    assert fast.v_mm_per_tick == pytest.approx(0.3 / (3 * 1.9))
    # one tick adds (F_hi - F_lo) / 3 = 0.1 N to the force at any stiffness, so the first contact cannot pass F_hi
    assert plan.v_mm_per_tick * 6.98 == pytest.approx(0.1)
    assert fast.v_mm_per_tick * 1.9 == pytest.approx(0.1)


def test_the_gain_defaults_to_the_speed_stiffness_and_can_differ():
    assert pc.PressPlan(6.98, 0.3).gain_nmm == 6.98
    assert pc.PressPlan(6.98, 0.3, k_gain_nmm=0.3).gain_nmm == 0.3


@pytest.mark.parametrize("err, expected", [(0.0, 1.0), (0.2, 1.0), (0.5, 1.5), (-0.5, 1.5), (-1.0, 3.0)])
def test_the_hover_is_one_mm_or_three_times_the_vertical_error(err, expected):
    assert pc.hover_height_mm(err) == pytest.approx(expected)


def test_contact_during_the_approach_is_an_early_contact():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)
    st, recs = run(plan, top_mm=5.0)  # the true top face is 5 mm above the expected one: the descent touches it
    assert st.failure == "press_early_contact"
    assert st.stage == "P2a" and recs[-1][0] == "P2a"


def test_contact_during_the_side_correction_is_an_early_contact():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)
    st = pc.PressState(stage="P2s", ticks=1, h_mm=1.0)
    new, cmd = pc.step(st, pc.Observation(contact=True, side_error_mm=(0.1, 0.0), force_n=0.0), plan)
    assert new.failure == "press_early_contact" and cmd.done and new.stage == "P2s"


def test_no_contact_within_the_limit_is_press_no_contact():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)
    st, recs = run(plan, top_mm=-5.0, max_ticks=600)  # the true face is 5 mm lower: the tip never reaches it
    assert st.failure == "press_no_contact"
    assert st.contact_seen is False
    assert st.descended_mm > plan.limit_mm(1.0)
    budget = plan.budget_ticks(1.0)
    assert st.p2b_ticks in (budget, budget + 1)
    assert all(depth == 0.0 for stage, depth, _ in recs if stage == "P2b")


def test_contact_that_never_reaches_F_lo_by_the_limit_is_force_out_of_range():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)
    st, _ = run(plan, top_mm=0.0, k_true=0.05, max_ticks=600)  # a soft contact of 0.05 N/mm
    assert st.failure == "press_force_out_of_range"
    assert st.contact_seen is True


def test_the_nominal_run_visits_the_stages_in_order_and_ends_at_the_gate():
    plan = pc.PressPlan(k_speed_nmm=3.0, k_limit_nmm=0.3)
    st, recs = run(plan, top_mm=0.0, k_true=3.0)
    stages = [s for i, (s, _, _) in enumerate(recs) if i == 0 or s != recs[i - 1][0]]
    assert stages == ["P1", "P2a", "P2s", "P2b", "P3", "P4"]
    assert st.stage == "GATE" and st.failure is None
    with pytest.raises(ValueError):
        pc.step(st, pc.Observation(), plan)


def test_the_hover_follows_the_vertical_error_and_p2b_starts_there():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)
    st, _ = run(plan, top_mm=0.0, k_true=6.98, vert_err=0.5)
    assert st.hover_mm == pytest.approx(1.5)
    assert st.vertical_error_mm == pytest.approx(0.5)
    assert st.stage == "GATE"


@pytest.mark.parametrize("k", [1.9, 3.0, 6.98])
def test_with_noise_the_true_force_never_passes_F_hi_while_descending_or_correcting(k):
    plan = pc.PressPlan(k_speed_nmm=k, k_limit_nmm=0.3)
    worst, gates = 0.0, 0
    for seed in range(20):
        st, recs = run(plan, top_mm=0.0, k_true=k, sigma=0.09, seed=seed)
        worst = max([worst] + [f for stage, _, f in recs if stage in ("P2b", "P3")])
        gates += st.stage == "GATE"
    assert worst <= 0.5
    assert gates >= 16  # most runs reach the gate at sigma 0.09 per physics step (three ticks in range in a row)


def test_a_slipping_stiffness_ends_in_the_gate_or_a_named_failure():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)
    allowed = {"press_no_contact", "press_force_out_of_range"}
    for seed in range(10):
        st, _ = run(plan, top_mm=0.0, k_true=lambda rng: float(rng.uniform(1.9, 6.98)), sigma=0.05, seed=seed)
        assert st.stage == "GATE" or st.failure in allowed


def test_a_gain_far_above_the_true_stiffness_is_slow_and_ends_in_P3_as_out_of_range():
    """The gain 6.98 against a true 0.3 N/mm: one tick moves the force by about 0.003 N, so P3 cannot reach the window's lower edge
    (0.275 N) within ten ticks. The press ends as a named failure and never passes F_hi. The old window let such a press through to the
    gate near F_lo."""
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)  # the gain is 6.98, the true stiffness 0.3
    st, recs = run(plan, top_mm=0.0, k_true=0.3)
    assert st.stage == "P3" and st.failure == pc.FAIL_OUT_OF_RANGE
    assert p3_ticks(recs) == plan.p3_ticks
    assert max(f for stage, _, f in recs if stage in ("P2b", "P3")) < pc.F_HI_N


# --- the two-speed press (design 5.30 (A)): the fast descent before the first contact is seen, the slow v after it ---

# the face height measured in crash check 2, 0.204 mm above the expected top face (design 5.30: 면 높이 0.204 mm): the travel before the first
# contact is then 1 − 0.204 = 0.80 mm, the design's number. With the face at the nominal top the travel is the whole 1 mm hover.
MEASURED_FACE_MM = 0.204


def test_one_speed_descends_at_v_on_every_tick_and_counts_no_fast_tick():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)
    assert plan.k_fast_nmm is None and plan.v_fast_mm_per_tick == plan.v_mm_per_tick
    st, _ = run(plan, top_mm=0.0, k_true=6.98)
    assert st.stage == "GATE" and st.fast_ticks == 0
    assert pc.summary(st, plan)["p2b_fast_ticks"] == 0


def test_v2_is_the_measured_stiffness_with_the_fast_descent_at_F_lo_over_7_8():
    plan = pc.PressPlan.v2(6.4839)
    assert plan.k_speed_nmm == plan.k_limit_nmm == plan.k_gain_nmm == pytest.approx(6.4839)
    assert plan.k_fast_nmm == pc.K_STICK_MAX_NMM == 7.8
    assert plan.v_mm_per_tick == pytest.approx(0.3 / (3 * 6.4839), rel=1e-12)  # 0.01542 mm a tick
    assert plan.v_fast_mm_per_tick == pytest.approx(0.2 / 7.8, rel=1e-12)  # 0.02564 mm a tick


def test_the_descent_is_fast_until_a_contact_report_or_F_lo_and_slow_after_it():
    plan = pc.PressPlan.v2(6.4839)
    st = pc.PressState(stage="P2b", h_mm=1.0, hover_mm=1.0)
    st, _ = pc.step(st, pc.Observation(force_n=0.0, contact=False), plan)  # nothing seen yet: the descent is fast
    assert st.h_mm == pytest.approx(1.0 - plan.v_fast_mm_per_tick) and st.fast_ticks == 1 and st.first_contact_tick is None
    st, _ = pc.step(st, pc.Observation(force_n=0.1, contact=True, force_max_n=0.12), plan)  # a contact report below F_lo: slow after it
    assert st.h_mm == pytest.approx(1.0 - plan.v_fast_mm_per_tick - plan.v_mm_per_tick)
    assert st.fast_ticks == 1 and st.first_contact_tick == 2
    assert st.first_contact_force_n == pytest.approx(0.1) and st.first_contact_force_max_n == pytest.approx(0.12)
    st, _ = pc.step(st, pc.Observation(force_n=0.0, contact=False), plan)  # the contact stays seen: still slow
    assert st.h_mm == pytest.approx(1.0 - plan.v_fast_mm_per_tick - 2 * plan.v_mm_per_tick) and st.fast_ticks == 1


def test_a_force_at_F_lo_without_a_contact_report_starts_the_wait_but_is_not_the_first_contact():
    plan = pc.PressPlan.v2(6.4839)
    st = pc.PressState(stage="P2b", h_mm=1.0, hover_mm=1.0)
    st, _ = pc.step(st, pc.Observation(force_n=0.21, contact=False, force_max_n=0.3), plan)
    assert st.wait_left == 3 and st.h_mm == 1.0 and st.fast_ticks == 0  # the wait starts without a descent, as before
    assert st.contact_seen and st.first_contact_tick is None  # seen (the descent slows), but no contact report: not the first contact (design 5.35)


@pytest.mark.parametrize("k_true", [6.2, 7.25, 7.8])
def test_the_two_speed_press_reaches_the_gate_in_28_to_40_p2b_ticks_on_the_measured_face(k_true):
    plan = pc.PressPlan.v2(6.4839)
    st, _ = run(plan, top_mm=MEASURED_FACE_MM, k_true=k_true)
    assert st.stage == "GATE" and st.failure is None
    assert 28 <= st.p2b_ticks <= 40  # the design's count (5.30 (A)): 32 fast ticks over 0.80 mm, the contact tick, one slow tick and the wait
    assert st.fast_ticks == 32 and st.first_contact_tick == 33  # the 33rd tick is the first that sees the contact
    assert st.first_contact_force_n <= k_true * plan.v_fast_mm_per_tick + 1e-12  # one fast tick adds at most K × v_fast to the force
    assert st.first_contact_force_n <= pc.F_HI_N


def test_a_fast_stiffness_above_K_stick_max_records_a_first_contact_force_above_F_lo_and_ends_in_a_gate_or_a_named_failure():
    plan = pc.PressPlan.v2(6.4839)
    st, _ = run(plan, top_mm=MEASURED_FACE_MM, k_true=13.4)
    assert st.first_contact_force_n is not None and st.first_contact_force_n > pc.F_LO_N  # one fast tick gives 0.27 N here
    assert st.stage == "GATE" or st.failure is not None  # recorded, not corrected; the end is named either way


@pytest.mark.parametrize("h", [1.0, 2.5])
def test_the_budget_the_limit_and_the_tick_cap_stay_on_the_slow_speed_as_in_the_one_speed_press(h):
    one, two = pc.PressPlan.measured(6.4839), pc.PressPlan.v2(6.4839)
    assert two.budget_ticks(h) == one.budget_ticks(h)
    assert two.p2b_tick_cap(h) == one.p2b_tick_cap(h)
    assert two.limit_mm(h) == one.limit_mm(h)


def test_the_two_speed_press_is_refused_when_its_fast_descent_would_be_below_the_slow_one():
    pc.PressPlan.v2(4.0)  # the slow descent is 0.0250 mm a tick here, the fast one 0.0256: allowed
    with pytest.raises(ValueError, match="at least 3.90 N/mm"):
        pc.PressPlan.v2(3.8)
    with pytest.raises(ValueError):
        pc.PressPlan(k_speed_nmm=6.4839, k_limit_nmm=6.4839, k_fast_nmm=-1.0)


def test_the_first_episode_of_the_two_speed_press_is_the_first_episode_with_the_fast_descent():
    plan = pc.PressPlan.v2_first_episode()
    base = pc.PressPlan.first_episode()
    assert plan.k_speed_nmm == base.k_speed_nmm and plan.k_limit_nmm == base.k_limit_nmm and plan.p3_ticks == base.p3_ticks == 15
    assert plan.k_fast_nmm == pc.K_STICK_MAX_NMM and base.k_fast_nmm is None
    assert plan.v_mm_per_tick == base.v_mm_per_tick and plan.v_fast_mm_per_tick == pytest.approx(0.2 / 7.8)


def test_the_four_ticks_after_the_first_contact_are_kept_whatever_stage_they_fall_in_and_the_contact_tick_is_not():
    plan = pc.PressPlan.v2(6.4839)
    st = pc.PressState(stage="P2b", h_mm=0.5, hover_mm=1.0)
    st, _ = pc.step(st, pc.Observation(force_n=0.25, contact=True, force_max_n=0.26), plan)  # the contact tick, at F_lo: the wait starts on it
    assert st.first_contact_tick == 1 and st.first_contact_sample_index == 0 and st.after_contact_forces == ()
    for force, fmax in ((0.3, 0.31), (0.22, 0.23), (0.4, 0.45), (0.35, 0.36)):  # the three wait ticks and the judging tick
        st, _ = pc.step(st, pc.Observation(force_n=force, contact=True, force_max_n=fmax), plan)
    assert st.stage == "P3"  # the judging tick at 0.35 N started P3, and its force is recorded all the same
    assert st.after_contact_forces == (0.3, 0.22, 0.4, 0.35)
    assert st.after_contact_max_forces == (0.31, 0.23, 0.45, 0.36)
    st, _ = pc.step(st, pc.Observation(force_n=0.9, contact=True, force_max_n=0.95), plan)  # a later P3 tick is not kept
    assert st.after_contact_forces == (0.3, 0.22, 0.4, 0.35)
    s = pc.summary(st, plan)
    assert s["wait_max_obs_N"] == pytest.approx(0.4) and s["wait_max_step_N"] == pytest.approx(0.45)
    assert s["after_contact_forces_N"] == [0.3, 0.22, 0.4, 0.35]


def test_the_fit_leaves_out_the_first_contact_sample_and_keeps_the_old_value_beside_it():
    k = 2.0
    line = tuple((d, k * d) for d in (0.15, 0.18, 0.21, 0.24))  # a press on the line F = K d
    partial = (0.1, 0.6 * k * 0.1)  # the first contact: the force has only just begun to rise, at 60 % of the line
    samples = (partial,) + line
    assert pc.stiffness_ls_N_per_mm(line, 0.5) == pytest.approx(k, rel=1e-9)  # a straight line gives its own stiffness
    assert pc.stiffness_ls_N_per_mm(samples, 0.5, skip_index=0) == pytest.approx(k, rel=1e-9)  # leaving the partial sample out keeps it
    with_first = pc.stiffness_ls_N_per_mm(samples, 0.5)
    assert with_first > 1.2 * k  # the partial sample inflates the fit (2.52 here)
    st = pc.PressState(hover_mm=1.0, samples=samples, first_contact_sample_index=0)
    s = pc.summary(st, pc.PressPlan.measured(k))
    assert s["k_measured_N_mm"] == pytest.approx(k, rel=1e-9) and s["k_measured_with_first_N_mm"] == pytest.approx(with_first)
    assert s["first_contact_sample_excluded"] is True
    assert s["k_measured_record"]["n"] == 4 and s["k_measured_record"]["n_with_first"] == 5


def test_a_first_contact_sample_above_the_fit_range_is_not_counted_as_excluded():
    samples = ((0.3, 0.7),) + tuple((d, 2.0 * d) for d in (0.15, 0.18, 0.21, 0.24))  # the first contact's force is above F_hi
    st = pc.PressState(hover_mm=1.0, samples=samples, first_contact_sample_index=0)
    s = pc.summary(st, pc.PressPlan.measured(2.0))
    assert s["first_contact_sample_excluded"] is False
    assert s["k_measured_N_mm"] == pytest.approx(2.0, rel=1e-9) and s["k_measured_with_first_N_mm"] == pytest.approx(2.0, rel=1e-9)


def test_the_dart_weight_is_one_then_falls_to_zero_over_p2a_and_is_zero_after():
    w = [pc.dart_weight("P2a", j) for j in range(10)]
    assert pc.dart_weight("P1") == 1.0
    assert all(a >= b for a, b in zip(w, w[1:]))
    assert 0.98 < w[0] < 1.0
    assert w[-1] == pytest.approx(0.0, abs=1e-12)
    for stage in ("P2s", "P2b", "P3", "P4"):
        assert pc.dart_weight(stage) == 0.0


def test_the_solver_record_has_the_settings_and_refuses_nonsense():
    rec = pc.solver_record(32, 1, 1.0 / 120.0, True)
    assert rec["position_iterations"] == 32 and rec["velocity_iterations"] == 1
    assert rec["physics_dt_s"] == pytest.approx(1.0 / 120.0)
    assert rec["self_collisions"] is True and rec["solver_type"] == "not readable"
    assert pc.solver_record(32, 1, 1.0 / 240.0, False, solver_type="TGS")["solver_type"] == "TGS"
    with pytest.raises(ValueError):
        pc.solver_record(0, 1, 1.0 / 120.0, True)
    with pytest.raises(ValueError):
        pc.solver_record(32, 1, 0.0, True)


def test_a_self_collision_switch_the_simulator_does_not_give_is_recorded_as_null_not_false():
    assert pc.solver_record(32, 1, 1.0 / 120.0, None)["self_collisions"] is None
    assert pc.solver_record(32, 1, 1.0 / 120.0, False)["self_collisions"] is False


def test_the_stop_rule_stops_the_batch_after_more_than_three_gate_failures():
    assert pc.batch_must_stop(3) is False
    assert pc.batch_must_stop(4) is True


def test_the_summary_is_json_and_has_the_recorded_fields():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)
    st, _ = run(plan, top_mm=0.0, k_true=6.98, sigma=0.05, seed=3)
    s = pc.summary(st, plan)
    for key in ("k_speed_N_mm", "k_limit_N_mm", "k_gain_N_mm", "hover_mm", "vertical_error_mm", "p2b_limit_mm", "p2b_budget_ticks",
                "contact_seen", "samples_depth_force_N", "failure", "stage_reached", "p3_ticks_cap",
                "p3_window_half_N", "in_range_run", "side_error_after_mm", "p2b_tick_cap", "k_fast_N_mm", "v_fast_mm_per_tick",
                "p2b_fast_ticks", "first_contact_p2b_tick", "first_contact_force_N", "first_contact_force_max_N",
                "k_measured_with_first_N_mm", "wait_max_obs_N", "wait_max_step_N", "first_contact_sample_excluded"):
        assert key in s
    json.dumps(s)


def test_the_two_speed_summary_records_the_fast_ticks_and_the_first_contact_and_is_json():
    plan = pc.PressPlan.v2(6.4839)
    st, _ = run(plan, top_mm=MEASURED_FACE_MM, k_true=6.4839, sigma=0.05, seed=3)
    s = pc.summary(st, plan, k_planning_nmm=6.4839)
    assert s["k_fast_N_mm"] == 7.8 and s["v_fast_mm_per_tick"] == pytest.approx(0.2 / 7.8, abs=1e-6)
    assert s["p2b_fast_ticks"] == st.fast_ticks and s["first_contact_p2b_tick"] == st.first_contact_tick
    assert s["first_contact_force_N"] == pytest.approx(st.first_contact_force_n, abs=1e-6)
    json.dumps(s)


def test_the_plan_refuses_a_zero_stiffness_or_an_unordered_force_range():
    with pytest.raises(ValueError):
        pc.PressPlan(k_speed_nmm=0.0, k_limit_nmm=0.3)
    with pytest.raises(ValueError):
        pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3, k_gain_nmm=-1.0)
    with pytest.raises(ValueError):
        pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3, f_lo_n=0.4, f_target_n=0.35)


def test_a_failed_press_takes_no_more_ticks():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)
    st = pc.PressState(stage="P2a", ticks=3, failure="time_out")
    with pytest.raises(ValueError):
        pc.step(st, pc.Observation(), plan)


def test_the_wait_counts_ticks_without_descending_or_judging():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3, tick_wait_after_contact=3)
    st = pc.PressState(stage="P2b", p2b_ticks=5, h_mm=-0.01, contact_seen=False)
    st, _ = pc.step(st, pc.Observation(force_n=0.25, contact=True), plan)  # the first tick at F_lo: the wait starts, depth held
    assert st.stage == "P2b" and st.wait_left == 3 and st.h_mm == -0.01
    for _ in range(3):  # the wait: even a force above F_lo is not judged yet
        st, _ = pc.step(st, pc.Observation(force_n=0.3, contact=True), plan)
        assert st.stage == "P2b" and st.h_mm == -0.01
    assert st.wait_left == 0
    st, _ = pc.step(st, pc.Observation(force_n=0.3, contact=True), plan)  # the judging tick: F >= F_lo starts P3
    assert st.stage == "P3"


def test_the_decisions_use_the_control_reading_and_the_tick_extremes_are_only_recorded():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3, tick_wait_after_contact=0)
    st = pc.PressState(stage="P2b", p2b_ticks=5, h_mm=-0.01, contact_seen=True, post_contact=True, wait_left=0)
    low_control = pc.Observation(force_n=0.05, contact=True, force_mean_n=0.05, force_max_n=0.9)
    st2, _ = pc.step(st, low_control, plan)
    assert st2.stage == "P2b"  # the tick maximum of 0.9 N does not start P3
    high_control = pc.Observation(force_n=0.25, contact=True, force_mean_n=0.05, force_max_n=0.1)
    st3, _ = pc.step(st, high_control, plan)
    assert st3.stage == "P3"  # the control reading of 0.25 N does, whatever the tick mean says


def test_p1_and_p2a_end_by_time_even_when_the_tip_has_not_reached_its_target():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)
    st = pc.PressState()
    for _ in range(pc.P1_TICKS - 1):
        st, _ = pc.step(st, pc.Observation(reached=False), plan)
        assert st.stage == "P1"
    st, _ = pc.step(st, pc.Observation(reached=False), plan)
    assert st.stage == "P2a" and st.failure is None
    for _ in range(pc.P2A_TICKS - 1):
        st, _ = pc.step(st, pc.Observation(reached=False), plan)
        assert st.stage == "P2a"
    st, _ = pc.step(st, pc.Observation(reached=False), plan)
    assert st.stage == "P2s" and st.failure is None


@pytest.mark.parametrize("err, stage, failure", [((9.0, 0.0), "P2a", pc.FAIL_IK_RESIDUAL), ((6.0, 6.0), "P2a", pc.FAIL_IK_RESIDUAL),
                                                  ((8.0, 0.0), "P2s", None), ((7.0, 0.0), "P2s", None)])
def test_a_lateral_error_over_8_mm_at_the_end_of_P2a_is_ik_residual_and_7_mm_continues(err, stage, failure):
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)
    st = pc.PressState(stage="P2a", ticks=9, h_mm=1.0, hover_mm=1.0)
    new, cmd = pc.step(st, pc.Observation(side_error_mm=err), plan)
    assert new.stage == stage and new.failure == failure
    assert cmd.done == (failure is not None)


@pytest.mark.parametrize("f0", [0.227, 0.200])
def test_the_first_episode_gain_reaches_P4_within_10_ticks_from_a_judging_force_near_F_lo(f0):
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=1.887, p3_ticks=10)  # K_speed and gain 6.98, the later episodes' 10-tick cap
    st, recs = run(plan, k_true=1.9, start=judge_start(1.9, f0))
    assert st.stage == "GATE" and p3_ticks(recs) <= 10


@pytest.mark.parametrize("f0, allowed", [(0.227, (4,)), (0.200, (4, 5))])
def test_a_measured_stiffness_equal_to_its_gain_takes_4_p3_ticks_from_a_judging_force_near_F_lo(f0, allowed):
    # 0.200 N lands one tick later on the window's lower edge (0.275 N = 0.35 - 0.075), so its count can be 4 or 5 by rounding
    st, recs = run(pc.PressPlan.measured(1.9), k_true=1.9, start=judge_start(1.9, f0))
    assert st.stage == "GATE" and p3_ticks(recs) in allowed


def _state_on_a_line(k, hover=1.0):
    """A state whose samples lie on a straight line of stiffness k: depth d = F / k, for forces between F_lo and F_hi."""
    return pc.PressState(hover_mm=hover, samples=tuple((f / k, f) for f in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45)))


def test_the_kp_rule_is_retired_and_the_summary_keeps_the_measured_and_the_planning_stiffness_apart():
    # design 5.30 retires the kp rule of design 1.4: its constants and function are gone and no summary key names it (the runner records the
    # left kp in force instead). The episode's own stiffness is still measured, and the planning value is recorded beside it, not used.
    for name in ("kp_rule_ticks", "P2B_KP_RULE_TICKS", "KP_RULE_SUGGESTED_LEFT_KP"):
        assert not hasattr(pc, name), name
    plan = pc.PressPlan()
    s = pc.summary(pc.PressState(hover_mm=1.0), plan)
    assert s["k_measured_N_mm"] is None and s["k_measured_record"]["reason"] == "fewer than two samples with 0 < F <= F_hi"
    assert not any(key.startswith("kp_rule") for key in s)
    s = pc.summary(_state_on_a_line(6.98), plan, k_planning_nmm=1.9)
    assert s["k_measured_N_mm"] == pytest.approx(6.98) and s["k_planning_N_mm"] == 1.9
    assert not any(key.startswith("kp_rule") for key in s)


def test_the_lateral_error_after_three_side_corrections_is_recorded_at_the_first_P2b_tick():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)
    st, _ = run(plan, top_mm=0.0, k_true=6.98, d0=(1.0, 0.0))
    # each correction halves the error: 1 mm at the end of P2a, then 0.5, 0.25 and 0.125 mm at the first P2b tick
    assert st.side_error_after_mm == pytest.approx((0.125, 0.0))


def test_p2b_switches_to_P3_on_the_force_alone_with_no_contact_report():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)
    st = pc.PressState(stage="P2b", h_mm=1.0, hover_mm=1.0)
    for _ in range(400):
        depth = max(0.0, -st.h_mm)
        st, cmd = pc.step(st, pc.Observation(force_n=6.98 * depth, contact=False), plan)
        if cmd.done or st.stage != "P2b":
            break
    assert st.stage == "P3" and st.failure is None and st.contact_seen


def test_a_force_above_F_hi_during_the_wait_is_not_judged_and_P3_then_reduces_the_depth():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3, tick_wait_after_contact=3)
    st = pc.PressState(stage="P2b", p2b_ticks=5, h_mm=-0.02, hover_mm=1.0)
    st, _ = pc.step(st, pc.Observation(force_n=0.25, contact=True), plan)  # the first tick at F_lo starts the wait
    for _ in range(3):
        st, _ = pc.step(st, pc.Observation(force_n=0.7, contact=True), plan)  # above F_hi: not judged, no failure, no descent
        assert st.stage == "P2b" and st.failure is None and st.h_mm == -0.02
    st, _ = pc.step(st, pc.Observation(force_n=0.7, contact=True), plan)  # the judging tick at 0.7 N starts P3
    assert st.stage == "P3" and st.failure is None
    assert st.h_mm == pytest.approx(-0.02 + plan.v_mm_per_tick)  # the change ½ (0.35 - 0.7) / 6.98 is clipped to v: depth comes off


def test_a_judging_tick_below_F_lo_re_arms_the_wait_as_in_the_simulation():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3, tick_wait_after_contact=0)
    st = pc.PressState(stage="P2b", p2b_ticks=5, h_mm=-0.02, hover_mm=1.0)
    st, _ = pc.step(st, pc.Observation(force_n=0.25), plan)  # the wait starts (zero ticks)
    st, _ = pc.step(st, pc.Observation(force_n=0.15), plan)  # the judging tick reads below F_lo: the descent goes on
    assert st.stage == "P2b" and st.post_contact is False and st.h_mm < -0.02
    st, _ = pc.step(st, pc.Observation(force_n=0.25), plan)  # F_lo again: a new wait, not P3
    assert st.stage == "P2b" and st.post_contact is True and st.wait_left == 0
    st, _ = pc.step(st, pc.Observation(force_n=0.3), plan)  # the judging tick: P3
    assert st.stage == "P3"


def test_the_judging_tick_adds_one_sample_not_two():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3, tick_wait_after_contact=0)
    st = pc.PressState(stage="P2b", p2b_ticks=5, h_mm=-0.02, hover_mm=1.0, contact_seen=True, post_contact=True, wait_left=0)
    before = len(st.samples)
    st, _ = pc.step(st, pc.Observation(force_n=0.3), plan)
    assert st.stage == "P3" and len(st.samples) == before + 1


def test_the_constants_are_the_values_of_the_simulation_report_and_the_header_cites_it():
    assert pc.P3_WINDOW_FRACTION == 0.25 and (pc.F_HI_N - pc.F_LO_N) * pc.P3_WINDOW_FRACTION == pytest.approx(0.075)
    assert pc.P3_TICKS == 10 and pc.P3_TICKS_FIRST_EPISODE == 15
    assert pc.P1_TICKS == 15 and pc.P2A_TICKS == 10 and pc.P2A_SIDE_LIMIT_MM == 8.0
    assert pc.IN_RANGE_RUN == 3 and pc.GATE_TICKS == 5 and pc.SIDE_TICKS == 3
    assert pc.FIRST_EPISODE_K_SPEED_NMM == 6.98 and pc.FIRST_EPISODE_K_LIMIT_NMM == 1.887
    assert "PRESS_rules_sim_coder1.md" in _PATH.read_text(encoding="utf-8")


def test_the_first_episode_with_a_judging_force_of_060_takes_12_p3_ticks_and_times_out_at_10():
    plan = pc.PressPlan.first_episode()  # K_speed 6.98, gain 6.98, the 15-tick cap
    st, recs = run(plan, k_true=1.9, start=judge_start(1.9, 0.60))
    assert st.stage == "GATE" and p3_ticks(recs) == 12
    st10, _ = run(dataclasses.replace(plan, p3_ticks=10), k_true=1.9, start=judge_start(1.9, 0.60))
    assert st10.stage == "P3" and st10.failure == pc.FAIL_OUT_OF_RANGE


def test_the_first_episode_with_a_judging_force_of_045_reaches_P4_within_5_p3_ticks():
    st, recs = run(pc.PressPlan.first_episode(), k_true=1.9, start=judge_start(1.9, 0.45))
    assert st.stage == "GATE" and p3_ticks(recs) <= 5


def test_a_measured_stiffness_reaches_P4_in_3_to_5_p3_ticks_on_a_normal_run():
    st, recs = run(pc.PressPlan.measured(1.9), k_true=1.9)
    assert st.stage == "GATE" and 3 <= p3_ticks(recs) <= 5


@pytest.mark.parametrize("plan, k, ticks, end_n", [
    (pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=1.887, p3_ticks=10), 1.9, 7, 0.3045),  # the first episode, cap 10
    (pc.PressPlan.measured(1.9), 1.9, 4, 0.3406),  # the gain equal to the true stiffness
    (pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=1.887, p3_ticks=10), 1.2, 10, 0.2929),  # the worse mismatch
])
def test_the_noise_free_normal_runs_match_the_simulation_check(plan, k, ticks, end_n):
    """The end force is the hold's force after the third in-window correction, which P3 applies on the tick that enters P4 as the
    simulation does; without that correction the first episode's end force is 0.007 N low."""
    st, recs = run(plan, k_true=k)
    assert st.stage == "GATE" and p3_ticks(recs) == ticks
    assert p4_force(recs) == pytest.approx(end_n, abs=5e-4)


def test_the_p2b_tick_cap_is_the_budget_plus_eight_wait_surcharges():
    assert pc.PressPlan.first_episode().p2b_tick_cap(1.0) == 147 + 8 * 4  # 179 ticks
    assert pc.PressPlan.measured(1.9).p2b_tick_cap(1.0) == 40 + 8 * 4  # 72 ticks: the budget at K 1.9 is 40 ticks


def test_a_force_that_keeps_re_arming_the_wait_at_F_lo_ends_as_time_out_at_the_cap():
    """The wait starts on a tick at F_lo, its judging tick reads below F_lo and the press descends one tick: five ticks per descent
    tick. The distance limit alone would take about 735 ticks to fire; the cap ends the press at 179 ticks instead."""
    plan = pc.PressPlan.first_episode()
    cap = plan.p2b_tick_cap(1.0)
    readings = [0.25, 0.25, 0.25, 0.25, 0.15]  # the wait's start, three wait ticks, the judging tick that fails
    st = pc.PressState(stage="P2b", h_mm=1.0, hover_mm=1.0)
    for i in range(1000):  # far more ticks than the cap, so a missing cap fails the assert below instead of hanging
        if st.failure is not None:
            break
        st, _ = pc.step(st, pc.Observation(force_n=readings[i % 5], contact=True), plan)
    assert st.stage == "P2b" and st.failure == pc.FAIL_TIME_OUT
    assert st.p2b_ticks == cap
    assert st.descended_mm < plan.limit_mm(1.0)  # the distance limit did not fire first


def test_the_cap_does_not_end_a_judging_tick_that_enters_P3():
    plan = pc.PressPlan.first_episode()
    cap = plan.p2b_tick_cap(1.0)
    st = pc.PressState(stage="P2b", p2b_ticks=cap - 1, h_mm=-0.02, hover_mm=1.0, contact_seen=True, post_contact=True, wait_left=0)
    new, _ = pc.step(st, pc.Observation(force_n=0.3), plan)
    assert new.stage == "P3" and new.failure is None


def test_a_normal_first_episode_descent_is_under_the_cap():
    plan = pc.PressPlan.first_episode()
    st, recs = run(plan, k_true=1.9)
    assert st.stage == "GATE"
    assert sum(1 for stage, _, _ in recs if stage == "P2b") < plan.p2b_tick_cap(st.hover_mm)


def test_a_normal_measured_descent_is_under_its_cap():
    plan = pc.PressPlan.measured(1.9)
    st, recs = run(plan, k_true=1.9)
    assert st.stage == "GATE"
    assert sum(1 for stage, _, _ in recs if stage == "P2b") < plan.p2b_tick_cap(st.hover_mm)


def test_three_side_corrections_take_the_lateral_error_from_8_mm_to_1_mm_and_p2b_starts_after_the_third_p2s_tick():
    """P2s is three ticks: the first correction (made at the end of P2a) rides on the first P2s tick, the second on the second, the third on the
    third. The third tick's observation only hands over to P2b, so P2b's first command comes one tick after the third P2s command, at the hover.
    The tip is modelled as tracking the command it was given: the lateral error it shows is 8 mm plus that command's side (the side error is
    relative to the planned point). From 8 mm the three corrections leave 1 mm, and P2b's first tick sees that."""
    plan = pc.PressPlan.first_episode()
    st = pc.PressState()
    for _ in range(pc.P1_TICKS):
        st, _ = pc.step(st, pc.Observation(side_error_mm=(0.0, 0.0), contact=False, vertical_error_mm=0.0), plan)
    e0 = 8.0
    for _ in range(pc.P2A_TICKS - 1):
        st, _ = pc.step(st, pc.Observation(side_error_mm=(e0, 0.0), contact=False, vertical_error_mm=0.0), plan)
    st, cmd = pc.step(st, pc.Observation(side_error_mm=(e0, 0.0), contact=False, vertical_error_mm=0.0), plan)  # P2a's end: correction 1
    assert cmd.stage == "P2s" and st.stage == "P2s"
    hover = st.hover_mm
    stages, sides, heights = [cmd.stage], [cmd.side_xy_mm[0]], [cmd.h_mm]
    for _ in range(3):
        st, cmd = pc.step(st, pc.Observation(side_error_mm=(e0 + cmd.side_xy_mm[0], 0.0), contact=False, vertical_error_mm=0.0), plan)
        stages.append(cmd.stage)
        sides.append(cmd.side_xy_mm[0])
        heights.append(cmd.h_mm)
    assert stages == ["P2s", "P2s", "P2s", "P2b"], stages
    assert sides[:3] == pytest.approx([-4.0, -6.0, -7.0]) and sides[2] == sides[3]  # the three corrections, then no more
    assert e0 + sides[2] == pytest.approx(1.0)  # the error the third P2s tick showed, after the third correction, is 1 mm
    assert len(st.side_errors_mm) == 3
    assert heights == pytest.approx([hover, hover, hover, hover])  # the height is the hover through P2s and at P2b's first tick
    st, cmd = pc.step(st, pc.Observation(side_error_mm=(1.0, 0.0), force_n=0.0, contact=False, vertical_error_mm=0.0), plan)
    assert cmd.stage == "P2b" and cmd.h_mm == pytest.approx(hover - plan.v_mm_per_tick)  # the descent starts on P2b's first observation
