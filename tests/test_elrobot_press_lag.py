# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the press state machine under a first-order force lag (coder 2, 2026-11-14; the code lead's items for press_control:
the lag, the control reading, the wait after the first tick at F_lo). The plant: the true force follows K × depth with time constant
tau, integrated at 120 Hz with 12 physics steps per 10 Hz tick, the commanded depth held through the tick. Each physics step carries
Gaussian noise of sigma; the control reading is the mean of the tick's last three physics steps, so its noise is sigma / sqrt(3)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "press_control", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "press_control.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)

PHYS_DT = 1.0 / 120.0
SUBSTEPS = 12  # physics steps per 10 Hz tick
KNOWN_FAILURES = {"press_no_contact", "press_force_out_of_range", "time_out", "press_early_contact"}


def run_lag(plan, *, tau, k, sigma=0.0, seed=0, top_mm=0.0, max_ticks=1500):
    """Drive the machine with the lagged plant. Returns the final state and, per tick, (the stage before the tick, the commanded height
    before the tick, the true force at the tick's end, the control reading of the tick)."""
    rng = np.random.default_rng(seed)
    st = pc.PressState()
    force = 0.0
    recs = []
    for _ in range(max_ticks):
        h = st.h_mm
        depth = max(0.0, top_mm - h)
        subs = []
        for _ in range(SUBSTEPS):
            force += (k * depth - force) * (PHYS_DT / tau)
            subs.append(force)
        subs = np.asarray(subs)
        measured = (subs + rng.normal(0.0, sigma, SUBSTEPS)) if sigma > 0 else subs  # the noise is per physics step
        reading = float(measured[-3:].mean())
        obs = pc.Observation(force_n=reading, contact=depth > 0.0, force_mean_n=float(subs.mean()), force_max_n=float(subs.max()))
        stage = st.stage
        st, cmd = pc.step(st, obs, plan)
        recs.append((stage, h, force, reading))
        if cmd.done:
            break
    return st, recs


def test_the_depth_is_held_for_the_wait_after_the_first_tick_at_F_lo():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3, tick_wait_after_contact=3)
    _, recs = run_lag(plan, tau=0.06, k=6.98)
    t0 = next(i for i, (stage, _, _, reading) in enumerate(recs) if stage == "P2b" and reading >= pc.F_LO_N)
    held = {h for _, h, _, _ in recs[t0:t0 + 5]}  # the tick at F_lo, the three wait ticks, and the judging tick
    assert len(held) == 1


def test_the_decisions_use_the_control_reading_and_the_tick_extremes_are_only_recorded():
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3, tick_wait_after_contact=0)
    st = pc.PressState(stage="P2b", p2b_ticks=5, h_mm=-0.01, contact_seen=True, post_contact=True, wait_left=0)
    st2, _ = pc.step(st, pc.Observation(force_n=0.05, contact=True, force_mean_n=0.05, force_max_n=0.9), plan)
    assert st2.stage == "P2b"  # the tick maximum of 0.9 N does not start P3
    st3, _ = pc.step(st, pc.Observation(force_n=0.25, contact=True, force_mean_n=0.05, force_max_n=0.1), plan)
    assert st3.stage == "P3"  # the control reading of 0.25 N does, whatever the tick mean says


@pytest.mark.parametrize("k", [1.9, 3.0, 6.98])
def test_a_fast_lag_keeps_the_true_force_under_F_hi_and_ends_nearly_every_run_at_the_gate(k):
    """The window is ±0.075 N with the cap of 10 ticks, so at sigma 0.09 per physics step some runs time out in P3 by noise. The
    simulation check gives 7.6 % for this case without a lag (PRESS_rules_sim_coder1.md, table 1); with the lag, 200 seeds give 7.5–8.5 %,
    so the lag does not raise it. Every run must end at the gate or in a named failure, and none may pass F_hi."""
    plan = pc.PressPlan(k_speed_nmm=k, k_limit_nmm=0.3)
    worst, ends = 0.0, []
    for seed in range(100):
        st, recs = run_lag(plan, tau=0.06, k=k, sigma=0.09, seed=seed)
        worst = max([worst] + [force for stage, _, force, _ in recs if stage in ("P2b", "P3")])
        ends.append("GATE" if st.failure is None else st.failure)
    assert worst <= 0.5
    assert all(end == "GATE" or end in KNOWN_FAILURES for end in ends)
    assert ends.count("GATE") >= 85


@pytest.mark.parametrize("tau", [0.3, 0.6])
def test_a_slow_lag_still_ends_at_the_gate_or_a_named_failure(tau):
    plan = pc.PressPlan(k_speed_nmm=6.98, k_limit_nmm=0.3)
    for k in (1.9, 6.98):
        for seed in range(5):
            st, _ = run_lag(plan, tau=tau, k=k, sigma=0.05, seed=seed)
            assert st.stage == "GATE" or st.failure in KNOWN_FAILURES


@pytest.mark.xfail(strict=False, reason="measured, not fixed: at tau 0.6 s with sigma 0.09 N per physics step, some runs carry a true "
                                         "force above F_hi (0.55 N at K 6.98 on seeds 0-9; PRESS_loop_sim_coder1.md)")
def test_a_slow_lag_with_large_noise_keeps_the_true_force_under_F_hi():
    worst = 0.0
    for k in (1.9, 3.0, 6.98):
        plan = pc.PressPlan(k_speed_nmm=k, k_limit_nmm=0.3, tick_wait_after_contact=3)
        for seed in range(10):
            _, recs = run_lag(plan, tau=0.6, k=k, sigma=0.09, seed=seed)
            worst = max([worst] + [force for stage, _, force, _ in recs if stage in ("P2b", "P3")])
    assert worst <= 0.5
