# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The left arm's press for the T2 tofu episodes (MPM), as a pure state machine (coder 1, 2026-11-14; the request
REQUEST_T2_mpm_ko.md 1절 13번, 3.1–3.3절 and 5절, and the design DESIGN_tofu_T2_ko.md 2절 and 3절). No simulator here: the runner reads
the MPM plate's reaction and depth at each physics step, and each step's rest reason from the solver's wake rule, and sends the command
this module returns. The structure follows T1's press_control.py, which is frozen and is not changed here.

The press is a depth ring, not a force ring. P3 puts the plate's bottom d_press below the first top surface and holds it there. The
depth is measured from that first top surface, which the MPM knows exactly, so a contact report that arrives a tick late does not move
the target.

Stages, in order:
  P2a  descend from p2a_start_mm (20 mm above the first top surface, where P1 ends) to the hover, min-jerk over p2a_ticks ticks. A
       measured reaction at or above f_touch_estimate is press_early_contact. A tick whose steps all rest because the solver found the
       plate far away ("not_near") advances the descent without reading contact. time_out at its tick cap.
  P2s  hover at hover_mm for p2s_ticks measured ticks. The spread of the step reactions gives sigma_mov (population), and
       F_touch = max(3 sigma_mov, 0.01 N). A measured reaction at or above f_touch_estimate here is press_early_contact too.
       time_out at its tick cap.
  P2b  descend at v_approach until the first measured tick whose reaction is at or above F_touch (the first contact), and stop there.
       Then wait tick_wait_after_contact measured ticks without descending or judging, and judge on the next measured tick: at or above
       F_touch starts P3, else the descent goes on. press_no_contact at the distance limit (hover_mm + cap_depth_mm) when no contact was
       seen; press_force_out_of_range at that limit when a contact was seen and lost (the tick it was lost is recorded); time_out at
       p2b_tick_cap ticks.
  P3   the depth ring: the plate's bottom moves toward -d_press by at most v_p3 a tick, up or down, and stops there. A first contact
       deeper than d_press + the window is raised back to d_press here, and the gate judges the result. time_out at p3_ticks_cap.
  P4   hold for p4_ticks measured ticks; the gate window leaves out the first gate_skip_ticks of them. time_out at its tick cap.
  GATE the window's steps: depth within d_press ± depth_window_mm, depth at most cap_depth_mm, and reaction at or above F_touch on
       every step. A step outside any of these is press_force_out_of_range.

A tick's reaction is the mean of its measured steps. A step the solver skipped is NaN, meaning not measured, and its reason is given in
rest_steps: "not_near" (the wake rule found the plate far from the tofu) or "near" (the rule found it near, and the step rested anyway).
Without rest_steps the reason is unknown. A tick with no measured step is idle: the command and the stage stay, and the stage's cap counts
the tick. An idle tick is never read as no-contact, because that would send the plate further down. Idle ticks that should not happen
are recorded as anomalies: any "near" or unknown tick, and a "not_near" tick after P2a. The one exception is the P2a clock, which runs on
through "not_near" ticks, since the plate is then far from the tofu and cannot touch it.

Timing: the command this module returns governs the next tick, and the observation it receives in the next call is the tick the
previous command governed. The reaction therefore lags the command by one tick, as the request's 3.1 has it.
"""

import math
from dataclasses import dataclass, field, replace

STEPS_PER_TICK = 12  # the physics steps of one tick; a tick's reaction is the mean of its measured steps
STAGES = ("P2a", "P2s", "P2b", "P3", "P4", "GATE")
K_APPROACH_NMM = 0.36  # the fast-load stiffness's upper end (request 3.2): the approach moves F_lo / K = 0.556 mm a tick (3.3: about 0.56)
V_P3_LIMIT_MM = 0.28  # the depth ring moves at most this much a tick (request 1절 13번)
D_PRESS_RANGE_MM = (0.8, 1.2)  # the press depth may be set between these (request 1절 13번)
REST_MEASURED = ""  # the step was measured
REST_NOT_NEAR = "not_near"  # the solver's wake rule found the plate far from the tofu, so the step rested
REST_NEAR = "near"  # the rule found the plate near, and the step rested anyway
REST_REASONS = (REST_MEASURED, REST_NOT_NEAR, REST_NEAR)
FAIL_EARLY_CONTACT = "press_early_contact"
FAIL_NO_CONTACT = "press_no_contact"
FAIL_OUT_OF_RANGE = "press_force_out_of_range"
FAIL_TIME_OUT = "time_out"


def min_jerk(tau):
    """The minimum-jerk profile: 0 at tau 0, 1 at tau 1 (the same shape as T1's P2a)."""
    t = min(max(float(tau), 0.0), 1.0)
    return 10.0 * t ** 3 - 15.0 * t ** 4 + 6.0 * t ** 5


@dataclass(frozen=True)
class Plan:
    """The press's numbers. The defaults come from the request (REQUEST_T2_mpm_ko.md) and the design (DESIGN_tofu_T2_ko.md) where either
    gives one, and each comment says which. '[손으로 정한 값]' marks a number set by hand, and '[계획이 정함]' one the plan sets, which the
    review settled. The code lead decides them before the batch runs."""

    d_press_mm: float = 1.0  # [요청서 1절 13번] the plate's bottom below the first top surface; 0.8–1.2 mm allowed
    depth_window_mm: float = 0.2  # [요청서 5.1절] ±0.2 mm, fixed: V2 does not widen it
    cap_depth_mm: float = 1.5  # [요청서 1절 13번] the depth never passes this: the STL jaw margin of 2.0 mm less 0.5 mm
    hover_mm: float = 1.0  # [요청서 1절 13번] P2s hovers 1.0 mm above the first top surface
    f_lo_n: float = 0.2  # [요청서 3.3절] F_lo
    k_approach_nmm: float = K_APPROACH_NMM  # [요청서 3.3절] the approach speed is F_lo / K
    v_p3_mm_per_tick: float = V_P3_LIMIT_MM  # [요청서 1절 13번] at most 0.28 mm a tick
    f_touch_estimate_n: float = 0.05  # [연구 3의 어림, 요청서 7절] the early-contact threshold until P2s has measured F_touch
    sigma_factor: float = 3.0  # [요청서 5.1절] F_touch = max(3 σ_맴, floor); σ_맴 is the population spread
    f_touch_floor_n: float = 0.01  # [손으로 정한 값, 요청서 5.1절] the floor of F_touch
    p2a_start_mm: float = 20.0  # [T2 설계 2절, T1과 같은 단계: P1이 끝난 20 mm 위(q_left_prepress_20mm)] where P2a starts
    p2a_ticks: int = 10  # [T1 값 그대로] the descent from the start height to the hover
    p2s_ticks: int = 3  # [요청서 1절 13번] three measured ticks, 36 steps
    tick_wait_after_contact: int = 3  # [요청서 1절 13번] the wait after the first contact
    p2b_tick_cap: int = 50  # [요청서 5.1절 받아들임 7번] P2b takes at most 50 ticks
    p3_ticks_cap: int = 10  # [손으로 정한 값; 안전망] the ring is expected to take about four ticks
    p4_ticks: int = 5  # [요청서 1절 13번] P4 holds five ticks
    gate_skip_ticks: int = 1  # [연구 3 설계 2절, 기본 1] the gate window leaves out the first P4 tick: the arm's lag (62.5 ms in 100 ms)
    p2a_tick_cap: int = None  # [연구 3 받아들임 E; 솔버가 안 깨어날 때의 안전망] None: 2 × p2a_ticks = 20
    p2s_tick_cap: int = None  # [연구 3 받아들임 E; 솔버가 안 깨어날 때의 안전망] None: 2 × p2s_ticks = 6
    p4_tick_cap: int = None  # [연구 3 받아들임 E; 솔버가 안 깨어날 때의 안전망] None: 2 × p4_ticks = 10

    def __post_init__(self):
        lo, hi = D_PRESS_RANGE_MM
        if not lo <= self.d_press_mm <= hi:
            raise ValueError(f"d_press must be {lo}–{hi} mm, not {self.d_press_mm}")
        if not self.depth_window_mm > 0.0:
            raise ValueError("the depth window must be positive")
        if self.cap_depth_mm < self.d_press_mm + self.depth_window_mm:
            raise ValueError("the depth cap must allow the far edge of the window")
        if not 0.0 < self.v_p3_mm_per_tick <= V_P3_LIMIT_MM + 1e-12:
            raise ValueError(f"the P3 speed must be at most {V_P3_LIMIT_MM} mm a tick, not {self.v_p3_mm_per_tick}")
        if not self.hover_mm > 0.0:
            raise ValueError("the hover must be above the first top surface")
        if not self.p2a_start_mm > self.hover_mm:
            raise ValueError("P2a must start above the hover")
        if not (self.f_lo_n > 0.0 and self.k_approach_nmm > 0.0):
            raise ValueError("the approach needs a positive F_lo and stiffness")
        if not (self.f_touch_floor_n > 0.0 and self.sigma_factor >= 0.0):
            raise ValueError("F_touch needs a positive floor and a non-negative factor")
        for name, low in (("p2a_ticks", 1), ("p2s_ticks", 1), ("tick_wait_after_contact", 0),
                          ("p2b_tick_cap", 1), ("p3_ticks_cap", 1), ("p4_ticks", 1)):
            if int(getattr(self, name)) < low:
                raise ValueError(f"{name} must be at least {low}")
        if not 0 <= int(self.gate_skip_ticks) < int(self.p4_ticks):
            raise ValueError("gate_skip_ticks must leave at least one P4 tick in the window")
        for name, cap, needed in (("p2a_tick_cap", self.p2a_tick_cap, self.p2a_ticks),
                                  ("p2s_tick_cap", self.p2s_tick_cap, self.p2s_ticks),
                                  ("p4_tick_cap", self.p4_tick_cap, self.p4_ticks)):
            if cap is not None and int(cap) < int(needed):
                raise ValueError(f"{name} must allow the stage's {needed} ticks")

    @property
    def v_approach_mm_per_tick(self):
        """The descent a tick before the first contact: F_lo / K (request 3.3, about 0.56 mm a tick)."""
        return self.f_lo_n / self.k_approach_nmm

    def tick_cap(self, stage):
        """The observations a stage may take before time_out, idle ones included. None for GATE, which has no cap."""
        caps = {"P2a": self.p2a_tick_cap if self.p2a_tick_cap is not None else 2 * self.p2a_ticks,
                "P2s": self.p2s_tick_cap if self.p2s_tick_cap is not None else 2 * self.p2s_ticks,
                "P2b": self.p2b_tick_cap, "P3": self.p3_ticks_cap,
                "P4": self.p4_tick_cap if self.p4_tick_cap is not None else 2 * self.p4_ticks}
        return caps.get(stage)


@dataclass(frozen=True)
class Obs:
    """One tick's measurements, for the tick the previous command governed. reaction_steps_n: the tick's step reactions, NaN for a step
    the solver did not measure. depth_steps_mm: the plate's bottom depth below the first top surface at each step (negative above it).
    rest_steps: for each step, its rest reason (REST_MEASURED for a measured step, REST_NOT_NEAR or REST_NEAR for a NaN one), or None when
    the reasons are not known; a measured step must say REST_MEASURED and an unmeasured one must give its reason."""

    reaction_steps_n: tuple
    depth_steps_mm: tuple
    rest_steps: tuple = None

    def __post_init__(self):
        react = tuple(float(r) for r in self.reaction_steps_n)
        depth = tuple(float(d) for d in self.depth_steps_mm)
        if len(react) != STEPS_PER_TICK or len(depth) != STEPS_PER_TICK:
            raise ValueError(f"a tick has {STEPS_PER_TICK} steps: got {len(react)} reactions and {len(depth)} depths")
        if not all(math.isfinite(d) for d in depth):
            raise ValueError("the plate's depth must be finite at every step")
        object.__setattr__(self, "reaction_steps_n", react)
        object.__setattr__(self, "depth_steps_mm", depth)
        if self.rest_steps is not None:
            rest = tuple(str(r) for r in self.rest_steps)
            if len(rest) != STEPS_PER_TICK:
                raise ValueError(f"rest_steps needs {STEPS_PER_TICK} reasons, got {len(rest)}")
            for value, reason in zip(react, rest):
                if reason not in REST_REASONS:
                    raise ValueError(f"an unknown rest reason {reason!r}")
                if not math.isnan(value) and reason != REST_MEASURED:
                    raise ValueError("a measured step must have no rest reason")
                if math.isnan(value) and reason == REST_MEASURED:
                    raise ValueError("an unmeasured step must give its rest reason")
            object.__setattr__(self, "rest_steps", rest)

    @property
    def reaction_n(self):
        """The tick's reaction: the mean of its measured steps. NaN when every step was idle, so the tick is idle."""
        measured = [r for r in self.reaction_steps_n if not math.isnan(r)]
        return math.fsum(measured) / len(measured) if measured else math.nan

    @property
    def depth_end_mm(self):
        """The plate's depth at the tick's last step: where the tick ended."""
        return self.depth_steps_mm[-1]


def tick_class(obs):
    """What a tick is for the state machine. "measured": some step was measured, so the tick is an ordinary one (a mixed tick counts its
    measured steps). For an all-idle tick: "not_near" when every step rested for that reason, "near" when any step rested because the
    rule found the plate near, and "unknown" when no reasons were given."""
    if not math.isnan(obs.reaction_n):
        return "measured"
    if obs.rest_steps is None:
        return "unknown"
    return REST_NOT_NEAR if all(r == REST_NOT_NEAR for r in obs.rest_steps) else REST_NEAR


@dataclass(frozen=True)
class State:
    """The press between two ticks. h_mm is the plate's bottom height for the next tick (above the first top surface positive, so the
    depth is -h_mm). ticks counts the measured ticks in the stage; total_ticks counts every observation in the stage, idle ones too, and is
    what the caps count. observed and idle count the observations per stage; observations counts all of them, and anomalies lists the
    idle ticks that should not happen, as (observation, stage, reason)."""

    stage: str = "P2a"
    h_mm: float = 0.0
    ticks: int = 0
    total_ticks: int = 0
    observations: int = 0
    observed: dict = field(default_factory=dict)
    idle: dict = field(default_factory=dict)
    anomalies: tuple = ()
    phase: str = "descend"  # P2b only: descend, wait, or judge
    wait_left: int = 0
    hover_steps: tuple = ()  # P2s: the measured step reactions (NaN dropped), for sigma_mov
    hover_means: tuple = ()  # P2s: each measured tick's reaction mean (recorded for V2, not judged)
    sigma_mov_n: float = None
    f_touch_n: float = None
    contact_seen: bool = False
    first_contact_tick: int = None  # the P2b tick (counted from 1, idle ones too) of the first contact
    first_contact_reaction_n: float = None
    first_contact_depth_mm: float = None  # the depth at the first contact's last step
    lost_tick: int = None  # the P2b tick of the first judging tick that lost the contact
    p3_start_depth_mm: float = None  # the depth the plate was at when P3 began (its direction and the amount it moved are read from it)
    p3_reached_ticks: int = None  # the P3 ticks it took the depth ring to reach d_press
    gate_steps: tuple = ()  # P4: (depth_mm, reaction_n) of each measured step of the window
    gate_skipped: tuple = ()  # P4: (depth deviation, smallest measured reaction) of each tick the gate left out
    failure: str = None


@dataclass(frozen=True)
class Command:
    """The command for the next tick. done is True at GATE (the gate has been evaluated) and at a failure."""

    stage: str
    h_mm: float
    failure: str
    done: bool


def command_of(st):
    """The command that a state implies for its next tick."""
    return Command(stage=st.stage, h_mm=st.h_mm, failure=st.failure,
                   done=st.failure is not None or st.stage == "GATE")


def initial_state(plan):
    """The press before its first tick: P2a from p2a_start_mm, and the command for that first tick."""
    st = State(stage="P2a", h_mm=plan.p2a_start_mm)
    return st, command_of(st)


def p2a_height_mm(j, plan):
    """The command after j P2a ticks (measured or clock): from p2a_start_mm to the hover, min-jerk over p2a_ticks."""
    t = min_jerk(j / plan.p2a_ticks)
    return plan.p2a_start_mm - (plan.p2a_start_mm - plan.hover_mm) * t


def _pop_std(values):
    """The population standard deviation (divides by n, as the other spreads in this tree do), or None with fewer than two values."""
    n = len(values)
    if n < 2:
        return None
    m = sum(values) / n
    return math.sqrt(sum((v - m) ** 2 for v in values) / n)


def _idle(st):
    """A tick with no measured step: the command and the stage stay; only the idle count grows. The stage's cap still counts it."""
    idle = dict(st.idle)
    idle[st.stage] = idle.get(st.stage, 0) + 1
    return replace(st, idle=idle)


def _p2a_advance(st, plan):
    """The P2a clock: one tick of the min-jerk descent, and the hover once it has run its ticks."""
    n = st.ticks + 1
    if n < plan.p2a_ticks:
        return replace(st, ticks=n, h_mm=p2a_height_mm(n, plan))
    return replace(st, stage="P2s", ticks=0, total_ticks=0, h_mm=plan.hover_mm)


def _p2a(st, obs, plan):
    if obs.reaction_n >= plan.f_touch_estimate_n:
        return replace(st, failure=FAIL_EARLY_CONTACT)
    return _p2a_advance(st, plan)


def _p2s(st, obs, plan):
    if obs.reaction_n >= plan.f_touch_estimate_n:
        return replace(st, failure=FAIL_EARLY_CONTACT)
    measured = tuple(r for r in obs.reaction_steps_n if not math.isnan(r))
    n = st.ticks + 1
    st = replace(st, ticks=n, hover_steps=st.hover_steps + measured, hover_means=st.hover_means + (obs.reaction_n,))
    if n < plan.p2s_ticks:
        return st
    # every measured tick has at least one measured step, so three ticks leave at least three steps and sigma is defined. sigma is the
    # population spread (divided by n), as the other spreads in this tree are
    sigma = _pop_std(st.hover_steps)
    f_touch = max(plan.sigma_factor * sigma, plan.f_touch_floor_n)
    return replace(st, stage="P2b", ticks=0, total_ticks=0, phase="descend", sigma_mov_n=sigma, f_touch_n=f_touch)


def _descend(st, plan):
    """One descent tick of P2b. The distance limit is hover + cap, so the commanded height may not pass -cap_depth. Past it the press ends:
    press_no_contact when the plate never touched, press_force_out_of_range when it touched and lost the contact (the lost tick is recorded
    by the judging tick that lost it)."""
    nxt = st.h_mm - plan.v_approach_mm_per_tick
    if nxt < -plan.cap_depth_mm - 1e-12:
        return replace(st, failure=FAIL_OUT_OF_RANGE if st.contact_seen else FAIL_NO_CONTACT)
    return replace(st, h_mm=nxt)


def _p2b_descend(st, obs, plan):
    if obs.reaction_n < st.f_touch_n:
        return _descend(replace(st, ticks=st.ticks + 1), plan)
    if st.first_contact_tick is None:
        # the depth at the tick's last step: the command holds there after the contact, so it is the contact depth. A first contact
        # deeper than d_press + the window is not a question: P3's ring raises the plate back to d_press, and the gate judges it.
        st = replace(st, first_contact_tick=st.total_ticks, first_contact_reaction_n=obs.reaction_n,
                     first_contact_depth_mm=obs.depth_end_mm)
    phase = "wait" if plan.tick_wait_after_contact > 0 else "judge"
    return replace(st, ticks=st.ticks + 1, contact_seen=True, phase=phase, wait_left=plan.tick_wait_after_contact)


def _p2b(st, obs, plan):
    if st.phase == "descend":
        return _p2b_descend(st, obs, plan)
    if st.phase == "wait":
        left = st.wait_left - 1
        return replace(st, ticks=st.ticks + 1, wait_left=left, phase="judge" if left == 0 else "wait")
    # the judging tick: at or above F_touch starts P3 with this tick; otherwise the contact is lost and the descent goes on
    if obs.reaction_n >= st.f_touch_n:
        return _p3_ring(replace(st, stage="P3", ticks=0, total_ticks=0, phase="descend", wait_left=0,
                                p3_start_depth_mm=-st.h_mm), plan)
    lost = st.lost_tick if st.lost_tick is not None else st.total_ticks
    return _descend(replace(st, phase="descend", ticks=st.ticks + 1, lost_tick=lost), plan)


def _p3_ring(st, plan):
    """The depth ring: the plate's bottom moves toward -d_press by at most v_p3, up or down, and P4 starts on the tick it arrives. The
    reaction is not read here: the press holds a depth, not a force (the difference from T1's force ring)."""
    target = -plan.d_press_mm
    delta = target - st.h_mm
    v = plan.v_p3_mm_per_tick
    h = target if abs(delta) <= v + 1e-12 else st.h_mm + math.copysign(v, delta)
    h = max(h, -plan.cap_depth_mm)
    if h == target:
        return replace(st, stage="P4", ticks=0, total_ticks=0, h_mm=h, p3_reached_ticks=st.total_ticks)
    return replace(st, h_mm=h)


def _p3(st, obs, plan):
    return _p3_ring(st, plan)


def _p4(st, obs, plan):
    n = st.ticks + 1
    steps, skipped = st.gate_steps, st.gate_skipped
    pairs = tuple(zip(obs.depth_steps_mm, obs.reaction_steps_n))
    if n > plan.gate_skip_ticks:
        steps = steps + pairs
    else:  # the tick the gate leaves out is recorded: how far its depth strays from d_press, and its smallest measured reaction
        finite = [r for _, r in pairs if not math.isnan(r)]
        skipped = skipped + ((max(abs(d - plan.d_press_mm) for d, _ in pairs), min(finite) if finite else None),)
    st = replace(st, ticks=n, gate_steps=steps, gate_skipped=skipped)
    if n < plan.p4_ticks:
        return st
    passed = gate_report(steps, plan, st.f_touch_n)["passed"]
    return replace(st, stage="GATE", failure=None if passed else FAIL_OUT_OF_RANGE)


def gate_report(steps, plan, f_touch_n):
    """The gate over the P4 window's measured steps, each (depth_mm, reaction_n). It passes when every step has its depth within
    d_press ± depth_window, its depth at most cap_depth, and its reaction at or above F_touch. A NaN reaction is not at or above it, so
    an unmeasured step fails the gate. That is the literal reading, which the code lead kept; nan_steps is reported, so a window with
    idle steps shows in the batch record.

    Returns:
        A dict with passed, the window's step count, the failing step counts, the depth and reaction extremes, and the window.
    """
    depths = [d for d, _ in steps]
    reacts = [r for _, r in steps]
    in_window = [abs(d - plan.d_press_mm) <= plan.depth_window_mm for d in depths]
    under_cap = [d <= plan.cap_depth_mm for d in depths]
    force_ok = [r >= f_touch_n for r in reacts]
    finite = [r for r in reacts if not math.isnan(r)]
    passed = bool(steps) and all(in_window) and all(under_cap) and all(force_ok)
    return {"passed": passed, "steps": len(steps),
            "steps_out_of_window": sum(not ok for ok in in_window), "steps_over_cap": sum(not ok for ok in under_cap),
            "steps_below_f_touch": sum(not ok for ok in force_ok), "nan_steps": len(reacts) - len(finite),
            "depth_min_mm": min(depths) if depths else None, "depth_max_mm": max(depths) if depths else None,
            "reaction_min_N": min(finite) if finite else None,
            "window_mm": [plan.d_press_mm - plan.depth_window_mm, plan.d_press_mm + plan.depth_window_mm]}


_HANDLERS = {"P2a": _p2a, "P2s": _p2s, "P2b": _p2b, "P3": _p3, "P4": _p4}


def step(state, obs, plan):
    """One tick: the state and the tick's observation in; the next state and the next command out. A measured tick goes to the stage's
    handler. An all-idle tick holds the command and the stage, except that P2a's clock runs on through "not_near" ticks; every other idle
    tick that should not happen is recorded as an anomaly. After that, a stage that has taken its tick_cap observations (idle ones
    included) ends as time_out. A handover resets the count of the stage it enters, so the observation that causes it is not counted there.
    """
    if state.failure is not None or state.stage == "GATE":
        raise ValueError("the press is finished: no more ticks")
    if not isinstance(obs, Obs):
        raise ValueError("step needs an Obs")
    seen = dict(state.observed)
    seen[state.stage] = seen.get(state.stage, 0) + 1
    counted = replace(state, total_ticks=state.total_ticks + 1, observed=seen, observations=state.observations + 1)
    klass = tick_class(obs)
    if klass == "measured":
        new = _HANDLERS[state.stage](counted, obs, plan)
    elif state.stage == "P2a" and klass == REST_NOT_NEAR:
        new = _p2a_advance(counted, plan)
    else:
        new = _idle(counted)
        new = replace(new, anomalies=new.anomalies + ((new.observations, state.stage, klass),))
    cap = plan.tick_cap(new.stage)
    if new.failure is None and cap is not None and new.total_ticks >= cap:
        new = replace(new, failure=FAIL_TIME_OUT)
    return new, command_of(new)


def summary(state, plan):
    """What the json records about the press: the parameters and the caps, the stages and their observation counts, the anomalies, sigma_mov
    (population) with F_touch and the hover's reaction mean (recorded for V2, not judged), the first contact and the lost contact, the P3
    start depth with its direction and the amount it moved, the P4 window with the tick it left out, and the gate's report."""
    gate = gate_report(state.gate_steps, plan, state.f_touch_n) if state.gate_steps else None
    hover_mean = sum(state.hover_means) / len(state.hover_means) if state.hover_means else None

    def rounded(value, digits=6):
        return None if value is None else round(value, digits)

    dev = None if state.p3_start_depth_mm is None else state.p3_start_depth_mm - plan.d_press_mm
    return {
        "stage_reached": state.stage, "failure": state.failure,
        "finished": state.failure is not None or state.stage == "GATE",
        "d_press_mm": plan.d_press_mm, "depth_window_mm": plan.depth_window_mm, "cap_depth_mm": plan.cap_depth_mm,
        "hover_mm": plan.hover_mm, "v_approach_mm_per_tick": rounded(plan.v_approach_mm_per_tick),
        "v_p3_mm_per_tick": plan.v_p3_mm_per_tick, "f_touch_estimate_N": plan.f_touch_estimate_n,
        "f_touch_floor_N": plan.f_touch_floor_n, "sigma_factor": plan.sigma_factor,
        "p2a_start_mm": plan.p2a_start_mm, "p2a_ticks": plan.p2a_ticks, "p2s_ticks": plan.p2s_ticks,
        "tick_wait_after_contact": plan.tick_wait_after_contact, "p2b_tick_cap": plan.p2b_tick_cap,
        "p3_ticks_cap": plan.p3_ticks_cap, "p4_ticks": plan.p4_ticks, "gate_skip_ticks": plan.gate_skip_ticks,
        "tick_caps": {stage: plan.tick_cap(stage) for stage in ("P2a", "P2s", "P2b", "P3", "P4")},
        "observations": state.observations, "observed_ticks": dict(state.observed), "idle_ticks": dict(state.idle),
        "anomalies": [{"tick": t, "stage": s, "reason": r} for t, s, r in state.anomalies],
        "sigma_mov_N": rounded(state.sigma_mov_n), "sigma_mov_basis": "population (divided by n)",
        "f_touch_N": rounded(state.f_touch_n),
        "hover_reaction_mean_N": rounded(hover_mean), "hover_steps": len(state.hover_steps),
        "contact_seen": state.contact_seen, "first_contact_p2b_tick": state.first_contact_tick,
        "first_contact_reaction_N": rounded(state.first_contact_reaction_n),
        "first_contact_depth_mm": rounded(state.first_contact_depth_mm),
        "lost_contact_p2b_tick": state.lost_tick,
        "p3_start_depth_mm": rounded(state.p3_start_depth_mm),
        "p3_direction": None if dev is None else ("up" if dev > 1e-12 else ("down" if dev < -1e-12 else "none")),
        "p3_moved_up_mm": None if dev is None else rounded(max(dev, 0.0)),
        "p3_moved_down_mm": None if dev is None else rounded(max(-dev, 0.0)),
        "p3_reached_ticks": state.p3_reached_ticks,
        "p3_end_depth_mm": None if state.stage not in ("P4", "GATE") else rounded(-state.h_mm),
        "gate_window_steps": len(state.gate_steps),
        "gate_skipped": [{"depth_dev_max_mm": rounded(d), "reaction_min_N": rounded(r)} for d, r in state.gate_skipped],
        "gate": gate,
    }
