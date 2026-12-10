# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The left arm's press for the tofu episodes, as a pure state machine (coder 2, 2026-11-14; the design of 연구 3, 1.3–2.9, and the
code lead's review; the rules of 2026-11-14 after the simulation check PRESS_rules_sim_coder1.md). No simulator here: the runner reads
the joints and the press force, computes the tip with forward kinematics, and sends the command this module returns. The synthetic
tests in tests/test_elrobot_press_control.py drive it with a spring.

Stages, in order:
  P1   go to 20 mm above the press point (the DART weight is 1). It ends by time: P1_TICKS ticks, whatever the tip has reached.
  P2a  descend to the nominal hover (1 mm above the expected top face) in 10 ticks, min-jerk, by time; the DART weight falls from 1
       to 0. Contact in this stage is press_early_contact. At its end the lateral error must be within P2A_SIDE_LIMIT_MM (8 mm), else
       ik_residual; the vertical stop error sets the hover h_s.
  P2s  side correction, 3 ticks: the tip's lateral error e (from forward kinematics) is halved on each observation, target -= e / 2, and
       each correction rides on the next tick: the first (made at the end of P2a) on the first P2s tick, the second on the second, the third
       on the third. The third tick's observation only checks for contact and hands over to P2b, so P2b starts one tick after the third P2s
       tick. The height is kept through P2s (the hover); the DART weight is 0. Contact here is press_early_contact too.
  P2b  descend per tick: v_fast = F_lo / K_STICK_MAX until the contact is seen, then v (design 5.30 (A); with one speed v_fast is v).
       The force alone decides the stage: the first tick with the force at F_lo or more starts a post-contact
       wait of tick_wait_after_contact ticks (no descent, no judging; F_hi is not judged in the wait). The judging tick after the wait:
       the force at F_lo or more starts P3, else the descent goes on, and a later tick at F_lo starts a new wait (the rule of the
       simulation check, PRESS_rules_sim_coder1.md §1). The press ends when the descent passes h_s + 1 mm + F_lo / K_limit:
       press_no_contact if no contact was seen, press_force_out_of_range if contact was seen but the force never reached F_lo.
       The contact report only labels that failure; it starts no wait and switches no stage. P2b also ends as time_out at its tick
       cap (PressPlan.p2b_tick_cap: the descent budget plus eight re-arm surcharges), so noise that keeps re-arming the wait is bounded.
  P3   half-gain force control: depth change ½ (F_target - F) / K_gain, clipped to ±v per tick, on every P3 tick including the one
       that enters P4, so P4 holds the depth that the third in-window reading set (PRESS_rules_sim_coder1.md §1). Three ticks in a row
       with the force within p3_window_half_n (F_hi - F_lo) / 4 = 0.075 N of F_target go to P4; p3_ticks ticks without that (10, or
       15 in the first episode) is press_force_out_of_range.
  P4   hold 5 ticks (0.5 s); then GATE, where the caller evaluates the gate (press_gates) and reports the outcome.

Two stiffnesses, as the design's 1.6 says. v = (F_hi - F_lo) / (3 K_speed) per tick: one tick's descent adds at most K v to the
force, and K v = (F_hi - F_lo) / 3 whatever K is. The P2b distance limit uses K_limit, the press-pose stiffness of probe p6 (1.887 N/mm
for the first episode), for how far the tip may go before it is judged a miss. P3's gain K_gain defaults to K_speed, as agreed; it
converges when the true stiffness is less than four times the gain (its gain is one half).

The hover height h_s = max(1 mm, 3 × |the vertical stop error at the end of P2a|); the error is recorded in mm.
"""

import math
from dataclasses import dataclass, replace

F_LO_N = 0.2
F_HI_N = 0.5
F_TARGET_N = 0.35
HOVER_MIN_MM = 1.0  # the nominal hover at the end of P2a, and the floor of h_s
HOVER_SAFETY = 3.0  # h_s is at least this many times the vertical stop error at the end of P2a
PREPRESS_MM = 20.0  # the start of P1, above the press point
P1_TICKS = 15
P2A_TICKS = 10
P2A_SIDE_LIMIT_MM = 8.0  # a lateral error above this at the end of P2a is ik_residual: the three side corrections halve it each tick,
# so 8 mm becomes 1 mm, the press gate's movement limit (press_checks.MAX_MOVE_MM)
SIDE_TICKS = 3
SIDE_GAIN = 0.5
P2B_EXTRA_MM = 1.0  # the P2b distance limit is h_s + this + F_lo / K_limit
P3_WINDOW_FRACTION = 0.25  # P3's window half-width is (F_hi - F_lo) / 4 = 0.075 N: the choice of PRESS_rules_sim_coder1.md, table 3
P3_TICKS = 10  # the P3 cap of the later episodes (PressPlan.p3_ticks); their gain is the measured K, 3–5 ticks (the report, table 1, row B)
P3_TICKS_FIRST_EPISODE = 15  # the first episode's P3 cap: its gain is K_speed 6.98 and a 0.6 N press that stays after the wait needs 12
# ticks (the report, tables 2 and 5); the cap of 10 would time out there
IN_RANGE_RUN = 3
GATE_TICKS = 5
# The two-speed press (design 5.30 (A)): before the first contact is seen the descent is F_lo / K_STICK_MAX_NMM a tick, after it the slow v.
# K_STICK_MAX is the upper end of the kp 80 pose model's K_stick (6.2–7.8 N/mm; the measured 6.48 and 7.25 lie inside). At the first contact
# tick the tip has only begun to touch, so its force sits below the line its depth gives; one fast tick adds at most K × v_fast to it, so for
# a true K above K_STICK_MAX that force can pass F_lo. It is recorded (first_contact_force_N), not corrected. The diagnostic fits that keep
# the first contact sample read 9.6–13.4 N/mm; without it they read 6.2–8.1 (design 5.34), so the fit leaves that sample out.
K_STICK_MAX_NMM = 7.8
AFTER_CONTACT_TICKS = 4  # the record keeps the forces of the four ticks after the first contact tick: the wait's three and the judging tick
FLAT_RUN_TICKS = 3  # a flat stretch's force and depth are the means of its last three ticks (design 6, 5.17)
FLAT_MIN_DEPTH_MM = 0.003  # the two flats' depths must differ by at least 3 um for the flat slope to be given
# The P2b tick cap (PressPlan.p2b_tick_cap) is the descent budget plus this many re-arm surcharges. A re-arm (the wait starts, its judging
# tick fails, the press descends one tick) takes wait + 2 ticks for one tick of descent, so it costs wait + 1 ticks beyond the descent
# alone. The number 8 is hand-chosen, not measured.
P2B_REARM_ALLOWANCE = 8
STOP_GATE_FAILURES = 3  # the coordinator's rule: more gate failures in a batch than this stops the batch
STAGES = ("P1", "P2a", "P2s", "P2b", "P3", "P4", "GATE")
FAIL_TIME_OUT = "time_out"  # P2b ends with it at its tick cap (PressPlan.p2b_tick_cap); P1 and P2a end by time, P3 has its own cap
FAIL_EARLY_CONTACT = "press_early_contact"
FAIL_NO_CONTACT = "press_no_contact"
FAIL_OUT_OF_RANGE = "press_force_out_of_range"
FAIL_IK_RESIDUAL = "ik_residual"


def min_jerk(tau):
    """The minimum-jerk profile: 0 at tau 0, 1 at tau 1."""
    t = min(max(float(tau), 0.0), 1.0)
    return 10.0 * t ** 3 - 15.0 * t ** 4 + 6.0 * t ** 5


def dart_weight(stage, j=0):
    """The left arm's DART weight for a tick: P1 is 1; P2a is 1 - min_jerk((j + 1) / 10), j the tick within P2a (about 0.99 at
    j = 0, 0 at j = 9; the same shape as the cylinder's L2); from the side correction on it is 0."""
    if stage == "P1":
        return 1.0
    if stage == "P2a":
        return 1.0 - min_jerk((j + 1) / P2A_TICKS)
    return 0.0


def descent_height_mm(j):
    """The commanded tip height for tick j of P2a: from the prepress height to the nominal hover, min-jerk over 10 ticks."""
    return PREPRESS_MM - (PREPRESS_MM - HOVER_MIN_MM) * min_jerk((j + 1) / P2A_TICKS)


def hover_height_mm(vertical_error_mm):
    """h_s = max(1 mm, 3 × |the vertical stop error measured at the end of P2a|), in mm."""
    return max(HOVER_MIN_MM, HOVER_SAFETY * abs(float(vertical_error_mm)))


def solver_record(position_iterations, velocity_iterations, physics_dt_s, self_collisions, solver_type=None):
    """The solver settings that every episode's json records (the coordinator's rule 3, the code lead's item 1): the solver type when
    the simulator gives one, the physics step, the articulation's position and velocity iteration counts, and the self-collision
    switch. The runner reads them from the simulator after it has set them. A switch the simulator does not give is recorded as null,
    not as False: False would state a reading that was never made."""
    pos, vel = int(position_iterations), int(velocity_iterations)
    if pos < 1 or vel < 1:
        raise ValueError("the solver iteration counts must be at least 1")
    dt = float(physics_dt_s)
    if not dt > 0.0:
        raise ValueError("the physics step must be positive")
    return {"solver_type": "not readable" if solver_type is None else str(solver_type), "physics_dt_s": dt,
            "position_iterations": pos, "velocity_iterations": vel,
            "self_collisions": None if self_collisions is None else bool(self_collisions)}


# The first episode's stiffnesses (design 2.1, the code lead, 2026-11-14). v comes from K_speed = 6.98 N/mm, the large value, so the
# contact is found slowly and the stiffness is measured. The P2b distance limit comes from K_limit = 1.887 N/mm: the press-pose z
# stiffness of probe p6 at armature 0.01 kg·m² (the Jacobian with the compliance: Kz 1.887 regrav, 1.906 fixed; the diagonal model
# gives 1.902). It replaces the rough 0.3 N/mm.
FIRST_EPISODE_K_SPEED_NMM = 6.98
FIRST_EPISODE_K_LIMIT_NMM = 1.887


@dataclass(frozen=True)
class PressPlan:
    """What the press needs before it starts. k_speed_nmm sets v; k_limit_nmm sets the P2b distance limit; k_gain_nmm (None: the
    speed stiffness) sets P3's gain; p3_ticks caps P3. All stiffnesses in N/mm. The defaults are the first episode's stiffnesses with
    the 10-tick cap; first_episode() adds the 15-tick cap; measured(k) is a later episode, whose speed, limit and gain are the measured K;
    v2(k) is measured(k) with the descent before the first contact at F_lo / K_STICK_MAX (design 5.30 (A))."""

    k_speed_nmm: float = FIRST_EPISODE_K_SPEED_NMM
    k_limit_nmm: float = FIRST_EPISODE_K_LIMIT_NMM
    k_gain_nmm: float = None
    f_lo_n: float = F_LO_N
    f_hi_n: float = F_HI_N
    f_target_n: float = F_TARGET_N
    tick_wait_after_contact: int = 3  # ticks P2b waits, without descending or judging, after the first contact (the code lead, 2026-11-14)
    p3_ticks: int = P3_TICKS  # the P3 cap in ticks (10; the first episode uses 15, see first_episode)
    k_fast_nmm: float = None  # the stiffness of the descent before the first contact: F_lo / K_fast a tick (design 5.30 (A)); None: one speed

    def __post_init__(self):
        if not self.k_speed_nmm > 0.0:
            raise ValueError("the speed stiffness must be positive")
        if not self.k_limit_nmm > 0.0:
            raise ValueError("the limit stiffness must be positive")
        if self.k_gain_nmm is not None and not self.k_gain_nmm > 0.0:
            raise ValueError("the gain stiffness must be positive, or None for the speed stiffness")
        if not 0.0 < self.f_lo_n < self.f_target_n < self.f_hi_n:
            raise ValueError("the force range must be ordered: F_lo < F_target < F_hi")
        if int(self.p3_ticks) < IN_RANGE_RUN:
            raise ValueError("P3 needs at least three ticks: the in-window run")
        if self.k_fast_nmm is not None:
            if not self.k_fast_nmm > 0.0:
                raise ValueError("the fast stiffness must be positive, or None for one speed")
            if self.v_fast_mm_per_tick < self.v_mm_per_tick:
                # the budget and the tick cap are computed on the slow speed, which bounds the ticks only when no fast tick is slower
                needed = self.k_fast_nmm * (self.f_hi_n - self.f_lo_n) / (3.0 * self.f_lo_n)
                raise ValueError(f"the fast descent {self.v_fast_mm_per_tick:.5f} mm a tick is below the slow one "
                                 f"{self.v_mm_per_tick:.5f}: the budget and the tick cap would not bound the ticks; "
                                 f"the measured stiffness must be at least {needed:.2f} N/mm")

    @classmethod
    def first_episode(cls):
        """The first episode: the defaults' stiffnesses (K_speed 6.98, K_limit 1.887), P3's gain K_speed (agreed), and the 15-tick P3 cap."""
        return cls(p3_ticks=P3_TICKS_FIRST_EPISODE)

    @classmethod
    def measured(cls, k_measured_nmm):
        """A later episode, after the first one measured K: speed, limit and gain are all K (the 20 episodes; with K = gain the P3 takes
        3–5 ticks, the report's table 1, row B)."""
        k = float(k_measured_nmm)
        return cls(k_speed_nmm=k, k_limit_nmm=k, k_gain_nmm=k)

    @classmethod
    def v2(cls, k_measured_nmm):
        """The two-speed press (design 5.30 (A)) for a later episode, after its K was measured: measured(k), with the descent before the first
        contact at F_lo / K_STICK_MAX_NMM a tick. The budget, the distance limit and the tick cap stay on the slow speed v, which is the worst
        case and so bounds the fast descent too. For K 6.484 the fast descent is 0.0256 mm a tick and the slow one 0.0154."""
        k = float(k_measured_nmm)
        return cls(k_speed_nmm=k, k_limit_nmm=k, k_gain_nmm=k, k_fast_nmm=K_STICK_MAX_NMM)

    @classmethod
    def v2_first_episode(cls):
        """The first episode in the two-speed press (design 5.35): first_episode() with the fast descent before the contact at F_lo / K_STICK_MAX.
        Without a planning stiffness the first episode measures K itself, so its own K is the one the two-speed press is then frozen to."""
        return replace(cls.first_episode(), k_fast_nmm=K_STICK_MAX_NMM)

    @property
    def gain_nmm(self):
        return self.k_speed_nmm if self.k_gain_nmm is None else self.k_gain_nmm

    @property
    def v_mm_per_tick(self):
        """The descent per tick in P2b, and the clip of P3's change: (F_hi - F_lo) / (3 K_speed)."""
        return (self.f_hi_n - self.f_lo_n) / (3.0 * self.k_speed_nmm)

    @property
    def v_fast_mm_per_tick(self):
        """The descent per tick before the first contact is seen (design 5.30 (A)): F_lo / K_fast; v itself when no fast stiffness is given."""
        return self.v_mm_per_tick if self.k_fast_nmm is None else self.f_lo_n / self.k_fast_nmm

    @property
    def p3_window_half_n(self):
        """P3's window half-width around F_target: (F_hi - F_lo) × P3_WINDOW_FRACTION, 0.075 N for the range 0.2–0.5 N."""
        return (self.f_hi_n - self.f_lo_n) * P3_WINDOW_FRACTION

    def limit_mm(self, hover_mm):
        """The P2b distance limit from the hover: h_s + 1 mm + F_lo / K_limit."""
        return hover_mm + P2B_EXTRA_MM + self.f_lo_n / self.k_limit_nmm

    def budget_ticks(self, hover_mm):
        """The ticks P2b may take before its distance limit, at v."""
        return math.ceil(round(self.limit_mm(hover_mm) / self.v_mm_per_tick, 9))

    def p2b_tick_cap(self, hover_mm):
        """The most ticks P2b may take before it ends as time_out: budget_ticks(hover) + P2B_REARM_ALLOWANCE × (wait + 1). The cap counts
        every P2b tick, so a press that reaches F_lo after few descent ticks has room for more than eight re-arms before it."""
        return self.budget_ticks(hover_mm) + P2B_REARM_ALLOWANCE * (self.tick_wait_after_contact + 1)


@dataclass(frozen=True)
class PressState:
    """The press between two ticks. h_mm and side_xy_mm are the command for the next tick; ticks counts the ticks in the stage;
    descended_mm is the commanded descent since P2b started; samples are (depth, force) pairs of P2b and P3 for the stiffness fit;
    side_error_after_mm is the lateral error at the first P2b tick, after the side correction (recorded only)."""

    stage: str = "P1"
    ticks: int = 0
    h_mm: float = PREPRESS_MM
    side_xy_mm: tuple = (0.0, 0.0)
    side_errors_mm: tuple = ()
    side_error_after_mm: tuple = None
    in_range: int = 0
    p2b_ticks: int = 0
    descended_mm: float = 0.0
    hover_mm: float = HOVER_MIN_MM
    vertical_error_mm: float = None
    contact_seen: bool = False
    depth_mm: float = None
    samples: tuple = ()
    failure: str = None
    wait_left: int = 0  # ticks of the post-contact wait still to run in P2b
    post_contact: bool = False  # set by the tick at F_lo that starts a wait; cleared by a judging tick that fails
    fast_ticks: int = 0  # P2b's descents at the fast speed, before the contact was seen; 0 with one speed (design 5.30 (A))
    first_contact_tick: int = None  # the P2b tick (counted from 1) of the first tick that sees the contact; None before it
    first_contact_force_n: float = None  # that tick's control force (the mean of its last three physics steps)
    first_contact_force_max_n: float = None  # that tick's largest physics-step force; recorded only
    first_contact_sample_index: int = None  # the index into samples of the first contact tick's sample (the samples before it); None before it
    after_contact_forces: tuple = ()  # the control forces of the four ticks after the first contact tick (design 5.35), whatever stage they fall in
    after_contact_max_forces: tuple = ()  # the largest physics-step forces of the same four ticks; None where a tick had none


@dataclass(frozen=True)
class Observation:
    """One tick's measurements. side_error_mm: the tip's lateral error, tip minus planned, from forward kinematics of the measured
    joints. force_n: the control force, the mean of the tick's last three physics steps. contact: a contact between the press jaws
    and the tofu in the tick, from the contact reports; it is used for early contact and to label a P2b failure, and starts no wait
    and switches no stage.
    vertical_error_mm: the tip's height minus the commanded height, from forward kinematics (read at the end of P2a). reached: the
    stage's target is within 1 mm; it is recorded only, since P1 and P2a end by time and no stage waits for it.
    force_mean_n and force_max_n are recorded only: the tick's mean and maximum over its physics steps."""

    reached: bool = True
    side_error_mm: tuple = (0.0, 0.0)
    force_n: float = 0.0
    contact: bool = False
    vertical_error_mm: float = 0.0
    force_mean_n: float = None
    force_max_n: float = None


@dataclass(frozen=True)
class Command:
    """The command for the next tick. done is True at GATE (the caller evaluates the gate) and at a failure."""

    stage: str
    h_mm: float
    side_xy_mm: tuple
    dart_weight: float
    failure: str
    done: bool


def command_of(st):
    """The command that a state implies for its next tick."""
    done = st.failure is not None or st.stage == "GATE"
    weight = dart_weight(st.stage, st.ticks) if st.stage in ("P1", "P2a") else 0.0
    return Command(stage=st.stage, h_mm=st.h_mm, side_xy_mm=st.side_xy_mm, dart_weight=weight,
                   failure=st.failure, done=done)


def _side(st, obs, plan):
    """One side correction per observation, three in all (P2s, design section 2). The first is made at the end of P2a and rides on the first
    P2s tick; the second, made on that tick's observation, rides on the second; the third rides on the third. The observation of the third
    P2s tick makes no correction: it only checks for contact and hands over to P2b, whose first tick holds the hover, so P2s is three ticks
    and P2b starts one tick after it did before. The height is kept through P2s. Contact during the correction is an early contact."""
    if obs.contact:
        return replace(st, failure=FAIL_EARLY_CONTACT)
    if st.ticks >= SIDE_TICKS:  # the third P2s tick's observation: the hand-over to P2b (no further correction)
        return replace(st, stage="P2b", ticks=0, descended_mm=0.0)
    ex, ey = (float(v) for v in obs.side_error_mm)
    sx, sy = st.side_xy_mm
    side = (sx - SIDE_GAIN * ex, sy - SIDE_GAIN * ey)
    errors = st.side_errors_mm + ((ex, ey),)
    return replace(st, stage="P2s", ticks=st.ticks + 1, side_xy_mm=side, side_errors_mm=errors)


def _p1(st, obs, plan):
    """P1 ends by time: P1_TICKS ticks, then P2a from the prepress height, whatever the tip has reached (reached is recorded only)."""
    n = st.ticks + 1
    if n >= P1_TICKS:
        return replace(st, stage="P2a", ticks=0, h_mm=descent_height_mm(0))
    return replace(st, ticks=n)


def _p2a(st, obs, plan):
    if obs.contact:
        return replace(st, ticks=st.ticks + 1, failure=FAIL_EARLY_CONTACT)
    n = st.ticks + 1
    if n < P2A_TICKS:
        return replace(st, ticks=n, h_mm=descent_height_mm(n))
    # the end of P2a, by time: the lateral error must be within the limit that three halvings bring to the gate's 1 mm
    ex, ey = (float(v) for v in obs.side_error_mm)
    if math.hypot(ex, ey) > P2A_SIDE_LIMIT_MM:
        return replace(st, ticks=n, failure=FAIL_IK_RESIDUAL)
    # the vertical stop error sets h_s, and this tick's lateral error is the first side correction
    hover = hover_height_mm(obs.vertical_error_mm)
    st2 = replace(st, stage="P2s", ticks=0, h_mm=hover, hover_mm=hover, vertical_error_mm=float(obs.vertical_error_mm))
    return _side(st2, obs, plan)


def _p2b(st, obs, plan):
    """P2b with its tick cap: a tick that leaves the press in P2b at or past plan.p2b_tick_cap(hover) ends it as time_out, so noise that
    keeps re-arming the wait at F_lo cannot hold it in P2b. A tick that enters P3 is not capped here; P3 has its own cap."""
    new = _p2b_step(st, obs, plan)
    if new.failure is None and new.stage == "P2b" and new.p2b_ticks >= plan.p2b_tick_cap(st.hover_mm):
        return replace(new, failure=FAIL_TIME_OUT)
    return new


def _p2b_step(st, obs, plan):
    """P2b, on the force alone (PRESS_rules_sim_coder1.md §1). A tick at F_lo or more with no wait running starts the wait; the
    wait's ticks neither descend nor judge; the judging tick at F_lo or more starts P3, otherwise the descent goes on and the next
    tick at F_lo starts a new wait. The contact report labels a failure and nothing else.

    The descent of a tick is v_fast until the contact is seen (a contact report or a force at F_lo or more, this tick's own included),
    and v from then on (design 5.30 (A)). The first tick whose contact report has a positive impulse keeps its number and forces
    (first_contact_*): one fast tick adds at most K × v_fast to the force, and the record shows what it was; nothing corrects it. The
    distance limit and the tick cap are on v, so they bound the fast descent too."""
    force = float(obs.force_n)
    at_lo = force >= plan.f_lo_n
    seen = st.contact_seen or bool(obs.contact) or at_lo
    n = st.p2b_ticks + 1
    if st.first_contact_tick is None and bool(obs.contact):  # the first contact: the first tick whose contact report has a positive impulse
        # (design 5.35). Its number, its sample's index (the samples before it) and its forces are kept; the fit leaves its sample out
        st = replace(st, first_contact_tick=n, first_contact_sample_index=len(st.samples), first_contact_force_n=force,
                     first_contact_force_max_n=None if obs.force_max_n is None else float(obs.force_max_n))
    samples = st.samples + ((-st.h_mm, force),)
    after = st.side_error_after_mm
    if st.p2b_ticks == 0:  # the first P2b tick: the lateral error after the side correction (recorded, not used)
        after = (float(obs.side_error_mm[0]), float(obs.side_error_mm[1]))
    if not st.post_contact and at_lo:  # the wait starts: no descent, no judging, and F_hi is not judged here
        return replace(st, p2b_ticks=n, contact_seen=seen, post_contact=True, wait_left=plan.tick_wait_after_contact,
                       samples=samples, side_error_after_mm=after)
    if st.post_contact and st.wait_left > 0:  # the rest of the wait
        return replace(st, p2b_ticks=n, contact_seen=seen, wait_left=st.wait_left - 1, samples=samples, side_error_after_mm=after)
    if st.post_contact and at_lo:  # the judging tick: F at F_lo or more starts P3 with this tick (_p3 appends its sample)
        return _p3(replace(st, stage="P3", ticks=0, in_range=0, p2b_ticks=n, contact_seen=seen, post_contact=False,
                           samples=st.samples, side_error_after_mm=after), obs, plan)
    # the descent goes on: the judging tick failed (post_contact clears), or the force is still below F_lo. The step is v_fast until the
    # contact is seen, v after it; with one speed both are v, and then no tick counts as fast
    step = plan.v_mm_per_tick if seen else plan.v_fast_mm_per_tick
    fast = 1 if (not seen and plan.k_fast_nmm is not None) else 0
    descended = st.descended_mm + step
    if descended > plan.limit_mm(st.hover_mm):
        failure = FAIL_OUT_OF_RANGE if seen else FAIL_NO_CONTACT
        return replace(st, p2b_ticks=n, contact_seen=seen, post_contact=False, descended_mm=descended, samples=samples,
                       failure=failure, side_error_after_mm=after, fast_ticks=st.fast_ticks + fast)
    return replace(st, p2b_ticks=n, contact_seen=seen, post_contact=False, descended_mm=descended, samples=samples,
                   h_mm=st.h_mm - step, side_error_after_mm=after, fast_ticks=st.fast_ticks + fast)


def _p3(st, obs, plan):
    """One P3 tick. Every tick sets the depth for the next tick, the tick that enters P4 included, so P4 holds the depth that the
    third in-window reading set: the simulation check's rule (PRESS_rules_sim_coder1.md §1). Holding the depth of the tick before
    would leave the first episode's noise-free end force about 0.007 N below the simulation's."""
    n = st.ticks + 1
    f = float(obs.force_n)
    samples = st.samples + ((-st.h_mm, f),)
    in_window = abs(f - plan.f_target_n) <= plan.p3_window_half_n
    in_range = st.in_range + 1 if in_window else 0
    v = plan.v_mm_per_tick
    change = 0.5 * (plan.f_target_n - f) / plan.gain_nmm  # mm of depth wanted; more force needs more depth
    change = max(-v, min(v, change))
    h = st.h_mm - change
    if in_range >= IN_RANGE_RUN:  # hold the depth this tick set
        return replace(st, stage="P4", ticks=0, in_range=in_range, h_mm=h, depth_mm=-h, samples=samples)
    if n >= plan.p3_ticks:
        return replace(st, ticks=n, in_range=in_range, depth_mm=-st.h_mm, samples=samples, failure=FAIL_OUT_OF_RANGE)
    return replace(st, ticks=n, in_range=in_range, h_mm=h, samples=samples)


def _p4(st, obs, plan):
    n = st.ticks + 1
    if n >= GATE_TICKS:
        return replace(st, stage="GATE", ticks=n)
    return replace(st, ticks=n)


_HANDLERS = {"P1": _p1, "P2a": _p2a, "P2s": _side, "P2b": _p2b, "P3": _p3, "P4": _p4}


def step(state, obs, plan):
    """One tick: the state and the tick's observation in; the next state and the next command out."""
    if state.stage == "GATE" or state.failure is not None:
        raise ValueError("the press is finished: no more ticks")
    new = _HANDLERS[state.stage](state, obs, plan)
    if state.first_contact_tick is not None and len(state.after_contact_forces) < AFTER_CONTACT_TICKS:
        # the four ticks after the first contact tick, whatever stage they fall in (design 5.35): this tick's control force and largest step force
        new = replace(new, after_contact_forces=state.after_contact_forces + (float(obs.force_n),),
                      after_contact_max_forces=state.after_contact_max_forces
                      + (None if obs.force_max_n is None else float(obs.force_max_n),))
    return new, command_of(new)


def batch_must_stop(gate_failures, limit=STOP_GATE_FAILURES):
    """The coordinator's rule (2026-11-14), applied by the data driver outside the runner: more gate failures in a batch than the
    limit stop the batch before its 20 episodes are all made."""
    return int(gate_failures) > int(limit)


def _ls_samples(samples, f_hi_n):
    """The (depth, force) pairs the stiffness fit uses: 0 < F <= F_hi. A tick before contact has F = 0, and a force above F_hi is out of range."""
    return [(float(d), float(f)) for d, f in samples if 0.0 < float(f) <= float(f_hi_n)]


def stiffness_ls_N_per_mm(samples, f_hi_n, skip_index=None):
    """The press's stiffness from its own samples (design 6, 5.16): the least-squares slope of force on commanded depth, with an intercept,
    over the (depth, force) pairs with 0 < F <= F_hi. The samples carry depth = -h, so a stiffness is positive. None when fewer than two of the
    pairs are left or their depths all agree (no slope). skip_index leaves out one sample (its index into samples) before the range filter:
    the first contact's sample (design 5.35), whose force is still rising, so it sits below the line its depth gives."""
    kept = [s for i, s in enumerate(samples) if i != skip_index]
    pairs = _ls_samples(kept, f_hi_n)
    if len(pairs) < 2:
        return None
    dm = sum(d for d, _ in pairs) / len(pairs)
    fm = sum(f for _, f in pairs) / len(pairs)
    sxx = sum((d - dm) ** 2 for d, _ in pairs)
    if sxx == 0.0:
        return None
    return sum((d - dm) * (f - fm) for d, f in pairs) / sxx


def flat_slope_record(stages, h_mm, force_n, f_lo_n):
    """The second column of the stiffness (design 6, 5.17): recorded, not judged. Flat A is the stretch from the first P2b tick with a force of
    F_lo or more (the contact) on, while the command h stays where the contact found it: the wait after contact, and the judging tick. Flat B is
    the P4 hold. Each flat's force and depth (depth = -h, as the samples carry it) are the means of its last FLAT_RUN_TICKS ticks, and the slope is
    (F_B - F_A) / (d_B - d_A) in N/mm. The record is null, with the reason, when a flat is not found or is shorter than its run, and when the two
    depths differ by less than FLAT_MIN_DEPTH_MM.

    Args:
        stages: the press stage of each tick ("" outside the press).
        h_mm: the command height of each tick (NaN outside the press).
        force_n: the press force of each tick.
        f_lo_n: the contact force F_lo.
    """
    T = len(stages)
    if len(h_mm) != T or len(force_n) != T:
        raise ValueError(f"the stages, the heights and the forces need one entry per tick, got {T}, {len(h_mm)} and {len(force_n)}")
    h = [float(v) for v in h_mm]
    f = [float(v) for v in force_n]
    base = {"slope_N_mm": None, "flat_A": None, "flat_B": None, "depth_difference_mm": None}
    contact = next((t for t in range(T) if stages[t] == "P2b" and math.isfinite(f[t]) and f[t] >= f_lo_n), None)
    if contact is None:
        return {**base, "reason": "no P2b tick with a force at F_lo or more, so no flat A"}
    a = [contact]
    t = contact + 1
    while t < T and stages[t] == "P2b" and math.isfinite(h[t]) and abs(h[t] - h[contact]) <= 1e-9:
        a.append(t)
        t += 1
    if len(a) < FLAT_RUN_TICKS:
        return {**base, "reason": f"the command held after contact for {len(a)} ticks, fewer than {FLAT_RUN_TICKS}"}
    b = [t for t in range(T) if stages[t] == "P4" and math.isfinite(h[t])]
    if len(b) < FLAT_RUN_TICKS:
        return {**base, "reason": f"{len(b)} P4 ticks, fewer than {FLAT_RUN_TICKS}: no flat B"}
    a3, b3 = a[-FLAT_RUN_TICKS:], b[-FLAT_RUN_TICKS:]
    flat_a = {"ticks": a3, "force_N": sum(f[i] for i in a3) / len(a3), "depth_mm": sum(-h[i] for i in a3) / len(a3)}
    flat_b = {"ticks": b3, "force_N": sum(f[i] for i in b3) / len(b3), "depth_mm": sum(-h[i] for i in b3) / len(b3)}
    dd = flat_b["depth_mm"] - flat_a["depth_mm"]
    if abs(dd) < FLAT_MIN_DEPTH_MM:
        return {**base, "flat_A": flat_a, "flat_B": flat_b, "depth_difference_mm": dd,
                "reason": f"the two flats' depths differ by {abs(dd) * 1000.0:.3f} um, below {FLAT_MIN_DEPTH_MM * 1000.0:.0f} um"}
    return {"slope_N_mm": (flat_b["force_N"] - flat_a["force_N"]) / dd, "flat_A": flat_a, "flat_B": flat_b, "depth_difference_mm": dd,
            "reason": None}


def summary(state, plan, k_planning_nmm=None):
    """What the json records about the press: the stiffnesses and the speeds (v, and v_fast before the first contact), the P3 cap and window,
    the hover and the vertical error, the P2b end (the limit, the budget, the descent, the fast ticks, the recorded tick count), the first
    contact (its P2b tick, its force and its largest step force), the side errors before and after the correction, the stop depth and the
    (depth, force) samples of P2b and P3. The episode's own stiffness is least squares over its samples; k_planning_nmm is the stiffness the
    press was planned with (the batch's PRESS_K_NMM; None for the first episode), recorded beside it. When the samples give no slope the
    stiffness is not decided (None with the reason). The kp rule of design 1.4 is not recorded: design 5.30 retires it."""
    hover = state.hover_mm
    skip = state.first_contact_sample_index
    k_own = stiffness_ls_N_per_mm(state.samples, plan.f_hi_n, skip_index=skip)
    k_with_first = stiffness_ls_N_per_mm(state.samples, plan.f_hi_n)
    fit_n = len(_ls_samples([s for i, s in enumerate(state.samples) if i != skip], plan.f_hi_n))
    n_with_first = len(_ls_samples(state.samples, plan.f_hi_n))
    excluded = skip is not None and n_with_first - fit_n == 1  # the first contact's sample was one the fit would have used
    if k_own is None:
        fit_reason = "fewer than two samples with 0 < F <= F_hi" if fit_n < 2 else "the samples with 0 < F <= F_hi have one depth"
    else:
        fit_reason = None
    forces = list(state.after_contact_forces)
    max_forces = [f for f in state.after_contact_max_forces if f is not None]
    return {"stage_reached": state.stage, "failure": state.failure,
            "k_speed_N_mm": plan.k_speed_nmm, "k_limit_N_mm": plan.k_limit_nmm, "k_gain_N_mm": plan.gain_nmm,
            "k_fast_N_mm": plan.k_fast_nmm,
            "p3_ticks_cap": plan.p3_ticks, "p3_window_half_N": round(plan.p3_window_half_n, 6),
            "v_mm_per_tick": round(plan.v_mm_per_tick, 6), "v_fast_mm_per_tick": round(plan.v_fast_mm_per_tick, 6),
            "hover_mm": round(hover, 4),
            "vertical_error_mm": None if state.vertical_error_mm is None else round(state.vertical_error_mm, 4),
            "p2b_limit_mm": round(plan.limit_mm(hover), 4), "p2b_budget_ticks": plan.budget_ticks(hover), "p2b_tick_cap": plan.p2b_tick_cap(hover),
            "p2b_ticks": state.p2b_ticks, "p2b_fast_ticks": state.fast_ticks,
            "descended_mm": round(state.descended_mm, 4), "contact_seen": state.contact_seen,
            "first_contact_p2b_tick": state.first_contact_tick,
            "first_contact_force_N": None if state.first_contact_force_n is None else round(state.first_contact_force_n, 6),
            "first_contact_force_max_N": None if state.first_contact_force_max_n is None else round(state.first_contact_force_max_n, 6),
            "k_measured_N_mm": k_own,
            "k_measured_with_first_N_mm": k_with_first,
            "first_contact_sample_index": skip,
            "first_contact_sample_excluded": excluded,
            "k_measured_record": {"n": fit_n, "n_with_first": n_with_first, "reason": fit_reason,
                                  "basis": "least squares of force on commanded depth over the P2b and P3 samples with 0 < F <= F_hi, "
                                           "with an intercept, leaving out the sample of the first P2b tick whose contact report has a "
                                           "positive impulse (design 5.35)"},
            "wait_max_obs_N": None if not forces else round(max(forces), 6),
            "wait_max_step_N": None if not max_forces else round(max(max_forces), 6),
            "after_contact_forces_N": [round(f, 6) for f in forces],
            "k_planning_N_mm": None if k_planning_nmm is None else float(k_planning_nmm),
            "depth_mm_at_p3_end": None if state.depth_mm is None else round(state.depth_mm, 4),
            "side_xy_mm": [round(v, 4) for v in state.side_xy_mm],
            "side_errors_mm": [[round(a, 4), round(b, 4)] for a, b in state.side_errors_mm],
            "side_error_after_mm": None if state.side_error_after_mm is None else
            [round(a, 4) for a in state.side_error_after_mm],
            "in_range_run": state.in_range,
            "tick_wait_after_contact": plan.tick_wait_after_contact,
            "samples_depth_force_N": [[round(d, 8), round(f, 8)] for d, f in state.samples]}  # 10 pm and 10 nN: a record re-fits to the in-run K
            # (six decimals, 1 nm, re-fit up to 8e-4 N/mm away on the real episodes; eight give 1e-5)


def max_press_ticks(plan, hover_mm):
    """The most ticks the controller can make from P2s to the GATE at this hover (C6, the code lead's item 7): the side correction's three
    ticks, P2b to its own tick cap, P3 to its cap, and P4's hold. The runner's guard on the press is this plus a margin, so the controller
    always ends first, unless a crash check stops the press early on purpose (PRESS_TICKS_CAP)."""
    return SIDE_TICKS + plan.p2b_tick_cap(hover_mm) + plan.p3_ticks + GATE_TICKS


def guard_ticks(plan, hover_mm, cap_override=None):
    """The runner's guard on the press's ticks (C6, the code lead's item 7): max_press_ticks plus two, so the controller ends first. A non-empty
    cap_override (the environment's PRESS_TICKS_CAP, a string) replaces it: a crash check stops the press early on purpose. An empty or unset
    one is no override. Pure, so the guard a run uses is the one the CPU tests check (the code lead's request, 2026-11-14)."""
    if cap_override:
        return int(cap_override)
    return max_press_ticks(plan, hover_mm) + 2
