# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DART stems that keep the two arms apart (coder 2, 2026-11-14; design 4, 4.3 and 6, and the code lead's items a to h). Pure.

A stem is one arm's noise over an episode: the knot offsets of tofu_dart.DartNoise, one per tick. A stem is accepted when three checks
pass, in one loop (design 4.3, research 3). First, the arm's IK plan reaches every tick's goal: each tick's residual is within
IK_RESIDUAL_MM and IK_RESIDUAL_RAD (criterion ii; a goal the arm cannot reach is a failed draw, not a longer solve). Second, the
commanded joints change by at most MOTION_BOUND_DEG per tick, on the 7-joint maximum, for both arms (criterion i; check_stem_motion).
Third, the planned gap between the two arms stays at or above THRESHOLD_MM at every physics step. A step's gap is the exact distance between
the two arms' hulls (exact_clearance.ExactClearance, the union shape of design 5.20) at the commanded joints, which run straight between tick
commands (STEPS_PER_TICK points per tick). Every step is measured exactly; there is no coarse stage. When no stem passes in MAX_ATTEMPTS
draws, DartInfeasible is raised and the episode is not made.

The module takes the planning and the distances as functions, so it needs neither the simulator nor the archive. The runner supplies
them: the arm_ik plan of an offset stem (with its residuals), and the exact gap function of the clearance object with the knife at
Gripper_Base x the orthonormal mount (planned_knife_pose).
"""

import dataclasses

import numpy as np

import tofu_dart

STEPS_PER_TICK = 12  # physics steps per tick (120 Hz at 10 Hz ticks)
THRESHOLD_MM = 10.0  # a stem is drawn again when any physics step's exact gap is below this: the design's 10 mm bound (5.13, 5.20)
GAP_UPPER_M = 0.06  # the exact gap is searched within 60 mm: a pair farther apart is no danger, and below 60 mm the gap and its minimum are exact
# The gap between two physics steps is proven, not sampled (plan_gap.substep_proof; design 2.6 and 5.13: the 10 mm rule's real spacing;
# design 5.27: the proof). Between steps a and b the gap is at least (g_a + g_b - D) / 2, where D is the largest relative move of the
# arms and the knife over the step (relative_step_motion_mm). An interval the bound does not prove is halved, and the gap is measured at
# its middle, up to SUBSTEP_MAX_DEPTH halvings (32 pieces per step). A middle under SUBSTEP_MIN_MM refuses the plan; so does an interval
# still unproven at the depth limit.
SUBSTEP_MIN_MM = 8.0
SUBSTEP_MAX_DEPTH = 5
MAX_ATTEMPTS = 50  # stems drawn per arm before the episode is refused
# Design 4.3, criterion (ii) (research 3): a planned tick that misses its goal by more than these draws the stem again. Both limits are
# hand-chosen values from the design. At 5 mm the Monte-Carlo gave the same pass rates as at 1 mm in every row, so the tighter limit costs
# nothing. A change is a number agreed with research 3, not a tuning of this module.
IK_RESIDUAL_MM = 1.0
IK_RESIDUAL_RAD = 0.005
# Design 4.3, criterion (i) (research 3): the commanded joints change by at most this per tick (the 7-joint maximum), for both arms. The
# value is hand-chosen from the followed path's largest per-tick change, 20.51 deg (design 4.3). A change is research 3's to agree.
MOTION_BOUND_DEG = 21.0


class DartInfeasible(RuntimeError):
    """No stem passed within the attempts: the episode is refused, not made with a plan that clashes or cannot be reached. reason is the
    refusal kind the batch records: "dart_infeasible" for a noisy seed, and "clean_plan_<check>" (ik_residual, motion or gap) for a
    zero-noise seed, whose one plan is the stem and fails its named check (the code lead's review, 2026-11-14)."""

    def __init__(self, message, reason="dart_infeasible"):
        super().__init__(message)
        self.reason = str(reason)


@dataclasses.dataclass
class StemCheck:
    """The result of checking one stem's gaps: ok when no step is below the threshold; first_bad_step is the first such step (or None);
    min_gap_mm is the smallest gap over the steps checked (inf when no step is within GAP_UPPER_M); steps_checked counts the steps and
    steps_below_threshold those below the threshold."""

    ok: bool
    first_bad_step: object
    min_gap_mm: float
    steps_checked: int
    steps_below_threshold: int
    first_bad_gap_mm: object = None


@dataclasses.dataclass
class MotionCheck:
    """A stem's command motion (criterion i): ok when every transition's 7-joint maximum change is at or below bound_deg. worst_deg is the
    largest of those changes [deg]; first_bad_tick is the index of the first transition above the bound (or None); transitions counts the
    transitions checked."""

    ok: bool
    worst_deg: float
    first_bad_tick: object
    bound_deg: float
    transitions: int


@dataclasses.dataclass
class StemResult:
    """An accepted stem: the attempt that passed, its raw knot offsets per tick, the planned joints per tick and per physics step, its
    gap check, the IK residual record of its plan, its command motion (criterion i), and a record of each check an
    earlier draw failed. The reason is "ik_residual" (index: the first tick that misses), "motion" (index: the first transition above the
    bound) or "gap" (index: the first bad physics step). motion is the MotionCheck of the accepted plan."""

    attempt: int
    offsets: np.ndarray
    q_ticks: np.ndarray
    q_steps: np.ndarray
    check: StemCheck
    rejected: list
    ik_residual: dict
    motion: object = None


def stem_seed(seed, arm, attempt):
    """The integer seed of one stem: SeedSequence([seed, RNG_TAG, arm, attempt]), passed on as tofu_dart.DartNoise's seed."""
    return int(np.random.SeedSequence([int(seed), tofu_dart.RNG_TAG, int(arm), int(attempt)]).generate_state(1)[0])


def draw_stem(seed, arm, attempt, n_ticks, sigma_m, tau_s, clip_m, dt_s):
    """The raw knot offsets of one stem at each tick: an (n_ticks, 2) array [m]. The runner applies the step weights itself.

    Args:
        seed: the episode's seed.
        arm: 0 for the left arm, 1 for the right.
        attempt: the draw's index (0 for the first).
        n_ticks: the number of ticks.
        sigma_m, tau_s, clip_m: as tofu_dart.DartNoise takes them.
        dt_s: the time between ticks [s] (the runner's DART_DT).

    Returns:
        The offsets, with tick 0 at zero (knot 0 is zero). With sigma_m 0 (the zero-noise episodes) the draw is the zero stem, with no
        generator: tofu_dart.DartNoise takes only a positive sigma.
    """
    if float(sigma_m) == 0.0:
        return np.zeros((int(n_ticks), 2))
    noise = tofu_dart.DartNoise(stem_seed(seed, arm, attempt), sigma_m, tau_s, clip_m)
    return np.array([noise.offset(i * dt_s) for i in range(int(n_ticks))], dtype=float)


def steps_from_ticks(q_ticks):
    """The joint commands at the physics steps: STEPS_PER_TICK points per tick, straight between tick commands.

    Point s (1 to 12) of tick t lies s/12 of the way from the tick t command to the tick t+1 command. The last tick has no next
    command, so it holds its own.

    Args:
        q_ticks: (n_ticks, dof) joint commands, one per tick.

    Returns:
        (n_ticks * STEPS_PER_TICK, dof).
    """
    q = np.asarray(q_ticks, dtype=float)
    if q.ndim != 2 or q.shape[0] < 1:
        raise ValueError(f"q_ticks must be (n_ticks, dof) with at least one tick, not shape {q.shape}")
    nxt = np.vstack([q[1:], q[-1:]])
    frac = np.arange(1, STEPS_PER_TICK + 1) / STEPS_PER_TICK
    steps = q[:, None, :] + frac[None, :, None] * (nxt - q)[:, None, :]
    return steps.reshape(-1, q.shape[1])


def check_stem(q_steps, gap_fn, threshold_mm=THRESHOLD_MM):
    """Whether every physics step of a stem keeps the exact gap at threshold_mm or more.

    Args:
        q_steps: (n_steps, dof) joint commands at the physics steps.
        gap_fn: q_steps -> (n_steps,) exact gaps [mm], the distance between the two arms at each step (inf where no pair is within
            GAP_UPPER_M).
        threshold_mm: the gap that must hold.

    Returns:
        A StemCheck.

    Raises:
        ValueError: when gap_fn does not return one gap per step.
    """
    n = len(q_steps)
    gaps = np.asarray(gap_fn(q_steps), dtype=float)
    if gaps.shape != (n,):
        raise ValueError(f"gap_fn must return {n} gaps, not shape {gaps.shape}")
    bad = np.flatnonzero(gaps < threshold_mm)
    return StemCheck(ok=bool(bad.size == 0), first_bad_step=(int(bad[0]) if bad.size else None),
                     min_gap_mm=(float(gaps.min()) if n else float("inf")), steps_checked=int(n), steps_below_threshold=int(bad.size),
                     first_bad_gap_mm=(float(gaps[bad[0]]) if bad.size else None))


def check_stem_motion(q_poses, bound_deg=MOTION_BOUND_DEG, q_start=None):
    """Design 4.3 criterion (i) (research 3): whether every tick-to-tick change of the commanded joints stays at or below bound_deg.

    The commanded joints are the clean plan plus the stem's noise (arm_ik.offset_plan's q_cmd, one row per tick). A transition's change
    is the largest of its seven joints' absolute changes, in degrees. The bound is inclusive and the same for both arms. The transitions
    run between consecutive tick commands, as in the Monte-Carlo: 24 for R1 + R2 (25 ticks). Passing q_start adds the transition from the
    start posture to the first tick (25 for R1 + R2).

    Args:
        q_poses: (n_ticks, dof) the commanded joints per tick [rad].
        bound_deg: the bound [deg] per transition.
        q_start: optional (dof,) the joints before the first tick [rad].

    Returns:
        A MotionCheck.

    Raises:
        ValueError: when bound_deg is not positive, when q_poses is not (n_ticks, dof), when q_start has the wrong length, or when fewer
            than two commands remain.
    """
    if not float(bound_deg) > 0.0:
        raise ValueError(f"bound_deg must be positive, not {bound_deg!r}")
    q = np.asarray(q_poses, dtype=float)
    if q.ndim != 2:
        raise ValueError(f"q_poses must be (n_ticks, dof), not shape {q.shape}")
    if q_start is not None:
        s = np.asarray(q_start, dtype=float).reshape(-1)
        if s.shape[0] != q.shape[1]:
            raise ValueError(f"q_start has {s.shape[0]} joints, the plan has {q.shape[1]}")
        q = np.vstack([s[None, :], q])
    if q.shape[0] < 2:
        raise ValueError("a motion check needs at least two commands: a tick and the next one, or the start and the first tick")
    step = np.abs(np.diff(q, axis=0)).max(axis=1)  # the 7-joint maximum of each transition [rad]
    bound_rad = np.radians(float(bound_deg))  # compared in radians, so an input of exactly 21.0 deg passes exactly
    bad = np.flatnonzero(step > bound_rad)
    return MotionCheck(ok=bool(bad.size == 0), worst_deg=float(np.degrees(step.max())),
                       first_bad_tick=(int(bad[0]) if bad.size else None), bound_deg=float(bound_deg), transitions=int(step.size))


def _rejection(attempt, reason, index, tick, value, unit, limit):
    """One refused check of one draw, as the record keeps it (design 4; the code lead's request, 2026-11-14): the criterion, where it first
    failed (index: the physics step for the gap, the transition for the motion, the tick for the IK residual), the tick it belongs to, the
    value there, its unit and its limit. The IK residual's value and limit are dicts of the mm and rad parts."""
    def plain(x):
        if isinstance(x, dict):
            return {k: float(v) for k, v in x.items()}
        return None if x is None else float(x)
    return {"attempt": int(attempt), "reason": str(reason), "index": int(index), "tick": int(tick), "value": plain(value),
            "unit": str(unit), "limit": plain(limit)}


def describe_rejection(record):
    """The words for one refused check, with its value and its limit (the zero-noise refusal names the failing check this way)."""
    v, lim = record["value"], record["limit"]
    if record["reason"] == "ik_residual":
        return f"an IK residual of {v['mm']:.3g} mm or {v['rad']:.3g} rad, above {lim['mm']:g} mm or {lim['rad']:g} rad"
    if record["reason"] == "motion":
        return f"a command change of {v:.3g} deg per tick, above {lim:g} deg"
    return f"a gap of {v:.3g} mm, below {lim:g} mm"


def search_stem(seed, arm, n_ticks, sigma_m, tau_s, clip_m, dt_s, plan_fn, gap_fn, max_attempts=MAX_ATTEMPTS,
                bound_deg=MOTION_BOUND_DEG, ik_limit_mm=None, ik_limit_rad=None):
    """Draws stems for one arm until one passes all three checks, in one loop: the IK residual at every tick (criterion ii), the command
    motion (criterion i), then the gaps at every physics step. A draw that fails the IK or the motion check is not gap-checked. Every
    failed check of a draw is recorded in rejected, so one draw can be recorded twice.

    Args:
        seed, arm, n_ticks, sigma_m, tau_s, clip_m, dt_s: as draw_stem takes them. tau_s is the runner's DART_TAU_S (0.5 s for the stems).
        plan_fn: (offsets) -> (q_ticks, residual_mm, residual_rad). q_ticks is the arm's joints per tick for these raw offsets; the two
            residual arrays give each tick's miss against its goal, in mm and rad (arm_ik.offset_plan's diagnostics).
        gap_fn: as check_stem takes it.
        max_attempts: how many draws to try.
        bound_deg: the criterion (i) bound [deg] per transition (check_stem_motion).
        ik_limit_mm, ik_limit_rad: the criterion (ii) limits; None takes IK_RESIDUAL_MM and IK_RESIDUAL_RAD.

    Returns:
        A StemResult. rejected lists one record per failed check, {attempt, reason, index, tick, value, unit, limit} (see _rejection), with reason "ik_residual", "motion" or "gap".

    Raises:
        DartInfeasible: when no draw in max_attempts passes all three checks. The message counts, per check, the draws it rejected.
    """
    limit_mm = IK_RESIDUAL_MM if ik_limit_mm is None else float(ik_limit_mm)
    limit_rad = IK_RESIDUAL_RAD if ik_limit_rad is None else float(ik_limit_rad)
    zero_noise = float(sigma_m) == 0.0
    if zero_noise:
        # a zero-noise draw is the zero stem every time (draw_stem), so one attempt is the whole search; a second attempt would repeat it
        max_attempts = 1
    if int(max_attempts) < 1:
        raise ValueError(f"max_attempts must be at least 1, not {max_attempts!r}")
    rejected = []
    for attempt in range(int(max_attempts)):
        offsets = draw_stem(seed, arm, attempt, n_ticks, sigma_m, tau_s, clip_m, dt_s)
        q_ticks, res_mm, res_rad = plan_fn(offsets)
        q_ticks = np.asarray(q_ticks, dtype=float)
        res_mm = np.asarray(res_mm, dtype=float)
        res_rad = np.asarray(res_rad, dtype=float)
        if res_mm.shape != (int(n_ticks),) or res_rad.shape != (int(n_ticks),):
            raise ValueError(f"plan_fn must give one residual per tick ({int(n_ticks)}), not shapes {res_mm.shape} and {res_rad.shape}")
        failed = False
        miss = np.flatnonzero((res_mm > limit_mm) | (res_rad > limit_rad))
        if miss.size:
            rejected.append(_rejection(attempt, "ik_residual", int(miss[0]), int(miss[0]),
                                       {"mm": float(res_mm.max()), "rad": float(res_rad.max())}, "mm, rad",
                                       {"mm": limit_mm, "rad": limit_rad}))
            failed = True
        motion = check_stem_motion(q_ticks, bound_deg)
        if not motion.ok:
            rejected.append(_rejection(attempt, "motion", motion.first_bad_tick, motion.first_bad_tick + 1, motion.worst_deg,
                                       "deg per tick", float(bound_deg)))
            failed = True
        if failed:
            continue
        q_steps = steps_from_ticks(q_ticks)
        check = check_stem(q_steps, gap_fn)
        if check.ok:
            return StemResult(attempt=attempt, offsets=offsets, q_ticks=q_ticks, q_steps=q_steps, check=check, rejected=rejected,
                              ik_residual=ik_residual_record(res_mm, res_rad), motion=motion)
        rejected.append(_rejection(attempt, "gap", check.first_bad_step, check.first_bad_step // STEPS_PER_TICK,
                                   check.first_bad_gap_mm, "mm", THRESHOLD_MM))
    reasons = [record["reason"] for record in rejected]
    if zero_noise:
        # the clean plan itself failed: the first failing check is named, with its value, and no DART draw is to blame
        first = rejected[0]
        raise DartInfeasible(f"clean_plan_{first['reason']}: arm {arm}, seed {seed}: the zero-noise plan has "
                             f"{describe_rejection(first)} (first at index {first['index']})", reason=f"clean_plan_{first['reason']}")
    raise DartInfeasible(f"dart_infeasible: arm {arm}, seed {seed}: none of {int(max_attempts)} stems passed; the IK residual rejected "
                         f"{reasons.count('ik_residual')} draws (above {limit_mm} mm or {limit_rad} rad), the command motion "
                         f"{reasons.count('motion')} (above {float(bound_deg)} deg per tick) and the gap "
                         f"{reasons.count('gap')} (below {THRESHOLD_MM:g} mm)")


def planned_knife_pose(gripper_base_pose, T_orth):
    """The knife's planned world pose with no simulator: Gripper_Base's world pose times the orthonormal mount (review K0).

    Args:
        gripper_base_pose: the 4x4 world pose of the right Gripper_Base_v1_1 link.
        T_orth: the 4x4 mount from knife_mount.load_knife_mount(...)["T"].

    Returns:
        The 4x4 knife pose.
    """
    return np.asarray(gripper_base_pose, dtype=float) @ np.asarray(T_orth, dtype=float)


def gap_summary(gaps_mm, steps_per_tick=STEPS_PER_TICK):
    """The smallest gap of a run of physics steps: its value [mm], its step, its tick and the number of steps."""
    g = np.asarray(gaps_mm, dtype=float)
    k = int(np.argmin(g))
    return {"min_mm": float(g[k]), "min_step": k, "min_tick": k // steps_per_tick, "steps": int(g.size)}


def planned_actual_record(planned_mm, actual_mm, steps_per_tick=STEPS_PER_TICK):
    """The planned and the actual gap per physics step: each one's smallest value and tick, and the step where they differ most.

    Raises:
        ValueError: when the two runs have different lengths.
    """
    p = np.asarray(planned_mm, dtype=float)
    a = np.asarray(actual_mm, dtype=float)
    if p.shape != a.shape:
        raise ValueError(f"planned and actual gaps differ in shape: {p.shape} and {a.shape}")
    d = np.abs(p - a)
    kd = int(np.argmax(d))
    return {"planned": gap_summary(p, steps_per_tick), "actual": gap_summary(a, steps_per_tick),
            "largest_difference_mm": float(d[kd]), "largest_difference_step": kd, "largest_difference_tick": kd // steps_per_tick}


def command_motion_record(q_ticks, q_clean_ticks):
    """Record only (review item g): the largest joint change from one tick to the next, and the largest difference from the clean plan.

    Args:
        q_ticks, q_clean_ticks: (n_ticks, dof) joint commands [rad], the stem's and the clean plan's.

    Returns:
        Degrees and ticks: max_tick_change_deg (the change lands on max_tick_change_tick), max_diff_from_clean_deg (at max_diff_tick).

    Raises:
        ValueError: when the two plans have different shapes.
    """
    q = np.degrees(np.asarray(q_ticks, dtype=float))
    c = np.degrees(np.asarray(q_clean_ticks, dtype=float))
    if q.shape != c.shape:
        raise ValueError(f"the plans differ in shape: {q.shape} and {c.shape}")
    change = np.abs(np.diff(q, axis=0)).max(axis=1) if len(q) > 1 else np.zeros(1)
    diff = np.abs(q - c).max(axis=1)
    kc = int(np.argmax(change))
    kd = int(np.argmax(diff))
    return {"max_tick_change_deg": float(change[kc]), "max_tick_change_tick": (kc + 1 if len(q) > 1 else 0),
            "max_diff_from_clean_deg": float(diff[kd]), "max_diff_tick": kd}


def ik_residual_record(residual_mm, residual_rad):
    """The largest IK residual of a stem's plan in mm and in rad, each with its tick (review C10c; recorded in the json)."""
    rm = np.asarray(residual_mm, dtype=float)
    rr = np.asarray(residual_rad, dtype=float)
    km = int(np.argmax(rm))
    kr = int(np.argmax(rr))
    return {"max_mm": float(rm[km]), "max_mm_tick": km, "max_rad": float(rr[kr]), "max_rad_tick": kr}
