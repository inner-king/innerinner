# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The two arms' planned gap over a whole episode, before it starts (coder 2, 2026-11-14; C4d-2, design section 4; C14c-1, design 5.20).

The stems' check (dart_stream.check_stem) covers only a stem's own ticks, with the other arm static. The clean plan itself can break the
10 mm gap in a phase where both arms move, and no stem can repair that. So before an episode starts, the two arms' whole planned timeline is
checked at every physics step (STEPS_PER_TICK points per tick, straight between tick commands, as dart_stream.steps_from_ticks gives them).
Each step's gap is the exact distance between the two arms' hulls (exact_clearance.ExactClearance, the union shape); there is no coarse
stage. A step below the threshold refuses the seed: the seed is not made, and the refusal is recorded with the phase, the tick, the step, the
gap, and the two bodies at the closest point (the right arm's part, the left arm's part). The same pass records the step motion: the largest
bound on how far the gap can move in one physics step (ExactClearance.relative_step_motion_mm), with its tick and phase, computed from the
link poses the gap already needed. skipped_seed_record and summarize_skips build the batch's record (the code lead's list of skipped seeds,
with every drawn value).

A plan row is the runner's 16-entry command: [left joints (7), left gear, right joints (7), right gear]. Pure: elrobot_kin, arm_poses,
exact_clearance, dart_stream and arm_ik; no simulator.
"""

import json
from pathlib import Path

import numpy as np

import arm_ik as ik
import arm_poses
import dart_stream as ds

SKIPPED_SEEDS_FILE = "skipped_seeds.json"  # the batch folder's list of the seeds it does not make (the code lead's record, C4d-3)


def two_arm_steps(plan):
    """The two arms' commands at every physics step: (STEPS_PER_TICK * N, 16) from the plan's N rows.

    Each row's joints run straight to the next row (dart_stream.steps_from_ticks); the gears hold their tick's value over its steps.

    Raises:
        ValueError: when the plan is not (N, 16) with at least one row.
    """
    P = np.asarray(plan, dtype=float)
    if P.ndim != 2 or P.shape[1] != 16 or P.shape[0] < 1:
        raise ValueError(f"the plan must be (ticks, 16) with at least one tick, not {P.shape}")
    qL = ds.steps_from_ticks(P[:, 0:7])
    qR = ds.steps_from_ticks(P[:, 8:15])
    gL = np.repeat(P[:, 7], ds.STEPS_PER_TICK)
    gR = np.repeat(P[:, 15], ds.STEPS_PER_TICK)
    return np.hstack([qL, gL[:, None], qR, gR[:, None]])


def arm_poses_and_knife(robot, row, T_knife):
    """The two arms' link poses for one 16-entry row, and the knife's planned pose on the right arm."""
    PL = arm_poses.arm_link_poses(robot, row[0:7], row[7], ik.BASE_WORLD_M["left"])
    PR = arm_poses.arm_link_poses(robot, row[8:15], row[15], ik.BASE_WORLD_M["right"])
    return PL, PR, ds.planned_knife_pose(PR["Gripper_Base_v1_1"], T_knife)


def _at(phases, s):
    """The phase, tick and step-in-tick (1 to STEPS_PER_TICK) of physics step s."""
    tick = s // ds.STEPS_PER_TICK
    return {"phase": str(phases[tick]), "tick": int(tick), "step_in_tick": int(s % ds.STEPS_PER_TICK) + 1}


def check_plan(robot, clearance, T_knife, plan, phases, threshold_mm=ds.THRESHOLD_MM, with_motion=True,
               substep_max_depth=ds.SUBSTEP_MAX_DEPTH):
    """Whether the two arms keep the exact gap at every physics step of the plan, and the largest step motion.

    Args:
        robot: an elrobot_kin.Robot.
        clearance: the exact_clearance.ExactClearance of the two arms (the union shape).
        T_knife: the knife's orthonormal mount from Gripper_Base.
        plan: (N, 16) the runner's planned commands, one row per tick, in order.
        phases: N phase names, one per tick.
        threshold_mm: the gap that must hold (design 4 and 5.20: 10 mm).
        with_motion: whether to compute the step motion (it reuses the link poses the gap needs).
        substep_max_depth: the number of halvings the proof between steps may use (dart_stream.SUBSTEP_MAX_DEPTH).

    Returns:
        dict: ok; min_gap_mm, the smallest gap over the plan (inf when no step is within dart_stream.GAP_UPPER_M); argmin, the step that gives it,
        {"phase", "tick", "step_in_tick", "gap_mm", "bodies": {"right", "left"}}, or None when that gap is inf; first_bad, the first step below
        the threshold in the same shape (None when ok); steps, the number of steps; steps_below_threshold; and step_motion, {"max_mm", "half_mm",
        "tick", "phase"}, the largest bound on the gap's change in one physics step, or None without with_motion. half_mm is half of max_mm: it is
        the change between a step and the middle of the next one if the joints move straight between the two (an assumption of this record).
        substep: the gap between the steps, proven by substep_proof (None without with_motion, and then ok is the step check alone). ok
        needs it too: a middle under dart_stream.SUBSTEP_MIN_MM, or an interval the depth limit leaves unproven, refuses the plan.

    Raises:
        ValueError: when the plan and the phase names differ in length, or the plan has no tick.
    """
    P = np.asarray(plan, dtype=float)
    if len(phases) != len(P):
        raise ValueError(f"the plan has {len(P)} ticks and {len(phases)} phase names")
    steps = two_arm_steps(P)
    n = len(steps)
    gaps = np.empty(n)
    bodies = [None] * n
    motion = np.zeros(n)
    poses = []
    for s, row in enumerate(steps):
        pose = arm_poses_and_knife(robot, row, T_knife)
        PL, PR, knife = pose
        poses.append(pose)
        d, right_part, left_part = clearance.min_distance(PL, PR, upper_m=ds.GAP_UPPER_M, knife_pose=knife)
        gaps[s] = d * 1000.0
        if right_part is not None:
            bodies[s] = {"right": str(right_part), "left": str(left_part)}
        if with_motion and s >= 1:
            motion[s] = interval_motion(clearance, poses[s - 1], pose)
    bad = np.flatnonzero(gaps < threshold_mm)
    s_min = int(np.argmin(gaps))
    argmin = None
    if np.isfinite(gaps[s_min]):
        argmin = {**_at(phases, s_min), "gap_mm": float(gaps[s_min]), "bodies": bodies[s_min]}
    first_bad = None
    if bad.size:
        s = int(bad[0])
        first_bad = {**_at(phases, s), "gap_mm": float(gaps[s]), "bodies": bodies[s]}
    step_motion = None
    if with_motion:
        s_m = 1 + int(np.argmax(motion[1:])) if n > 1 else 0
        max_mm = float(motion[s_m])
        step_motion = {"max_mm": max_mm, "half_mm": 0.5 * max_mm, "tick": _at(phases, s_m)["tick"], "phase": _at(phases, s_m)["phase"]}
    substep = substep_proof(robot, clearance, T_knife, steps, poses, gaps, motion, phases, substep_max_depth) if with_motion else None
    ok = bool(bad.size == 0) and (substep is None or substep["ok"])
    return {"ok": ok, "min_gap_mm": float(gaps[s_min]), "argmin": argmin, "first_bad": first_bad, "steps": int(n),
            "steps_below_threshold": int(bad.size), "step_motion": step_motion, "substep": substep}


#: The record's bound and its current limit (the code lead's request, 2026-11-14; design 5.27 and 5.28.2).
SUBSTEP_BOUND = "(d0 + d1 - delta) / 2: the gap at any point between two physics steps, from their exact gaps d0 and d1 and the step motion delta"
SUBSTEP_LIMIT = ("delta is the chord between the two end poses; the curved paths are longer by at most 1.6e-4 mm (research 3, 16 plans, "
                 "delta/E <= 6.2e-5), negligible within one physics step")


def interval_motion(clearance, pose_a, pose_b):
    """The step motion D (mm) between two poses (PL, PR, knife): the left arm's largest link-vertex move, plus the larger of the right
    arm's link move and the knife's (design 5.28.2). The knife is part of the pose: a knife dropped here would be left out of the bound,
    and it moves fastest in the cut. relative_step_motion_mm takes the knife only when it is given at both ends."""
    return clearance.relative_step_motion_mm(pose_a[0], pose_b[0], pose_a[1], pose_b[1], pose_a[2], pose_b[2])


def _prove_interval(robot, clearance, T_knife, phases, state, depth, start, a, b):
    """The proof for the interval between two physics steps a and b, which starts at step ``start`` (see substep_proof).

    a and b are (row, pose, gap_mm) triples: the step's 16-entry row, its (PL, PR, knife) pose and its exact gap. The bound
    (g_a + g_b - D) / 2, with D the step motion between a and b, holds at every point between them, so an interval whose bound is at least
    SUBSTEP_MIN_MM is proven. Otherwise the interval is halved at the middle row (joints and gears interpolate straight), the gap is
    measured there, and each half is proven in turn, down to the depth limit.
    """
    row_a, pose_a, gap_a = a
    row_b, pose_b, gap_b = b
    delta = interval_motion(clearance, pose_a, pose_b)
    lower = (gap_a + gap_b - delta) / 2.0
    state["deepest"] = max(state["deepest"], depth)
    if lower >= ds.SUBSTEP_MIN_MM:
        return
    if depth >= state["max_depth"]:
        state["unproven"].append({**_at(phases, start), "depth": depth, "lb_mm": float(lower), "motion_mm": float(delta)})
        return
    row_m = (row_a + row_b) / 2.0
    pose_m = arm_poses_and_knife(robot, row_m, T_knife)
    d, right_part, left_part = clearance.min_distance(pose_m[0], pose_m[1], upper_m=ds.GAP_UPPER_M, knife_pose=pose_m[2])
    gap_m = float(d) * 1000.0
    state["midpoints"] += 1
    state["deepest"] = max(state["deepest"], depth + 1)
    state["min_mm"] = gap_m if state["min_mm"] is None else min(state["min_mm"], gap_m)
    if gap_m < ds.SUBSTEP_MIN_MM:
        if state["first_bad"] is None:
            bodies = {"right": str(right_part), "left": str(left_part)} if right_part is not None else None
            state["first_bad"] = {**_at(phases, start), "depth": depth + 1, "gap_mm": gap_m, "bodies": bodies}
        return
    _prove_interval(robot, clearance, T_knife, phases, state, depth + 1, start, a, (row_m, pose_m, gap_m))
    _prove_interval(robot, clearance, T_knife, phases, state, depth + 1, start, (row_m, pose_m, gap_m), b)


def substep_proof(robot, clearance, T_knife, steps, poses, gaps, motion, phases, max_depth=ds.SUBSTEP_MAX_DEPTH):
    """The gap between physics steps, proven (design 5.27; the code lead's rule of 2026-11-14).

    The step check measures the gap at each physics step; between two steps the gap could still fall, and this proves it does not. For
    each pair (a, b) of consecutive steps the bound (g_a + g_b - D) / 2 holds on the whole interval between them, where D is the step
    motion (relative_step_motion_mm: the largest relative move of the arms and the knife over the step). A pair whose bound is at least
    SUBSTEP_MIN_MM is proven and nothing is measured. Any other pair is halved at its middle row, and the gap there is measured: a middle
    under SUBSTEP_MIN_MM refuses the plan; the halves are proven in turn, down to max_depth halvings. An interval still unproven at the
    depth limit refuses the plan too, and is listed in unproven.

    Limit: D is the straight line between the two end poses. Between them the points move along curves a little longer than that line,
    which is of the second order within one physics step (1/120 s).

    Returns:
        dict: threshold_mm, max_depth_limit, intervals_split (pairs the bound did not prove at the top), midpoints (the middles measured),
        max_depth (the deepest level examined or measured), min_mm (the smallest middle, None when none), ok (no middle under the threshold
        and nothing unproven), first_bad (the first middle under the threshold: phase, tick and step_in_tick of the interval's first step,
        depth, gap_mm, bodies; None), and unproven (each interval the depth limit left unproven).
    """
    state = {"max_depth": int(max_depth), "midpoints": 0, "deepest": 0, "min_mm": None, "first_bad": None, "unproven": []}
    intervals_split = 0
    for s in range(1, len(steps)):
        if (gaps[s - 1] + gaps[s] - motion[s]) / 2.0 >= ds.SUBSTEP_MIN_MM:
            continue
        intervals_split += 1
        _prove_interval(robot, clearance, T_knife, phases, state, 0, s - 1,
                        (steps[s - 1], poses[s - 1], float(gaps[s - 1])), (steps[s], poses[s], float(gaps[s])))
    return {"threshold_mm": float(ds.SUBSTEP_MIN_MM), "max_depth_limit": int(max_depth), "intervals_split": intervals_split,
            "bound": SUBSTEP_BOUND, "limit": SUBSTEP_LIMIT,
            "midpoints": state["midpoints"], "max_depth": state["deepest"],
            "min_mm": None if state["min_mm"] is None else float(state["min_mm"]),
            "ok": state["first_bad"] is None and not state["unproven"], "first_bad": state["first_bad"], "unproven": state["unproven"]}


def skipped_seed_record(seed, draws, reason, detail):
    """One refused seed for the batch's skipped-seed file: the seed, every value drawn for it (the draws dict), the reason kind (pose_solve,
    plan_gap, dart_infeasible, or clean_plan_ik_residual, clean_plan_motion, clean_plan_gap for a zero-noise seed), and the detail the check
    reports (for plan_gap: phase, tick, step_in_tick, gap_mm and bodies)."""
    return {"seed": int(seed), "draws": dict(draws), "reason": str(reason), "detail": dict(detail)}


def summarize_skips(records):
    """The batch summary of the refused seeds: their number and the count of each reason kind."""
    counts = {}
    for r in records:
        counts[r["reason"]] = counts.get(r["reason"], 0) + 1
    return {"n_skipped": len(records), "counts_by_reason": counts}


def record_refusal(batch_dir, seed, draws, reason, detail):
    """Writes one refused seed into the batch folder's skipped_seeds.json and returns that file's path.

    The batch folder is made when it is missing, and an existing file gets the new record appended, then is rewritten with its summary.
    No episode folder is made here: the runner refuses a seed before it makes the episode's folder, so a refused seed leaves nothing but
    its record in the batch folder.

    Args:
        batch_dir: the batch folder (the runner's OUT_DIR).
        seed: the refused seed.
        draws: every value drawn for the seed (the draws dict).
        reason: the refusal kind (see skipped_seed_record).
        detail: what the check reports.

    Returns:
        pathlib.Path: the skipped-seed file.
    """
    folder = Path(batch_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / SKIPPED_SEEDS_FILE
    records = json.loads(path.read_text(encoding="utf-8"))["skipped"] if path.exists() else []
    records.append(skipped_seed_record(seed, draws, reason, detail))
    payload = {"skipped": records, **summarize_skips(records)}
    path.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    return path
