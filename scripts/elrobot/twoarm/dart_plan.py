# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The two arms' DART stems, decided before an episode starts (coder 2, 2026-11-14; C4b, design section 4; C14c-1, design 5.20). Pure: numpy,
the copied kinematics (elrobot_kin), the exact clearance (exact_clearance.ExactClearance) and the CPU IK (arm_ik). No simulator.

A stem is one arm's knot-offset draws over a segment of its clean plan. dart_stream.search_stem draws stems until one passes the three checks
of design 4.3: the IK residual at every tick (criterion ii), the command motion (criterion i), and the 10 mm gap at every physics step.
decide_arm_stem wires those checks to arm_ik.offset_plan and to the gap function gap_functions builds, with the other arm held static at a
given pose.

The right arm's segment is R1 (15 ticks, zero to h60) then R2 (10 ticks, h60 to h30); the weight of R1 is 1 and of R2 1 - min_jerk((j + 1)
/ 10), the base curve (design 4.3: no weight ramp). The left arm's P1 and P2a come with the press (C5 and C6).
"""

import numpy as np

import arm_ik as ik
import arm_poses
import dart_stream as ds
import tofu_dart

GEAR_CLOSED = 2.2028  # the closed jaws' gear position [rad] (the runner's GEAR_CLOSED)
N_FIRST, N_SECOND = 15, 10  # R1 and R2 tick counts (and P1 and P2a, which C5 and C6 bring)
ZERO = np.zeros(7)


def lerp(a, b, n):
    """n joint vectors from a towards b, the first at 1/n of the way and the last at b (the runner's lerp_q)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.array([a + (b - a) * (k + 1) / n for k in range(n)])


def base_weights(n_first=N_FIRST, n_second=N_SECOND):
    """The base weight curve: 1 over the first segment, then 1 - min_jerk((j + 1) / n_second) over the second."""
    return np.array([1.0] * n_first + [1.0 - tofu_dart.min_jerk((j + 1) / n_second) for j in range(n_second)])


def right_segment(q_h60, q_h30):
    """The right arm's R1 and R2 clean joints (25, 7) [rad] and their weights (25,), from zero through h60 to h30."""
    seg = np.vstack([lerp(ZERO, q_h60, N_FIRST), lerp(q_h60, q_h30, N_SECOND)])
    return seg, base_weights()


def gap_functions(clearance, robot, side, q_static, T_knife):
    """The exact gap function search_stem's check takes, for one arm's stem, with the other arm held at q_static.

    Args:
        clearance: the exact_clearance.ExactClearance of the two arms (the union shape, design 5.20).
        robot: an elrobot_kin.Robot.
        side: "right" (the right arm moves; the left holds q_static) or "left" (the left moves; the right holds q_static).
        q_static: the static arm's 7 joints [rad].
        T_knife: the knife's orthonormal mount (knife_mount.load_knife_mount(...)["T"]), used by the right arm.

    Returns:
        gap_fn(q_steps) -> the exact gaps [mm] of the two arms at each step, inf where no pair is within dart_stream.GAP_UPPER_M.

    Raises:
        ValueError: for an unknown side.
    """
    q_static = np.asarray(q_static, dtype=float)
    if side == "right":
        static_left = arm_poses.arm_link_poses(robot, q_static, GEAR_CLOSED, ik.BASE_WORLD_M["left"])
        saved = {}  # the cache entry this function set last, by identity

        def own():
            # min_distance (and check_plan through it) replaces the cache entry, so the entry's identity says whether it is still this
            # function's. The left arm is set once here, and min_distance_right then reads that entry.
            if id(clearance) not in saved or saved[id(clearance)] is not clearance._left:  # an unset cache is None, so the key is tested too
                clearance.set_left(static_left)
                saved[id(clearance)] = clearance._left

        def gap(q_steps):
            out = np.empty(len(q_steps))
            for i, q in enumerate(q_steps):
                poses = arm_poses.arm_link_poses(robot, q, GEAR_CLOSED, ik.BASE_WORLD_M["right"])
                knife = ds.planned_knife_pose(poses["Gripper_Base_v1_1"], T_knife)
                own()
                out[i] = clearance.min_distance_right(poses, upper_m=ds.GAP_UPPER_M, knife_pose=knife)[0] * 1000.0
            return out

        return gap
    if side == "left":
        static_right = arm_poses.arm_link_poses(robot, q_static, GEAR_CLOSED, ik.BASE_WORLD_M["right"])
        knife = ds.planned_knife_pose(static_right["Gripper_Base_v1_1"], T_knife)

        def gap(q_steps):
            out = np.empty(len(q_steps))
            for i, q in enumerate(q_steps):
                poses = arm_poses.arm_link_poses(robot, q, GEAR_CLOSED, ik.BASE_WORLD_M["left"])
                out[i] = clearance.min_distance(poses, static_right, upper_m=ds.GAP_UPPER_M, knife_pose=knife)[0] * 1000.0
            return out

        return gap
    raise ValueError(f"side must be 'right' or 'left', not {side!r}")


def decide_arm_stem(seed, side, seg, weights, robot, tool_T, gap, *, sigma_m, tau_s, clip_m, dt_s,
                    max_attempts=ds.MAX_ATTEMPTS, bound_deg=ds.MOTION_BOUND_DEG, ik_limit_mm=None, ik_limit_rad=None):
    """The first accepted stem of one arm over a segment: search_stem with arm_ik.offset_plan as the plan and gap as the clearance.

    Args:
        seed: the episode's seed (the stems of an arm are SeedSequence([seed, RNG_TAG, arm, attempt])).
        side: "right" or "left".
        seg: (n_ticks, 7) the arm's clean joints per tick [rad].
        weights: (n_ticks,) the step weights of the offsets.
        robot: an elrobot_kin.Robot.
        tool_T: the hand's transform from Gripper_Base (the knife mount for the right arm; None for the left, as arm_ik takes it).
        gap: the gap function from gap_functions.
        sigma_m, tau_s, clip_m, dt_s: the draws' sigma, knot spacing, clip and tick time (design 4: 0.010, 0.5, 0.025, 0.1).
        max_attempts, bound_deg, ik_limit_mm, ik_limit_rad: as search_stem takes them (defaults: the design values).

    Returns:
        A dart_stream.StemResult.

    Raises:
        dart_stream.DartInfeasible: when no draw in max_attempts passes all three checks.
    """
    arm_idx = 1 if side == "right" else 0
    seg = np.asarray(seg, dtype=float)
    weights = np.asarray(weights, dtype=float)

    def plan_fn(offsets):
        q_cmd, diag = ik.offset_plan(robot, side, seg, offsets, weights, tool_T=tool_T)
        return q_cmd, diag["residual_mm"], diag["residual_rad"]

    return ds.search_stem(seed, arm_idx, len(seg), sigma_m, tau_s, clip_m, dt_s, plan_fn, gap,
                          max_attempts=max_attempts, bound_deg=bound_deg, ik_limit_mm=ik_limit_mm, ik_limit_rad=ik_limit_rad)


def _finite_or_none(x):
    return float(x) if np.isfinite(x) else None


def stem_record(result, side, seed, sigma_m, tau_s, clip_m, dt_s):
    """The json record of one decided stem: the attempt, every refused check as a record {attempt, reason, index, tick, value, unit, limit}
    (dart_stream._rejection), the largest per-tick change, the IK residual maxima, and the gap's record: the smallest exact gap (None when no
    step is within GAP_UPPER_M), the steps checked and the steps below the threshold."""
    return {"arm": side, "seed": int(seed), "sigma_mm": float(sigma_m) * 1000.0, "tau_s": float(tau_s), "clip_mm": float(clip_m) * 1000.0,
            "dt_s": float(dt_s), "attempt": int(result.attempt),
            "rejected": [dict(record) for record in result.rejected],
            "motion_worst_deg": float(result.motion.worst_deg), "motion_bound_deg": float(result.motion.bound_deg),
            "ik_residual": dict(result.ik_residual), "gap_min_mm": _finite_or_none(result.check.min_gap_mm),
            "gap_steps_checked": int(result.check.steps_checked), "gap_steps_below_threshold": int(result.check.steps_below_threshold)}
