# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The episode's right-arm poses, solved for the knife's motion, with the slice thickness interpolated between the layout's outer slices
(coder 2, 2026-11-14; C4d, the code lead's rule for a continuous slice, and design 5.0). Pure: elrobot_kin, arm_ik, tofu_layout and scipy's
rotations; no simulator.

The knife follows the tofu's yaw and its normal shift dv, and not the blade-axis shift du. Research 1's corner definition (tofu_wrist_mounts.py,
tofu_fdown_check.py) moves the tofu by du along the blade under a knife that stays put: du is the sliding that the bolster and the end margin
measure, so a knife that followed du would cancel it. With Rz the yaw about z and c0 the nominal tofu centre:

  box centre     c = c0 + Rz [du, dv, 0]                         (the tofu, with its yaw, moves by both shifts)
  knife edge     p = c0 + Rz (p_nom - c0 + [0, dv, 0])           (the knife turns with the tofu about c0 and moves dv along its rotated normal)
  hand           R = Rz R_nom                                    (the same yaw; z is unchanged)

The slice thickness t is continuous. Its nominal poses come from the two outer slices only, t_lo and t_hi (tofu_layout.interpolation_slices:
the smallest and largest slices with all five poses in the layout's slice band), with beta = (t - t_lo) / (t_hi - t_lo):

  q_ref  = (1 - beta) q_lo + beta q_hi    the joints the null space is pulled toward, per step
  p_nom  = (1 - beta) p_lo + beta p_hi    the knife edge midpoint of each end's nominal hand, world coordinates
  R_nom  = R_lo                           the low end's hand direction; the two ends must agree within SLICE_FRAME_TOL_DEG, else the layout is refused

The middle slices (26 mm) are not interpolated through: their nominal joints lie on another null-space branch (the code lead's oracle, 2026-11-14),
so a path through them dips the joint margin in a V shape. layout_family_check records how far each one is from the outer interpolation.

The five right-arm poses (h60, h30, h0, h30_up, h60_up) are solved with arm_ik.solve from q_ref. A pose the arm cannot reach within POS_TOL_MM
(and the solver's rotation tolerance), or that leaves its joint limits, makes the episode refused: PoseSolveError.
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

import arm_ik as ik
import dart_stream as ds
import elrobot_kin as K
import tofu_layout

POS_TOL_MM = 0.1  # the solved knife edge must lie within this of its goal
ROT_TOL_RAD = ik.ROT_TOL_RAD  # the solver's own rotation tolerance
STEPS = tofu_layout.POSE_STEPS  # the layout's right poses the episode uses: h60, h30, h0, h30_up, h60_up
SLICE_FRAME_TOL_DEG = 0.01  # the two ends' hand directions must agree within this (the code lead's rule, 2026-11-14)


class PoseSolveError(RuntimeError):
    """A layout pose cannot be reached for the episode's tofu motion, or the slice lies outside the interpolation ends: the episode is not made."""


def rot_z(yaw_deg):
    """The rotation about z by yaw_deg [deg], 3x3."""
    th = math.radians(float(yaw_deg))
    return np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])


def box_centre(centre0_m, yaw_deg, du_mm, dv_mm):
    """The tofu's centre after the episode's draws: the nominal centre moved by du and dv in the yaw-turned frame [m], (3,)."""
    c0 = np.asarray(centre0_m, dtype=float).reshape(3)
    return c0 + rot_z(yaw_deg) @ np.array([float(du_mm) * 1e-3, float(dv_mm) * 1e-3, 0.0])


def knife_motion(centre0_m, yaw_deg, dv_mm):
    """The knife's rigid motion for the episode: p' = Rz p + t maps the nominal edge midpoint to its goal. The knife takes the yaw about the
    nominal tofu centre and moves dv along the rotated normal; it does not take du (see the module docstring).

    Returns:
        (Rz, t): the 3x3 rotation about z and the 3-vector translation [m].
    """
    c0 = np.asarray(centre0_m, dtype=float).reshape(3)
    Rz = rot_z(yaw_deg)
    return Rz, c0 - Rz @ c0 + Rz @ np.array([0.0, float(dv_mm) * 1e-3, 0.0])


def _knife_point_and_hand(robot, q, T_knife):
    """The knife edge midpoint (world, m) and the hand's rotation (3x3) of one nominal joint vector of the right arm."""
    p_base, R = ik.hand_pose(robot, np.asarray(q, dtype=float).reshape(7), "right", T_knife)
    return np.asarray(p_base, dtype=float) + ik.BASE_WORLD_M["right"], np.asarray(R, dtype=float)


def _nominal_steps(robot, nominal_q, T_knife):
    """One slice's five nominal steps as (q_ref, p_world, R). Raises PoseSolveError when a step is missing."""
    missing = [s for s in STEPS if s not in nominal_q]
    if missing:
        raise PoseSolveError(f"the nominal poses lack {missing}")
    out = {}
    for s in STEPS:
        q = np.asarray(nominal_q[s], dtype=float).reshape(7)
        p, R = _knife_point_and_hand(robot, q, T_knife)
        out[s] = (q, p, R)
    return out


def _solve_steps(robot, steps, T_knife, centre0_m, yaw_deg, dv_mm, *, pos_tol_mm, rot_tol_rad, extra=None):
    """Solves the five steps: each step's knife goal is the knife motion applied to its p, its hand goal is Rz R, and the solve starts at
    its q_ref (the null space is pulled toward it).

    Args:
        steps: {step: (q_ref (7,), p_world (3,), R (3, 3))}.
        extra: optional {step: dict}, added to each step's record (the slice, the ends and the weight).

    Returns:
        (poses, record): poses maps each step to its solved joints (7,) [rad]; record maps each step to residual_mm, residual_rad and
        margin_rad (the smallest distance of any joint to its limit, the layout's joint_limit_margin_rad), plus the extra fields.

    Raises:
        PoseSolveError: a pose misses its goal or leaves the joint limits.
    """
    Rz, t = knife_motion(centre0_m, yaw_deg, dv_mm)
    limits = robot.limits(K.ARM)
    lo, hi = limits[:, 0], limits[:, 1]
    poses, record, failed = {}, {}, []
    for step in STEPS:
        q_ref, p_nom, R_nom = steps[step]
        q, res_mm, res_rad, _ = ik.solve(robot, q_ref, Rz @ p_nom + t, Rz @ R_nom, "right", T_knife)
        q = np.asarray(q, dtype=float)
        margin = float(min(np.min(q - lo), np.min(hi - q)))
        record[step] = {"residual_mm": float(res_mm), "residual_rad": float(res_rad), "margin_rad": margin}
        if extra is not None:
            record[step].update(extra[step])
        if not (res_mm <= pos_tol_mm and res_rad <= rot_tol_rad and margin >= 0.0):
            failed.append(step)
        poses[step] = q
    if failed:
        raise PoseSolveError(f"the poses {failed} do not solve for this knife motion (yaw {yaw_deg} deg, dv {dv_mm} mm): "
                             + "; ".join(f"{s} {record[s]}" for s in failed))
    return poses, record


def solve_right_poses(robot, nominal_q, T_knife, centre0_m, yaw_deg, dv_mm, *, pos_tol_mm=POS_TOL_MM, rot_tol_rad=ROT_TOL_RAD):
    """The five right-arm poses of one layout slice, from that slice's own nominal joints (no interpolation), solved for the knife's motion.

    Args:
        robot: an elrobot_kin.Robot.
        nominal_q: a dict from the layout's step names (STEPS) to the nominal joints (7,) [rad] of one slice.
        T_knife: the knife's orthonormal mount from Gripper_Base (knife_mount.load_knife_mount(...)["T"]).
        centre0_m: the nominal tofu centre (layout tofu.centre_world_m) [m].
        yaw_deg, dv_mm: the yaw and the place_normal_mm of the episode. The blade-axis shift du is not an input: the knife does not follow it.
        pos_tol_mm, rot_tol_rad: the solve's accepted errors.

    Returns:
        (poses, record): as _solve_steps returns them.

    Raises:
        PoseSolveError: a step is missing from nominal_q, or a pose misses its goal or leaves the joint limits.
    """
    steps = _nominal_steps(robot, nominal_q, T_knife)
    return _solve_steps(robot, steps, T_knife, centre0_m, yaw_deg, dv_mm, pos_tol_mm=pos_tol_mm, rot_tol_rad=rot_tol_rad)


def frame_check(robot, by_slice, T_knife, ends):
    """The two ends' hand directions must agree within SLICE_FRAME_TOL_DEG at every step: the interpolated hand takes the low end's direction.

    Args:
        by_slice: tofu_layout.right_poses_by_slice(layout).
        ends: (t_lo, t_hi), from tofu_layout.interpolation_slices.

    Returns:
        float: the largest angle between the two ends' hands at any step [deg].

    Raises:
        tofu_layout.LayoutError: when that angle is above SLICE_FRAME_TOL_DEG.
    """
    lo_t, hi_t = float(ends[0]), float(ends[1])
    worst = 0.0
    for s in STEPS:
        _, R_lo = _knife_point_and_hand(robot, by_slice[lo_t][s], T_knife)
        _, R_hi = _knife_point_and_hand(robot, by_slice[hi_t][s], T_knife)
        worst = max(worst, math.degrees(float(np.linalg.norm(Rot.from_matrix(R_lo.T @ R_hi).as_rotvec()))))
    if worst > SLICE_FRAME_TOL_DEG:
        raise tofu_layout.LayoutError(f"the hands of the slices {lo_t} and {hi_t} mm differ by {worst:.4f} deg at a step, above "
                                      f"{SLICE_FRAME_TOL_DEG} deg: the interpolation's hand direction would be wrong")
    return worst


def interpolated_steps(robot, by_slice, T_knife, ends, t_mm):
    """The five steps' nominal references at slice thickness t_mm, from the two end slices only (the module docstring's rule).

    Args:
        by_slice: tofu_layout.right_poses_by_slice(layout).
        ends: (t_lo, t_hi), from tofu_layout.interpolation_slices.
        t_mm: the episode's slice thickness [mm], continuous.

    Returns:
        (steps, beta): steps as _solve_steps takes them, and beta = (t - t_lo) / (t_hi - t_lo).

    Raises:
        PoseSolveError: when t_mm lies outside the ends.
        tofu_layout.LayoutError: when the ends' hands differ (frame_check).
    """
    t_lo, t_hi = float(ends[0]), float(ends[1])
    t = float(t_mm)
    if not t_lo <= t <= t_hi:
        raise PoseSolveError(f"the slice {t} mm lies outside the interpolation ends {t_lo} to {t_hi} mm: no pose is given there")
    frame_check(robot, by_slice, T_knife, ends)
    beta = (t - t_lo) / (t_hi - t_lo)
    low = _nominal_steps(robot, by_slice[t_lo], T_knife)
    high = _nominal_steps(robot, by_slice[t_hi], T_knife)
    steps = {}
    for s in STEPS:
        q_lo, p_lo, R_lo = low[s]
        q_hi, p_hi, _ = high[s]
        steps[s] = ((1.0 - beta) * q_lo + beta * q_hi, (1.0 - beta) * p_lo + beta * p_hi, R_lo)
    return steps, beta


def episode_geometry(robot, by_slice, T_knife, centre0_m, draws, slice_band):
    """The episode's tofu-dependent geometry from its whole draws dict: the box's centre, the five right poses at the draws' slice thickness,
    and the solve's record. This is the only entry the runner uses.

    The knife's goal takes the draws' yaw and place_normal_mm; the box's centre takes du and dv. A change of du alone moves the box and leaves
    every pose exactly as it was.

    Args:
        robot: an elrobot_kin.Robot.
        by_slice: tofu_layout.right_poses_by_slice(layout): the layout's poses by slice thickness.
        T_knife: the knife's orthonormal mount from Gripper_Base.
        centre0_m: the layout's nominal tofu centre [m].
        draws: the episode's draws (tofu_random.draw_episode): slice_mm, yaw_deg, place_axis_mm and place_normal_mm are read.
        slice_band: the layout's slice_t_mm interval, which gives the interpolation ends.

    Returns:
        (centre, poses, record): the box's centre (3,) [m], the poses, and the record; each step's record names the slice, the ends and beta.

    Raises:
        PoseSolveError, tofu_layout.LayoutError: as interpolated_steps and _solve_steps raise them.
    """
    ends = tofu_layout.interpolation_slices(by_slice, slice_band)
    steps, beta = interpolated_steps(robot, by_slice, T_knife, ends, draws["slice_mm"])
    extra = {s: {"slice_mm": float(draws["slice_mm"]), "ends_mm": [ends[0], ends[1]], "beta": float(beta)} for s in STEPS}
    poses, record = _solve_steps(robot, steps, T_knife, centre0_m, draws["yaw_deg"], draws["place_normal_mm"],
                                 pos_tol_mm=POS_TOL_MM, rot_tol_rad=ROT_TOL_RAD, extra=extra)
    centre = box_centre(centre0_m, draws["yaw_deg"], draws["place_axis_mm"], draws["place_normal_mm"])
    return centre, poses, record


def layout_family_check(by_slice, ends):
    """For each complete slice strictly between the ends (not used by the episode): the largest joint difference in degrees between its
    nominal joints and the linear interpolation of the two ends' nominal joints at its own beta, per step. A record only, with no threshold:
    the middle slices sit on other null-space branches, and the episode does not interpolate through them.

    Returns:
        {str(slice_mm): {"beta": float, "max_joint_diff_deg_by_step": {step: float}}}, in ascending order of slice.
    """
    t_lo, t_hi = float(ends[0]), float(ends[1])
    out = {}
    for t in sorted(s for s in by_slice if t_lo < s < t_hi):
        if not all(s in by_slice[t] for s in STEPS):
            continue
        beta = (t - t_lo) / (t_hi - t_lo)
        per_step = {}
        for s in STEPS:
            q_mid = np.asarray(by_slice[t][s], dtype=float).reshape(7)
            q_low = np.asarray(by_slice[t_lo][s], dtype=float).reshape(7)
            q_high = np.asarray(by_slice[t_hi][s], dtype=float).reshape(7)
            per_step[s] = float(np.degrees(np.max(np.abs(q_mid - ((1.0 - beta) * q_low + beta * q_high)))))
        out[str(t)] = {"beta": float(beta), "max_joint_diff_deg_by_step": per_step}
    return out


def knife_edge_xy(robot, q, T_knife, half_length_m=0.05):
    """The knife's edge line on the board, as two world points (xy) on either side of the edge midpoint, for the blade check.

    The edge runs along the knife's x axis at the midpoint (arm_ik's hand), so the two points are the midpoint plus or minus half_length_m
    along the knife's x in the world.
    """
    p_base, R = ik.hand_pose(robot, np.asarray(q, dtype=float).reshape(7), "right", T_knife)
    mid = np.asarray(p_base, dtype=float) + ik.BASE_WORLD_M["right"]
    axis = np.asarray(R, dtype=float)[:, 0]
    return (mid - half_length_m * axis)[:2], (mid + half_length_m * axis)[:2]


def vertical_leg(robot, q_start, q_end, T_knife, n):
    """A right-arm leg with the knife's edge midpoint on the straight line from q_start's edge midpoint to q_end's (vertical when their x and y
    agree, as the layout's h30 and h0 do to 0.03 mm), and the hand's direction turned from q_start's to q_end's by the same fraction (slerp)
    as the position. Tick k = 1..n targets the fraction k/n. Its joints are solved by arm_ik.solve from the tick's point on the joint line from
    q_start to q_end, q_start + (k/n)(q_end - q_start), with the null space pulled to that same point. The seed is the joint line's, not the
    previous tick's: a null space pulled tick to tick drifts along the sequence (research 3's comparison: up to 0.80 deg short of the h0 family
    at the end of R3b and 7.71 deg at the start of the R4 stretch). The last tick is q_end itself: assigned, not solved, so the leg meets the
    next stretch's pose exactly. The leg replaces the joint line on the R3b and R4 stretches, whose knife path a bolster or handle can reach the
    tofu on (the coordinator's review, 2026-11-14).

    Args:
        robot: an elrobot_kin.Robot.
        q_start, q_end: the right arm's joints at the leg's two ends (7,) [rad].
        T_knife: the knife's orthonormal mount from Gripper_Base.
        n: the number of ticks (n >= 1).

    Returns:
        dict: q (n, 7) the joints per tick [rad]; res_mm, res_rad (n,) the residuals of each tick against its target (position in mm, rotation in
        rad); margin_rad (n,) the smallest distance of a tick's joints to a limit; step_deg (n,) the largest joint change into each tick, from the
        previous tick (q_start for the first) [deg]; max_step_deg, the largest of those, the last step included; dev_from_line_deg (n,) the
        largest joint difference of each tick from its point on the joint line [deg]; max_dev_from_line_deg; ok, true when every tick is within
        the solver's tolerances (dart_stream's IK_RESIDUAL_MM and IK_RESIDUAL_RAD), inside the joint limits, and every step within
        MOTION_BOUND_DEG.

    Raises:
        ValueError: when n < 1.
    """
    n = int(n)
    if n < 1:
        raise ValueError(f"the leg needs at least one tick, not {n}")
    q_start = np.asarray(q_start, dtype=float).reshape(7)
    q_end = np.asarray(q_end, dtype=float).reshape(7)
    p0_b, R0 = ik.hand_pose(robot, q_start, "right", T_knife)
    p1_b, R1 = ik.hand_pose(robot, q_end, "right", T_knife)
    p0 = np.asarray(p0_b, dtype=float) + ik.BASE_WORLD_M["right"]
    p1 = np.asarray(p1_b, dtype=float) + ik.BASE_WORLD_M["right"]
    slerp = Slerp([0.0, 1.0], Rot.from_matrix(np.stack([np.asarray(R0, dtype=float), np.asarray(R1, dtype=float)])))
    lim = robot.limits(K.ARM)
    lo, hi = lim[:, 0], lim[:, 1]
    q_all, res_mm, res_rad, margin = np.zeros((n, 7)), np.zeros(n), np.zeros(n), np.zeros(n)
    step, dev = np.zeros(n), np.zeros(n)
    q_prev = q_start
    for k in range(1, n + 1):
        f = k / n
        p_k = p0 + f * (p1 - p0)
        R_k = slerp(f).as_matrix()
        q_line = q_start + f * (q_end - q_start)  # this tick's point on the joint line: the seed, and the null space's pull
        if k == n:
            q_k = q_end.copy()  # the end pose itself: no solve, so the leg ends exactly where the caller asked
        else:
            q_k, _, _, _ = ik.solve(robot, q_line, p_k, R_k, "right", T_knife)
            q_k = np.asarray(q_k, dtype=float)
        p_fk_b, R_fk = ik.hand_pose(robot, q_k, "right", T_knife)
        p_fk = np.asarray(p_fk_b, dtype=float) + ik.BASE_WORLD_M["right"]
        j = k - 1
        q_all[j] = q_k
        res_mm[j] = float(np.linalg.norm(p_k - p_fk)) * 1e3
        res_rad[j] = float(np.linalg.norm(Rot.from_matrix(R_k @ np.asarray(R_fk, dtype=float).T).as_rotvec()))
        margin[j] = float(min(np.min(q_k - lo), np.min(hi - q_k)))
        step[j] = float(np.degrees(np.max(np.abs(q_k - q_prev))))
        dev[j] = float(np.degrees(np.max(np.abs(q_k - q_line))))
        q_prev = q_k
    ok = bool(np.all(res_mm <= ds.IK_RESIDUAL_MM) and np.all(res_rad <= ds.IK_RESIDUAL_RAD) and np.all(margin >= 0.0)
              and np.max(step) <= ds.MOTION_BOUND_DEG)
    return {"q": q_all, "res_mm": res_mm, "res_rad": res_rad, "margin_rad": margin, "step_deg": step,
            "max_step_deg": float(np.max(step)), "dev_from_line_deg": dev, "max_dev_from_line_deg": float(np.max(dev)), "ok": ok}
