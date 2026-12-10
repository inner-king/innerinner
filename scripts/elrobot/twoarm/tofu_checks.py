# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure checks of the tofu episode from the simulator's readings (coder 2, 2026-11-14): the blade's alignment with the tofu's long
side, the cut point along the blade, the tofu's clearance to the bolster face, and the reasons for bolster_risk.

No Isaac, no OmniGibson. Frames are world (metres, z up) unless a knife frame is named. Quaternions are xyzw, scalar last, as the
layout and three.js use. The knife frame's x axis runs along the blade; its world direction is the blade axis (research 1's
blade_axis_world, -x in the layout). The tofu body's origin is the centre of its box, and its local x is the 96.3 mm side
(tofu_layout.asset_size_m gives the extents in that order). A runner that reads a body whose origin is elsewhere shifts it first.
"""

import math

import numpy as np

import tofu_bolster as tb

BLADE_AXIS_RANGE_MM = (-7.0, 7.0)  # the coordinator's decision (DECISIONS 255-259, 2026-11-14): symmetric; callers may pass (lo, hi)
BLADE_ALIGN_TOL_DEG = 1.0  # this episode's blade normal against the tofu's long side, as lines


def quat_matrix(q_xyzw):
    """The rotation matrix of a quaternion (xyzw, scalar last). It is normalised first; a zero quaternion is refused."""
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        raise ValueError("a zero quaternion is not a rotation")
    x, y, z, w = q / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def axis_x_world(q_xyzw):
    """The frame's x axis in the world (a unit vector)."""
    return quat_matrix(q_xyzw)[:, 0]


def long_side_xy(tofu_quat_xyzw):
    """The tofu's long side (its local x) projected on the board plane, as a unit vector (x, y).

    Raises:
        ValueError: if the local x is vertical (no long side on the board)
    """
    v = axis_x_world(tofu_quat_xyzw)[:2]
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ValueError("the tofu's local x is vertical: it has no long side on the board")
    return v / n


def blade_alignment(tofu_quat_xyzw, cut_start_xy, cut_end_xy, tol_deg=BLADE_ALIGN_TOL_DEG):
    """The angle between the blade's normal and the tofu's long side, as lines, from the simulator's tofu pose and the episode's
    cut line.

    The blade normal is perpendicular to the cut line's direction on the board; the tofu's long side is its local x. The two are
    compared as lines, so a sign flip does not count.

    Args:
        tofu_quat_xyzw (array-like, (4,)): the tofu body's world orientation (xyzw)
        cut_start_xy, cut_end_xy (array-like): the cut line's two endpoints on the board [m], world (x, y[, z])
        tol_deg (float): the largest angle that passes [deg]

    Returns:
        dict: angle_deg, tol_deg and pass (bool)
    """
    c = np.asarray(cut_end_xy, dtype=np.float64)[:2] - np.asarray(cut_start_xy, dtype=np.float64)[:2]
    n = float(np.linalg.norm(c))
    if n < 1e-12:
        raise ValueError("the cut line has no length")
    c = c / n
    normal = np.array([-c[1], c[0]])
    cos = min(1.0, abs(float(normal @ long_side_xy(tofu_quat_xyzw))))
    angle = math.degrees(math.acos(cos))
    return {"angle_deg": angle, "tol_deg": float(tol_deg), "pass": bool(angle <= tol_deg)}


def blade_axis_offset_mm(knife_pos_world, knife_quat_xyzw, tofu_centre_world, x_point_knife_m):
    """The tofu centre's offset along the blade axis from the cut point, in mm.

    The centre's knife-frame x minus x_point_knife_m (the layout's cut x, tofu_layout.cut_point_knife_x_m). Positive means the
    centre lies toward the knife's +x.

    Args:
        knife_pos_world (array-like, (3,)): the knife frame's origin, world [m]
        knife_quat_xyzw (array-like, (4,)): the knife frame's orientation, world (xyzw)
        tofu_centre_world (array-like, (3,)): the tofu's centre, world [m]
        x_point_knife_m (float): the cut point's knife-frame x [m]

    Returns:
        float: the offset [mm]
    """
    axis = axis_x_world(knife_quat_xyzw)
    rel = np.asarray(tofu_centre_world, dtype=np.float64).reshape(3) - np.asarray(knife_pos_world, dtype=np.float64).reshape(3)
    return float((rel @ axis - float(x_point_knife_m)) * 1000.0)


def tofu_corners_world(tofu_pos_world, tofu_quat_xyzw, size_m):
    """The eight corners of the tofu box, world [m]: the body's origin at its centre, and size_m the full local extents (x, y, z)."""
    half = np.asarray(size_m, dtype=np.float64).reshape(3) / 2.0
    signs = np.array([[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)])
    local = signs * half
    return np.asarray(tofu_pos_world, dtype=np.float64).reshape(3) + local @ quat_matrix(tofu_quat_xyzw).T


def bolster_clearance_mm(knife_pos_world, knife_quat_xyzw, tofu_pos_world, tofu_quat_xyzw, tofu_size_m, bolster_face_knife_x_m):
    """The tofu's clearance to the bolster face along the blade axis, in mm.

    The smallest knife-frame x of the tofu's eight corners, minus the bolster face's knife x. The bolster lies at smaller knife x, so
    the corner nearest it gives the value. Negative means the tofu has crossed the face to the bolster's side.

    Args:
        knife_pos_world, knife_quat_xyzw: the knife frame, world
        tofu_pos_world, tofu_quat_xyzw: the tofu body, world
        tofu_size_m (array-like, (3,)): the tofu's full local extents (x, y, z) [m]
        bolster_face_knife_x_m (float or None): the face's knife-frame x [m]; None is refused (the layout does not give it yet)

    Returns:
        float: the clearance [mm]

    Raises:
        ValueError: if bolster_face_knife_x_m is None
    """
    if bolster_face_knife_x_m is None:
        raise ValueError("the bolster face's knife x is not in the layout (research 1 is asked for the key)")
    knife_T = np.eye(4)
    knife_T[:3, :3] = quat_matrix(knife_quat_xyzw)
    knife_T[:3, 3] = np.asarray(knife_pos_world, dtype=np.float64).reshape(3)
    corners_k = tb.to_knife_frame(tofu_corners_world(tofu_pos_world, tofu_quat_xyzw, tofu_size_m), knife_T)
    return tb.bolster_clearance_mm(corners_k, float(bolster_face_knife_x_m))


def other_shape_touch(contact_names, blade_names):
    """True if a knife mesh in contact with the tofu is not one of the blade's meshes (the bolster or the handle touched it).

    Args:
        contact_names (iterable of str): the knife's mesh names in contact with the tofu in the step
        blade_names (iterable of str): the knife's blade meshes (from the knife asset, not written here)
    """
    blades = set(blade_names)
    return any(name not in blades for name in contact_names)


def bolster_risk_reasons(clearance_mm, contact_names, blade_names):
    """The reasons the episode is a bolster_risk (design 5.24: two only); empty when none holds.

    'bolster_clearance_negative': the tofu has crossed the bolster face.
    'other_shape_touch': a knife mesh other than the blade touched the tofu.

    The blade-axis offset is not a reason. The caller records it (the outcome's details.axis_offset_mm), so BLADE_AXIS_RANGE_MM only
    documents the decision of 2026-11-14 (±7 mm) and judges nothing.
    """
    reasons = []
    if float(clearance_mm) < 0.0:
        reasons.append("bolster_clearance_negative")
    if other_shape_touch(contact_names, blade_names):
        reasons.append("other_shape_touch")
    return reasons


def thickness_error_mm(small_fraction, L_perp_mm, slice_thickness_mm, half_gap_mm):
    """How far the cut's small piece is from the slice's thickness, in mm: |small_fraction x L_perp - (t - half_gap)| (design 3).

    The small piece is the tofu's slab of thickness t less the blade's half gap on that side. L_perp is the tofu's side across the blade
    (tofu_size_m[0], the 96.3 mm side), and t is the slice thickness the runner drew; the box's 30 mm height is not t.
    """
    return abs(float(small_fraction) * float(L_perp_mm) - (float(slice_thickness_mm) - float(half_gap_mm)))


def _quat_mul(a_xyzw, b_xyzw):
    """The product a x b of two quaternions (xyzw, scalar last)."""
    ax, ay, az, aw = (float(v) for v in a_xyzw)
    bx, by, bz, bw = (float(v) for v in b_xyzw)
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def _quat_angle_deg(a_xyzw, b_xyzw):
    """The angle [deg] of the whole rotation from orientation a to orientation b (xyzw): 2 atan2(|v|, |w|) of conj(a) x b.

    The angle of the whole turn, not one axis of it, and accurate for turns of a few 1e-5 deg (no arccos near 1).
    """
    a = np.asarray(a_xyzw, dtype=np.float64).reshape(4)
    b = np.asarray(b_xyzw, dtype=np.float64).reshape(4)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    rel = _quat_mul(np.array([-a[0], -a[1], -a[2], a[3]]), b)
    return float(np.degrees(2.0 * np.arctan2(np.linalg.norm(rel[:3]), abs(rel[3]))))


def _check_shape(positions, quats, name):
    """The shapes only: positions (n, 3) and quaternions (n, 4) for the same n >= 1. The caller checks the values it reads."""
    P = np.asarray(positions, dtype=np.float64)
    Q = np.asarray(quats, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or Q.shape != (P.shape[0], 4) or P.shape[0] < 1:
        raise ValueError(f"{name}: positions (n, 3) and quaternions (n, 4) for the same n >= 1, got {P.shape} and {Q.shape}")
    return P, Q


def _check_poses(positions, quats, name):
    P = np.asarray(positions, dtype=np.float64)
    Q = np.asarray(quats, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 3 or Q.shape != (P.shape[0], 4) or P.shape[0] < 1:
        raise ValueError(f"{name}: positions (n, 3) and quaternions (n, 4) for the same n >= 1, got {P.shape} and {Q.shape}")
    if not (np.all(np.isfinite(P)) and np.all(np.isfinite(Q))):
        raise ValueError(f"{name}: non-finite pose values")
    return P, Q


def board_displacement(positions, quats):
    """The board's largest move [mm] and turn [deg] from its first tick's pose (the outcome's board facts, design 3).

    Args:
        positions: (n, 3) the board's origin per tick [m], in the world.
        quats: (n, 4) its orientation per tick, xyzw.

    Returns:
        dict: max_move_mm (the largest distance of the origin from its first tick), max_turn_deg (the largest whole-rotation angle).
    """
    P, Q = _check_poses(positions, quats, "board_displacement")
    move = float(np.linalg.norm(P - P[0], axis=1).max()) * 1000.0
    turn = max(_quat_angle_deg(Q[0], q) for q in Q)
    return {"max_move_mm": move, "max_turn_deg": turn}


def after_gate_push(ee_pos, ee_quat, tofu_pos, tofu_quat, first_tick, last_tick):
    """The tofu's push in the left hand's frame after the gate (design 3, the press-slip rule), over ticks first_tick..last_tick.

    T_rel(t) = inv(T_ee_left(t)) @ T_tofu(t). max_push_mm is the largest distance of p_rel(t) from p_rel(first_tick), in mm; max_push_deg
    is the largest whole-rotation angle of R_rel(t) from R_rel(first_tick), in degrees. Both ends are included: the tofu is still there at
    last_tick, and the record of a tick is read at its start (so the first tick after the gate is the press's last tick's next record).

    Args:
        ee_pos, ee_quat: (n, 3) and (n, 4) xyzw, the left end-effector per tick (the record's ee_left).
        tofu_pos, tofu_quat: (n, 3) and (n, 4) xyzw, the tofu body per tick (the record's stand_in).
        first_tick, last_tick: the reference tick and the last tick, both indices into the arrays.

    Returns:
        dict: max_push_mm, max_push_deg, first_tick, last_tick, ticks (= last_tick - first_tick + 1).
    """
    Pe, Qe = _check_shape(ee_pos, ee_quat, "after_gate_push ee")
    Pt, Qt = _check_shape(tofu_pos, tofu_quat, "after_gate_push tofu")
    if Pe.shape[0] != Pt.shape[0]:
        raise ValueError("after_gate_push: the end-effector and the tofu have different tick counts")
    n = Pe.shape[0]
    first, last = int(first_tick), int(last_tick)
    if not (0 <= first <= last < n):
        raise ValueError(f"after_gate_push: need 0 <= first_tick <= last_tick < {n}, got {first} and {last}")
    # only the window is read: the runner's stand-in turns NaN once the tofu is cut (crash check 4 is NaN from tick 129 on)
    window = slice(first, last + 1)
    if not all(np.all(np.isfinite(x)) for x in (Pe[window], Qe[window], Pt[window], Qt[window])):
        raise ValueError(f"after_gate_push: non-finite pose values inside ticks {first}..{last}; values outside the window are not read")
    p_rel, q_rel = [], []
    for t in range(first, last + 1):
        R_ee = quat_matrix(Qe[t])
        p_rel.append(R_ee.T @ (Pt[t] - Pe[t]))
        q_rel.append(_quat_mul(np.array([-Qe[t][0], -Qe[t][1], -Qe[t][2], Qe[t][3]]), Qt[t] / np.linalg.norm(Qt[t])))
    p_rel = np.array(p_rel)
    push_mm = float(np.linalg.norm(p_rel - p_rel[0], axis=1).max()) * 1000.0
    turn_deg = max(_quat_angle_deg(q_rel[0], q) for q in q_rel)
    return {"max_push_mm": push_mm, "max_push_deg": turn_deg, "first_tick": first, "last_tick": last, "ticks": last - first + 1}


def torque_at_cap_runs(torque_demand_steps, stage_of_step, first_step=0, cap_Nm=2.94, eps=1e-6):
    """The longest run of physics steps in which one joint's torque demand stays at the cap (design 3, torque_at_cap).

    A run is not cut at a stage border (design 5.26): it counts across stages, and the stages of its first and last steps are recorded.
    The demand is at the cap when |demand| >= cap_Nm - eps. Ties go to the run that starts first.

    Args:
        torque_demand_steps: (S, 14) the joints' torque demand per physics step [N m]. Columns 0-6 are the left arm's joints 1 to 7,
            columns 7-13 the right arm's.
        stage_of_step: S stage names, one per physics step.
        first_step: the physics step number of row 0.
        cap_Nm, eps: the cap and the tolerance below it (design 3: 2.94 N m and 1e-6).

    Returns:
        dict: max_run_steps (0 when no joint is at the cap), arm ('left' or 'right'), joint (the joint's number within its arm, 1 to 7),
        start_stage, end_stage (the stages of the run's first and last steps), first_step (the run's first physics step number),
        total_steps_at_cap (the physics steps in which at least one joint is at the cap), cap_Nm.

    Raises:
        ValueError: if the demands are not (S, 14) finite values, or the stage list is not one name per step.
    """
    D = np.asarray(torque_demand_steps, dtype=np.float64)
    stages = [str(s) for s in stage_of_step]
    if D.ndim != 2 or D.shape[1] != 14:
        raise ValueError(f"torque_demand_steps must be (S, 14), got {D.shape}")
    if len(stages) != D.shape[0]:
        raise ValueError(f"stage_of_step needs one name per step: {len(stages)} names for {D.shape[0]} steps")
    if not np.all(np.isfinite(D)):
        raise ValueError("torque_demand_steps has non-finite values")
    at = np.abs(D) >= float(cap_Nm) - float(eps)
    total = int(np.count_nonzero(at.any(axis=1))) if D.shape[0] else 0
    best = None  # (length, first index, last index, joint column)
    for j in range(14 if D.shape[0] else 0):
        col = at[:, j]
        i = 0
        while i < len(col):
            if not col[i]:
                i += 1
                continue
            k = i
            while k + 1 < len(col) and col[k + 1]:
                k += 1
            length = k - i + 1
            if best is None or length > best[0] or (length == best[0] and i < best[1]):
                best = (length, i, k, j)
            i = k + 1
    if best is None:
        return {"max_run_steps": 0, "arm": None, "joint": None, "start_stage": None, "end_stage": None, "first_step": None,
                "total_steps_at_cap": total, "cap_Nm": float(cap_Nm)}
    length, i0, i1, j = best
    return {"max_run_steps": length, "arm": "left" if j < 7 else "right", "joint": j % 7 + 1,
            "start_stage": stages[i0], "end_stage": stages[i1], "first_step": int(first_step) + i0, "total_steps_at_cap": total,
            "cap_Nm": float(cap_Nm)}
