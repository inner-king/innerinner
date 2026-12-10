# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The left arm's press pose for one tofu episode, its approach and the decided DART stems (coder 2, 2026-11-14; C5, design sections 2 and 4).
The definition is the code lead's oracle (review_codelead_1114/left_press_oracle.py), restated here and compared with it by the tests.
Pure: arm_ik, elrobot_kin, dart_plan, press_control, plan_gap, tofu_layout and tofu_poses; no simulator.

The press point. With c = c0 + Rz [du, dv, 0] the box centre (tofu_poses.box_centre) and Rz the yaw, the press point is
  pp = c + Rz (lat, -LY/2 + d, 0), at the layout's press height,
where lat is the press point's u along the blade (press_lateral_mm), d its distance from the near end (press_d_mm), and LY the 96.3 mm side
(tofu.size_m.v_along_slices). The box's near end is at v = -LY/2.

The left hand follows the tofu. Each of the layout's three left poses (press, prepress 20 mm above, high 100 mm above) is moved rigidly:
  goal point  M(p) = pp + Rz (p - pp0),   goal rotation  R -> Rz R,
where p is that pose's tool point (arm_ik's left hand: the tool frame, which is not the contact face), pp0 is the layout's nominal press point
(press_point_world_m) and Rz the yaw. arm_ik.solve starts from the layout's joints, so the null space is pulled to them. A pose the arm cannot
reach within POS_TOL_MM and ROT_TOL_RAD, or that leaves its joint limits, refuses the episode: tofu_poses.PoseSolveError ('pose_solve').

The contact face. The tool frame is not where the jaws touch: at the layout's press pose it sits about 14.9 mm above the contact face, the flat
tips of the closed jaws (the code lead's measurement, 2026-11-14). The heights of the approach are therefore read on the contact face:
patch_point(q) is the tool point plus the same offset rotated with the tool, and the offset comes from the layout (patch_offset_tool), so that
the face is at the press point at the layout's press pose. The tool goals of the descent and the press path are the press pose's tool goal
raised along the world z, which is the pressing direction because the hand points straight down.

The approach, from the start (left at zero) to the press (the clean plan): P1 is the joint line from zero to the prepress pose (15 ticks,
DART weight 1); P2a is the descent of the contact face from the prepress height to press_control's hover, 1 mm above the top face, in ten
min-jerk ticks, each solved from the last (DART weight 1 - min_jerk((j + 1) / 10)). P2b, the pressing, is closed-loop in the runner; its planned
gap uses the path from the hover down to depth_bound_mm, the controller's own bound (P2b's distance limit plus P3's largest change). The right
arm's stems are decided with the left arm held at its press pose, the one the episode stops at (C5 order: draws, right poses, left press,
stems, plan gap).
"""

import numpy as np

import arm_ik as ik
import dart_plan as dp
import elrobot_kin as K
import press_control as pcn
import tofu_layout
import tofu_poses as tp

LEFT_POSE_KEYS = (("press", "q_left_press"), ("prepress", "q_left_prepress_20mm"), ("high", "q_left_high_100mm"))  # the layout's names

# The press's own solve tolerances (the code lead's review of crash check 2, 2026-11-14). arm_ik's 0.1 mm stop is a dead band for a command
# solved from the previous tick's joints: a hand within 0.1 mm of its goal returns the joints it started from, so the tool moved in 0.1 mm
# jumps while the controller asked for 0.014 mm per tick. The force resolves to K x tolerance: at K = 7.2 N/mm, 1 µm is 0.007 N, and 0.1 mm
# would be 0.73 N, a step as large as the P3 window (0.2 to 0.5 N).
PRESS_POS_TOL_M = 1e-6
PRESS_ROT_TOL_RAD = 1e-5
# A press command is refused when its solve ends farther from its goal: 5 µm, five times the solve's position tolerance, and 1e-4 rad, ten
# times its rotation tolerance (a command the solve misses by more is not the command the controller asked for).
PRESS_CHECK_POS_MM = 0.005
PRESS_CHECK_ROT_RAD = 1e-4


def press_point(lay, centre_m, yaw_deg, press_d_mm, press_lateral_mm):
    """The press point pp (3,) [m]: c + Rz (lat, -LY/2 + d, 0), at the height of the layout's press point.

    Args:
        lay: the layout's data (tofu_layout.load_layout).
        centre_m: the box centre c (tofu_poses.box_centre) [m].
        yaw_deg: the tofu's yaw [deg].
        press_d_mm: the distance of the press point from the near end [mm].
        press_lateral_mm: the press point's u along the blade [mm].
    """
    LY = tofu_layout.asset_size_m(lay)[0]  # the 96.3 mm side, along the slices (v)
    offset = np.array([float(press_lateral_mm) * 1e-3, -0.5 * LY + float(press_d_mm) * 1e-3, 0.0])
    pp = np.asarray(centre_m, dtype=float).reshape(3) + tp.rot_z(yaw_deg) @ offset
    pp[2] = float(lay["left_press"]["press_point_world_m"][2])
    return pp


def patch_offset_tool(robot, lay):
    """The contact face's centre in the tool frame, from the layout: R_tool^T (pp0 - p_tool) at the layout's press pose [m], (3,).

    The layout's press point pp0 is where the flat jaw tips touch the top face at that pose, so the offset is read from the layout and
    no number of the design is written here. It rotates with the tool (patch_point), so it follows the yaw."""
    q = np.asarray(lay["left_press"]["q_left_press"], dtype=float).reshape(7)
    p_h, R_h = ik.hand_pose(robot, q, "left")
    p_tool = np.asarray(p_h, dtype=float) + ik.BASE_WORLD_M["left"]
    pp0 = np.asarray(lay["left_press"]["press_point_world_m"], dtype=float)
    return np.asarray(R_h, dtype=float).T @ (pp0 - p_tool)


def patch_point(robot, q, offset_tool):
    """The contact face's world point (3,) [m] for the left joints q: the tool point plus the offset, rotated with the tool."""
    p_h, R_h = ik.hand_pose(robot, np.asarray(q, dtype=float).reshape(7), "left")
    p_tool = np.asarray(p_h, dtype=float) + ik.BASE_WORLD_M["left"]
    return p_tool + np.asarray(R_h, dtype=float) @ np.asarray(offset_tool, dtype=float)


def episode_press(robot, lay, draws):
    """The left press poses of one episode: the press point, and the three layout poses moved with the tofu (the module docstring).

    Args:
        robot: an elrobot_kin.Robot.
        lay: the layout's data.
        draws: the episode's draws (tofu_random.draw_episode): yaw_deg, place_axis_mm, place_normal_mm, press_d_mm and press_lateral_mm are read.

    Returns:
        dict: pp (3,) the press point [m]; R_yaw (3, 3) the yaw's rotation; q (name -> joints (7,) [rad]), goal_tool (name -> the tool's goal
        point, world [m]) and R_goal (name -> the tool's goal rotation) for "press", "prepress" and "high"; record (name -> residual_mm,
        residual_rad, margin_rad).

    Raises:
        tofu_poses.PoseSolveError: a pose misses its goal or leaves the joint limits.
    """
    c0 = tofu_layout.tofu_pose(lay)["centre_m"]
    centre = tp.box_centre(c0, draws["yaw_deg"], draws["place_axis_mm"], draws["place_normal_mm"])
    pp = press_point(lay, centre, draws["yaw_deg"], draws["press_d_mm"], draws["press_lateral_mm"])
    pp0 = np.asarray(lay["left_press"]["press_point_world_m"], dtype=float)
    R = tp.rot_z(draws["yaw_deg"])
    lim = robot.limits(K.ARM)
    lo, hi = lim[:, 0], lim[:, 1]
    q_out, goal_p, goals, record, failed = {}, {}, {}, {}, []
    for name, key in LEFT_POSE_KEYS:
        q_nom = np.asarray(lay["left_press"][key], dtype=float).reshape(7)
        p_h, R_h = ik.hand_pose(robot, q_nom, "left")
        p_world = np.asarray(p_h, dtype=float) + ik.BASE_WORLD_M["left"]
        goal_pt = pp + R @ (p_world - pp0)
        goal_R = R @ np.asarray(R_h, dtype=float)
        q, res_mm, res_rad, _ = ik.solve(robot, q_nom, goal_pt, goal_R, "left")
        q = np.asarray(q, dtype=float)
        margin = float(min(np.min(q - lo), np.min(hi - q)))
        record[name] = {"residual_mm": float(res_mm), "residual_rad": float(res_rad), "margin_rad": margin}
        if not (res_mm <= tp.POS_TOL_MM and res_rad <= tp.ROT_TOL_RAD and margin >= 0.0):
            failed.append(name)
        q_out[name], goal_p[name], goals[name] = q, goal_pt, goal_R
    if failed:
        raise tp.PoseSolveError(f"the left poses {failed} do not solve for this press (yaw {draws['yaw_deg']} deg, du "
                                f"{draws['place_axis_mm']} mm, dv {draws['place_normal_mm']} mm): "
                                + "; ".join(f"{s} {record[s]}" for s in failed))
    return {"pp": pp, "R_yaw": R, "q": q_out, "goal_tool": goal_p, "R_goal": goals, "record": record}


def descent_clean(robot, q_prepress, goal_press, R_hand):
    """P2a's clean plan on the contact face: the tool's goal is the press pose's tool goal raised along the world z by
    press_control.descent_height_mm(j) (min-jerk, from the prepress height to the hover), so the contact face follows that profile. Each tick
    is solved from the last with the hand's rotation held, to the press's tolerances (PRESS_POS_TOL_M): the approach the runner executes is
    this solve, and the press's commands use the same one, so a 0.1 mm stop does not hold the last steps (the code lead's spec, 2026-11-14).

    Args:
        goal_press: the press pose's tool goal [m] (episode_press's goal_tool["press"]).
        R_hand: the hand's goal rotation for the descent (episode_press's R_goal["press"]).

    Returns:
        (q (P2A_TICKS, 7) [rad], residual_mm, residual_rad): the joints and the solve's residuals per tick, against the tool goals.
    """
    goal_press = np.asarray(goal_press, dtype=float).reshape(3)
    q_run = np.asarray(q_prepress, dtype=float).reshape(7)
    qs, rmm, rrad = [], [], []
    for j in range(pcn.P2A_TICKS):
        goal = goal_press + np.array([0.0, 0.0, pcn.descent_height_mm(j) * 1e-3])
        q, r_mm, r_rad, _ = ik.solve(robot, q_run, goal, R_hand, "left", pos_tol_m=PRESS_POS_TOL_M, rot_tol_rad=PRESS_ROT_TOL_RAD)
        qs.append(np.asarray(q, dtype=float))
        rmm.append(r_mm)
        rrad.append(r_rad)
        q_run = np.asarray(q, dtype=float)
    return np.array(qs), np.array(rmm), np.array(rrad)


def approach_segment(q_prepress, q_descent):
    """The left arm's clean approach over P1 and P2a: (N_FIRST + P2A_TICKS, 7) joints and the DART weights (dart_plan.base_weights).

    P1 is the joint line from zero to the prepress pose (15 ticks, weight 1); P2a is the descent (10 ticks, weight 1 - min_jerk((j + 1) / 10)).
    """
    seg = np.vstack([dp.lerp(np.zeros(7), q_prepress, dp.N_FIRST), np.asarray(q_descent, dtype=float).reshape(-1, 7)])
    return seg, dp.base_weights(dp.N_FIRST, pcn.P2A_TICKS)


def depth_bound_mm(plan=None):
    """The deepest command the press can make, in mm of the contact face relative to the top face (negative is below it).

    P2b's distance limit is h_s + 1 mm + F_lo / K_limit from the hover, so its command reaches 1 mm + F_lo / K_limit below the top face whatever
    the hover is; P3 then moves the command by at most v per tick for P3's cap of ticks. The bound is the controller's own (the code lead's rule
    for the planned gap: the deepest pose of the pressing path); it lies below the design's overpress at the top of the force band."""
    plan = pcn.PressPlan.first_episode() if plan is None else plan
    return -(pcn.P2B_EXTRA_MM + plan.f_lo_n / plan.k_limit_nmm + plan.p3_ticks * plan.v_mm_per_tick)


def p2b_rows(robot, q_hover, goal_press, R_hand, plan=None, n=10):
    """The P2b path for the planned gap, on the contact face: n joints from the hover (the last P2a joints) down to depth_bound_mm, equal steps
    in height, each solved from the last against the tool goal raised by that height along the world z (the pressing direction). The solve is
    to the press's tolerances (PRESS_POS_TOL_M), as the press's commands are: the plan's gap is the path the press follows."""
    goal_press = np.asarray(goal_press, dtype=float).reshape(3)
    bound = depth_bound_mm(plan)
    heights = np.linspace(pcn.HOVER_MIN_MM, bound, int(n) + 1)[1:]
    q_run = np.asarray(q_hover, dtype=float).reshape(7)
    out = []
    for h in heights:
        q, _, _, _ = ik.solve(robot, q_run, goal_press + np.array([0.0, 0.0, h * 1e-3]), R_hand, "left", pos_tol_m=PRESS_POS_TOL_M,
                              rot_tol_rad=PRESS_ROT_TOL_RAD)
        out.append(np.asarray(q, dtype=float))
        q_run = np.asarray(q, dtype=float)
    return np.array(out)


def decide_left_stem(seed, robot, clearance, T_knife, seg, weights, *, sigma_m, tau_s, clip_m, dt_s, q_right_static=None):
    """The left approach's decided stem (dart_plan.decide_arm_stem): the right arm is held at q_right_static (zero when None, the arm's
    zero pose during the left's approach), and the gap is the exact clearance of the two arms (design 5.20) with the knife on the right hand."""
    q_static = np.zeros(7) if q_right_static is None else np.asarray(q_right_static, dtype=float)
    gap = dp.gap_functions(clearance, robot, "left", q_static, T_knife)
    return dp.decide_arm_stem(seed, "left", seg, weights, robot, None, gap, sigma_m=sigma_m, tau_s=tau_s, clip_m=clip_m, dt_s=dt_s)


def decide_right_stem(seed, robot, clearance, T_knife, q_h60, q_h30, q_left_static, *, sigma_m, tau_s, clip_m, dt_s):
    """The right arm's R1 and R2 stem, decided with the left arm held at q_left_static (the press pose the episode stops at, the C5 order)."""
    seg, w = dp.right_segment(q_h60, q_h30)
    gap = dp.gap_functions(clearance, robot, "right", np.asarray(q_left_static, dtype=float), T_knife)
    return dp.decide_arm_stem(seed, "right", seg, w, robot, T_knife, gap, sigma_m=sigma_m, tau_s=tau_s, clip_m=clip_m, dt_s=dt_s)


def rigid_box_motion(centre_plan_m, R_plan, centre_meas_m, R_meas):
    """The box's rigid motion from its planned pose to its measured one: x -> R_rel (x - c_plan) + c_meas, with R_rel = R_meas R_plan^T (the
    box's rotations, 3x3, from the asset quaternions). The press point and the left hand's goal move with the box by this motion, so the press
    runs on the measured box and the left hand keeps following the tofu.

    Returns:
        (R_rel (3, 3), t_rel (3,)): the rotation and the translation, t_rel = c_meas - R_rel c_plan.
    """
    R_rel = np.asarray(R_meas, dtype=float) @ np.asarray(R_plan, dtype=float).T
    c_plan = np.asarray(centre_plan_m, dtype=float).reshape(3)
    c_meas = np.asarray(centre_meas_m, dtype=float).reshape(3)
    return R_rel, c_meas - R_rel @ c_plan


def moved_point(point_m, R_rel, t_rel):
    """A point moved by the box's rigid motion (rigid_box_motion)."""
    return R_rel @ np.asarray(point_m, dtype=float).reshape(3) + np.asarray(t_rel, dtype=float).reshape(3)


def solve_at_height(robot, q_from, goal_press_m, R_hand, height_mm):
    """The left joints whose contact face stands height_mm above the top face: the press pose's tool goal goal_press_m (the contact face on
    the top face) raised along the world z by height_mm, solved from q_from to the press's tolerances, as command_joints solves a press command
    (PRESS_POS_TOL_M). Returns (q (7,), residual_mm, residual_rad)."""
    goal = np.asarray(goal_press_m, dtype=float).reshape(3) + np.array([0.0, 0.0, float(height_mm) * 1e-3])
    q, r_mm, r_rad, _ = ik.solve(robot, np.asarray(q_from, dtype=float).reshape(7), goal, R_hand, "left", pos_tol_m=PRESS_POS_TOL_M,
                                 rot_tol_rad=PRESS_ROT_TOL_RAD)
    return np.asarray(q, dtype=float), float(r_mm), float(r_rad)


def lift_rows(robot, q_from, goal_from_m, R_hand, lift_m, n=10):
    """The lift: n joints from q_from, the tool goal moved straight up (along the world z) by lift_m in n equal steps, each solved from the
    last with the hand's rotation held. goal_from_m is the tool goal at q_from (the held pose's tool point, from its forward kinematics)."""
    goal0 = np.asarray(goal_from_m, dtype=float).reshape(3)
    q_run = np.asarray(q_from, dtype=float).reshape(7)
    out = []
    for k in range(1, int(n) + 1):
        goal = goal0 + np.array([0.0, 0.0, float(lift_m) * k / int(n)])
        q, _, _, _ = ik.solve(robot, q_run, goal, R_hand, "left")
        out.append(np.asarray(q, dtype=float))
        q_run = np.asarray(q, dtype=float)
    return np.array(out)


def press_on_measured(robot, press, R_rel, t_rel):
    """The press poses on the measured box (C6): the planned press (episode_press's dict) moved by the box's rigid motion. Each of the three
    goals moves with the box (its point by moved_point, its rotation by R_rel), the three poses are solved again from their planned joints,
    and the press point moves with the box. The tolerances and joint margins are episode_press's.

    Args:
        press: episode_press's dict for the planned box.
        R_rel, t_rel: the box's rigid motion from its planned pose to its measured one (rigid_box_motion).

    Returns:
        dict with the keys of episode_press (pp, R_yaw, q, goal_tool, R_goal, record), on the measured box.

    Raises:
        tofu_poses.PoseSolveError: a pose misses its goal or leaves the joint limits.
    """
    R_rel = np.asarray(R_rel, dtype=float).reshape(3, 3)
    t_rel = np.asarray(t_rel, dtype=float).reshape(3)
    lim = robot.limits(K.ARM)
    lo, hi = lim[:, 0], lim[:, 1]
    q_out, goal_p, goals, record, failed = {}, {}, {}, {}, []
    for name, _ in LEFT_POSE_KEYS:
        goal_pt = moved_point(press["goal_tool"][name], R_rel, t_rel)
        goal_R = R_rel @ np.asarray(press["R_goal"][name], dtype=float)
        q, res_mm, res_rad, _ = ik.solve(robot, press["q"][name], goal_pt, goal_R, "left")
        q = np.asarray(q, dtype=float)
        margin = float(min(np.min(q - lo), np.min(hi - q)))
        record[name] = {"residual_mm": float(res_mm), "residual_rad": float(res_rad), "margin_rad": margin}
        if not (res_mm <= tp.POS_TOL_MM and res_rad <= tp.ROT_TOL_RAD and margin >= 0.0):
            failed.append(name)
        q_out[name], goal_p[name], goals[name] = q, goal_pt, goal_R
    if failed:
        raise tp.PoseSolveError(f"the left poses {failed} do not solve on the measured box: "
                                + "; ".join(f"{s} {record[s]}" for s in failed))
    return {"pp": moved_point(press["pp"], R_rel, t_rel), "R_yaw": R_rel @ np.asarray(press["R_yaw"], dtype=float), "q": q_out,
            "goal_tool": goal_p, "R_goal": goals, "record": record}


def face_from_tool(p_tool_m, R_tool, offset_tool):
    """The contact face's world point (3,) from a measured tool point and rotation (the simulator's tool frame): p + R offset, with the
    offset of patch_offset_tool. patch_point is the same point computed from the joints on the CPU kinematics."""
    return np.asarray(p_tool_m, dtype=float).reshape(3) + np.asarray(R_tool, dtype=float).reshape(3, 3) @ np.asarray(offset_tool, dtype=float).reshape(3)


def command_joints(robot, q_from, goal_press_m, R_goal, h_mm, side_xy_mm=(0.0, 0.0)):
    """The left joints of one press command (C6): the press pose's tool goal moved by the side correction (mm, x and y) and raised by h_mm
    along the world z, solved from q_from with the hand's rotation R_goal. The contact face follows the tool rigidly, so the face of the
    solution stands at the press point raised by h_mm and moved by the side correction. The solve stops within the press's own tolerances
    (PRESS_POS_TOL_M, PRESS_ROT_TOL_RAD), not arm_ik's 0.1 mm (see the constants above).

    Returns:
        (q (7,), residual_mm, residual_rad): the solve's residuals; command_missed judges them.
    """
    sx, sy = (float(v) for v in side_xy_mm)
    goal = np.asarray(goal_press_m, dtype=float).reshape(3) + np.array([sx * 1e-3, sy * 1e-3, float(h_mm) * 1e-3])
    q, r_mm, r_rad, _ = ik.solve(robot, np.asarray(q_from, dtype=float).reshape(7), goal, np.asarray(R_goal, dtype=float).reshape(3, 3),
                                 "left", pos_tol_m=PRESS_POS_TOL_M, rot_tol_rad=PRESS_ROT_TOL_RAD)
    return np.asarray(q, dtype=float), float(r_mm), float(r_rad)


def command_missed(r_mm, r_rad):
    """Whether a press command's solve missed its goal by more than the press's check (PRESS_CHECK_POS_MM, PRESS_CHECK_ROT_RAD). A missed
    command stops the episode before its tick (press_ik_residual)."""
    return float(r_mm) > PRESS_CHECK_POS_MM or float(r_rad) > PRESS_CHECK_ROT_RAD


def observe(face_m, pp_m, h_mm, side_xy_mm, step_forces_N, contact, n_last=3):
    """One tick's press observation, in press_control.Observation's fields (C6).

    side_error_mm is the face's lateral error from the planned press point (the press point's x and y, not the corrected target), in mm.
    vertical_error_mm is the face's height above the top face minus the commanded height h_mm, in mm (read at the end of P2a). force_n is
    the mean of the tick's last n_last physics steps; force_mean_n and force_max_n are over all the tick's steps. reached says the face is
    within 1 mm of its target (the planned point with the side correction and h_mm); it is recorded only.

    Args:
        step_forces_N: the normal force of each physics step of the tick [N] (press_checks.normal_force_N).
        contact: a jaw–box contact in the tick.
    """
    face = np.asarray(face_m, dtype=float).reshape(3)
    pp = np.asarray(pp_m, dtype=float).reshape(3)
    f = np.asarray(step_forces_N, dtype=float).reshape(-1)
    if f.size < int(n_last):
        raise ValueError(f"the tick has {f.size} physics steps; the force needs the last {n_last}")
    sx, sy = (float(v) for v in side_xy_mm)
    target = pp + np.array([sx * 1e-3, sy * 1e-3, float(h_mm) * 1e-3])
    return {"reached": bool(np.linalg.norm(face - target) * 1000.0 <= 1.0),
            "side_error_mm": (float((face[0] - pp[0]) * 1000.0), float((face[1] - pp[1]) * 1000.0)),
            "force_n": float(f[-int(n_last):].mean()), "contact": bool(contact),
            "vertical_error_mm": float((face[2] - pp[2]) * 1000.0 - float(h_mm)),
            "force_mean_n": float(f.mean()), "force_max_n": float(f.max())}
