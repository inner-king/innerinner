# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The planned timeline of one two-arm tofu episode (coder 2, 2026-11-14; C6, design sections 2 and 4): the left press and the right arm's
DART stems, the planned rows of every phase in PHASES order, and the planned gap of both arms. Pure: arm_ik, dart_plan, elrobot_kin,
press_checks, press_control, press_poses, plan_gap, tofu_layout and tofu_poses; no simulator. The runner (episode_tofu.py) and the CPU dry
run of the planner call these same functions, so the rows the gap is checked on are the rows the runner commands.

Timeline (10 Hz ticks; PHASES, code, name, ticks):
  S0    3  both arms hold their start poses; the left jaws closed at the layout's gear from the first tick
  P1   15  the left arm: the joint line from zero to 20 mm above the press point, DART weight 1
  P2a  10  the left arm: the contact face descends, min-jerk, to the hover; the DART weight falls to 0
  PRESS    the closed loop of press_control (P2s, P2b, P3, P4): its tick count is the controller's, so it has no fixed count. The planned
           rows of the press are the hover (P2s), the descent to the deepest bound (P2b, 10 rows) and the hold (P4)
  R1   15, R2 10  the right arm's DART stems, with the left arm held at its last press command (the planned rows: at the press pose, or at
           the deepest bound, see plan_episode)
  R3    3  the right arm stops at h30 for 3 ticks (the coordinator's decision, design 5.8: the gap and the board check are unchanged)
  R3b  13  the right arm: h30 to h0 on the vertical leg in 10 ticks (C13: the knife's edge on a straight vertical line, the hand turned by
           the same fraction), then a 3-tick hold on the last target
  R4   15  the right arm: h0 to h30_up on the vertical leg in 10 ticks, then to h60_up on a joint line in 5 ticks
  L5   15  the left arm lifts 6 cm straight up in 15 ticks (IK from its held pose); the left jaws stay closed, the right arm at h60_up
           (C6 fix: the contact face is on the top face, and opening the jaws there would drag it sideways)
"""

import time

import numpy as np
from scipy.spatial.transform import Rotation as Rot

import arm_ik as ik
import dart_plan as dp
import plan_gap
import press_checks
import press_control as pcn
import press_poses as pp
import tofu_layout
import tofu_poses as tp

ZERO = np.zeros(7)
PRESS_CODE = 12  # the closed loop's phase code in the record (L3 and L4 are gone with the cylinder grasp)
R3B_MOTION_TICKS = 10  # R3b: h30 to h0
R3B_HOLD_TICKS = 3  # the hold on the last R3b target (the PD lag; C2)
R4_FIRST_TICKS = 10  # R4's first stretch, h0 to h30_up: the vertical leg, 10 ticks (C13)
R4_SECOND_TICKS = 5  # R4's second stretch, h30_up to h60_up
R3_TICKS = 3  # R3: the right arm stops at h30 (the coordinator's decision, design 5.8); one constant, the planned rows follow it
L5_TICKS = 15  # the lift: 6 cm straight up, n of lift_rows; the left jaws stay closed through it (C6 fix)
PRESS_PLANNED_DESCENT = 10  # P2b's planned rows: from the hover to the deepest bound, in equal steps of height
PHASES = ((0, "S0", 3), (1, "P1", pcn.P1_TICKS), (2, "P2a", pcn.P2A_TICKS), (PRESS_CODE, "PRESS", None), (5, "R1", 15), (6, "R2", 10),
          (7, "R3", R3_TICKS), (8, "R3b", R3B_MOTION_TICKS + R3B_HOLD_TICKS), (9, "R4", R4_FIRST_TICKS + R4_SECOND_TICKS),
          (11, "L5", L5_TICKS))
_PRESS_INDEX = [code for code, _name, _n in PHASES].index(PRESS_CODE)
POST_PRESS_CODES = tuple(code for code, _name, _n in PHASES[_PRESS_INDEX + 1:])  # the phases after the press, in order: R1 ... L5 (no 10)
PRESS_PLANNED = (("P2s", pcn.SIDE_TICKS), ("P2b", PRESS_PLANNED_DESCENT), ("P4", pcn.GATE_TICKS))  # the planned press rows, in order
LEFT, RIGHT = "left", "right"
R3B_PATHS = ("vertical", "joint")  # the R3b and R4a legs: the vertical leg (the coordinator's decision, C13) or the joint line (the fallback)


def left_gear(lay):
    """The left jaws' closed gear from the layout (rad): the gear of the press pose, closed from the first tick (C6)."""
    return float(lay["left_press"]["gear"])


def pack(qL, gL, qR, gR):
    """The 16-entry command: [L q1..q7, L gear, R q1..q7, R gear] (the runner's pack)."""
    return np.array([*np.asarray(qL, dtype=float), float(gL), *np.asarray(qR, dtype=float), float(gR)], dtype=np.float64)


def linear(a, b, n):
    """n joint vectors from a towards b, the first at 1/n of the way and the last at b (the runner's linear)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return [a + (k + 1) / n * (b - a) for k in range(n)]


def right_legs(robot, poses, T_knife, r3b_path="vertical"):
    """The right arm's two legs of the knife's motion (C13): R3b, h30 to h0 in R3B_MOTION_TICKS ticks, and R4a, h0 to h30_up in R4_FIRST_TICKS
    ticks. "vertical" solves each leg as tofu_poses.vertical_leg (the knife's edge midpoint on a straight line, the hand's direction turned by
    the same fraction, the last tick the leg's own end pose). "joint" is the joint line of the earlier runner, the fallback.

    Args:
        robot: an elrobot_kin.Robot.
        poses: the episode's right poses (h30, h0, h30_up).
        T_knife: the knife's mount from Gripper_Base.
        r3b_path: "vertical" or "joint".

    Returns:
        dict: "r3b" and "r4a", the (n, 7) joints of each leg [rad]; "records", each leg's solve record: ok, max_step_deg,
        max_dev_from_line_deg and max_residual_mm (None for the joint line).

    Raises:
        ValueError: an unknown path.
        tofu_poses.PoseSolveError: a vertical leg that does not solve (its solve record is not ok).
    """
    if r3b_path not in R3B_PATHS:
        raise ValueError(f"the R3b path must be one of {R3B_PATHS}, not {r3b_path!r}")
    h30 = np.asarray(poses["h30"], dtype=float)
    h0 = np.asarray(poses["h0"], dtype=float)
    h30_up = np.asarray(poses["h30_up"], dtype=float)
    if r3b_path == "joint":
        return {"r3b": np.array(linear(h30, h0, R3B_MOTION_TICKS)), "r4a": np.array(linear(h0, h30_up, R4_FIRST_TICKS)),
                "records": {"r3b": None, "r4a": None}}
    legs, records = {}, {}
    for name, q0, q1, n in (("r3b", h30, h0, R3B_MOTION_TICKS), ("r4a", h0, h30_up, R4_FIRST_TICKS)):
        leg = tp.vertical_leg(robot, q0, q1, T_knife, n)
        if not leg["ok"]:
            raise tp.PoseSolveError(f"the right arm's {name} leg does not solve on the vertical path: the largest residual "
                                    f"{float(np.max(leg['res_mm'])):.4f} mm, the largest step {leg['max_step_deg']:.3f} deg, the smallest margin "
                                    f"{float(np.min(leg['margin_rad'])):.4f} rad")
        legs[name] = np.asarray(leg["q"], dtype=float)
        records[name] = {"ok": bool(leg["ok"]), "max_step_deg": float(leg["max_step_deg"]),
                         "max_dev_from_line_deg": float(leg["max_dev_from_line_deg"]), "max_residual_mm": float(np.max(leg["res_mm"]))}
    return {"r3b": legs["r3b"], "r4a": legs["r4a"], "records": records}


def left_tool(robot, q):
    """The left tool point (world, m) and rotation of the joints q, on the CPU kinematics: the hold's goal for the lift."""
    p, R = ik.hand_pose(robot, np.asarray(q, dtype=float).reshape(7), LEFT)
    return np.asarray(p, dtype=float) + ik.BASE_WORLD_M[LEFT], np.asarray(R, dtype=float)


def _dart(applied, side):
    """The (n, 2, 2) DART record of one tick: row 0 the left arm's applied offset, row 1 the right arm's (zero for the arm that does not
    move its offset in this phase)."""
    d = np.zeros((len(applied), 2, 2))
    d[:, 0 if side == LEFT else 1, :] = np.asarray(applied, dtype=float)
    return d


def timeline_rows(robot, poses, approach, stems, q_hold, gear, legs):
    """The planned rows of every phase other than the press, by code: "clean" (the labels, (n, 16)), "exec" (the commanded joints with the
    DART offsets, (n, 16)) and "dart" ((n, 2, 2): the applied offsets, row 0 the left arm, row 1 the right). S0, P1 and P2a are the left
    arm's approach; R1 to L5 are the right arm's motions with the left arm held at q_hold, closed at gear, and L5 lifts the held pose
    straight up (press_poses.lift_rows), the jaws closed.

    Args:
        robot: an elrobot_kin.Robot.
        poses: the episode's right poses (tofu_poses.episode_geometry's episode_poses: h60, h30, h0, h30_up, h60_up).
        approach: {"seg_L", "w_L", "seg_R", "w_R"}: the clean approach of the left arm (press_poses.approach_segment) and of the right arm
            (dart_plan.right_segment), with their weights.
        stems: {"left", "right"}: the decided stems (dart_stream.StemResult).
        q_hold: the left arm's held joints: the press pose on the top face, or the deepest bound (plan_episode), at runtime the last command.
        gear: the left jaws' closed gear (left_gear).
        legs: right_legs' R3b and R4a joints (C13): the vertical legs by default.
    """
    gL = float(gear)
    GC = dp.GEAR_CLOSED
    qh = np.asarray(q_hold, dtype=float).reshape(7)
    out = {}
    hold0 = pack(ZERO, gL, ZERO, GC)
    out[0] = {"clean": np.array([hold0] * 3), "exec": np.array([hold0] * 3), "dart": np.zeros((3, 2, 2))}
    applied_L = np.asarray(approach["w_L"], dtype=float)[:, None] * np.asarray(stems[LEFT].offsets, dtype=float)
    applied_R = np.asarray(approach["w_R"], dtype=float)[:, None] * np.asarray(stems[RIGHT].offsets, dtype=float)
    seg_L, seg_R = np.asarray(approach["seg_L"], dtype=float), np.asarray(approach["seg_R"], dtype=float)
    q_L, q_R = np.asarray(stems[LEFT].q_ticks, dtype=float), np.asarray(stems[RIGHT].q_ticks, dtype=float)
    for code, lo, hi in ((1, 0, 15), (2, 15, 25)):
        out[code] = {"clean": np.array([pack(q, gL, ZERO, GC) for q in seg_L[lo:hi]]),
                     "exec": np.array([pack(q, gL, ZERO, GC) for q in q_L[lo:hi]]), "dart": _dart(applied_L[lo:hi], LEFT)}
    for code, lo, hi in ((5, 0, 15), (6, 15, 25)):
        out[code] = {"clean": np.array([pack(qh, gL, q, GC) for q in seg_R[lo:hi]]),
                     "exec": np.array([pack(qh, gL, q, GC) for q in q_R[lo:hi]]), "dart": _dart(applied_R[lo:hi], RIGHT)}
    q_h60, q_h30 = np.asarray(poses["h60"], dtype=float), np.asarray(poses["h30"], dtype=float)
    q_h0 = np.asarray(poses["h0"], dtype=float)
    q_h30_up, q_h60_up = np.asarray(poses["h30_up"], dtype=float), np.asarray(poses["h60_up"], dtype=float)
    r3 = [pack(qh, gL, q_h30, GC)] * R3_TICKS
    r3b = [pack(qh, gL, q, GC) for q in legs["r3b"]] + [pack(qh, gL, q_h0, GC)] * R3B_HOLD_TICKS
    r4 = ([pack(qh, gL, q, GC) for q in legs["r4a"]]
          + [pack(qh, gL, q, GC) for q in linear(q_h30_up, q_h60_up, R4_SECOND_TICKS)])
    goal_hold, R_hold = left_tool(robot, qh)
    lift = pp.lift_rows(robot, qh, goal_hold, R_hold, press_checks.PRESS_CLEARANCE_M, n=L5_TICKS)
    l5 = [pack(q, gL, q_h60_up, GC) for q in lift]  # the jaws stay closed through the lift (C6 fix)
    for code, rows in ((7, r3), (8, r3b), (9, r4), (11, l5)):
        rows = np.asarray(rows, dtype=float)
        out[code] = {"clean": rows, "exec": rows, "dart": np.zeros((len(rows), 2, 2))}
    return out


def press_planned_rows(robot, q_hover, q_descent_bound, q_hold, gear):
    """The press's planned rows for the gap (C6): P2s holds the hover, P2b descends the bound's rows, P4 holds q_hold (the variant's pose).
    The right arm is at zero. Returns (rows (18, 16), names)."""
    gL = float(gear)
    GC = dp.GEAR_CLOSED
    hover = np.asarray(q_hover, dtype=float).reshape(7)
    rows = [pack(hover, gL, ZERO, GC)] * pcn.SIDE_TICKS
    rows += [pack(q, gL, ZERO, GC) for q in np.asarray(q_descent_bound, dtype=float)]
    rows += [pack(np.asarray(q_hold, dtype=float).reshape(7), gL, ZERO, GC)] * pcn.GATE_TICKS
    names = [name for name, n in PRESS_PLANNED for _ in range(n)]
    return np.asarray(rows, dtype=float), names


def check_order(rows_by_code, press_rows):
    """The layout's order rule as the timeline keeps it (C2, C6): the left arm's moves (S0, P1, P2a and the press) keep the right arm at its
    zero pose; the retreat passes the 30 mm lift pose h30_up at the end of its first stretch; the R3b hold keeps its last target.

    Raises:
        ValueError: the rule is broken (the runner refuses the episode with this message).
    """
    for code in (0, 1, 2):
        if not all(np.allclose(x[8:15], 0.0) for x in rows_by_code[code]["clean"]):
            raise ValueError("the right arm leaves its zero pose before the left approach ends (the layout's order rule)")
    if not all(np.allclose(x[8:15], 0.0) for x in press_rows):
        raise ValueError("the right arm leaves its zero pose during the press (the layout's order rule)")
    return True


def check_retreat(rows_by_code, q_h30_up):
    """The retreat passes the 30 mm lift pose at the end of its first stretch, and the R3b hold keeps its last target (C2)."""
    if not np.allclose(rows_by_code[9]["clean"][R4_FIRST_TICKS - 1][8:15], q_h30_up):
        raise ValueError("the retreat does not pass the 30 mm lift pose h30_up (the layout's right path note)")
    b = rows_by_code[8]["clean"]
    if not np.allclose(b[-1][8:15], b[-3][8:15]):
        raise ValueError("the R3b hold does not keep its last target")
    return True


def assemble(rows_by_code, press_rows, press_names):
    """The whole planned timeline in PHASES order: (N, 16) rows and the phase name of each row. The press's rows come from press_rows."""
    rows, names = [], []
    for code, name, n in PHASES:
        if code == PRESS_CODE:
            rows.extend(list(press_rows))
            names.extend(press_names)
            continue
        block = rows_by_code[code]["exec"]
        if len(block) != n:
            raise ValueError(f"phase {name} has {len(block)} planned rows, not {n}")
        rows.extend(list(block))
        names.extend([name] * n)
    return np.asarray(rows, dtype=float), names


def _box_motion(lay, draws, box_meas):
    """The box's rigid motion from its planned pose to its measured one (press_poses.rigid_box_motion), and the record of the difference.
    box_meas: None (the planned box: identity) or {"centre_m": (3,), "quat_xyzw": (4,)} as the simulator reads the box after its placement."""
    c0 = tofu_layout.tofu_pose(lay)["centre_m"]
    centre_plan = tp.box_centre(c0, draws["yaw_deg"], draws["place_axis_mm"], draws["place_normal_mm"])
    if box_meas is None:
        return np.eye(3), np.zeros(3), {"measured": False, "diff_mm": None, "angle_deg": None}
    quat_plan = tofu_layout.tofu_pose(lay, yaw_deg=draws["yaw_deg"])["asset_quat_xyzw"]
    R_plan = Rot.from_quat(np.asarray(quat_plan, dtype=float)).as_matrix()
    R_meas = Rot.from_quat(np.asarray(box_meas["quat_xyzw"], dtype=float)).as_matrix()
    c_meas = np.asarray(box_meas["centre_m"], dtype=float).reshape(3)
    R_rel, t_rel = pp.rigid_box_motion(centre_plan, R_plan, c_meas, R_meas)
    angle = float(np.degrees(Rot.from_matrix(R_rel).magnitude()))
    diff = float(np.linalg.norm(c_meas - centre_plan) * 1000.0)
    return R_rel, t_rel, {"measured": True, "diff_mm": diff, "angle_deg": angle, "planned_centre_m": centre_plan.tolist(),
                          "measured_centre_m": c_meas.tolist()}


def plan_episode(robot, lay, draws, poses, *, seed, sigma_m, tau_s, clip_m, dt_s, T_knife, clearance, box_meas=None, plan=None,
                 r3b_path="vertical"):
    """The planned timeline of one episode (C6; the order of the design: the draws, the right poses, the left press, the stems, the gap).

    Args:
        robot: an elrobot_kin.Robot (the CPU kinematics of the plan).
        lay: the layout's data (tofu_layout.load_layout).
        draws: the episode's draws (tofu_random.draw_episode): yaw_deg, place_axis_mm, place_normal_mm, press_d_mm, press_lateral_mm.
        poses: the right poses (tofu_poses.episode_geometry's episode_poses).
        seed, sigma_m, tau_s, clip_m, dt_s: the episode's seed and the DART draws (dart_plan.decide_arm_stem).
        T_knife: the knife mount from Gripper_Base (knife_mount).
        clearance: the exact_clearance.ExactClearance of the two arms (the union shape, design 5.20).
        box_meas: the box as the simulator reads it after its placement, or None for the planned box.
        plan: the press's stiffnesses (press_control.PressPlan), default first_episode().

    Returns:
        dict: press (the press on the measured box), press_planned (episode_press on the planned box), box (the difference record), q_prepress,
        q_descent (P2a's clean joints), q_hover, q_bound, bound_mm (the deepest bound), approach, stems, variants: {"top", "bound"} each
        with q_hold, rows (N, 16), names, gap (plan_gap.check_plan's dict), gap_seconds and order; seconds (the timings).

    Raises:
        tofu_poses.PoseSolveError: a press pose or a right pose does not solve.
        dart_stream.DartInfeasible: a stem cannot be drawn (the seed is refused).
    """
    t0 = time.perf_counter()
    plan = pcn.PressPlan.first_episode() if plan is None else plan
    gear = left_gear(lay)
    press_planned = pp.episode_press(robot, lay, draws)
    R_rel, t_rel, box = _box_motion(lay, draws, box_meas)
    press = pp.press_on_measured(robot, press_planned, R_rel, t_rel)
    q_prepress = press["q"]["prepress"]
    goal_press, R_goal = press["goal_tool"]["press"], press["R_goal"]["press"]
    t_legs = time.perf_counter()
    legs = right_legs(robot, poses, T_knife, r3b_path)  # the right arm's R3b and R4a legs (C13); a leg that does not solve refuses the seed
    seconds_legs = time.perf_counter() - t_legs
    q_descent, d_mm, d_rad = pp.descent_clean(robot, q_prepress, goal_press, R_goal)
    seg_L, w_L = pp.approach_segment(q_prepress, q_descent)
    seg_R, w_R = dp.right_segment(poses["h60"], poses["h30"])
    t_stems = time.perf_counter()
    stem_L = pp.decide_left_stem(seed, robot, clearance, T_knife, seg_L, w_L, sigma_m=sigma_m, tau_s=tau_s, clip_m=clip_m, dt_s=dt_s)
    stem_R = pp.decide_right_stem(seed, robot, clearance, T_knife, poses["h60"], poses["h30"], press["q"]["press"],
                                  sigma_m=sigma_m, tau_s=tau_s, clip_m=clip_m, dt_s=dt_s)
    seconds_stems = time.perf_counter() - t_stems
    q_hover = q_descent[-1]
    q_descent_bound = pp.p2b_rows(robot, q_hover, goal_press, R_goal, plan=plan, n=PRESS_PLANNED_DESCENT)
    q_bound = q_descent_bound[-1]
    approach = {"seg_L": seg_L, "w_L": w_L, "seg_R": seg_R, "w_R": w_R}
    stems = {LEFT: stem_L, RIGHT: stem_R}
    variants = {}
    for name, q_hold in (("top", press["q"]["press"]), ("bound", q_bound)):
        by_code = timeline_rows(robot, poses, approach, stems, q_hold, gear, legs)
        p_rows, p_names = press_planned_rows(robot, q_hover, q_descent_bound, q_hold, gear)
        rows, names = assemble(by_code, p_rows, p_names)
        check_order(by_code, p_rows)
        check_retreat(by_code, poses["h30_up"])
        t_gap = time.perf_counter()
        gap = plan_gap.check_plan(robot, clearance, T_knife, rows, names)
        variants[name] = {"q_hold": np.asarray(q_hold, dtype=float).tolist(), "rows": rows, "names": names, "gap": gap,
                          "gap_seconds": time.perf_counter() - t_gap}
    return {"press": press, "press_planned": press_planned, "box": box, "q_prepress": q_prepress, "q_descent": q_descent,
            "descent_residual_mm": [float(v) for v in d_mm], "descent_residual_rad": [float(v) for v in d_rad], "q_hover": q_hover,
            "q_bound": q_bound, "bound_mm": pp.depth_bound_mm(plan), "approach": approach, "stems": stems, "variants": variants,
            "seconds": {"plan": time.perf_counter() - t0, "stems": seconds_stems, "legs": seconds_legs},
            "legs": legs, "r3b_path": r3b_path}
