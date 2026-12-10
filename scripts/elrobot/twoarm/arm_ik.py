# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The arms' inverse kinematics on the CPU, for the DART plan (coder 2, 2026-11-14; review C10b). Pure: numpy, scipy and the copied
research-1 kinematics (elrobot_kin.py). No simulator.

Why not the simulator's IK (review): (a) the DART stems are drawn again up to 50 times with 25 ticks of IK each, which a simulator
step per iteration cannot do in time; (b) the simulator's right-arm IK is wrong while the knife's fixed joint drags the arm through a
teleport (K2 avoids the drag, this module does not read the simulator at all); (c) the damped solver stops 1 to 2.7 mm short at large
offsets, because its null-space projection is damped. This module projects the null space with the exact pseudo-inverse, which
converged in 3 to 6 iterations at the offsets tried in review (0.01 to 0.09 mm).

The hands. The right hand is the knife's edge midpoint, Gripper_Base x the orthonormal knife mount x [KNIFE_EDGE_X, 0, 0, 1], with
the rotation of Gripper_Base x mount. The left hand is Gripper_Base x T_G_TOOL_LEFT, the simulator's tool_frame. Every pose here is
in the robot frame (the base at the origin); the base translation is added to world positions only.
"""

import numpy as np
from scipy.spatial.transform import Rotation as Rot

import elrobot_kin

ARM = elrobot_kin.ARM
GRIPPER_LINK = "Gripper_Base_v1_1"
BASE_WORLD_M = {"right": np.array([0.10, 0.0, 0.0]), "left": np.array([-0.10, 0.0, 0.0])}  # knife_frame_nograv.json
KNIFE_EDGE_X = 0.050  # the runner's KNIFE_EDGE_X: the knife edge midpoint, in the knife frame [m]

# The simulator's tool_frame in the Gripper_Base_v1_1 frame (the left hand). Recorded from 904 ticks of _smoke_k2s0, _smoke_k2s10,
# _smoke_k2s10b and _smoke_k2s10c: the spread is 0.005 mm and 0.0014 deg; the two arms agree to 1e-5 mm. Source:
# review_codelead_1114/tool_frame_in_gripper_base.json, sha256 f00a52ec44483c8c491fc76bbe6d563163ec4dc8707bf2e95bc2bb564c6b3244.
T_G_TOOL_LEFT = np.array([
    [3.166e-06, 1.0, -3.228e-06, 0.001569207],
    [-4.34e-07, 3.228e-06, 1.0, 0.088529608],
    [1.0, -3.166e-06, 4.34e-07, -0.00018927],
    [0.0, 0.0, 0.0, 1.0],
])

POS_TOL_M = 1e-4  # the solve has converged when the hand is within this of the goal ...
ROT_TOL_RAD = 2e-3  # ... and its rotation within this
MAX_ITERATIONS = 200
STEP_CAP_RAD = 0.1  # per joint and iteration
DAMPING = 0.02  # the damped least squares for the task
RCOND = 1e-6  # the pseudo-inverse of the Jacobian for the null-space projection


def _tool(side, tool_T):
    if side == "right":
        if tool_T is None:
            raise ValueError("the right hand needs the orthonormal knife mount (tool_T)")
        return np.asarray(tool_T, dtype=float)
    return T_G_TOOL_LEFT if tool_T is None else np.asarray(tool_T, dtype=float)


def _check_side(side):
    if side not in BASE_WORLD_M:
        raise ValueError(f"side must be 'right' or 'left', not {side!r}")


def _joints(q7):
    q = {name: float(q7[i]) for i, name in enumerate(ARM)}
    q["rev_motor_08"] = 0.0  # the gripper does not move the hand's frame
    return q


def hand_pose(robot, q7, side, tool_T=None):
    """The hand's point and rotation in the robot frame for one arm's seven joints.

    Args:
        robot: an elrobot_kin.Robot.
        q7: the seven arm joint angles [rad].
        side: "right" (the knife's edge midpoint) or "left" (the tool frame).
        tool_T: the 4x4 transform from Gripper_Base to the hand's own frame: the orthonormal knife mount for the right hand (required),
            T_G_TOOL_LEFT by default for the left hand.

    Returns:
        (point [m], rotation 3x3), in the robot frame.
    """
    _check_side(side)
    T, _ = robot.fk(_joints(q7))
    K = T[GRIPPER_LINK] @ _tool(side, tool_T)
    if side == "right":
        return (K @ np.array([KNIFE_EDGE_X, 0.0, 0.0, 1.0]))[:3], K[:3, :3]
    return K[:3, 3].copy(), K[:3, :3]


def solve(robot, q_ref, goal_pos, goal_rot, side, tool_T=None, max_iterations=MAX_ITERATIONS, *, pos_tol_m=POS_TOL_M,
          rot_tol_rad=ROT_TOL_RAD):
    """Joint angles that put one arm's hand at a world goal, close to q_ref.

    Damped least squares for the task; the null space is pulled toward q_ref at half a step per iteration, with the exact projection
    I - pinv(J) J. Each iteration moves a joint at most STEP_CAP_RAD and keeps it within its limits. The iteration stops when the hand
    is within pos_tol_m and rot_tol_rad of the goal, or after max_iterations. A hand already inside the tolerances at the start returns
    the start joints unchanged, so a tolerance is also a dead band for the commands solved from the previous tick's joints.

    Args:
        robot: an elrobot_kin.Robot.
        q_ref: the seven joint angles the solve starts from and is pulled toward (the tick's clean joints).
        goal_pos: the goal point in the world [m].
        goal_rot: the goal rotation, 3x3, in the world.
        side: "right" or "left".
        tool_T: the hand's transform from Gripper_Base (see hand_pose).
        max_iterations: the iteration cap.
        pos_tol_m: the position tolerance [m]; POS_TOL_M by default (the press passes a finer one, see press_poses).
        rot_tol_rad: the rotation tolerance [rad]; ROT_TOL_RAD by default.

    Returns:
        (q [rad], residual_mm, residual_rad, iterations): the joints, the final position and rotation errors, and the iterations used
        (the count at which the goal was met, or max_iterations when it was not).
    """
    _check_side(side)
    goal_p = np.asarray(goal_pos, dtype=float) - BASE_WORLD_M[side]
    goal_R = np.asarray(goal_rot, dtype=float)
    q_ref = np.asarray(q_ref, dtype=float)
    limits = robot.limits(ARM)
    lo, hi = limits[:, 0], limits[:, 1]
    q = np.clip(q_ref, lo, hi)
    iterations = int(max_iterations)
    eye7, eye6 = np.eye(7), np.eye(6)
    for it in range(int(max_iterations)):
        p, R = hand_pose(robot, q, side, tool_T)
        e_p = goal_p - p
        e_r = Rot.from_matrix(goal_R @ R.T).as_rotvec()
        if np.linalg.norm(e_p) < pos_tol_m and np.linalg.norm(e_r) < rot_tol_rad:
            iterations = it
            break
        J = robot.jacobian(_joints(q), GRIPPER_LINK, p, ARM)
        e = np.concatenate([e_p, e_r])
        J_damped = J.T @ np.linalg.inv(J @ J.T + DAMPING ** 2 * eye6)
        N = eye7 - np.linalg.pinv(J, rcond=RCOND) @ J
        dq = J_damped @ e + N @ (0.5 * (q_ref - q))
        q = np.clip(q + np.clip(dq, -STEP_CAP_RAD, STEP_CAP_RAD), lo, hi)
    p, R = hand_pose(robot, q, side, tool_T)
    residual_mm = float(np.linalg.norm(goal_p - p)) * 1000.0
    residual_rad = float(np.linalg.norm(Rot.from_matrix(goal_R @ R.T).as_rotvec()))
    return q, residual_mm, residual_rad, iterations


def offset_plan(robot, side, q_clean, offsets_xy, weights, tool_T=None, max_iterations=MAX_ITERATIONS):
    """The commanded joints of one arm for a DART plan: at each tick, the hand moved from its clean pose by weight x offset in x and y.

    The offset is in the board plane, as the runner's exec_with_offset applies it: the goal is the clean hand point plus
    (weight x offset_x, weight x offset_y, 0), and the clean hand rotation. A zero shift returns the clean joints.

    Args:
        robot: an elrobot_kin.Robot.
        side: "right" or "left".
        q_clean: (n_ticks, 7) the clean joints [rad].
        offsets_xy: (n_ticks, 2) the raw knot offsets [m] (dart_stream.draw_stem).
        weights: (n_ticks,) the step weights in [0, 1] (the runner's step_offset weights).
        tool_T: the hand's transform from Gripper_Base (see hand_pose).
        max_iterations: the iteration cap per tick.

    Returns:
        (q_cmd (n_ticks, 7), diagnostics), where diagnostics holds the arrays residual_mm, residual_rad and iterations per tick.
    """
    _check_side(side)
    q_clean = np.asarray(q_clean, dtype=float)
    offsets = np.asarray(offsets_xy, dtype=float)
    weights = np.asarray(weights, dtype=float)
    n = q_clean.shape[0]
    if q_clean.shape != (n, 7) or offsets.shape != (n, 2) or weights.shape != (n,):
        raise ValueError("q_clean must be (n, 7), offsets_xy (n, 2) and weights (n,) for the same n")
    q_cmd = q_clean.copy()
    res_mm, res_rad, iters = np.zeros(n), np.zeros(n), np.zeros(n, dtype=int)
    for t in range(n):
        shift = np.array([weights[t] * offsets[t, 0], weights[t] * offsets[t, 1], 0.0])
        if not np.any(shift):
            continue
        p0, R0 = hand_pose(robot, q_clean[t], side, tool_T)
        goal = p0 + BASE_WORLD_M[side] + shift
        q, rmm, rrad, it = solve(robot, q_clean[t], goal, R0, side, tool_T, max_iterations)
        q_cmd[t], res_mm[t], res_rad[t], iters[t] = q, rmm, rrad, it
    return q_cmd, {"residual_mm": res_mm, "residual_rad": res_rad, "iterations": iters}
