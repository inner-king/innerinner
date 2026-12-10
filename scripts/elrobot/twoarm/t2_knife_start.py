# SPDX-License-Identifier: Apache-2.0
"""Two record-only G1 facts of the knife's start (episode_t2.py, the K_start moment): how far the right arm is from zero, and how far the
simulator's Gripper_Base is from the kinematic model's Gripper_Base at the same joints.

Why: the start's knife_start_minus_plan_mm (8.58 mm in the 4c7ad78 start notes) has two candidate sources: the arm sagging under gravity (large at
the front, small behind it) or a mismatch between the simulator's arm and the kinematic model (large behind). These two numbers separate them. Both
are read at the moment the knife joins the wrist (K_start), so the facts are the arm's state then, not later. They are record only: no line
judges them.

Reads: read_at_start (the simulator's joints and Gripper_Base position, at that moment, never raising: a failure is kept as its sentence). Pure: the
two functions take the values. The gripper joint is left out of the residual: the arm's own docstring (arm_poses.py 1-10, 25) says it moves the jaw
links only, so the Gripper_Base pose does not depend on it.
"""

import numpy as np

import arm_ik
import arm_poses

GRIPPER_BASE = "Gripper_Base_v1_1"  # the link the knife is mounted on (plan_gap.arm_poses_and_knife reads it too)


def read_at_start(robot, dof_of, arm_names, gripper_base_position):
    """The right arm's joint angles [rad] and the Gripper_Base position [m, kitchen], read now.

    Args:
        robot: the simulator's right arm (get_joint_positions() a torch tensor, one value per degree of freedom).
        dof_of: the joint name to its degree-of-freedom index (the draft's dR).
        arm_names: the seven arm joint names (ARM).
        gripper_base_position: the Gripper_Base position from get_position_orientation() (torch or array-like, 3 values).

    Returns:
        {"q_right": (7,) ndarray or None, "gripper_base": (3,) ndarray or None, "error": None or the first error's sentence}. A failed read
        leaves its value None and names the error; the run goes on (value_of raises the sentence when a G1 item needs the value).
    """
    try:
        q = np.array([float(robot.get_joint_positions().float()[dof_of[n]]) for n in arm_names], dtype=float)
        pos = np.array([float(v) for v in gripper_base_position], dtype=float).reshape(3)
        return {"q_right": q, "gripper_base": pos, "error": None}
    except Exception as exc:  # the run's record names the failure; it must not stop the start
        return {"q_right": None, "gripper_base": None, "error": f"{type(exc).__name__}: {exc}"}


def value_of(facts, key):
    """facts[key], or a ValueError with the read's own sentence when the read failed (the G1 item then names it in g1_errors)."""
    if facts[key] is None:
        raise ValueError(facts["error"] or f"{key} was not read")
    return facts[key]


def joint_error_deg(q_right):
    """The largest absolute joint angle of the right arm, in degrees: how far the arm is from zero (max |q - 0|).

    Args:
        q_right: the seven joint angles [rad].
    """
    q = np.asarray(q_right, dtype=float).reshape(7)
    return float(np.degrees(np.max(np.abs(q))))


def fk_residual_mm(q_right, gripper_base, kin_robot, rig):
    """Distance in mm between the simulator's Gripper_Base and the kinematic model's Gripper_Base at the same arm joints, both in the kitchen.

    The kinematic model is in the rig frame with the right arm's base at ik's BASE_WORLD_M (arm_poses.arm_link_poses, the planned poses' own
    frame); rig.point moves it to the kitchen, where the simulator's position is.

    Args:
        q_right: the seven joint angles [rad].
        gripper_base: the simulator's Gripper_Base position, kitchen [m].
        kin_robot: elrobot_kin.Robot.
        rig: the rig placed in the kitchen (t2_runtime.RigKitchen).
    """
    q7 = [float(v) for v in np.asarray(q_right, dtype=float).reshape(7)]
    pose = arm_poses.arm_link_poses(kin_robot, q7, 0.0, arm_ik.BASE_WORLD_M["right"])[GRIPPER_BASE]
    predicted = rig.point(np.asarray(pose, dtype=float)[:3, 3])
    return 1e3 * float(np.linalg.norm(np.asarray(gripper_base, dtype=float).reshape(3) - predicted))
