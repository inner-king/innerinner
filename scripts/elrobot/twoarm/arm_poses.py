# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The world poses of one arm's links, from its joints, for the planned and the actual gaps (coder 2, 2026-11-14; review C11). Pure:
numpy and the copied research-1 forward kinematics (elrobot_kin.py).

The gripper joint rev_motor_08 drives both jaws (URDF mimic joints), so its angle moves the jaw links and nothing else. The gap needs it:
the planned gap takes the tick's gripper command, the actual gap the measured one. The right arm's gripper is always closed (GEAR_CLOSED);
the left arm's changes with the phase. The base is a translation only: each arm's frame is parallel to the world, as in
knife_frame_nograv.json (right_base_world_m [0.1, 0, 0], left_base_world_m [-0.1, 0, 0]).
"""

import numpy as np

import elrobot_kin

GEAR_JOINT = "rev_motor_08"  # the gripper joint; the two jaws follow it


def arm_link_poses(robot, q7, gear_rad, base_world_m):
    """Every link's world transform of one arm.

    Args:
        robot: an elrobot_kin.Robot, built once (it reads the URDF).
        q7: the seven arm joint angles [rad], rev_motor_01 to rev_motor_07.
        gear_rad: the gripper joint's angle [rad]; it moves the jaw links only. A value beyond the joint's limits is held at the limit:
            the simulator stops the jaws there, whatever command is sent (the code lead's review of C11, 2026-11-14), so a plan's gripper
            command of 3.04 rad against a 2.2028 rad limit gives the jaws' pose at 2.2028 rad.
        base_world_m: the arm's base position in the world [m].

    Returns:
        A dict of link name to its 4x4 world transform.

    Raises:
        ValueError: when q7 does not hold seven angles.
    """
    q7 = np.asarray(q7, dtype=float)
    if q7.shape != (7,):
        raise ValueError(f"q7 must hold the seven arm joint angles, not shape {q7.shape}")
    q = {name: float(q7[i]) for i, name in enumerate(elrobot_kin.ARM)}
    lo, hi = (float(v) for v in robot.limits([GEAR_JOINT])[0])
    q[GEAR_JOINT] = min(max(float(gear_rad), lo), hi)
    T, _ = robot.fk(q)
    base = np.eye(4)
    base[:3, 3] = np.asarray(base_world_m, dtype=float)
    return {name: base @ M for name, M in T.items()}
