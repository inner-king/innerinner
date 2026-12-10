# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gravity feedforward and attachment filter for a runtime-attached wrist knife (coder 2, 2026-11-13).

The knife is attached to the right Gripper_Base by a fixed joint created in the running stage, so it is outside the
articulation. The articulation's PhysX generalized gravity (ArticulationView.get_generalized_gravity_forces) therefore does
not include the knife, and the knife's weight is added here:

    tau_knife(q) = -Jc(q)^T (m g),   Jc = Jv(c) = Jv_G - [R_G c_G]x Jw_G

where Jv_G and Jw_G are the linear and angular rows of the Gripper_Base Jacobian (ArticulationView.get_jacobians, world
frame) and c_G is the knife centre of mass in the Gripper_Base frame. The sign was checked against research 1's knife share
of the gravity torque (knife on minus knife off) at the zero, P1 and P2 poses, to within about 0.05 N*m; the difference
is the arm's own gravity and the centre of mass, and is accepted (about 0.2 mm at the knife edge at a stiffness of 80).

The attachment filter: the fixed joint does not switch off collisions between the knife and its own gripper, so the knife
touches Gripper_Jaw_01 with about 10-16 N at rest with no overlap. These pairs are filtered (the knife's rigid body gets
FilteredPairsAPI targets for them). Overlap depth 0 mm (convex hulls, CPU); the nearest gaps are 21 mm (Jaw_01) and 17 mm
(Jaw_02), lower bounds from the hull planes, inside PhysX's 2 cm contact distance.
"""

import numpy as np
from scipy.spatial.transform import Rotation as Rot

KNIFE_MASS_KG = 0.18
GRAVITY_WORLD = np.array([0.0, 0.0, -9.80665])
# the knife centre of mass in the Gripper_Base frame (the v4 build, knife_wrist_joint)
KNIFE_COM_GRIPPER_BASE = np.array([-0.00066, 0.07391, -0.06448])
# the attachment pairs to filter against the knife's rigid body (Gripper_Base's own links, as named in the asset)
ATTACH_FILTER_LINKS = ("Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1", "Gripper_Base_v1_1", "ST3215_8_v1_1")


def knife_gravity_term(view, arm_dof_indices, gripper_base_name="Gripper_Base_v1_1", gripper_base_quat_xyzw=None,
                       mass=KNIFE_MASS_KG, com_g=KNIFE_COM_GRIPPER_BASE, g_world=GRAVITY_WORLD):
    """Knife gravity torque for the arm's joints, in N*m, in the feedforward sign (added to the arm's PhysX gravity).

    Args:
        view: the articulation view of the arm (ArticulationView).
        arm_dof_indices (list of int): the view's DOF index of each arm joint, in joint order.
        gripper_base_name (str): the Gripper_Base body name in the view.
        gripper_base_quat_xyzw (array-like): the Gripper_Base world orientation (xyzw).
        mass (float): the knife mass in kg.
        com_g (array-like): the knife centre of mass in the Gripper_Base frame, m.
        g_world (array-like): gravity in the world frame, m/s^2.

    Returns:
        list of float: the knife's torque per arm joint, N*m.
    """
    names = list(getattr(view, "body_names", None) or view._body_names)
    gi = names.index(gripper_base_name)
    J = view.get_jacobians()[0][gi]
    J = J.cpu().numpy() if hasattr(J, "cpu") else np.asarray(J)
    cols = list(arm_dof_indices)
    Jv_G, Jw_G = J[:3, cols], J[3:, cols]
    R_G = Rot.from_quat(np.asarray(gripper_base_quat_xyzw, dtype=float)).as_matrix()
    cw = R_G @ np.asarray(com_g, dtype=float)
    skew = np.array([[0.0, -cw[2], cw[1]], [cw[2], 0.0, -cw[0]], [-cw[1], cw[0], 0.0]])
    Jc = Jv_G - skew @ Jw_G
    return [float(v) for v in -(Jc.T @ (mass * np.asarray(g_world, dtype=float)))]
