# SPDX-License-Identifier: Apache-2.0
"""The board's scale and pose in the scene, from the measured footprint (pure numpy/cv2).

The board mesh is taken in its object frame (the stage-11 OBJ, no scale). OmniGibson applies args.scale per axis in that
frame, then the root pose. The plan's rule (BOARD_REFIT_PLAN_codelead_ko.md, method 4): the long side of the mesh is its
object x axis (checked: the mesh's PCA long axis is within a few degrees of x), so the scale is (s_long, s_short, s_short):
s_long sets the long side of the footprint and s_short the short side, the two YZ scales being equal.
The footprint is the minimum-area rectangle of the mesh vertices projected on the scene's horizontal plane.
"""

import numpy as np
from scipy.spatial.transform import Rotation as Rot

import board_fit as B


def footprint(vertices_scene):
    """Min-area rectangle of world vertices on the horizontal plane: centre (2,), long, short, yaw of the long side."""
    return B.min_rectangle(np.asarray(vertices_scene)[:, :2])


def place(verts_obj, scale, R_world, p_xy, z_bottom=0.0):
    """Scene vertices of the mesh: scaled in its frame, rotated by R_world, moved so that its footprint centre is p_xy and its
    lowest vertex sits at z_bottom."""
    v = (np.asarray(verts_obj) * np.asarray(scale)[None, :]) @ R_world.T
    centre, _, _, _ = B.min_rectangle(v[:, :2])
    v = v + np.array([p_xy[0] - centre[0], p_xy[1] - centre[1], z_bottom - v[:, 2].min()])
    return v


def fit_scale_and_yaw(verts_obj, R_base, long_m, short_m, yaw_target, iters=8):
    """Solve (s_long, s_short) and the yaw about the world z axis that give the measured long and short sides and the measured
    long-side direction. R_base is the object's current world rotation; the yaw is applied in front of it.

    Returns:
        dict with ``scale`` (3,), ``R_world`` (3x3), ``footprint`` (long, short, yaw) and ``iterations``.
    """
    s = np.array([1.0, 1.0, 1.0])
    dz = 0.0
    R_world = R_base
    for k in range(iters):
        R_world = Rot.from_euler("z", dz).as_matrix() @ R_base
        v = (np.asarray(verts_obj) * s[None, :]) @ R_world.T
        _, L, S, yaw = footprint(v)
        # the long side must follow the measured direction, modulo 180 degrees
        dz += np.arctan2(np.sin(yaw_target - yaw), np.cos(yaw_target - yaw))
        if k == 0:
            pass
        s = np.array([s[0] * long_m / L, s[1] * short_m / S, s[1] * short_m / S])
    R_world = Rot.from_euler("z", dz).as_matrix() @ R_base
    v = (np.asarray(verts_obj) * s[None, :]) @ R_world.T
    _, L, S, yaw = footprint(v)
    return {"scale": s, "R_world": R_world, "footprint": (L, S, yaw), "iterations": iters}
