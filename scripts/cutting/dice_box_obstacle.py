# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The dice's obstacles with rotated boxes (research 1, 2026-11-30; placement rule v9b): the one clearance function the rule's tools and the
runner are to share.

An obstacle is (name, lo, hi) - its world AABB, as the generator's dice_obstacles makes it for the scene's mesh props - or (name, lo, hi,
box) for a primitive box (the robot's pedestal): box = {"T": its 4x4 world pose, "lo": (3,), "hi": (3,)} in its own frame, and lo/hi its
world AABB (kept for the code that reads AABBs). A box is measured as the box: a yawed box's AABB is larger than the box (the pedestal's by
10.6 and 17.1 mm in x and y).

make_dice_clearance(H) is the generator's dice_clearance with the ElRobot hand points H (as the tools' dice_path.install_hand), unchanged
for an AABB entry; for a box entry the blade's bottom points are measured in the plane against the box's footprint where their heights meet
the box's, and the hand points in 3D against the box.
"""

import math

import numpy as np


def box_entry(name, T, lo, hi):
    """An obstacle entry for a box (lo, hi in its frame T): the name, its world AABB, and the box."""
    T, lo, hi = np.asarray(T, float), np.asarray(lo, float), np.asarray(hi, float)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ T[:3, :3].T + T[:3, 3]
    return (name, corners.min(axis=0), corners.max(axis=0), {"T": T, "lo": lo, "hi": hi})


def _local(box, pw):
    Ti = np.linalg.inv(box["T"])
    return np.asarray(pw, float) @ Ti[:3, :3].T + Ti[:3, 3]


def box_distance(box, pw):
    """Exact distance (m) of world points (N, 3) to the box (0 inside or on it)."""
    pb = _local(box, pw)
    return np.linalg.norm(np.maximum(np.maximum(box["lo"] - pb, 0.0), pb - box["hi"]), axis=1)


def box_distance_xy(box, pw):
    """The distance in the box's own x-y plane (its footprint), for a box whose z axis is the world's (a yawed box)."""
    pb = _local(box, pw)
    return np.linalg.norm(np.maximum(np.maximum(box["lo"][:2] - pb[:, :2], 0.0), pb[:, :2] - box["hi"][:2]), axis=1)


def box_z_range(box):
    """The box's world height range (a yawed box: its z axis is the world's)."""
    return float(box["T"][2, 3] + box["lo"][2]), float(box["T"][2, 3] + box["hi"][2])


def make_dice_clearance(H):
    """dice_clearance(W, sim, c, yaw, u_t, obstacles) with the hand points H (solver knife frame)."""
    from simfoundry.cutting.knife import KnifePose

    def dice_clearance(W, sim, c, yaw, u_t, obstacles):
        g = sim.knife_geometry
        e_u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        o = np.array([c[0], c[1], sim.board_z]) - u_t * e_u
        us = np.linspace(-g.half_length, g.half_length, 41)
        lo_s = o + us[:, None] * e_u + g.edge_height(us)[:, None] * np.array([0, 0, 1.0])
        hi_s = o + us[:, None] * e_u + g.spine_height(us)[:, None] * np.array([0, 0, 1.0])
        Rk = np.stack(KnifePose(origin=o, yaw=yaw, pitch=0.0, roll=0.0).axes(), axis=1)
        hand_s = o + H @ Rk.T
        to_w = lambda p: p @ W[:3, :3].T + W[:3, 3]  # noqa: E731
        lo_w, hi_w, hand_w = to_w(lo_s), to_w(hi_s), to_w(hand_s)
        best = np.inf
        for ob in obstacles:
            if len(ob) == 4:  # a box: measured as the box
                box = ob[3]
                z0, z1 = box_z_range(box)
                shares = (lo_w[:, 2] < z1 + 0.005) & (hi_w[:, 2] > z0 - 0.005)
                if shares.any():
                    d = box_distance_xy(box, lo_w[shares])
                    best = min(best, float(d.min()) if (d > 0).all() else -1.0)
                gh = box_distance(box, hand_w)
                best = min(best, float(gh.min()) if (gh > 0).all() else -1.0)
                continue
            _, a, b = ob
            gap_xy = np.maximum(np.maximum(a[None, :2] - lo_w[:, :2], lo_w[:, :2] - b[None, :2]), 0.0)
            d = np.linalg.norm(gap_xy, axis=1)
            shares = (lo_w[:, 2] < b[2] + 0.005) & (hi_w[:, 2] > a[2] - 0.005)
            if shares.any():
                best = min(best, float(d[shares].min()) if (d[shares] > 0).all() else -1.0)
            gh = np.linalg.norm(np.maximum(np.maximum(a[None, :] - hand_w, hand_w - b[None, :]), 0.0), axis=1)
            best = min(best, float(gh.min()) if (gh > 0).all() else -1.0)
        return best

    return dice_clearance
