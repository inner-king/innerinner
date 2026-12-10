# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The nominal home0 pose of a sawing dice run (pure numpy, no simulator).

The placement rule's home0 is the expert stroke's start pose raised 8 cm (``cook_stroke``: the knife pitched 30 deg, the cap applied). A
sawing run (``--dice-saw-cycles``) never holds that pitch: its strokes hover at the food's top + 12 mm pitched ``--dice-saw-pitch-deg`` down
(KnifeTrajectory.saw_stroke). With the real-fitted knife mount (v7_realfit) this arm reaches pitch 3.4 deg only up to z ~ 0.06 m, so the 30 deg
pose 11 cm up is out of reach and no q_home0 can satisfy check_home0 (DECISIONS 2026-12-10, V10_BASE_DRAFT_r1_ko.md section 4).
``saw_home0`` is a hover pose over the food instead: the expert start's place and yaw (NOT the first saw stroke's own start: that depends on the
dice plan, made after the simulator starts), the saw's pitch, the saw stroke's hover height; nothing is raised.
"""

import math

import numpy as np

HOVER_CLEARANCE_M = 0.012  # the saw stroke's hover above the food's top (dice_expert's clearance=0.012)


def saw_home0(cook_start_world, top_z_world, pitch_deg, clearance_m=HOVER_CLEARANCE_M):
    """The nominal home0 of a sawing run: a hover pose over the food (see the module's text).

    Args:
        cook_start_world: the solver knife frame's pose at the expert stroke's start in the world (4x4, not raised). Its rotation is a turn about
            the vertical by the stroke's yaw and a pitch about the knife's y axis: R = Rz(yaw) Ry(pitch).
        top_z_world: the food's top face in the world [m].
        pitch_deg: the saw stroke's entry pitch (``--dice-saw-pitch-deg``), the tip down positive, as KnifeTrajectory.saw_stroke takes it.
        clearance_m: the hover height above the top.

    Returns:
        (4, 4) pose: the start's x and y, its yaw, pitch ``pitch_deg``, z = top + clearance. Nothing is raised.
    """
    K = np.asarray(cook_start_world, dtype=float)
    yaw = math.atan2(K[1, 0], K[0, 0])
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    out = np.eye(4)
    out[:3, :3] = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]) @ np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    out[:3, 3] = K[:3, 3]
    out[2, 3] = float(top_z_world) + float(clearance_m)
    return out
