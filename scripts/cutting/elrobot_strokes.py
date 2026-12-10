# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The knife's strokes of one ElRobot episode (pure numpy): the outcome's ``knife_strokes``, in policy mode and in the dice's.

A stroke is the stretch in which the knife edge's lowest point (the rows' ``edge_z``, world z) falls below the block's top after having been
above top + ``ARM_MM`` (8 mm). It is the same measure as research 2's strokes2.py and the plumbing analysis' strokes(), so a policy episode and
a demonstration can be put side by side. Each record:
  t            the time of the stroke's lowest step (the row's ``t``)
  bottom_mm    the lowest edge point above the block's bottom face [mm], the first measure of how deep the knife went (the block's own height is
               ``size_mm``: a cut is through at about that)
  at_mm        where the blade plane lies along the block axis it cuts across, from the block's min edge [mm] (the plan's ``at_m`` measure):
               the knife's y axis is the blade plane's normal, at the lowest step, with the command's hand pose and the knife in the hand
  axis         0 or 1: the block axis the blade plane cuts across (the one the normal is most aligned with)
  max_force_n  the largest solver force on the knife during the stretch
  cut          the index of the cut that began in the stretch, None when none began (the knife dipped without cutting)
  complete     that cut is through at the end of the episode; False when no cut began
"""

import numpy as np

ARM_M = 0.008  # the edge must have been this far above the block top for the next dip to count as a stroke [hand: strokes2.py]


def knife_strokes(rows, cmd_steps, knife_in_eef, block, cut_complete):
    """The strokes of one episode.

    Args:
        rows: the physics steps' records (dicts with ``t``, ``fx``, ``fy``, ``fz``, ``edge_z`` and ``n_cuts``, the cuts begun after the step).
        cmd_steps: the commanded hand pose of each step, (n, 4, 4).
        knife_in_eef: the knife in the hand, (4, 4).
        block: the tofu block (cx, cy, cz, yaw, sx, sy, sz): centre, yaw about z and size [m], as the episode's npz holds it.
        cut_complete: for each cut the solver made, whether it is through at the end of the episode.

    Returns:
        A list of records (see the module's text), in time order.
    """
    block = np.asarray(block, float)
    centre, yaw, size = block[:3], float(block[3]), block[4:7]
    top, bottom = centre[2] + size[2] / 2, centre[2] - size[2] / 2
    axes = [np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])]
    edge = np.array([r.get("edge_z", np.nan) for r in rows], float)
    force = np.linalg.norm(np.array([[r.get("fx", 0.0), r.get("fy", 0.0), r.get("fz", 0.0)] for r in rows], float).reshape(-1, 3), axis=1)
    begun = [int(r.get("n_cuts", 0)) for r in rows]
    K = np.asarray(knife_in_eef, float)
    out, armed, i = [], False, 0
    while i < len(rows):
        if np.isfinite(edge[i]) and edge[i] > top + ARM_M:
            armed = True
        elif armed and np.isfinite(edge[i]) and edge[i] < top:
            j = i
            while j + 1 < len(rows) and not (np.isfinite(edge[j + 1]) and edge[j + 1] > top + ARM_M):
                j += 1
            b = i + int(np.nanargmin(edge[i:j + 1]))
            before = begun[i - 1] if i > 0 else 0
            cut = before if begun[j] > before else None
            pose = np.asarray(cmd_steps[b], float) @ K
            origin, normal = pose[:3, 3], pose[:3, 1]
            k = int(np.argmax([abs(normal @ a) for a in axes]))
            at = float(((origin - centre) @ normal) / (axes[k] @ normal) + size[k] / 2) if abs(axes[k] @ normal) > 1e-9 else float("nan")
            out.append({"t": round(float(rows[b]["t"]), 3), "bottom_mm": round(1e3 * float(edge[b] - bottom), 3), "at_mm": round(1e3 * at, 2),
                        "axis": k, "max_force_n": round(float(np.nanmax(force[i:j + 1])), 3), "cut": cut,
                        "complete": bool(cut is not None and cut < len(cut_complete) and cut_complete[cut])})
            armed, i = False, j + 1
            continue
        i += 1
    return out
