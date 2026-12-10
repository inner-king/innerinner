# SPDX-License-Identifier: Apache-2.0
"""The slice thickness of a T2 run, from the plan's corner (the code lead's rule, 2026-11-15).

The plan (checks/plans/plan_both.json) gives each corner an ``args`` list [du, dv, yaw_deg, t, ...]; t = args[3] is the slice thickness in metres
(corner 64: 0.024, so 24 mm). The T2 plan solves its poses per corner, so the layout's right_poses are not the plan's (no exact match is expected).

Two checks make the value a fact of the plan and not a guess: the cut plane that the plan's R3b start pose sets (the knife edge's world y, from
t2_knife_path._edge) lies t from a tofu face (the far, +v face, in the pinned layout; the near, -v face is reported too); and the nearest layout
right pose, as a reference, has the same thickness. Nothing here picks a thickness when the plan does not give one.
"""

import json

import numpy as np

import t2_layout as L

#: The tolerance of the cut plane against the thickness [m] (the code lead's 0.1 mm).
PLANE_TOL_M = 1e-4


class SliceError(ValueError):
    """The plan does not give a thickness for the corner, or the cut plane disagrees with it: the run is not started with a guessed value."""


def plan_corner_thickness_mm(plan, corner):
    """The slice thickness of a plan corner: 1000 x args[3] [mm].

    Args:
        plan: the plan's list of corner entries (load_plan_json()).
        corner: the corner number.

    Raises:
        SliceError: the corner is not in the plan, has no args, or its args have fewer than four entries.
    """
    entries = [e for e in plan if isinstance(e, dict) and e.get("corner") == corner]
    if len(entries) != 1:
        raise SliceError(f"the plan has {len(entries)} entries for corner {corner} (one is needed)")
    args = entries[0].get("args")
    if not isinstance(args, list) or len(args) < 4:
        raise SliceError(f"corner {corner} has no thickness: its args are {args!r} (args[3] is the thickness)")
    return round(1000.0 * float(args[3]), 6)


def load_plan_json(path=L.PLAN_BOTH):
    """The plan file's entries (its sha256 is checked by t2_layout's pinned loaders; this reads the file the plan rows come from)."""
    return json.loads(path.read_text(encoding="utf-8"))


def tofu_faces_y(layout):
    """The tofu's near (-v) and far (+v) faces along the world y axis [m] (v runs along world +y, the tofu centred at centre_world_m)."""
    cy = float(layout["tofu"]["centre_world_m"][1])
    half = float(layout["tofu"]["size_m"]["v_along_slices"]) / 2.0
    return cy - half, cy + half


def cut_plane_check(rows, names, layout, thickness_mm, robot, T_knife, tol_m=PLANE_TOL_M):
    """The plan's cut plane against the thickness: the knife edge at the first R3b tick sets the plane; its distance from the far face and from the
    near face is returned, and the thickness must match one of them within tol_m.

    Returns:
        (face, offset_m): face is "far" or "near" (the one that matches), offset_m the difference from the thickness.

    Raises:
        SliceError: no R3b tick, or neither face matches.
    """
    import t2_knife_path as K

    names = list(names)
    if "R3b" not in names:
        raise SliceError("the plan has no R3b tick: no cut plane")
    q = np.asarray(rows, dtype=float)[names.index("R3b"), 8:15]
    edge_y = float(K._edge(robot, q, T_knife)[0][1])
    near, far = tofu_faces_y(layout)
    t = float(thickness_mm) / 1000.0
    offsets = {"far": edge_y - (far - t), "near": edge_y - (near + t)}
    matches = [face for face, off in offsets.items() if abs(off) <= tol_m]
    if not matches:
        raise SliceError(f"the cut plane at y={edge_y:.5f} m is not {thickness_mm} mm from either tofu face "
                         f"(from the far face {far - edge_y:.5f} m, from the near face {edge_y - near:.5f} m)")
    face = matches[0]
    return face, offsets[face]


def nearest_layout_pose_thickness(rows, names, layout):
    """The thickness of the layout's right pose nearest the plan's R3b start pose (a reference only: the plan's poses are its own)."""
    names = list(names)
    q = np.asarray(rows, dtype=float)[names.index("R3b"), 8:15]
    poses = layout["right_poses"]
    i = min(range(len(poses)), key=lambda k: float(np.max(np.abs(np.asarray(poses[k]["q_right"], dtype=float) - q))))
    return int(poses[i]["slice_thickness_mm"]), i
