# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The press's gate and the joint-limit record of the tofu episodes (coder 2, 2026-11-14; C7 and C8 of the design: section 2, the gate's six
conditions, and section 3, the failure kinds). Pure: numpy, scipy and the footprint file; the runner gives it the jaws' contacts per physics
step, the tofu's track per tick and the arms' joints per physics step, and reads the verdict. The force stays press_checks.normal_force_N
(C7 keeps the definition).

The gate (design section 2): P4's last 0.5 s, 60 physics steps, and every condition must hold. The verdict is the first failing condition in
this order; a gate failure ends the episode before the right arm moves (the cut waits for the gate):
  1  the window's force: the mean is in [F_lo, F_hi], and at least 90 % of its samples are (press_checks.IN_RANGE_FRACTION)
       -> press_force_out_of_range
  2  the tofu moves at most 1 mm and turns at most 1 deg (its yaw) from its pose just before the first contact, on every tick of the press
       -> press_slip
  3  every jaw-to-tofu contact normal is within 20 deg of vertical (the top face is pressed, not a side) -> press_off_face
  4  every jaw-to-tofu contact point lies within 1 mm of the union of the two jaws' footprints (design 5.15, research 3's rule, 2026-11-14):
     each footprint is the convex hull of a jaw's collider points, placed at the planned press point and turned with the tofu's yaw
     -> press_off_face
  5  no left link other than the two jaw end links touches the tofu during the press -> press_off_face
  6  no two-arm contact above 0.5 N during the press -> arm_collision

The joint limit (C8, design section 3): an arm joint that stays within 0.001 rad of its limit for more than 12 physics steps in a row is
joint_limit. The record keeps each joint's longest run and its total steps near a limit. The episode is labelled, not discarded: the run goes on.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot

import press_checks
import tofu_outcome

FOOTPRINT_FILE = Path(__file__).resolve().parent / "gate4_footprints.json"  # the two jaws' footprints (gate 4), with their source
FOOTPRINT_TOL_MM = 1.0  # a contact point may lie this far outside the union of the footprints [mm]
FOOTPRINT_EPS_MM = 1e-9  # the frame change rounds in the last bits: a point exactly on the limit passes
# Contact points that agree to this many decimals of a metre (1 um) are one contact point: the simulator's contact positions carry solver noise
# below that, and the record prints points to the same 1 um (2026-11-14).
DISTINCT_POINT_DECIMALS = 6
# The planned end-face spot of the old condition 4 (6.0 x 18.8 mm, centred on the press point). The gate no longer uses it (design 5.15 moved
# condition 4 to the footprints); the spot's geometry stays here for the tests that pin outside_face_mm.
FACE_MM = (6.0, 18.8)
NORMAL_TOL_DEG = 20.0  # a contact normal may tilt this far from vertical
MOVE_TOL_MM = 1.0  # the tofu's largest move from its pose before the first contact, over the press [mm]
YAW_TOL_DEG = 1.0  # the tofu's largest turn about the vertical axis over the press [deg]
JOINT_LIMIT_TOL_RAD = 0.001  # a joint within this of its limit is at the limit
JOINT_LIMIT_RUN_STEPS = 12  # more than this many physics steps in a row at the limit is a joint_limit failure (0.1 s)
GATE_WINDOW_STEPS = 60  # P4's last 0.5 s at 120 Hz

# the 22 failure kinds of the outcome (tofu_outcome.KINDS, the judging order of its spec 2). The episode keeps its name tag; this module
# names the gate's and the joint limit's.
FAILURE_KINDS = tofu_outcome.KINDS


def tilt_from_vertical_deg(normals):
    """The angle of each contact normal from the vertical axis [deg] (the sign is not used: a contact has no direction of its own)."""
    n = np.asarray(normals, dtype=float).reshape(-1, 3)
    if len(n) == 0:
        return np.zeros(0)
    cos = np.abs(n[:, 2]) / np.linalg.norm(n, axis=1)
    return np.degrees(np.arccos(np.clip(cos, 0.0, 1.0)))


def outside_face_mm(points, centre, yaw_deg, face_mm=FACE_MM):
    """How far each contact point lies outside the planned end-face spot [mm]: 0 inside it. Not used by the gate (see FACE_MM); kept with
    its tests as the spot's own geometry. The spot is centred on ``centre``, its x side (face_mm[0]) and y side (face_mm[1]) turned by yaw_deg."""
    p = np.asarray(points, dtype=float).reshape(-1, 3) - np.asarray(centre, dtype=float).reshape(3)
    if len(p) == 0:
        return np.zeros(0)
    yaw = np.radians(float(yaw_deg))
    u = (p[:, 0] * np.cos(yaw) + p[:, 1] * np.sin(yaw)) * 1000.0  # along the turned x axis [mm]
    v = (-p[:, 0] * np.sin(yaw) + p[:, 1] * np.cos(yaw)) * 1000.0  # along the turned y axis [mm]
    return np.maximum(np.maximum(np.abs(u) - face_mm[0] / 2.0, np.abs(v) - face_mm[1] / 2.0), 0.0)


def load_footprints(path=FOOTPRINT_FILE):
    """The two jaws' footprints of gate 4 (design 5.15): {jaw name: (N, 2) (u, v) points in mm of the tofu frame, relative to the layout's
    nominal press point pp0}; the file's sha256 (the runner records it); and the file's source record (where the points came from)."""
    raw = Path(path).read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    jaws = {name: np.asarray(pts, dtype=float).reshape(-1, 2) for name, pts in doc["jaws"].items()}
    return jaws, hashlib.sha256(raw).hexdigest(), dict(doc.get("source", {}))


def _as_named(polygons):
    """The footprints as {name: points}: a dict is taken as it is, a list is named by position."""
    if isinstance(polygons, dict):
        return {str(name): np.asarray(pts, dtype=float).reshape(-1, 2) for name, pts in polygons.items()}
    return {f"footprint_{i}": np.asarray(pts, dtype=float).reshape(-1, 2) for i, pts in enumerate(polygons)}


def _hull_uv(points):
    """The convex hull of a footprint's points [mm]: its vertices, counter-clockwise (scipy's 2-D hull)."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    return pts[ConvexHull(pts).vertices]


def points_to_uv_mm(points, centre, yaw_deg):
    """The contact points in the tofu frame [mm] relative to the planned press point ``centre``, turned by ``yaw_deg``: u = dx cos(yaw) +
    dy sin(yaw), v = -dx sin(yaw) + dy cos(yaw), with (dx, dy) the displacement from centre (z is not used). The frame of outside_face_mm."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    d = p[:, :2] - np.asarray(centre, dtype=float).reshape(3)[:2]
    yaw = np.radians(float(yaw_deg))
    u = (d[:, 0] * np.cos(yaw) + d[:, 1] * np.sin(yaw)) * 1000.0
    v = (-d[:, 0] * np.sin(yaw) + d[:, 1] * np.cos(yaw)) * 1000.0
    return np.stack([u, v], axis=1)


def _distance_to_convex(uv, hull):
    """Each point's distance [mm] to a convex polygon given by its counter-clockwise vertices: 0 inside it or on its boundary, else the distance
    to the nearest edge. The footprints are thin (0.2 mm), so the distance is taken to the edges, not from a width."""
    p = np.asarray(uv, dtype=float).reshape(-1, 2)
    a = np.asarray(hull, dtype=float).reshape(-1, 2)
    b = np.roll(a, -1, axis=0)
    e = b - a  # the edges (m, 2)
    rel = p[:, None, :] - a[None, :, :]  # (n, m, 2)
    cross = e[None, :, 0] * rel[:, :, 1] - e[None, :, 1] * rel[:, :, 0]  # >= 0 on the inner side of each counter-clockwise edge
    inside = np.all(cross >= 0.0, axis=1)
    L2 = np.einsum("mi,mi->m", e, e)
    t = np.einsum("nmi,mi->nm", rel, e) / np.where(L2 > 0.0, L2, 1.0)[None, :]
    t = np.where((L2 > 0.0)[None, :], np.clip(t, 0.0, 1.0), 0.0)
    nearest = a[None, :, :] + t[:, :, None] * e[None, :, :]
    d = np.linalg.norm(p[:, None, :] - nearest, axis=2).min(axis=1)
    return np.where(inside, 0.0, d)


def outside_footprint_mm(points, centre, yaw_deg, polygons_uv_mm):
    """How far each contact point lies outside the union of the footprints [mm]: 0 on or inside any one of them, otherwise the distance to the
    nearest footprint. The minimum over the footprints is taken, so a point near one jaw passes whatever the other is doing. ``polygons_uv_mm``
    is the jaws' points in the tofu frame (a dict of name to points, or a list), each footprint being their convex hull; the points are placed at
    ``centre`` (the planned press point) and turned by ``yaw_deg`` as points_to_uv_mm does. No points gives an empty array."""
    if len(np.asarray(points).reshape(-1, 3)) == 0:
        return np.zeros(0)
    named = _as_named(polygons_uv_mm)
    if not named:
        raise ValueError("gate 4 needs the jaws' footprints")
    uv = points_to_uv_mm(points, centre, yaw_deg)
    best = np.full(len(uv), np.inf)
    for pts in named.values():
        best = np.minimum(best, _distance_to_convex(uv, _hull_uv(pts)))
    return best


def _to_world(uv_mm, centre, yaw_deg):
    """Footprint points (u, v) [mm] in the tofu frame placed at the planned press point ``centre`` and turned by ``yaw_deg``: the world points
    (x, y, z) [m] at the centre's height. The inverse of points_to_uv_mm."""
    uv = np.asarray(uv_mm, dtype=float).reshape(-1, 2) * 1e-3
    th = np.radians(float(yaw_deg))
    c = np.asarray(centre, dtype=float).reshape(3)
    x = c[0] + uv[:, 0] * np.cos(th) - uv[:, 1] * np.sin(th)
    y = c[1] + uv[:, 0] * np.sin(th) + uv[:, 1] * np.cos(th)
    return np.stack([x, y, np.full(len(uv), c[2])], axis=1)


def _first_occurrences(points):
    """The indices of the distinct points (equal to 1 um, DISTINCT_POINT_DECIMALS), each at its first occurrence, in order."""
    seen, keep = set(), []
    for i, p in enumerate(np.round(np.asarray(points, dtype=float).reshape(-1, 3), DISTINCT_POINT_DECIMALS)):
        key = tuple(float(v) for v in p)
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return keep


def footprint_record(points, links, centre, yaw_deg, polygons_uv_mm):
    """The gate-4 record for the json (2026-11-14): the planned press point and the yaw, each jaw's footprint (the convex hull) in the tofu frame
    and in the world, and every distinct contact point with the link that made it and its distance to the footprints' union. ``links`` names the
    link of each point (the same length as ``points``)."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    names = list(links)
    if len(names) != len(pts):
        raise ValueError("footprint_record needs a link name for each contact point")
    named = _as_named(polygons_uv_mm)
    hulls = {name: _hull_uv(p) for name, p in named.items()}
    dist = outside_footprint_mm(pts, centre, yaw_deg, named) if len(pts) else np.zeros(0)
    uv = points_to_uv_mm(pts, centre, yaw_deg) if len(pts) else np.zeros((0, 2))
    keep = _first_occurrences(pts) if len(pts) else []
    return {
        "centre_world_m": [float(v) for v in np.asarray(centre, dtype=float).reshape(3)],
        "yaw_deg": float(yaw_deg),
        "jaw_footprints_uv_mm": {name: np.round(h, 4).tolist() for name, h in hulls.items()},
        "jaw_footprints_world_m": {name: np.round(_to_world(h, centre, yaw_deg), 6).tolist() for name, h in hulls.items()},
        "contacts": [{"link": names[i], "point_world_m": np.round(pts[i], 6).tolist(), "uv_mm": np.round(uv[i], 4).tolist(),
                      "outside_mm": round(float(dist[i]), 4)} for i in keep],
        "contacts_total": int(len(pts)),
        "max_outside_mm": round(float(dist.max()), 4) if len(dist) else None,
    }


#: The nominal contact area of the press [mm²]: the PhysX collider end-face area of the closed jaws' flat tips, research 1's shell value (105.5
#: mm²), requested by research 2 (coordinator decision, 2026-11-14). In T1 one jaw vertex bears the press, so the pressure is a name value.
NOMINAL_CONTACT_AREA_MM2 = 105.5


def pressure_nominal_kpa(force_window_mean_N, force_max_over_press_N, area_mm2=NOMINAL_CONTACT_AREA_MM2):
    """The nominal pressure of the press [kPa] (research 2's request, 2026-11-14): the gate window's mean press force over the nominal area. N/mm²
    is MPa, so the value is multiplied by 1000. Beside it, the largest total press force over the whole press (from P1 to the press's end), to show
    a spike when the contact is made. Both forces are the normal force summed over the jaws' contacts per physics step (press_checks)."""
    return {"value_kpa": round(float(force_window_mean_N) / float(area_mm2) * 1000.0, 4), "area_mm2": float(area_mm2),
            "force_window_mean_N": round(float(force_window_mean_N), 6), "force_max_over_press_N": round(float(force_max_over_press_N), 6),
            "basis": "nominal: PhysX collider end-face area; in T1 one jaw vertex bears the press"}


def press_force_max_N(step_forces_N):
    """The largest total press force over the given physics steps [N] (the press's steps, from P1 to the end): the spike the record keeps."""
    f = np.asarray(step_forces_N, dtype=float).ravel()
    if f.size == 0:
        raise ValueError("the press force maximum needs at least one physics step")
    return float(f.max())


def contact_point_table(points_by_step, links_by_step, forces_by_step, window_steps, centre, yaw_deg, polygons_uv_mm):
    """The press's contact points (research 2's request, 2026-11-14): one item per distinct loaded jaw contact point over the whole press. Each
    item gives the jaw that made it, its place in the tofu frame relative to the planned press point ``centre`` (u, v, and the planar distance from
    it, which is the end-face centre), its force in the gate window (the mean over the window's steps, zeros included, and the largest step), and
    its distance to the footprints' union (the gate's own distance). The window mean position is weighted by those window forces.

    Args:
        points_by_step, links_by_step, forces_by_step: for each physics step of the press (from P1 on), the loaded jaw contacts' world points
            (n, 3) [m], their link names and their normal forces [N].
        window_steps: the gate window's length in steps (the last steps of the press).
        centre, yaw_deg, polygons_uv_mm: the planned press point, the tofu's yaw and the jaws' footprints (as outside_footprint_mm takes them).
    """
    S = len(points_by_step)
    w0 = max(S - int(window_steps), 0)
    key_index, pts, names = {}, [], []
    for s in range(S):
        for p, name in zip(points_by_step[s], links_by_step[s]):
            key = tuple(round(float(v), DISTINCT_POINT_DECIMALS) for v in p)
            if key not in key_index:
                key_index[key] = len(pts)
                pts.append(np.asarray(p, dtype=float).reshape(3))
                names.append(str(name))
    n, L = len(pts), S - w0
    if n == 0:
        return {"window_steps": int(L), "points": [], "window_mean_uv_mm": None, "window_mean_distance_from_end_face_centre_mm": None}
    wf = np.zeros((n, L))
    for s in range(w0, S):
        for p, f in zip(points_by_step[s], forces_by_step[s]):
            wf[key_index[tuple(round(float(v), DISTINCT_POINT_DECIMALS) for v in p)], s - w0] += float(f)
    mean_f, max_f = wf.mean(axis=1), wf.max(axis=1)
    P = np.asarray(pts, dtype=float)
    uv = points_to_uv_mm(P, centre, yaw_deg)
    radial = np.hypot(uv[:, 0], uv[:, 1])
    dist = outside_footprint_mm(P, centre, yaw_deg, polygons_uv_mm)
    total = float(mean_f.sum())
    wmean = (mean_f[:, None] * uv).sum(axis=0) / total if total > 0.0 else None
    return {
        "window_steps": int(L),
        "points": [{"jaw": names[k], "point_world_m": np.round(P[k], 6).tolist(), "u_mm": round(float(uv[k, 0]), 4),
                    "v_mm": round(float(uv[k, 1]), 4), "force_N": round(float(mean_f[k]), 4), "force_max_N": round(float(max_f[k]), 4),
                    "distance_to_footprint_mm": round(float(dist[k]), 4),
                    "distance_from_end_face_centre_mm": round(float(radial[k]), 4)} for k in range(n)],
        "window_mean_uv_mm": None if wmean is None else [round(float(wmean[0]), 4), round(float(wmean[1]), 4)],
        "window_mean_distance_from_end_face_centre_mm": None if wmean is None else round(float(np.hypot(wmean[0], wmean[1])), 4),
    }


def track_extent(centres, quats_xyzw, ref):
    """The tofu's largest move [mm] and largest turn about the vertical axis [deg] over the ticks from ref on, measured from its pose at ref.

    Args:
        centres: (T, 3) the tofu's centre per tick [m].
        quats_xyzw: (T, 4) its orientation per tick.
        ref: the tick whose pose is the reference (the tick before the first contact).
    """
    c = np.asarray(centres, dtype=float).reshape(-1, 3)[int(ref):]
    q = np.asarray(quats_xyzw, dtype=float).reshape(-1, 4)[int(ref):]
    if len(c) == 0:
        return 0.0, 0.0
    move = float(np.max(np.linalg.norm(c - c[0], axis=1)) * 1000.0)
    r0 = Rot.from_quat(q[0])
    yaw = 0.0
    for qt in q:
        m = (r0.inv() * Rot.from_quat(qt)).as_matrix()
        yaw = max(yaw, abs(float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))))
    return move, yaw


def orientation_error_deg(R_meas, R_plan, yaw_deg):
    """The left hand's orientation error against its plan, read in the tofu's frame [deg]: the world rotation E = R_meas R_plan^T, turned into the
    tofu's frame by Rz(yaw)^T E Rz(yaw), as a rotation vector (about u, about v, about the vertical). The tofu's u and v are press_poses.press_point's
    axes. A plan held exactly gives zeros; a tilt of the hand shows in u and v, and a turn about the vertical in the third."""
    E = np.asarray(R_meas, dtype=float).reshape(3, 3) @ np.asarray(R_plan, dtype=float).reshape(3, 3).T
    th = np.radians(float(yaw_deg))
    Rz = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
    return np.degrees(Rot.from_matrix(Rz.T @ E @ Rz).as_rotvec())


def joint_limit_record(q_steps, lo, hi, tol=JOINT_LIMIT_TOL_RAD, run_steps=JOINT_LIMIT_RUN_STEPS):
    """The arm joints' limit record over a run (C8): per joint, the longest run of physics steps within tol of a limit and the total steps
    within it; failed is True when any run is longer than run_steps.

    Args:
        q_steps: (N, 7) one arm's joints at each physics step [rad].
        lo, hi: (7,) the joint limits [rad].
    """
    q = np.asarray(q_steps, dtype=float).reshape(-1, 7)
    lo = np.asarray(lo, dtype=float).reshape(7)
    hi = np.asarray(hi, dtype=float).reshape(7)
    near = (q - lo <= tol) | (hi - q <= tol)
    longest, total = [], []
    for j in range(7):
        best = run = 0
        for flag in near[:, j]:
            run = run + 1 if flag else 0
            best = max(best, run)
        longest.append(int(best))
        total.append(int(near[:, j].sum()))
    return {"longest_run_steps": longest, "total_steps": total, "run_limit_steps": int(run_steps),
            "failed": bool(max(longest, default=0) > int(run_steps))}


def evaluate_gate(force_window_N, f_lo_N, f_hi_N, move_mm, yaw_deg, contact_normals, contact_points, face_centre, face_yaw_deg,
                  other_link_touch, arm_hit, footprints):
    """The gate's verdict (design section 2). Every input is a quantity of the press, and each condition is recorded.

    Args:
        force_window_N: the physics steps' press force of the window (the last GATE_WINDOW_STEPS steps of P4) [N].
        f_lo_N, f_hi_N: the force range [N] (the layout's press range).
        move_mm, yaw_deg: the tofu's largest move and turn over the press (track_extent).
        contact_normals, contact_points: the jaw-to-tofu contacts of the press, (n, 3) each.
        face_centre, face_yaw_deg: the planned press point and the tofu's yaw: the footprints are placed there (outside_footprint_mm).
        other_link_touch: True when a left link other than the jaw end links touched the tofu during the press.
        arm_hit: True when the two arms touched above 0.5 N during the press.
        footprints: the jaws' footprints (load_footprints()[0]): {jaw name: (N, 2) points [mm] in the tofu frame}.

    Returns:
        dict: passed, failure (the first failing condition's kind, or None) and conditions (each: passed and its numbers).
    """
    f = np.asarray(force_window_N, dtype=float).ravel()
    if f.size == 0:
        raise ValueError("the gate needs the force of its window")
    mean = float(f.mean())
    in_range = float(np.mean((f >= f_lo_N) & (f <= f_hi_N)))
    c1 = bool(f_lo_N <= mean <= f_hi_N and in_range >= press_checks.IN_RANGE_FRACTION)
    tilt = tilt_from_vertical_deg(contact_normals)
    outside = outside_footprint_mm(contact_points, face_centre, face_yaw_deg, footprints)
    c2 = bool(float(move_mm) <= MOVE_TOL_MM and float(yaw_deg) <= YAW_TOL_DEG)
    c3 = bool(np.all(tilt <= NORMAL_TOL_DEG)) if tilt.size else True
    c4 = bool(np.all(outside <= FOOTPRINT_TOL_MM + FOOTPRINT_EPS_MM)) if outside.size else True
    c5 = not bool(other_link_touch)
    c6 = not bool(arm_hit)
    checks = [("1_force", c1, "press_force_out_of_range"), ("2_move_yaw", c2, "press_slip"), ("3_normal", c3, "press_off_face"),
              ("4_face_spot", c4, "press_off_face"), ("5_other_link", c5, "press_off_face"), ("6_two_arm", c6, "arm_collision")]
    distinct = [round(float(outside[i]), 4) for i in _first_occurrences(contact_points)] if outside.size else []
    conditions = {
        "1_force": {"passed": c1, "mean_N": round(mean, 4), "in_range_fraction": round(in_range, 4), "range_N": [float(f_lo_N), float(f_hi_N)],
                    "min_N": round(float(f.min()), 4), "max_N": round(float(f.max()), 4), "samples": int(f.size)},
        "2_move_yaw": {"passed": c2, "move_mm": round(float(move_mm), 4), "yaw_deg": round(float(yaw_deg), 4), "limits": [MOVE_TOL_MM, YAW_TOL_DEG]},
        "3_normal": {"passed": c3, "max_tilt_deg": round(float(tilt.max()), 3) if tilt.size else None, "limit_deg": NORMAL_TOL_DEG,
                     "contacts": int(tilt.size)},
        "4_face_spot": {"passed": c4, "max_outside_mm": round(float(outside.max()), 4) if outside.size else None,
                        "limit_mm": FOOTPRINT_TOL_MM, "reference": "jaw collider footprints (design 5.15)",
                        "polygons": {name: int(p.shape[0]) for name, p in _as_named(footprints).items()},
                        "contacts": int(outside.size), "distances_mm": distinct},
        "5_other_link": {"passed": c5, "touched": bool(other_link_touch)},
        "6_two_arm": {"passed": c6, "touched": bool(arm_hit)},
    }
    failure = next((kind for name, ok, kind in checks if not ok), None)
    return {"passed": failure is None, "failure": failure, "conditions": conditions}
