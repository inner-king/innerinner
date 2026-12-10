# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The camera of the cut-face check picture (coder 2, 2026-11-14; the code lead's GO 11). The picture is for a person to check the cut; it is not
data and is not in the npz.

The cut faces are the samples on each cut piece's cap, on the plane the blade cut through, taken from the cut record (tofu_record.piece_points_at_cut)
and moved to the pieces' final poses by each piece's rigid motion; a cap's normal points out of its piece and turns with it.

The camera is chosen on a ring around the cut faces, above the board, and at least EYE_CLEARANCE_M from every occluder. A cut face sample is
readable from an eye when the eye is in front of its cap, at least READABLE_COS_MIN in cosine from the cap's normal (so the face is not seen
edge-on through the gap), and no occluder lies between the sample and the eye. The occluders are the pieces' convex hulls and boxes: the board,
the table and the pedestals, the knife and the arms' links at the last physics step. The score of a view is (the readable fraction, the mean
cosine of the readable samples), in that order. Each scenario hides at most one piece: no piece hidden, the first hidden, or the second hidden.
A hidden piece leaves the picture and so leaves the score and the occluders. choose_pair returns the best scenario by the same score, and the
unhidden scenario's score beside it, so the record shows what hiding a piece bought.

Camera convention: the identity rotation looks along -z with +y up, so the rotation whose columns are right, up and -forward looks forward.

Pure: numpy and scipy. No simulator, no render.
"""

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation as Rot

import tofu_record

WORLD_UP = (0.0, 0.0, 1.0)
RING_RADIUS_M = 0.175  # the camera's distance from the cut faces' centre: at the front lens (24 mm, 20.995 mm aperture, 224 px) the 91.8 mm face
# fills 60% of the width, 134 px at 0.683 mm a pixel; at 0.30 m it was 78 px and 35% (the code lead's review of the picture; the pure choice on
# crash check 4 keeps every cut face readable at both radii, with mean cosine 0.956 here against 0.981 at 0.30 m, and 70 mm of eye clearance)
AZIMUTH_STEP_DEG = 5.0
ELEVATION_RANGE_DEG = 75.0  # the ring goes from straight below to straight above the cut faces, short of the poles
ELEVATION_STEP_DEG = 5.0
CAP_SPACING_M = 0.003  # the grid of cut-face samples on each cap (3 mm)
ON_PLANE_TOL_M = 1e-7  # a point this close to the cut plane is a cap vertex
NEAR_EPS = 1e-9  # a ray must cross an occluder by more than this fraction of its length to count as blocked
READABLE_COS_MIN = 0.5  # a cut face is readable when the view is at least this cosine to its normal (60 degrees off edge-on)
EYE_ABOVE_TOP_M = 0.05  # the camera stays this far above the highest top among the environment boxes (the board's), so the board is not in its view
EYE_CLEARANCE_M = 0.05  # and at least this far from every occluder (pieces, board, table, pedestals, knife, arms)
BOX_PAD_M = 1e-6  # boxes are padded by this so that a flat one still has a hull


def look_rotation(eye, target, up=WORLD_UP):
    """The camera's rotation for looking from eye at target: the 3x3 matrix whose columns are right, up and -forward.

    Raises:
        ValueError: when the eye and the target coincide, or the view direction is parallel to up (no right direction).
    """
    eye = np.asarray(eye, dtype=float)
    f = np.asarray(target, dtype=float) - eye
    n = np.linalg.norm(f)
    if n == 0.0:
        raise ValueError("the eye and the target are the same point")
    f = f / n
    r = np.cross(f, np.asarray(up, dtype=float))
    rn = np.linalg.norm(r)
    if rn < 1e-9:
        raise ValueError("the view direction is parallel to up")
    r = r / rn
    u = np.cross(r, f)
    return np.column_stack([r, u, -f])


def look_quat_xyzw(eye, target, up=WORLD_UP):
    """The camera's orientation as a quaternion (x, y, z, w), for the simulator."""
    return Rot.from_matrix(look_rotation(eye, target, up)).as_quat()


def cap_samples_at_cut(points, origin, normal, offset_m, side):
    """The samples on one piece's cap: the cut face, at the cut plane origin·n + side·offset_m along the normal, inside the cap's outline.

    The cap vertices are the points of the piece's clipped point set that lie on that plane (tofu_record.clip_points makes them). Their convex
    outline is sampled on a grid of CAP_SPACING_M. Returns (k, 3); empty when the cap has fewer than three non-collinear vertices.
    """
    P = np.asarray(points, dtype=float).reshape(-1, 3)
    n = np.asarray(normal, dtype=float).reshape(3)
    n = n / np.linalg.norm(n)
    o = np.asarray(origin, dtype=float).reshape(3)
    P0 = o + float(side) * float(offset_m) * n
    on = P[np.abs((P - P0) @ n) < ON_PLANE_TOL_M]
    if len(on) < 3:
        return np.zeros((0, 3))
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u1 = np.cross(n, a)
    u1 = u1 / np.linalg.norm(u1)
    u2 = np.cross(n, u1)
    C = np.column_stack([(on - P0) @ u1, (on - P0) @ u2])
    try:
        outline = ConvexHull(C)
    except QhullError:
        return np.zeros((0, 3))
    A, b = outline.equations[:, :2], outline.equations[:, 2]
    lo, hi = C.min(axis=0), C.max(axis=0)
    xs = np.arange(lo[0], hi[0] + CAP_SPACING_M / 2.0, CAP_SPACING_M)
    ys = np.arange(lo[1], hi[1] + CAP_SPACING_M / 2.0, CAP_SPACING_M)
    G = np.array([(x, y) for x in xs for y in ys])
    inside = np.all(G @ A.T + b <= 1e-12, axis=1)
    G = G[inside]
    return P0 + G[:, :1] * u1 + G[:, 1:2] * u2


def cut_face_samples(cut, size_m, piece_mats):
    """The two pieces of an accepted cut at the given world poses, as the picture needs them: each piece's point set (its hull), the samples on its
    cut face, and the outward direction of that face. Each is moved from the cut moment by the piece's own rigid motion (piece_mat @ inv(the box's
    cut pose)), as the visual record moves the pieces; the normal turns with the piece.

    Args:
        cut: the cut record (plane_origin, plane_normal, half_gap_m, parent_pos, parent_quat, pieces).
        size_m: the box's size along its own axes.
        piece_mats: the pieces' 4x4 world poses, in the record's order (+normal side first).

    Returns:
        dict: "hull_points", "cap_samples" and "cap_normals" (one entry per piece) and "labels", the piece names.
    """
    if len(piece_mats) != 2:
        raise ValueError(f"the cut has two pieces and {len(piece_mats)} poses were given")
    pieces = tofu_record.piece_points_at_cut(cut, size_m)
    origin, normal, half = cut["plane_origin"], cut["plane_normal"], float(cut["half_gap_m"])
    caps = [cap_samples_at_cut(pieces[0], origin, normal, half, +1.0), cap_samples_at_cut(pieces[1], origin, normal, half, -1.0)]
    inv_cut = np.linalg.inv(tofu_record.cut_pose_matrix(cut))
    names = [str(n) for n in cut["pieces"]]
    n_hat = np.asarray(normal, dtype=float).reshape(3)
    n_hat = n_hat / np.linalg.norm(n_hat)
    # the outward direction of each cap at the cut: the + piece's cap faces back toward the gap (-n), the - piece's cap faces +n
    cut_normals = [-n_hat, n_hat]
    Ts = [np.asarray(piece_mats[k], dtype=float).reshape(4, 4) @ inv_cut for k in range(2)]

    def moved(points, T):
        return np.asarray(points, dtype=float).reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]

    return {"hull_points": [moved(pieces[k], Ts[k]) for k in range(2)],
            "cap_samples": [moved(caps[k], Ts[k]) for k in range(2)],
            "cap_normals": [Ts[k][:3, :3] @ cut_normals[k] for k in range(2)],
            "labels": names}


def picture_absence(cut_log):
    """Why the cut-face picture is not taken, when that is expected, or None when there is one cut to picture.

    Two cases are expected, and the record names them rather than failing: no accepted cut (the rule made no cut, or refused every attempt; a
    refused attempt is a record with "refused", which the evaluator does not count as a cut either), and two or more accepted cuts (the picture
    is of the first cut's geometry only, so a second cut is not pictured from it). Exactly one accepted cut is the picture's own case.

    Args:
        cut_log: the cut rule's records in order: a record with "refused" is an attempt the rule refused, every other record is an accepted cut.

    Returns:
        str or None: the reason, which begins "no cut was made" or "<n> cuts were made", or None when exactly one cut was made.
    """
    accepted = [r for r in cut_log if "refused" not in r]
    if not accepted:
        refused = len(cut_log) - len(accepted)
        return "no cut was made" + (f": the rule refused {refused} attempt(s)" if refused else "")
    if len(accepted) > 1:
        return f"{len(accepted)} cuts were made: the picture is of the first cut's geometry only, so the second cut is not pictured from it"
    return None


def placed_points(points, T):
    """Points (n, 3) in a frame moved to the world by the 4x4 transform T."""
    T = np.asarray(T, dtype=float).reshape(4, 4)
    return np.asarray(points, dtype=float).reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]


def aabb_of(points):
    """The axis-aligned box (lo, hi) of a point set."""
    P = np.asarray(points, dtype=float).reshape(-1, 3)
    return P.min(axis=0), P.max(axis=0)


def box_points(lo, hi, pad=BOX_PAD_M):
    """The eight corners of the axis-aligned box from lo to hi, padded by pad on every side (so a flat box still has a hull)."""
    lo = np.asarray(lo, dtype=float).reshape(3) - pad
    hi = np.asarray(hi, dtype=float).reshape(3) + pad
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def hull_halfspaces(points):
    """The halfspaces of a point set's convex hull: (A, b) with A x + b <= 0 inside the hull."""
    eq = ConvexHull(np.asarray(points, dtype=float).reshape(-1, 3)).equations
    return eq[:, :3], eq[:, 3]


def segments_blocked(starts, eye, A, b):
    """Whether the segment from each start point to the eye crosses the hull with the halfspaces (A, b) by more than NEAR_EPS of its length.

    A start point on the hull's own surface does not block itself when its segment leaves the hull outward: the entry and exit interval is then empty.
    """
    S = np.asarray(starts, dtype=float).reshape(-1, 3)
    D = np.asarray(eye, dtype=float)[None, :] - S
    alpha = S @ A.T + b[None, :]  # (k, m): the halfspace values at t = 0
    beta = D @ A.T  # (k, m): their rate along the segment
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = -alpha / beta
    lower = np.where(beta < 0.0, ratio, -np.inf).max(axis=1, initial=-np.inf)
    upper = np.where(beta > 0.0, ratio, np.inf).min(axis=1, initial=np.inf)
    outside = np.any((beta == 0.0) & (alpha > 0.0), axis=1)  # parallel to a face and beyond it
    tlo, thi = np.maximum(0.0, lower), np.minimum(1.0, upper)
    return (~outside) & (thi - tlo > NEAR_EPS)


def candidate_eyes(target, radius=RING_RADIUS_M, az_step=AZIMUTH_STEP_DEG, el_range=ELEVATION_RANGE_DEG, el_step=ELEVATION_STEP_DEG):
    """The ring of candidate camera positions around the target, at the radius, in a fixed order: elevation from below to above, azimuth
    from 0 to 360 degrees. Each is the target plus radius times the unit vector of its angles."""
    t = np.asarray(target, dtype=float).reshape(3)
    out = []
    for el in np.arange(-el_range, el_range + el_step / 2.0, el_step):
        for az in np.arange(0.0, 360.0, az_step):
            a, e = np.radians(az), np.radians(el)
            out.append(t + radius * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]))
    return out


def choose_view(occluders, occluder_labels, cap_samples, cap_normals, target=None, radius=RING_RADIUS_M, candidates=None, eye_ok=None):
    """The best camera for the given cut-face samples, among the ring's candidates (or the given ones) that pass eye_ok.

    A sample is seen from an eye when the eye is in front of its cap and no occluder's hull lies between them. Its readable when the cosine of the
    view to the cap's normal is at least READABLE_COS_MIN. The score of a view is (the readable fraction, the mean cosine of the readable samples),
    compared in that order; the first candidate with the best score wins a tie.

    Args:
        occluders: the hulls' point sets (each at least four non-coplanar points) that block the view.
        occluder_labels: their names, for the record of what blocks the view.
        cap_samples, cap_normals: the samples to be seen, one array and one outward normal per piece.
        target: the point the camera looks at; the mean of the samples when None.
        radius, candidates: the ring; candidates replaces the ring when given.
        eye_ok: a predicate on an eye (None accepts every eye).

    Returns:
        dict: eye_m, target_m, quat_xyzw, visible_fraction (readable), visible_fraction_any_angle, mean_cos_of_visible, grazing_only,
        samples, facing_samples, blocked_samples_by_occluder, candidates (the number that were evaluated), and the ring's settings.

    Raises:
        ValueError: when there are no samples, or no candidate is allowed.
    """
    caps = [np.asarray(c, dtype=float).reshape(-1, 3) for c in cap_samples]
    S = np.vstack(caps)
    if len(S) == 0:
        raise ValueError("no cut-face samples: the pieces' caps have no outline")
    N_all = np.vstack([np.repeat(np.asarray(N, dtype=float).reshape(1, 3), len(c), axis=0) for c, N in zip(caps, cap_normals)])
    t = S.mean(axis=0) if target is None else np.asarray(target, dtype=float).reshape(3)
    halfspaces = [hull_halfspaces(P) for P in occluders]
    eyes = candidate_eyes(t, radius) if candidates is None else [np.asarray(e, dtype=float).reshape(3) for e in candidates]
    best = None
    evaluated = 0
    for eye in eyes:
        try:
            look_rotation(eye, t)
        except ValueError:
            continue
        if eye_ok is not None and not eye_ok(eye):
            continue
        evaluated += 1
        to_eye = eye[None, :] - S
        cos = np.sum(to_eye * N_all, axis=1) / np.linalg.norm(to_eye, axis=1)
        front = cos > 0.0
        per_occ = [segments_blocked(S, eye, A, b) & front for A, b in halfspaces]
        blocked = np.any(np.vstack(per_occ), axis=0) if per_occ else np.zeros(len(S), dtype=bool)
        seen_any = front & ~blocked
        readable = seen_any & (cos >= READABLE_COS_MIN)
        frac = float(np.mean(readable))
        mean_cos = float(np.mean(cos[readable])) if np.any(readable) else 0.0
        key = (frac, mean_cos)
        if best is None or key > best["key"]:
            best = {"eye": eye, "key": key, "frac": frac, "mean_cos": mean_cos, "any_frac": float(np.mean(seen_any)),
                    "per_occ": per_occ, "front": front}
    if best is None:
        raise ValueError("no candidate camera is allowed: each is too close to an occluder, below the board, or has no view direction")
    counts = {str(occluder_labels[k]): int(np.sum(best["per_occ"][k])) for k in range(len(occluders))}
    eye = best["eye"]
    return {"eye_m": [float(v) for v in eye], "target_m": [float(v) for v in t],
            "quat_xyzw": [float(v) for v in look_quat_xyzw(eye, t)], "visible_fraction": best["frac"],
            "visible_fraction_any_angle": best["any_frac"], "mean_cos_of_visible": best["mean_cos"] if best["frac"] > 0.0 else None,
            "grazing_only": bool(best["frac"] == 0.0 and best["any_frac"] > 0.0), "readable_cos_min": READABLE_COS_MIN,
            "samples": int(len(S)), "facing_samples": int(np.sum(best["front"])), "blocked_samples_by_occluder": counts,
            "candidates": int(evaluated),
            "ring": {"radius_m": float(radius), "azimuth_step_deg": AZIMUTH_STEP_DEG, "elevation_range_deg": ELEVATION_RANGE_DEG,
                     "elevation_step_deg": ELEVATION_STEP_DEG, "fixed_candidates": candidates is not None}}


def choose_pair(piece_hulls, piece_caps, piece_normals, piece_labels, env_points, env_labels, env_top_z=None, radius=RING_RADIUS_M,
                candidates=None):
    """The camera for the picture with at most one cut piece hidden: the best of three scenarios (no piece hidden, the first hidden, the second
    hidden), each with its own camera and its own score. A hidden piece is out of the picture, so its samples are not scored and its hull does
    not block. The chosen scenario is the one with the best score; a tie goes to the scenario with no piece hidden.

    Args:
        piece_hulls: the two pieces' point sets at their final poses (their hulls).
        piece_caps, piece_normals: each piece's cut-face samples and the outward normal of its cap.
        piece_labels: the pieces' names.
        env_points, env_labels: the environment's occluders (boxes of the board, table, pedestals, knife and arm links, as point sets) and names.
        env_top_z: the highest top of the board; the camera stays EYE_ABOVE_TOP_M above it (None: no floor).
        radius, candidates: as in choose_view.

    Returns:
        dict: "chosen" (the scenario's name), "hidden_piece" (its name, or None), "view" (the chosen scenario's choose_view record, with
        hidden_piece), "unhidden" (the no-piece-hidden record, for comparison) and "scenarios" (every scenario's record).

    Raises:
        ValueError: when a scenario has no samples or no allowed camera.
    """
    hulls = [np.asarray(P, dtype=float).reshape(-1, 3) for P in piece_hulls]
    env = [np.asarray(P, dtype=float).reshape(-1, 3) for P in env_points]
    boxes = [aabb_of(P) for P in hulls + env]
    LO = np.array([lo for lo, _ in boxes])
    HI = np.array([hi for _, hi in boxes])

    def eye_ok(eye):
        if env_top_z is not None and eye[2] < float(env_top_z) + EYE_ABOVE_TOP_M:
            return False
        d = np.maximum(np.maximum(LO - eye, 0.0), eye - HI)
        return bool(np.min(np.linalg.norm(d, axis=1)) >= EYE_CLEARANCE_M)

    scenarios = {}
    for hidden in (None, 0, 1):
        keep = [k for k in (0, 1) if k != hidden]
        occ = [hulls[k] for k in keep] + env
        occ_labels = [str(piece_labels[k]) for k in keep] + [str(x) for x in env_labels]
        view = choose_view(occ, occ_labels, [piece_caps[k] for k in keep], [piece_normals[k] for k in keep], radius=radius,
                           candidates=candidates, eye_ok=eye_ok)
        name = "none" if hidden is None else f"hide_{piece_labels[hidden]}"
        scenarios[name] = dict(view, hidden_piece=None if hidden is None else str(piece_labels[hidden]))
    chosen = max(scenarios, key=lambda k: (scenarios[k]["visible_fraction"],
                                           scenarios[k]["mean_cos_of_visible"] if scenarios[k]["mean_cos_of_visible"] is not None else 0.0,
                                           k == "none"))
    return {"chosen": chosen, "hidden_piece": scenarios[chosen]["hidden_piece"], "view": scenarios[chosen],
            "unhidden": scenarios["none"], "scenarios": scenarios}
