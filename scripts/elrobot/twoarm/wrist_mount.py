# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed wrist-camera mounts for the two-arm episode runner (coder 2, 2026-11-13). Pure numpy: no Isaac, no OmniGibson.

A wrist camera is rigidly attached to its Gripper_Base, like the real ElRobot wrist camera. Its pose in that frame, T_G_cam,
is chosen once, at one representative pose, and then kept for the whole episode:

- the camera sits outside every collision body (the arm's link boxes and the knife's box), with a 1 cm margin,
- the straight line from the camera to the target does not cross the gripper's boxes (the knife is not one of them: it
  carries the blade the camera has to see),
- the target lands in the middle 40 % of each side of the frame (30 % to 70 % of its width and of its height), and each
  extra point lands at least 10 % in from every edge,
- among the candidates, the one with the highest score is kept. The score is the clearance from the boxes (up to 10 cm)
  minus 0.05 times the target's offset from the frame centre (0 at the centre, 2 at a corner). The 0.05 is a choice that
  the geometry does not fix.

The search runs over a sphere of radii, elevations and azimuths in the Gripper_Base frame. It is a rule computed from the scene
geometry, not a hand-tuned pose.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

CLEARANCE_CAP_M = 0.10
RADII_M = (0.06, 0.09, 0.12, 0.15)


def look_at_quat(eye, target, up=(0.0, 0.0, 1.0)):
    """Orientation (xyzw) of a camera at ``eye`` looking at ``target``; a camera looks down its local -z.

    Raises:
        ValueError: if eye and target coincide, or the sight line is parallel to ``up`` (the camera's sideways
            axis would then be undefined; the division would give NaN).
    """
    up = np.asarray(up, float)
    sight = np.asarray(target, float) - np.asarray(eye, float)
    length = np.linalg.norm(sight)
    if not length > 1e-12:
        raise ValueError("eye and target coincide: there is no sight line")
    z = -sight / length
    x = np.cross(up, z)
    if not np.linalg.norm(x) > 1e-9 * np.linalg.norm(up):
        raise ValueError("the sight line is parallel to up: the camera's sideways axis is undefined")
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return Rot.from_matrix(np.column_stack([x, y, z])).as_quat()


def point_in_box(p, lo, hi, margin=0.0):
    return bool(np.all(p >= lo - margin) and np.all(p <= hi + margin))


def segment_hits_box(a, b, lo, hi, s_max=0.97):
    """Whether the segment from a to b (up to fraction s_max) passes through the box [lo, hi]."""
    d = b - a
    t0, t1 = 0.0, s_max
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if a[k] < lo[k] or a[k] > hi[k]:
                return False
            continue
        ta, tb = (lo[k] - a[k]) / d[k], (hi[k] - a[k]) / d[k]
        if ta > tb:
            ta, tb = tb, ta
        t0, t1 = max(t0, ta), min(t1, tb)
        if t0 > t1:
            return False
    return True


def distance_to_box(p, lo, hi):
    return float(np.linalg.norm(np.maximum(lo - p, 0.0) + np.maximum(p - hi, 0.0)))


def project(p, eye, R_cam, focal_px, cx, cy):
    """Pixel (u, v) of world point p for a camera at eye with rotation R_cam (columns: the camera's x, y and z axes;
    it looks along -z); None behind the camera."""
    pc = (np.asarray(p) - eye) @ R_cam
    depth = -pc[2]
    if depth <= 0:
        return None
    return cx + focal_px * pc[0] / depth, cy - focal_px * pc[1] / depth


def in_frame(uv, width, height, edge=0.1):
    return uv is not None and edge * width <= uv[0] <= (1 - edge) * width and edge * height <= uv[1] <= (1 - edge) * height


def in_centre(uv, width, height, fraction=0.4):
    """Whether uv is in the central ``fraction`` of the frame (the middle of each side)."""
    edge = (1 - fraction) / 2
    return in_frame(uv, width, height, edge=edge)


def choose_mount(G_pos, G_rot, target, occlusion_boxes, body_boxes, focal_px, width, height, extra_points=()):
    """The fixed mount of one wrist camera.

    Args:
        G_pos (np.ndarray): (3,) the Gripper_Base origin, world
        G_rot (np.ndarray): (3, 3) the Gripper_Base rotation, world
        target (np.ndarray): (3,) the point the camera must aim at (world), kept in the central 40 % of the frame
        occlusion_boxes (list of (lo, hi)): the gripper's collision boxes, world; they may not lie on the line of sight
        body_boxes (list of (lo, hi)): every collision body the camera must stay out of (arm links and the knife), world
        focal_px (float): the focal length in pixels
        width, height (int): the image size
        extra_points (iterable of (3,)): points that must land inside the frame (e.g. the stand-in's centre)

    Returns:
        dict or None: t_G_cam (3,) the camera's position in the Gripper_Base frame, R_G_cam (3, 3) its rotation in that
        frame, the world eye and the scores. None if no candidate works.
    """
    target = np.asarray(target, float)
    G_pos = np.asarray(G_pos, float)
    G_rot = np.asarray(G_rot, float)
    cx, cy = width / 2.0, height / 2.0
    best = None
    for r in RADII_M:
        for el in range(-60, 81, 10):
            for az in range(0, 360, 15):
                e, a = np.radians(el), np.radians(az)
                dir_G = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
                eye = G_pos + G_rot @ (r * dir_G)
                if any(point_in_box(eye, lo, hi, 0.01) for lo, hi in body_boxes):
                    continue
                if any(segment_hits_box(eye, target, lo, hi) for lo, hi in occlusion_boxes):
                    continue
                try:
                    look = look_at_quat(eye, target)
                except ValueError:  # the sight is along up, or the eye is on the target: no camera can be aimed from here
                    continue
                R_cam = Rot.from_quat(look).as_matrix()
                uv = project(target, eye, R_cam, focal_px, cx, cy)
                if not in_centre(uv, width, height):
                    continue
                extra = [project(p, eye, R_cam, focal_px, cx, cy) for p in extra_points]
                if not all(in_frame(q, width, height) for q in extra):
                    continue
                clearance = min((distance_to_box(eye, lo, hi) for lo, hi in body_boxes), default=CLEARANCE_CAP_M)
                off = abs(uv[0] - cx) / cx + abs(uv[1] - cy) / cy
                score = min(clearance, CLEARANCE_CAP_M) - 0.05 * off
                if best is None or score > best["score"]:
                    best = {"score": float(score), "clearance_m": float(clearance), "target_uv": [float(uv[0]), float(uv[1])],
                            "extra_uv": [[float(q[0]), float(q[1])] for q in extra], "radius_m": float(r),
                            "elevation_deg": int(el), "azimuth_deg": int(az), "t_G_cam": (r * dir_G).tolist(),
                            "R_G_cam": (G_rot.T @ R_cam).tolist(), "eye_world": eye.tolist()}
    return best


def world_pose(G_pos, G_rot, mount):
    """The camera's world position and orientation (xyzw) from the Gripper_Base pose and the fixed mount."""
    t = np.asarray(mount["t_G_cam"], float)
    R_gc = np.asarray(mount["R_G_cam"], float)
    pos = np.asarray(G_pos, float) + np.asarray(G_rot, float) @ t
    quat = Rot.from_matrix(np.asarray(G_rot, float) @ R_gc).as_quat()
    return pos, quat


def load_fixed_mounts(path):
    """The left and right fixed mounts of a wrist_mounts.json file, in the form the runner's constants have.

    Each side's T_G_cam gives the camera's position in its Gripper_Base frame ("position_m", three values in metres) and its rotation in that
    frame ("rotation_matrix", 3 by 3). The mount is {t_G_cam, R_G_cam, clearance_m, target_uv, extra_uv}, where the last three are None as the
    fixed record has them. The file's sha256 (of its bytes) is returned beside the mounts, with the path, so a json can name the file it used.

    Args:
        path: the JSON file.

    Returns:
        dict: {"left": mount, "right": mount, "sha256": hex digest, "path": str}.

    Raises:
        OSError: when the file cannot be read.
        ValueError: when a side, a key or a value is missing or not as described, a value is not finite, or a rotation is not orthonormal
            (the largest entry of R^T R - I is above 1e-6, or det R is not 1 within 1e-6).
    """
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ValueError(f"{path}: not a JSON file ({err})") from err
    mounts = {}
    for side in ("left", "right"):
        try:
            entry = data[side]["T_G_cam"]
            t = np.asarray(entry["position_m"], dtype=float)
            R = np.asarray(entry["rotation_matrix"], dtype=float)
        except (KeyError, TypeError) as err:
            raise ValueError(f"{path}: the {side} mount has no T_G_cam with position_m and rotation_matrix ({err})") from err
        if t.shape != (3,) or R.shape != (3, 3) or not (np.all(np.isfinite(t)) and np.all(np.isfinite(R))):
            raise ValueError(f"{path}: the {side} mount's position_m must be 3 finite values and its rotation_matrix 3 by 3 finite values")
        if np.max(np.abs(R.T @ R - np.eye(3))) > 1e-6 or abs(np.linalg.det(R) - 1.0) > 1e-6:
            raise ValueError(f"{path}: the {side} mount's rotation_matrix is not a rotation")
        mounts[side] = {"t_G_cam": t, "R_G_cam": R, "clearance_m": None, "target_uv": None, "extra_uv": None}
    return {"left": mounts["left"], "right": mounts["right"], "sha256": digest, "path": str(path)}


def load_pinned_fixed_mounts(path, sha256):
    """load_fixed_mounts, for a file that must be the one the caller pins: its sha256 (of its bytes) must be the given digest.

    The runner pins research 1's file by its digest (WRIST_MOUNT_SHA256), so a changed file stops the episode instead of running on other
    mounts. The digest is compared in lower case and must be the 64 hex digits of a sha256.

    Args:
        path: the JSON file.
        sha256: the pinned digest, as hex.

    Returns:
        dict: as load_fixed_mounts gives it.

    Raises:
        OSError: when the file cannot be read.
        ValueError: when the pin is not a sha256, when the file is not a mount file, or when its sha256 is not the pinned one.
    """
    pinned = str(sha256).strip().lower()
    if len(pinned) != 64 or any(c not in "0123456789abcdef" for c in pinned):
        raise ValueError(f"the pin {pinned!r} is not a sha256")
    mounts = load_fixed_mounts(path)
    if mounts["sha256"] != pinned:
        raise ValueError(f"{path}: its sha256 {mounts['sha256']} is not the pinned {pinned}")
    return mounts
