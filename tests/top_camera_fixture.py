# SPDX-License-Identifier: Apache-2.0
"""A synthetic top camera file in research 3's format, for the top-camera tests (no photo, no simulator).

The fit's ``uv_fit`` is projected here by a plain loop, not by top_camera.project, so a test of the projection does not check the module
against itself. The camera has a roll and a non-square image (304 x 224, the data's top size), the case the checks exist for.
"""

import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

POSITION = [0.42, -0.91, 1.12]
ROLL_DEG = 20.0
HFOV_DEG = 58.0
W, H = 304, 224


TARGET = [0.55, 0.0, 0.02]  # the board's centre: the camera looks at it, then rolls about its own axis


def orientation_xyzw(roll_deg=ROLL_DEG, position=POSITION, target=TARGET):
    """A camera looking from ``position`` at ``target``, rolled by ``roll_deg`` about its own axis (camera-to-world, xyzw).

    The USD camera looks along its -z, with +y up: z = -forward, x = y x z, and the roll turns x and y about z.
    """
    z = -np.asarray(target, float) + np.asarray(position, float)
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    y = up - np.dot(up, z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    a = math.radians(roll_deg)
    x, y = math.cos(a) * x + math.sin(a) * y, -math.sin(a) * x + math.cos(a) * y
    R = np.stack([x, y, z], axis=1)
    return [float(v) for v in Rotation.from_matrix(R).as_quat()]


def focal_px(hfov_deg=HFOV_DEG, width=W):
    return width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))


def vfov_deg(hfov_deg=HFOV_DEG, width=W, height=H):
    return math.degrees(2.0 * math.atan(math.tan(math.radians(hfov_deg) / 2.0) * height / width))


def plain_project(position, q, points, hfov_deg=HFOV_DEG, width=W, height=H):
    """The pinhole model written out per point (independent of top_camera's code): pixels of the render at its size."""
    R = Rotation.from_quat(q).as_matrix()  # camera-to-world
    f = focal_px(hfov_deg, width)
    out = []
    for X in points:
        p = R.T @ (np.asarray(X, float) - np.asarray(position, float))  # camera coordinates
        out.append([f * p[0] / (-p[2]) + width / 2.0, height / 2.0 - f * p[1] / (-p[2])])
    return out


def fit_points():
    """Eight points on the board's top (z 0.02) and two above it, spread over the image."""
    pts = []
    for x in (0.25, 0.55, 0.85):
        for y in (-0.22, 0.22):
            pts.append([x, y, 0.02])
    pts.append([0.55, 0.0, 0.10])
    pts.append([0.40, -0.10, 0.05])
    return pts


def camera_json(*, uv_fit_offset=(0.0, 0.0), scene_sha="1" * 64, **overrides):
    """The file as a dict, in research 3's format. ``uv_fit_offset`` moves every uv_fit (a wrong fit); ``scene_sha`` is the
    ``source.scene_json_sha256`` the file names; ``overrides`` replace top-level keys."""
    q = orientation_xyzw()
    pts = fit_points()
    uv_model = plain_project(POSITION, q, pts)
    rng = np.random.default_rng(3)
    photo = (np.asarray(uv_model) + rng.normal(0.0, 0.3, size=(len(pts), 2))).tolist()
    points = []
    for i, (X, uv, um) in enumerate(zip(pts, photo, uv_model)):
        points.append({"name": f"p{i}", "world_m": X, "uv_photo": uv,
                       "uv_fit": [um[0] + uv_fit_offset[0], um[1] + uv_fit_offset[1]], "resid_px": 0.3, "role": "check"})
    doc = {
        "name": "topdown", "frame": "world", "image_width": W, "image_height": H,
        "position": POSITION, "orientation": q, "hfov_deg": HFOV_DEG, "vfov_deg": vfov_deg(), "focal_length_px": focal_px(),
        "principal_point_px": [W / 2.0, H / 2.0], "distortion": "none",
        "pixel_convention": "continuous: origin at the image's top-left corner, u right, v down; image centre = (W/2, H/2)",
        "projection": "p = R^T (X - position); u = W/2 + f p_x / (-p_z), v = H/2 - f p_y / (-p_z)",
        "target": [0.55, 0.0, 0.02], "roll_deg": ROLL_DEG,
        "source": {"photo": "fixture.jpg", "photo_md5": "0" * 32, "scene_json": "fixture_scene.json", "scene_json_sha256": scene_sha},
        "fit": {"method": "fixture", "points": points,
                "reproj_px": {"mean": 0.3, "max": 0.9, "median": 0.3, "n": len(pts), "note": "photo residuals, not checked"}},
        "written": "fixture", "by": "fixture",
    }
    doc.update(overrides)
    return doc


def write(path, doc):
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return path
