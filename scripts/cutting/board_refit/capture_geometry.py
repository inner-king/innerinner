# SPDX-License-Identifier: Apache-2.0
"""Capture frames in the scene frame: the camera model and the two transforms the board refit uses (pure numpy).

Conventions, all checked against the pipeline's own files (2026-11-28):
- A capture frame k has an ARKit camera pose T_k (camera -> ARKit world, frames.jsonl ``T``, row-major) and intrinsics K
  at the RGB resolution (``K``, ``rgb_wh``). ARKit camera axes: x right, y up, the camera looks along -z.
- The depth is uint16 mm at ``depth_wh`` (256 x 192), the same field of view as the RGB: the intrinsics scale by the ratio.
- The scene frame is the stage-4 camera frame of frame 20293 (image_0_cam2world.npy, ``C``). The OpenCV camera frame p_cv
  is D p_ark with D = diag(1, -1, -1). Scene = C p_cv. Verified: the depth of frame 20293 mapped this way lies on the
  stage-4 point cloud (image_0_pc_raw_rotated.ply) to a median of 1 mm (90 % within 2 mm).
- Therefore the ARKit world maps to the scene by M = C D inv(T_20293), and camera k maps to the scene by M T_k.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

D = np.diag([1.0, -1.0, -1.0])


@dataclass
class CaptureFrame:
    frame_id: int
    T: np.ndarray        # camera -> ARKit world (4x4)
    K: np.ndarray        # intrinsics at RGB resolution (3x3)
    rgb_wh: tuple        # (W, H) of the RGB image
    depth_wh: tuple      # (W, H) of the depth image
    depth_m: np.ndarray  # (H_d, W_d) metres, 0 where missing


def load_frames_index(capture_dir):
    """frame id -> the frames.jsonl record (the pose and intrinsics of every frame)."""
    rows = {}
    for line in (Path(capture_dir) / "frames.jsonl").read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            rows[int(d["id"])] = d
    return rows


def load_frame(capture_dir, frame_id, index=None):
    index = index or load_frames_index(capture_dir)
    d = index[int(frame_id)]
    depth = np.asarray(Image.open(Path(capture_dir) / "depth" / f"{int(frame_id):06d}.png")).astype(float) / 1000.0
    return CaptureFrame(int(frame_id), np.array(d["T"], float).reshape(4, 4), np.array(d["K"], float).reshape(3, 3),
                        tuple(d["rgb_wh"]), tuple(d["depth_wh"]), depth)


def scene_from_arkit_world(C0, T0):
    """The 4x4 that maps ARKit world points to the scene (M = C D inv(T0))."""
    return C0 @ np.block([[D, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]) @ np.linalg.inv(T0)


def depth_points_scene(frame, M):
    """Scene-frame 3D points of every valid depth pixel of a frame, and their pixel coordinates in the RGB image.

    Returns:
        (points (N,3) in the scene frame, uv (N,2) RGB pixel centres of the depth pixels).
    """
    dep = frame.depth_m
    Wd, Hd = frame.depth_wh
    Wr, Hr = frame.rgb_wh
    sx, sy = Wr / Wd, Hr / Hd
    fx, fy = frame.K[0, 0] / sx, frame.K[1, 1] / sy
    cx, cy = frame.K[0, 2] / sx, frame.K[1, 2] / sy
    v, u = np.mgrid[0:dep.shape[0], 0:dep.shape[1]]
    ok = dep > 0.05
    z = dep[ok]
    uu, vv = u[ok] + 0.5, v[ok] + 0.5
    p_ark = np.c_[(uu - cx) * z / fx, -(vv - cy) * z / fy, -z]
    pts = (np.c_[p_ark, np.ones(len(p_ark))] @ (M @ frame.T).T)[:, :3]
    uv = np.c_[uu * sx, vv * sy]
    return pts, uv


def project_scene_points(frame, M, pts_scene, width=None, height=None):
    """RGB pixel coordinates of scene-frame points seen by the frame's camera (K at RGB resolution), and their depth."""
    Wr, Hr = frame.rgb_wh
    inv = np.linalg.inv(M @ frame.T)  # scene -> ARKit camera
    pc = (np.c_[pts_scene, np.ones(len(pts_scene))] @ inv.T)[:, :3]
    p_cv = pc @ D.T  # ARKit camera -> OpenCV camera
    z = p_cv[:, 2]
    u = frame.K[0, 0] * p_cv[:, 0] / z + frame.K[0, 2]
    v = frame.K[1, 1] * p_cv[:, 1] / z + frame.K[1, 2]
    return np.c_[u, v], z
