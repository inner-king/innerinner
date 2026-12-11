# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D prototype: the top and wrist cameras of a food-matrix episode as pinhole models (no Isaac Sim).

Built from what the runner recorded (setup.json) and the runner's own camera code (tofu_policy_episodes.py
capture(): wrist = eef @ EO.wrist_offset(mount); top = the topdown JSON at --top-size; the wrist rendered at 448x252
with the mount's aperture and PIL-resized to 224x224). USD cameras look along -z with +y up.
"""
import ast, json, os, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot

RUNNER_TREE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))  # this repository


def _lit(v):
    return ast.literal_eval(v) if isinstance(v, str) and v[:1] in "{[" else v


class Pinhole:
    """World -> pixel for a USD camera (looks along -z, +y up), with an optional per-axis rescale of the image."""

    def __init__(self, T_world_cam, f_px, W, H, sx=1.0, sy=1.0):
        self.T = np.asarray(T_world_cam, float); self.f = float(f_px); self.W, self.H = W, H; self.sx, self.sy = sx, sy

    def to_cam(self, X):
        R, t = self.T[:3, :3], self.T[:3, 3]
        return (np.asarray(X, float) - t) @ R            # p = R^T (X - t), row vectors

    def project(self, X):
        p = self.to_cam(X); z = -p[:, 2]
        u = self.W / 2 + self.f * p[:, 0] / z; v = self.H / 2 - self.f * p[:, 1] / z
        return np.stack([u * self.sx, v * self.sy], 1), z

    def K_cv(self):
        """OpenCV-style K (x right, y down, z forward) of the output image, and the camera->world in OpenCV axes."""
        K = np.array([[self.f * self.sx, 0, self.W / 2 * self.sx], [0, self.f * self.sy, self.H / 2 * self.sy], [0, 0, 1.0]])
        flip = np.diag([1.0, -1.0, -1.0, 1.0])
        return K, self.T @ flip


def load(setup_path, ep_npz):
    s = json.load(open(setup_path)); a = _lit(s["args"])
    tc = _lit(s["top_camera"]); c = tc["content"]; sk = tc["sensor_kwargs"]
    T_top = np.eye(4); T_top[:3, :3] = Rot.from_quat(c["orientation"]).as_matrix(); T_top[:3, 3] = c["position"]
    W, H = sk["image_width"], sk["image_height"]
    top = Pinhole(T_top, W * sk["focal_length"] / sk["horizontal_aperture"], W, H)
    # wrist
    for p in (RUNNER_TREE, os.path.join(RUNNER_TREE, "scripts", "cutting")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import elrobot_onearm as EO  # noqa: E402
    mount_T, _, _ = EO.right_wrist_mount(path=a["wrist_mount_json"])
    off = EO.wrist_offset(mount_T)
    wm = json.load(open(a["wrist_mount_json"]))["camera"]
    rw, rh = wm["sim_render_size_16_9"]; ow, oh = wm["policy_resize_size"]
    f_w = rw * float(a["wrist_focal_mm"]) / float(wm["horizontal_aperture_mm"])
    rb = _lit(s["robot_files"])["robot_base"]["content"]
    B = np.eye(4); B[:3, :3] = Rot.from_euler("z", rb["yaw_rad"]).as_matrix(); B[:3, 3] = rb["pos_m"]
    st = np.load(ep_npz)["state"]
    wrists = []
    for row in st:
        Eb = np.eye(4); Eb[:3, :3] = Rot.from_quat(row[12:16]).as_matrix(); Eb[:3, 3] = row[9:12]
        wrists.append(Pinhole(B @ Eb @ off, f_w, rw, rh, ow / rw, oh / rh))
    return top, wrists
