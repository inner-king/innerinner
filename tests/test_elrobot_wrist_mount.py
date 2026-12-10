# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the fixed wrist-camera mounts of the two-arm runner (scripts/elrobot/twoarm/wrist_mount.py, coder 2, 2026-11-13).

The rule: the camera sits outside every collision body, the line of sight to the cut point is clear of the gripper's boxes, and
the target lands in the central 40 % of the frame. The world pose rebuilt from T_G_cam must give back the chosen eye.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "wrist_mount", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "wrist_mount.py")
wm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wm)

W = H = 224
FOCAL_PX = 224 * 24.0 / 20.995  # the runner's 24 mm lens on the 21 mm aperture


def _box(c, half):
    c, half = np.asarray(c, float), np.asarray(half, float)
    return c - half, c + half


def test_mount_outside_bodies_and_aimed_at_the_centre():
    G = np.array([0.0, 0.0, 0.30])
    R = np.eye(3)
    target = np.array([0.0, 0.0, 0.0])
    gripper = _box(G, [0.03, 0.03, 0.03])
    m = wm.choose_mount(G, R, target, occlusion_boxes=[gripper], body_boxes=[gripper], focal_px=FOCAL_PX, width=W, height=H)
    assert m is not None
    eye = np.array(m["eye_world"])
    assert not wm.point_in_box(eye, *gripper, margin=0.0)
    assert wm.distance_to_box(eye, *gripper) >= 0.01 - 1e-9
    assert abs(m["target_uv"][0] - W / 2) <= 0.2 * W + 1e-6
    assert abs(m["target_uv"][1] - H / 2) <= 0.2 * H + 1e-6
    assert not wm.segment_hits_box(eye, target, *gripper)


def test_line_of_sight_avoids_a_block_in_the_way():
    G = np.array([0.0, 0.0, 0.30])
    target = np.array([0.0, 0.0, 0.0])
    gripper = _box(G, [0.03, 0.03, 0.03])
    block = _box([0.0, 0.0, 0.15], [0.05, 0.05, 0.02])  # across the middle, between the gripper and the target
    m = wm.choose_mount(G, np.eye(3), target, occlusion_boxes=[gripper, block], body_boxes=[gripper, block],
                        focal_px=FOCAL_PX, width=W, height=H)
    assert m is not None
    eye = np.array(m["eye_world"])
    assert not wm.segment_hits_box(eye, target, *block)
    assert not wm.segment_hits_box(eye, target, *gripper)


def test_the_knife_is_seen_but_not_blocking():
    # a knife box that holds the cut point on its edge: it is a body (the camera stays out of it) but not an occluder
    G = np.array([0.0, 0.0, 0.30])
    target = np.array([0.0, 0.0, 0.0])
    gripper = _box(G, [0.03, 0.03, 0.03])
    knife = _box([0.0, 0.0, 0.05], [0.02, 0.10, 0.06])  # its face is at the target
    m = wm.choose_mount(G, np.eye(3), target, occlusion_boxes=[gripper], body_boxes=[gripper, knife],
                        focal_px=FOCAL_PX, width=W, height=H)
    assert m is not None
    eye = np.array(m["eye_world"])
    assert not wm.point_in_box(eye, *knife, margin=0.0)


def test_world_pose_rebuilds_the_chosen_eye():
    G = np.array([0.1, -0.2, 0.4])
    R = Rot_z(0.7)
    target = np.array([0.1, 0.0, 0.1])
    gripper = _box(G, [0.03, 0.03, 0.03])
    m = wm.choose_mount(G, R, target, occlusion_boxes=[gripper], body_boxes=[gripper], focal_px=FOCAL_PX, width=W, height=H)
    assert m is not None
    pos, quat = wm.world_pose(G, R, m)
    assert np.allclose(pos, m["eye_world"], atol=1e-9)
    # the rebuilt camera still looks at the target
    R_cam = wm.Rot.from_quat(quat).as_matrix()
    uv = wm.project(target, pos, R_cam, FOCAL_PX, W / 2, H / 2)
    assert uv is not None and abs(uv[0] - m["target_uv"][0]) < 1e-6 and abs(uv[1] - m["target_uv"][1]) < 1e-6


def test_look_at_points_the_view_at_the_target():
    eye, target = np.array([0.3, 0.1, 0.2]), np.array([0.0, 0.0, 0.0])
    R_cam = wm.Rot.from_quat(wm.look_at_quat(eye, target)).as_matrix()
    view = -R_cam[:, 2]  # a camera looks down its local -z
    assert np.allclose(view, (target - eye) / np.linalg.norm(target - eye), atol=1e-12)


def test_look_at_refuses_a_sight_line_along_up_and_an_eye_on_the_target():
    # straight down with up = z: the sideways axis is undefined. Before the guard the NaN went on into scipy, which raises
    # a LinAlgError (itself a ValueError), so the message is what shows that the guard refused it
    with pytest.raises(ValueError, match="parallel to up"):
        wm.look_at_quat(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="coincide"):
        wm.look_at_quat(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]))


def test_choose_mount_skips_a_candidate_whose_sight_is_vertical():
    # the candidate 6 cm along +x, level with the gripper, sees the target straight below it: it is skipped, not an error
    G = np.array([0.0, 0.0, 0.30])
    target = np.array([0.06, 0.0, 0.0])
    gripper = _box(G, [0.03, 0.03, 0.03])
    m = wm.choose_mount(G, np.eye(3), target, occlusion_boxes=[gripper], body_boxes=[gripper],
                        focal_px=FOCAL_PX, width=W, height=H)
    assert m is not None
    eye = np.array(m["eye_world"])
    assert not np.allclose(eye[:2], target[:2], atol=1e-9)


def test_choose_mount_returns_none_when_every_candidate_is_inside_a_body():
    # a 2 m box around the gripper: every candidate eye (at most 15 cm out) lies inside it
    G = np.array([0.0, 0.0, 0.30])
    big = _box(G, [1.0, 1.0, 1.0])
    m = wm.choose_mount(G, np.eye(3), np.array([0.0, 0.0, 0.0]), occlusion_boxes=[], body_boxes=[big],
                        focal_px=FOCAL_PX, width=W, height=H)
    assert m is None


def Rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
