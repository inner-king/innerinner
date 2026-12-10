# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the visual penetration (scripts/elrobot/twoarm/tofu_record.py, coder 2, 2026-11-14; the code lead's (b), design 5.24 and 5.25).

The arms' visible meshes (the STL shells, the knife left out) against the tofu: the box before a cut, and the two pieces after it, each clipped
from the box by the cut plane's slab and moved by its own rigid motion. The cases: the clip keeps the half on its side; the two pieces of the
crash-check 4 cut have the volumes its record names; a piece moved rigidly keeps its shape; a second cut and an unread pose are not measured;
the arms at rest are clear of a tofu a metre away, and a link's visible mesh put inside the tofu is caught (the record's minimum is then <= 0);
the record's minimum is over the measured window steps, with its part and its phase; an unmeasured step leaves the minimum unchecked. The real
arm cases need the ElRobot URDF (research-1 files), and skip when it is not on this machine."""

import sys, os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import ConvexHull

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import arm_ik as ik  # noqa: E402
import arm_poses as ap  # noqa: E402
import elrobot_kin as K  # noqa: E402
import tofu_bolster as tb  # noqa: E402
import tofu_record as tr  # noqa: E402
from exact_clearance import KNIFE_PARTS, ExactClearance, _place  # noqa: E402

URDF = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_src/elrobot_follower.urdf'))
HULLS = TWOARM / "collider_hulls.npz"
SIZE = (0.096315, 0.091836, 0.030)  # the tofu box along its own axes: tofu_mm of the crash checks, divided by 1000
IDENTITY = [0.0, 0.0, 0.0, 1.0]

# The cut record of crash check 4 (tofu_crashchecks/_crashcheck_4/episode.json, cut_log[0]): the plane, the slab, the box's pose at the cut,
# the pieces in the record's order (+normal side first), and the collider volumes the record names.
CRASHCHECK4_CUT = {
    "plane_origin": [-0.03328492896542179, 0.1752207646001212, -0.009610442241287254],
    "plane_normal": [-0.008946586271686815, -0.9999505651589622, -0.004338874549364689],
    "half_gap_m": 0.0015999999940395355,
    "parent_pos": [0.018666435033082962, 0.15172581374645233, -0.04499940574169159],
    "parent_quat": [-3.801271304837428e-06, 6.706062549710623e-08, 0.7036780118942261, 0.7105190753936768],
    "parent_scale": [1.0, 1.0, 1.0],
    "pieces": ["half_tofu_box_0", "half_tofu_box_1"],
    "piece_volumes_m3": [0.0001921397934285139, 6.43994440640414e-05],
}


def _identity_cut(half_gap_m=0.002):
    """A cut through the middle of a box at the origin, its plane horizontal (normal +z)."""
    return {"plane_origin": [0.0, 0.0, 0.0], "plane_normal": [0.0, 0.0, 1.0], "half_gap_m": half_gap_m, "parent_pos": [0.0, 0.0, 0.0],
            "parent_quat": IDENTITY, "parent_scale": [1.0, 1.0, 1.0], "pieces": ["upper", "lower"], "piece_volumes_m3": []}


def _translation(t):
    M = np.eye(4)
    M[:3, 3] = t
    return M


def test_clipping_a_cube_keeps_the_half_on_its_side_and_meets_the_plane():
    corners = tb.tofu_vertices_world([0.0, 0.0, 0.0], IDENTITY, (0.1, 0.1, 0.1))
    P = tr.clip_points(corners, [0.0, 0.0, 0.01], [0.0, 0.0, 1.0], 0.0, +1.0)  # the part above z = 0.01
    assert P[:, 2].min() == pytest.approx(0.01, abs=1e-12) and P[:, 2].max() == pytest.approx(0.05, abs=1e-12)
    assert ConvexHull(P).volume == pytest.approx(0.1 * 0.1 * 0.04, rel=1e-9)
    Q = tr.clip_points(corners, [0.0, 0.0, 0.01], [0.0, 0.0, 1.0], 0.0, -1.0)  # the part below
    assert ConvexHull(Q).volume == pytest.approx(0.1 * 0.1 * 0.06, rel=1e-9)


def test_the_two_sides_of_a_slab_are_the_two_pieces_in_the_record_order():
    up, down = tr.piece_points_at_cut(_identity_cut(0.002), SIZE)  # the +normal side first
    H, h = SIZE[2] / 2.0, 0.002
    assert up[:, 2].min() == pytest.approx(h, abs=1e-12) and up[:, 2].max() == pytest.approx(H, abs=1e-12)
    assert down[:, 2].min() == pytest.approx(-H, abs=1e-12) and down[:, 2].max() == pytest.approx(-h, abs=1e-12)


def test_the_pieces_of_the_crashcheck4_cut_have_the_volumes_the_cut_record_names():
    pieces = tr.piece_points_at_cut(CRASHCHECK4_CUT, SIZE)
    volumes = [ConvexHull(P).volume for P in pieces]
    # the record's volumes are the simulator's collider volumes, written in float32: the two agree to 3.9e-6 relative here, and 1e-5 is
    # tighter than a slab error of a micrometre in the half gap would make
    np.testing.assert_allclose(volumes, CRASHCHECK4_CUT["piece_volumes_m3"], rtol=1e-5)
    assert volumes[0] > volumes[1]  # the +normal side is the larger piece, as the record names it first


def test_a_piece_moved_rigidly_keeps_its_shape_and_its_points_follow_its_pose():
    cut = CRASHCHECK4_CUT
    at_cut = tr.piece_points_at_cut(cut, SIZE)
    M_cut = tr.cut_pose_matrix(cut)
    moved = _translation([0.01, 0.0, 0.0]) @ M_cut  # piece 1 translated by 1 cm along x, piece 0 left at the cut pose
    state = {"pieces": cut["pieces"], "mats": [M_cut, moved], "cut_count": 1}
    bodies = tr.visual_bodies_by_step([state], cut, SIZE)[0]
    np.testing.assert_allclose(bodies[0][1], at_cut[0], atol=1e-12)
    np.testing.assert_allclose(bodies[1][1], at_cut[1] + np.array([0.01, 0.0, 0.0]), atol=1e-12)
    assert [label for label, _ in bodies] == cut["pieces"]


def test_a_rotated_piece_turns_its_points_about_the_cut_pose():
    cut = _identity_cut(0.002)
    at_cut = tr.piece_points_at_cut(cut, SIZE)
    turn = np.eye(4)
    turn[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # 90 deg about z, about the origin
    state = {"pieces": cut["pieces"], "mats": [turn, np.eye(4)], "cut_count": 1}
    up = tr.visual_bodies_by_step([state], cut, SIZE)[0][0][1]
    np.testing.assert_allclose(up, at_cut[0] @ turn[:3, :3].T, atol=1e-12)


def test_the_box_before_a_cut_is_its_eight_corners_at_its_pose():
    M = _translation([0.1, -0.2, 0.3])
    M[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    bodies = tr.visual_bodies_by_step([{"box": M}], None, SIZE)[0]
    assert bodies[0][0] == "tofu box"
    quat = np.array([0.0, 0.0, np.sin(np.pi / 4.0), np.cos(np.pi / 4.0)])
    np.testing.assert_allclose(bodies[0][1], tb.tofu_vertices_world([0.1, -0.2, 0.3], quat, SIZE), atol=1e-12)


def test_a_second_cut_a_missing_state_and_an_unread_pose_are_not_measured():
    cut = _identity_cut()
    two_cuts = {"pieces": ["upper", "lower"], "mats": [np.eye(4), np.eye(4)], "cut_count": 2}
    box_nan = {"box": np.full((4, 4), np.nan)}
    piece_nan = {"pieces": ["upper", "lower"], "mats": [np.full((4, 4), np.nan), np.eye(4)], "cut_count": 1}
    out = tr.visual_bodies_by_step([two_cuts, None, box_nan, piece_nan], cut, SIZE)
    assert out == [None, None, None, None]


def test_the_visual_gap_is_not_measured_at_a_step_with_no_body_and_is_counted():
    gaps, parts, unmeasured, failed, first = tr.visual_gap_by_step(None, [None, None], [None, None], [None, None], [0, 1])
    assert np.isnan(gaps).all() and parts == [None, None]
    assert (unmeasured, failed, first) == (2, 0, None)


def test_the_record_is_over_the_measured_window_steps_with_its_part_and_its_phase():
    step_ticks = [0] * 12 + [1] * 12
    labels = ["S0", "P2b"]
    gaps = np.full(24, np.nan)
    parts = [None] * 24
    gaps[13], parts[13] = 0.0021, ("right", "Joint_05_v1_1", "tofu box")
    gaps[20], parts[20] = 0.0007, ("left", "Gripper_Jaw_02_v1_1", "tofu box")
    gaps[3], parts[3] = 0.0001, ("left", "Joint_01_1", "tofu box")  # outside the window: not a candidate
    rec, per_tick_mm, per_tick_link = tr.visual_penetration_record(gaps, parts, list(range(12, 24)), step_ticks, labels, 0, 0, None)
    assert rec["min_mm"] == pytest.approx(0.7) and rec["steps"] == 2 and rec["window_steps"] == 12
    assert rec["tick"] == 1 and rec["phase"] == "P2b"
    assert rec["part"] == "left:Gripper_Jaw_02_v1_1 vs tofu box" and rec["window_first_tick"] == 1
    assert np.isnan(per_tick_mm[0]) and per_tick_mm[1] == pytest.approx(0.7)
    assert per_tick_link == ["", "left:Gripper_Jaw_02_v1_1 vs tofu box"]


def test_an_empty_window_gives_steps_zero_and_no_minimum():
    rec, per_tick_mm, per_tick_link = tr.visual_penetration_record(np.full(24, np.nan), [None] * 24, [], [0] * 12 + [1] * 12, ["S0", "S0"],
                                                                   0, 0, None)
    assert rec["min_mm"] is None and rec["steps"] == 0 and rec["window_steps"] == 0 and rec["tick"] is None
    assert rec["window_first_tick"] is None and np.isnan(per_tick_mm).all() and per_tick_link == ["", ""]


def test_an_unmeasured_step_in_the_window_leaves_the_minimum_unchecked_but_keeps_the_per_tick_values():
    step_ticks = [0] * 12 + [1] * 12
    gaps = np.full(24, np.nan)
    parts = [None] * 24
    gaps[14], parts[14] = 0.0009, ("right", "Joint_05_v1_1", "tofu box")
    rec, per_tick_mm, _ = tr.visual_penetration_record(gaps, parts, list(range(12, 24)), step_ticks, ["S0", "P2b"], 1, 0, None)
    assert rec["min_mm"] is None and rec["steps"] == 1 and rec["unmeasured_steps"] == 1
    assert per_tick_mm[1] == pytest.approx(0.9)


@pytest.mark.skipif(not URDF.exists(), reason="the ElRobot URDF (research-1 files) is not on this machine")
def test_the_arms_at_rest_are_clear_of_a_tofu_far_away_and_a_link_inside_the_tofu_is_caught():
    robot = K.Robot(URDF)
    PL = ap.arm_link_poses(robot, np.zeros(7), 0.0, ik.BASE_WORLD_M["left"])
    PR = ap.arm_link_poses(robot, np.zeros(7), 0.0, ik.BASE_WORLD_M["right"])
    visual = ExactClearance(HULLS, shape="stl")
    far = tb.tofu_vertices_world([1.0, 1.0, 1.0], IDENTITY, SIZE)
    jaw = _place(visual.links["Gripper_Jaw_02_v1_1"], PL["Gripper_Jaw_02_v1_1"]).points
    inside = tb.tofu_vertices_world(jaw.mean(axis=0), IDENTITY, SIZE)  # the box centred on that jaw's visible mesh
    gaps, parts, unmeasured, failed, first = tr.visual_gap_by_step(visual, [PL, PL], [PR, PR], [[("tofu box", far)], [("tofu box", inside)]],
                                                                  [0, 1])
    assert unmeasured == 0 and failed == 0 and first is None
    assert gaps[0] > 0.5  # at rest, a metre from the tofu: not caught
    assert gaps[1] <= 0.0  # the visible mesh inside the tofu overlaps it, and the exact distance is then zero: caught
    assert parts[1][0] == "left" and parts[1][1] not in KNIFE_PARTS
    rec, _, _ = tr.visual_penetration_record(gaps, parts, [0, 1], [0, 0], ["P2b"], unmeasured, failed, first)
    assert rec["min_mm"] <= 0.0 and rec["phase"] == "P2b"
    # the knife is not in this measure: the nearest part is never one of the knife's
    d, nearest, _ = visual.distance_to_convex(PL, inside)
    assert nearest not in KNIFE_PARTS
