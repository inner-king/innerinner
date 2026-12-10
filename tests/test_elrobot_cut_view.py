# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the cut-face picture's camera (scripts/elrobot/twoarm/cut_view.py, coder 2, 2026-11-14; the code lead's GO 11). The camera
convention (the identity rotation looks along -z with +y up); the cut-face samples on the cut plane inside the cap and their normals; the blocking
rays against the occluders; the readable threshold; the joint choice of the hidden piece (choose_pair); and the real crash-check 4 pieces with the
board, the table and the pedestals at their poses: the camera is above the board, reads the other cut face readably (mean cosine at least 0.9),
and an occluder box around the chosen eye removes that eye. The render itself is the runner's and needs the GPU; nothing here renders."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import cut_view as cv  # noqa: E402
import tofu_record as tr  # noqa: E402

SIZE = (0.096315, 0.091836, 0.030)
# crash check 4's cut record (tofu_crashchecks/_crashcheck_4/episode.json, cut_log[0]), the fields the picture needs
CUT = {
    "plane_origin": [-0.03328492896542179, 0.1752207646001212, -0.009610442241287254],
    "plane_normal": [-0.008946586271686815, -0.9999505651589622, -0.004338874549364689],
    "half_gap_m": 0.0015999999940395355,
    "parent_pos": [0.018666435033082962, 0.15172581374645233, -0.04499940574169159],
    "parent_quat": [-3.801271304837428e-06, 6.706062549710623e-08, 0.7036780118942261, 0.7105190753936768],
    "parent_scale": [1.0, 1.0, 1.0],
    "pieces": ["half_tofu_box_0", "half_tofu_box_1"],
}
BOARD_TOP_Z = -0.07 + 0.01  # the board: centre (0, 0.18, -0.07), scale 0.30 x 0.26 x 0.02 m


def _box(lo, hi):
    return cv.box_points(lo, hi, pad=0.0)


def _grid(y, x_range, z_range, step=0.002):
    xs = np.arange(x_range[0], x_range[1] + step / 2, step)
    zs = np.arange(z_range[0], z_range[1] + step / 2, step)
    return np.array([(x, y, z) for x in xs for z in zs])


def _gap_boxes():
    top = _box([-0.05, 0.0016, -0.015], [0.05, 0.05, 0.015])
    bottom = _box([-0.05, -0.05, -0.015], [0.05, -0.0016, 0.015])
    return top, bottom


def _env_real():
    """The board, the table and the pedestals of the runner, as boxes at their poses (identity orientation)."""
    def centred(c, scale):
        c, h = np.asarray(c, float), np.asarray(scale, float) / 2.0
        return _box(c - h, c + h)
    return ([centred((0.0, 0.18, -0.07), (0.30, 0.26, 0.02)), centred((0.0, 0.2, -0.16), (1.2, 1.0, 0.16)),
             centred((0.10, 0.023, -0.04), (0.10, 0.068, 0.08)), centred((-0.10, 0.023, -0.04), (0.10, 0.068, 0.08))],
            ["board", "table", "pedestal_right", "pedestal_left"])


def test_the_identity_rotation_looks_along_minus_z_with_plus_y_up_so_the_convention_is_the_simulators():
    R = cv.look_rotation((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), up=(0.0, 1.0, 0.0))
    np.testing.assert_allclose(R, np.eye(3), atol=1e-12)


def test_a_look_rotation_points_the_camera_at_its_target_with_up_up_and_is_a_proper_rotation():
    eye, target = np.array([0.0, -1.0, 0.2]), np.array([0.0, 0.0, 0.0])
    R = cv.look_rotation(eye, target)
    forward = (target - eye) / np.linalg.norm(target - eye)
    np.testing.assert_allclose(R @ np.array([0.0, 0.0, -1.0]), forward, atol=1e-12)
    assert (R @ np.array([0.0, 1.0, 0.0]))[2] > 0.0
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)


def test_the_quaternion_is_the_same_rotation_as_the_matrix():
    eye, target = np.array([0.2, -0.3, 0.1]), np.array([0.0, 0.0, 0.0])
    np.testing.assert_allclose(Rot.from_quat(cv.look_quat_xyzw(eye, target)).as_matrix(), cv.look_rotation(eye, target), atol=1e-12)


def test_a_view_parallel_to_up_and_an_empty_one_are_refused():
    with pytest.raises(ValueError):
        cv.look_rotation((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    with pytest.raises(ValueError):
        cv.look_rotation((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def test_the_candidate_ring_is_on_the_radius_in_a_fixed_order():
    target = np.array([0.1, 0.2, 0.3])
    ring = cv.candidate_eyes(target, radius=0.3)
    assert len(ring) == 31 * 72
    np.testing.assert_allclose([np.linalg.norm(e - target) for e in ring], 0.3, atol=1e-12)
    np.testing.assert_allclose(cv.candidate_eyes(target, radius=0.3)[17], ring[17])


def test_the_default_radius_puts_the_ninety_one_mm_face_at_sixty_percent_of_the_front_lens_width():
    # the front camera: a 24 mm lens and a 20.995 mm horizontal aperture (the run's record), 224 px across; the face's long side is the
    # tofu's u_along_blade, 91.836 mm. At the default radius it fills 60% of the picture's width: 134 px at 0.683 mm a pixel
    half_width_m = cv.RING_RADIUS_M * (20.995 / 2.0) / 24.0
    fraction = 0.091836 / (2.0 * half_width_m)
    assert 0.58 <= fraction <= 0.62
    assert fraction * 224 == pytest.approx(134, abs=3)


def test_the_cut_face_samples_lie_on_the_cut_plane_inside_the_outline_of_each_cap():
    pieces = tr.piece_points_at_cut(CUT, SIZE)
    o, n, h = CUT["plane_origin"], np.asarray(CUT["plane_normal"]), CUT["half_gap_m"]
    nn = n / np.linalg.norm(n)
    for side, P in ((+1.0, pieces[0]), (-1.0, pieces[1])):
        S = cv.cap_samples_at_cut(P, o, n, h, side)
        assert len(S) > 0
        np.testing.assert_allclose((S - (np.asarray(o) + side * h * nn)) @ nn, 0.0, atol=1e-9)
        assert len(S) * cv.CAP_SPACING_M ** 2 == pytest.approx(0.091836 * 0.030, rel=0.25)  # the section across the blade


def test_the_cap_normals_point_out_of_each_piece_toward_the_gap_and_turn_with_the_piece():
    M = tr.cut_pose_matrix(CUT)
    n = np.asarray(CUT["plane_normal"], dtype=float)
    n = n / np.linalg.norm(n)
    at_cut = cv.cut_face_samples(CUT, SIZE, [M, M])
    np.testing.assert_allclose(at_cut["cap_normals"][0], -n, atol=1e-12)
    np.testing.assert_allclose(at_cut["cap_normals"][1], n, atol=1e-12)
    turn = np.eye(4)
    turn[:3, :3] = Rot.from_rotvec([0.0, 0.0, np.pi / 2.0]).as_matrix()
    turned = cv.cut_face_samples(CUT, SIZE, [turn @ M, M])
    np.testing.assert_allclose(turned["cap_normals"][0], turn[:3, :3] @ (-n), atol=1e-12)
    np.testing.assert_allclose(turned["cap_normals"][1], n, atol=1e-12)


def test_the_cut_face_samples_move_with_their_piece_and_keep_their_shape():
    M = tr.cut_pose_matrix(CUT)
    shift = np.eye(4)
    shift[:3, 3] = [0.01, -0.02, 0.005]
    at_cut = cv.cut_face_samples(CUT, SIZE, [M, M])
    moved = cv.cut_face_samples(CUT, SIZE, [shift @ M, M])
    np.testing.assert_allclose(moved["cap_samples"][0], at_cut["cap_samples"][0] + np.array([0.01, -0.02, 0.005]), atol=1e-12)
    np.testing.assert_allclose(moved["cap_samples"][1], at_cut["cap_samples"][1], atol=1e-12)


def test_a_segment_through_the_other_piece_is_blocked_and_one_through_the_gap_is_not():
    top, bottom = _gap_boxes()
    A, b = cv.hull_halfspaces(bottom)
    starts = _grid(0.0016, (-0.04, 0.04), (-0.01, 0.01))
    assert not cv.segments_blocked(starts, (0.3, 0.0, 0.0), A, b).any()
    assert cv.segments_blocked(starts, (0.0, -0.3, 0.0), A, b).all()


def test_from_the_middle_of_the_gap_both_faces_are_unhidden_but_edge_on_so_they_are_not_readable():
    top, bottom = _gap_boxes()
    cap_top = _grid(0.0016, (-0.045, 0.045), (-0.012, 0.012))
    cap_bottom = _grid(-0.0016, (-0.045, 0.045), (-0.012, 0.012))
    normals = [(0.0, -1.0, 0.0), (0.0, 1.0, 0.0)]
    view = cv.choose_view([top, bottom], ["top", "bottom"], [cap_top, cap_bottom], normals, candidates=[(0.3, 0.0, 0.0)])
    assert view["visible_fraction_any_angle"] == pytest.approx(1.0)
    assert view["visible_fraction"] == 0.0 and view["grazing_only"] is True
    assert view["blocked_samples_by_occluder"] == {"top": 0, "bottom": 0}


def test_the_readable_threshold_counts_a_face_seen_head_on_and_not_one_seen_at_a_grazing_angle():
    cap = _grid(0.0016, (-0.045, 0.045), (-0.012, 0.012))
    normals = [(0.0, -1.0, 0.0)]
    # no occluders: the only test is the angle. Straight in front of the cap, every sample is readable
    good = cv.choose_view([], [], [cap], normals, candidates=[(0.0, 0.0016 - 0.2, 0.0)])
    assert good["visible_fraction"] == pytest.approx(1.0)
    assert good["visible_fraction"] <= good["visible_fraction_any_angle"]
    assert good["mean_cos_of_visible"] >= cv.READABLE_COS_MIN and good["grazing_only"] is False
    # from the side, 20 mm off the cap's plane: seen, but not readable
    grazing = cv.choose_view([], [], [cap], normals, candidates=[(0.3, 0.0016 - 0.02, 0.0)])
    assert grazing["visible_fraction"] == 0.0
    assert grazing["visible_fraction_any_angle"] == pytest.approx(1.0) and grazing["grazing_only"] is True


def test_a_view_from_behind_a_cap_does_not_count_it_and_the_blocker_is_named():
    top, bottom = _gap_boxes()
    cap_top = _grid(0.0016, (-0.045, 0.045), (-0.012, 0.012))
    cap_bottom = _grid(-0.0016, (-0.045, 0.045), (-0.012, 0.012))
    normals = [(0.0, -1.0, 0.0), (0.0, 1.0, 0.0)]
    view = cv.choose_view([top, bottom], ["top", "bottom"], [cap_top, cap_bottom], normals, candidates=[(0.0, 0.3, 0.0)])
    assert view["visible_fraction"] == 0.0
    assert view["blocked_samples_by_occluder"]["top"] > 0  # the top piece lies between the bottom cap and this eye


def test_the_choice_hides_at_most_one_piece_and_reports_the_best_of_the_three_scenarios():
    top, bottom = _gap_boxes()
    cap_top = _grid(0.0016, (-0.045, 0.045), (-0.012, 0.012))
    cap_bottom = _grid(-0.0016, (-0.045, 0.045), (-0.012, 0.012))
    pair = cv.choose_pair([top, bottom], [cap_top, cap_bottom], [np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0])],
                          ["top", "bottom"], [], [])
    assert set(pair["scenarios"]) == {"none", "hide_top", "hide_bottom"}
    assert pair["hidden_piece"] in ("top", "bottom", None)
    assert pair["chosen"] == ("none" if pair["hidden_piece"] is None else f"hide_{pair['hidden_piece']}")
    best = max(pair["scenarios"].values(), key=lambda v: (v["visible_fraction"], v["mean_cos_of_visible"] or 0.0))
    assert pair["view"]["visible_fraction"] == best["visible_fraction"]


def test_the_real_crashcheck4_cut_faces_are_read_from_above_the_board_with_one_piece_hidden():
    M = tr.cut_pose_matrix(CUT)
    geo = cv.cut_face_samples(CUT, SIZE, [M, M])  # the pieces where they were made: the cut moment
    env, env_labels = _env_real()
    pair = cv.choose_pair(geo["hull_points"], geo["cap_samples"], geo["cap_normals"], geo["labels"], env, env_labels, env_top_z=BOARD_TOP_Z)
    view = pair["view"]
    assert pair["hidden_piece"] in CUT["pieces"]  # the chosen view hides one piece and reads the other's cut face
    assert view["visible_fraction"] == pytest.approx(1.0)
    assert view["mean_cos_of_visible"] >= 0.9
    assert view["eye_m"][2] >= BOARD_TOP_Z + cv.EYE_ABOVE_TOP_M - 1e-12  # above the board, not under it
    assert view["blocked_samples_by_occluder"].get("board", 0) == 0


def test_an_occluder_around_the_chosen_eye_removes_that_eye_and_keeps_the_clearance():
    M = tr.cut_pose_matrix(CUT)
    geo = cv.cut_face_samples(CUT, SIZE, [M, M])
    env, env_labels = _env_real()
    first = cv.choose_pair(geo["hull_points"], geo["cap_samples"], geo["cap_normals"], geo["labels"], env, env_labels, env_top_z=BOARD_TOP_Z)
    eye = np.asarray(first["view"]["eye_m"])
    lo, hi = eye - 0.06, eye + 0.06  # a box an arm's shell could be, standing where the camera was
    second = cv.choose_pair(geo["hull_points"], geo["cap_samples"], geo["cap_normals"], geo["labels"], env + [_box(lo, hi)],
                            env_labels + ["arm shell"], env_top_z=BOARD_TOP_Z)
    new_eye = np.asarray(second["view"]["eye_m"])
    d = np.maximum(np.maximum(lo - new_eye, 0.0), new_eye - hi)
    assert np.linalg.norm(d) >= cv.EYE_CLEARANCE_M - 1e-9  # the new camera keeps the clearance from that shell
    assert not np.allclose(new_eye, eye)


def test_one_accepted_cut_is_the_pictures_own_case_and_a_refused_attempt_is_not_a_cut():
    one = {"pieces": ["half_tofu_box_0", "half_tofu_box_1"], "L_max_mm": 94.77}
    assert cv.picture_absence([one]) is None
    assert cv.picture_absence([one, {"refused": "force below the threshold"}]) is None


def test_no_cut_and_only_refused_attempts_are_expected_absences_named_by_a_reason():
    assert cv.picture_absence([]) == "no cut was made"
    refused = cv.picture_absence([{"refused": "force below the threshold"}, {"refused": "no contact"}])
    assert refused == "no cut was made: the rule refused 2 attempt(s)"


def test_two_or_more_accepted_cuts_are_an_expected_absence_that_counts_them():
    two = [{"pieces": ["a", "b"]}, {"pieces": ["c", "d"]}]
    reason = cv.picture_absence(two)
    assert reason.startswith("2 cuts were made") and "second cut is not pictured" in reason
    assert cv.picture_absence(two + [{"pieces": ["e"]}]).startswith("3 cuts were made")
    assert cv.picture_absence(two + [{"refused": "x"}]).startswith("2 cuts were made")
