# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The press plate's edge sag (scripts/elrobot/twoarm/t2_edge_sag.py, W6b, coder 1, 2026-11-15; request 덧붙임 2). CPU only.

The plate sits at the origin with yaw 0 in these tests, so the plate frame's u and v are the kitchen's x and y in mm. The boundary
values are chosen where the millimetre conversions are exact (checked: 1e3 * -0.0094 == -9.4, 1e3 * 0.003 == 3.0, -9.4 - 1e3 * -0.0114
== 2.0).
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_edge_sag as S  # noqa: E402
import t2_mpm_tofu as M  # noqa: E402  (the solver's world -> solver frame, for the frame test)

EXPECTED = {"minus_v": 8.0, "minus_u": 8.0}
CENTRE = np.zeros(3)
YAW = 0.0


def pt(x_mm, y_mm, z_mm):
    """A kitchen point from millimetres (the plate at the origin, yaw 0)."""
    return [x_mm * 1e-3, y_mm * 1e-3, z_mm * 1e-3]


def make(points_mm, expected=EXPECTED, knife=None):
    """An EdgeSag for the reference points (x, y, z in mm), and the reference positions."""
    P = np.array([pt(*p) for p in points_mm])
    return S.EdgeSag(P, CENTRE, YAW, expected, knife_plane=knife, ref_step=1000), P


def z_down(ed, P, sags_mm):
    """The chosen particles' z at a tick: each sags by sags_mm[index] (down is +) from its reference height."""
    return np.array([P[i, 2] - sags_mm[i] * 1e-3 for i in ed.indices])


# -- the bands and the top layer ------------------------------------------------------------------------


def test_the_minus_v_band_takes_the_top_layer_with_abs_u_at_most_3_and_v_below_minus_9_4():
    pts = [(0.0, -12.0, 0.0), (1.0, -15.0, 0.0),  # in the band, the top layer
           (0.0, -20.0, -2.0),  # in the band, but 2 mm below the layer
           (3.5, -12.0, 0.0),  # |u| > 3: not in the band
           (0.0, -9.0, 0.0)]  # v above -9.4: not in the band
    ed, _ = make(pts)
    assert ed.bands["minus_v"].tolist() == [0, 1]


def test_the_minus_u_band_takes_abs_v_at_most_9_4_and_u_below_minus_3():
    pts = [(-8.0, 0.0, 0.0), (-9.0, 5.0, 0.0),  # in the band, the top layer
           (-8.0, 0.0, -2.0),  # in the band, 2 mm below the layer
           (-8.0, 9.5, 0.0),  # |v| > 9.4: not in the band
           (-2.0, 0.0, 0.0)]  # u above -3: not in the band
    ed, _ = make(pts)
    assert ed.bands["minus_u"].tolist() == [0, 1]


def test_the_band_limits_are_inclusive_for_the_abs_limits_and_strict_for_the_edge_limits():
    # |u| = 3.0 is in the -v band (<=); v = -9.4 is not (strict <); |v| = 9.4 is in the -u band (<=); u = -3.0 is not (strict <).
    pts = [(3.0, -20.0, 0.0), (0.0, -9.4, 0.0), (-20.0, 9.4, 0.0), (-3.0, 0.0, 0.0)]
    ed, _ = make(pts)
    assert ed.bands["minus_v"].tolist() == [0]
    assert ed.bands["minus_u"].tolist() == [2]


def test_the_top_layer_is_1_mm_below_the_bands_highest_particle():
    pts = [(0.0, -12.0, 0.0), (0.0, -14.0, -0.9), (0.0, -16.0, -1.1)]
    ed, _ = make(pts)
    assert ed.bands["minus_v"].tolist() == [0, 1]  # 0.9 mm below is in the layer, 1.1 mm below is not


def test_the_top_layer_keeps_its_particles_under_0_2_mm_of_placement_jitter_on_the_layer():
    sheet = [(0.0, -12.0, 0.0), (1.0, -14.0, 0.0)]
    lower = [(0.0, -16.0, -2.0)]
    base, _ = make(sheet + lower)
    for jitter in (-0.2, 0.2):
        jittered, _ = make([(x, y, z + jitter) for x, y, z in sheet] + lower)
        assert jittered.bands["minus_v"].tolist() == base.bands["minus_v"].tolist() == [0, 1]


def test_the_layer_is_taken_from_the_bands_own_highest_particle_not_the_foods():
    pts = [(0.0, -12.0, 0.0), (0.0, -20.0, 2.0), (5.0, 0.0, 9.0)]
    ed, _ = make(pts)
    assert ed.bands["minus_v"].tolist() == [1]  # the band's own top is at 2 mm; the food's top (9 mm, outside the band) is no reference


# -- the sag ---------------------------------------------------------------------------------------------


def test_the_sag_is_positive_when_a_particle_goes_down_from_its_own_reference_height():
    ed, P = make([(0.0, -12.0, 0.0), (1.0, -13.0, 0.0)])
    row = ed.record(3, z_down(ed, P, {0: 0.3, 1: 0.1}))
    assert row["bands"]["minus_v"]["max"] == pytest.approx(0.3)  # down is +
    assert row["bands"]["minus_v"]["mean"] == pytest.approx(0.2)


def test_a_particle_that_rises_gives_a_negative_sag():
    ed, P = make([(0.0, -12.0, 0.0)])
    row = ed.record(0, z_down(ed, P, {0: -0.4}))
    assert row["bands"]["minus_v"]["max"] == pytest.approx(-0.4)


def test_the_near_group_is_within_2_mm_of_the_plate_edge_and_the_face_group_within_2_mm_of_the_farthest():
    # d = distance from the plate's -v edge (v = -9.4): 0.5 and 1.5 are near; 5.0 is neither; the farthest is 10.0 and its face
    # is d >= 8.0, so 10.0 and 9.0 are in the face.
    pts = [(0.0, -9.9, 0.0), (0.0, -10.9, 0.0), (0.0, -14.4, 0.0), (0.0, -19.4, 0.0), (0.0, -18.4, 0.0)]
    ed, P = make(pts)
    sags = {0: 0.1, 1: 0.3, 2: 0.7, 3: 1.0, 4: 0.9}
    row = ed.record(0, z_down(ed, P, sags))
    b = row["bands"]["minus_v"]
    assert b["near"] == pytest.approx(np.mean([0.1, 0.3]))
    assert b["face"] == pytest.approx(np.mean([1.0, 0.9]))


def test_the_near_edge_is_inclusive_at_2_mm_and_exclusive_just_above():
    pts = [(0.0, -11.4, 0.0), (0.0, -11.45, 0.0), (0.0, -20.0, 0.0)]  # d = 2.0 exactly, 2.05, and 10.6
    ed, P = make(pts)
    row = ed.record(0, z_down(ed, P, {0: 0.2, 1: 0.8, 2: 0.0}))
    assert row["bands"]["minus_v"]["near"] == pytest.approx(0.2)  # only the particle at 2.0 mm


def test_the_nan_rule_keeps_an_empty_stat_nan_and_never_zero():
    ed, P = make([(0.0, -12.0, 0.0)])  # d = 2.6: nothing within 2 mm of the edge
    row = ed.record(0, z_down(ed, P, {0: 0.1}))
    assert math.isnan(row["bands"]["minus_v"]["near"])


# -- the length and the axis check ---------------------------------------------------------------------


def test_the_length_is_the_farthest_distance_plus_one_mm():
    ed, _ = make([(0.0, -9.4 - 6.99, 0.0)])  # d = 6.99
    summary = ed.summary([], 0)
    assert summary["minus_v"]["length_mm"] == pytest.approx(7.99)


def test_the_axis_check_boundary_is_at_2_mm_from_the_expected_edge():
    for d_far, ok in ((8.99, True), (9.02, False)):  # lengths 9.99 and 10.02 against an expected 8: 1.99 and 2.02 mm
        ed, _ = make([(0.0, -9.4 - d_far, 0.0), (-8.0, 0.0, 0.0)], expected={"minus_v": 8.0, "minus_u": 6.0})
        summary = ed.summary([], 0)
        assert summary["minus_v"]["axis_ok"] is ok, d_far
        assert summary["axis_check"] is ok


def test_a_band_with_no_particles_has_no_keys_and_the_axis_check_is_false():
    ed, _ = make([(0.0, -12.0, 0.0)])
    summary = ed.summary([], 0)
    assert "minus_u" not in summary and "minus_v" in summary
    assert summary["axis_check"] is False


def test_the_expected_edge_distances_are_required():
    with pytest.raises(ValueError, match="minus_v"):
        S.EdgeSag(np.zeros((1, 3)), CENTRE, YAW, {"minus_v": 8.0})


# -- the far group ---------------------------------------------------------------------------------------


def test_the_far_group_is_20_mm_from_the_footprint_and_10_mm_from_the_knife_plane_with_the_top_layer():
    knife = (np.array([0.5, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))  # the plane x = 500 mm
    pts = [(30.0, 0.0, 5.0), (30.0, 0.0, 4.0), (10.0, 0.0, 5.0), (25.0, 0.0, 5.0)]
    # 30.0 and 25.0 are 27 and 22 mm from the footprint and far from the knife plane; 10.0 is 7 mm from it (out);
    # 30.0 at 4.0 mm is below the far layer (the top is 5.0; the layer is above 4.0).
    ed, _ = make(pts, knife=knife)
    assert ed.far.tolist() == [0, 3]


def test_a_far_particle_nearer_than_10_mm_to_the_knife_plane_is_out():
    knife = (np.array([0.0205, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))  # the plane 20.5 mm from the particle at x = 30 mm: 9.5 mm
    ed, _ = make([(30.0, 0.0, 0.0)], knife=knife)
    assert ed.far.tolist() == []


def test_without_a_knife_plane_the_far_group_is_empty_and_has_no_key():
    ed, _ = make([(30.0, 0.0, 0.0)], knife=None)
    assert len(ed.far) == 0
    assert "far" not in ed.summary([], 0)


# -- the arrays, the window and the summary ---------------------------------------------------------------


def test_the_arrays_are_t_by_2_by_4_and_nan_outside_the_window_and_for_empty_bands():
    ed, P = make([(0.0, -12.0, 0.0), (1.0, -14.0, 0.0)])
    ed.record(0, z_down(ed, P, {0: 0.1, 1: 0.1}))
    ed.record(1, z_down(ed, P, {0: 0.5, 1: 0.5}), in_window=False)
    per, far = ed.npz_arrays(3)
    assert per.shape == (3, 2, 4) and far.shape == (3,)
    assert per[0, 0, 0] == pytest.approx(0.1) and per[0, 0, 1] == pytest.approx(0.1)  # max and mean
    assert np.isnan(per[1]).all() and np.isnan(per[2]).all()  # outside the window, and the unrecorded tick
    assert np.isnan(per[0, 1]).all()  # minus_u is empty: NaN, not zero


def test_the_gate_and_r3b_end_summaries_average_the_window_rows_and_take_the_end_row():
    ed, P = make([(0.0, -12.0, 0.0), (1.0, -14.0, 0.0)])
    for t, s in ((2, 0.1), (3, 0.3), (4, 0.5), (5, 0.7), (6, 2.0)):
        ed.record(t, z_down(ed, P, {0: s, 1: s}))
    summary = ed.summary(gate_rows=[2, 3, 4, 5], r3b_end_row=6,
                         phase_of_row={2: "P4", 3: "P4", 4: "P4", 5: "P4", 6: "R3b"})
    assert summary["minus_v"]["gate"]["max"] == pytest.approx(np.mean([0.1, 0.3, 0.5, 0.7]))
    assert summary["minus_v"]["r3b_end"]["max"] == pytest.approx(2.0)
    press_max = summary["minus_v"]["press_max"]
    assert press_max["mm"] == pytest.approx(2.0) and press_max["tick"] == 6 and press_max["phase"] == "R3b"


def test_the_summary_is_json_and_has_the_request_s_keys():
    ed, P = make([(0.0, -12.0, 0.0), (0.0, -30.0, 0.0), (-8.0, 0.0, 0.0)])
    ed.record(0, z_down(ed, P, {0: 0.2, 1: 0.2, 2: 0.2}))
    summary = ed.summary(gate_rows=[0], r3b_end_row=0)
    json.dumps(summary, allow_nan=False)
    assert set(summary) >= {"ref_step", "axis_check", "minus_v", "minus_u"}
    assert set(summary["minus_v"]) >= {"n", "length_mm", "gate", "r3b_end", "press_max", "axis_ok"}


def test_a_tick_with_the_wrong_number_of_chosen_z_values_is_refused():
    ed, _ = make([(0.0, -12.0, 0.0)])
    with pytest.raises(ValueError, match="chosen z"):
        ed.record(0, np.zeros(5))


def test_a_layer_particle_below_the_bands_top_is_measured_from_its_own_reference_height():
    # both are in the top layer (within 1 mm); the second is 0.5 mm lower. Its sag is from its own reference, not the highest one.
    ed, P = make([(0.0, -12.0, 0.0), (1.0, -14.0, -0.5)])
    assert ed.bands["minus_v"].tolist() == [0, 1]
    row = ed.record(0, z_down(ed, P, {0: 0.2, 1: 0.2}))
    assert row["bands"]["minus_v"]["max"] == pytest.approx(0.2)
    assert row["bands"]["minus_v"]["mean"] == pytest.approx(0.2)


def test_the_far_rectangle_limit_is_inclusive_at_20_mm_exactly():
    knife = (np.array([0.5, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    ed, _ = make([(23.0, 0.0, 0.0), (22.9, 0.0, 0.0)], knife=knife)  # 23.0 is 20.0 mm from the rectangle; 22.9 is 19.9
    assert ed.far.tolist() == [0]


def test_the_near_and_face_limits_hold_to_within_a_hundredth_of_a_mm_at_2_mm():
    # the float distances cannot land on 2.0 exactly, so the limits are checked with 0.01 mm on each side
    # d: 1.99 (near, sag 1), 2.01 (not near, sag 5), 9.0 and 10.0 (face, sag 0), 8.01 (face: 8.01 >= 10.0 - 2.0, sag 7)
    # and 7.9 (not in the face, sag 100)
    pts = [(0.0, -9.4 - 1.99, 0.0), (0.0, -9.4 - 2.01, 0.0), (0.0, -9.4 - 9.0, 0.0), (0.0, -9.4 - 10.0, 0.0),
           (0.0, -9.4 - 8.01, 0.0), (0.0, -9.4 - 7.9, 0.0)]
    ed, P = make(pts)
    sags = {0: 1.0, 1: 5.0, 2: 0.0, 3: 0.0, 4: 7.0, 5: 100.0}
    row = ed.record(0, z_down(ed, P, sags))
    b = row["bands"]["minus_v"]
    assert b["near"] == pytest.approx(1.0)  # 1.99 mm in, 2.01 mm out
    assert b["face"] == pytest.approx(np.mean([0.0, 0.0, 7.0]))  # 9.0, 10.0 and 8.01 in; 7.9 out


def test_the_near_limit_is_exact_at_2_mm_in_whole_micrometres():
    pts = [(0.0, -11.4, 0.0), (0.0, -11.401, 0.0), (0.0, -20.0, 0.0)]  # d = 2.000 mm (in), 2.001 mm (out), and 10.6 mm
    ed, P = make(pts)
    row = ed.record(0, z_down(ed, P, {0: 0.2, 1: 0.8, 2: 0.0}))
    assert row["bands"]["minus_v"]["near"] == pytest.approx(0.2)


def test_the_face_limit_is_exact_at_2_mm_below_the_farthest():
    pts = [(0.0, -19.4, 0.0), (0.0, -17.4, 0.0), (0.0, -17.399, 0.0)]  # 10.0 mm (farthest), 8.0 mm (in), 7.999 mm (out)
    ed, P = make(pts)
    row = ed.record(0, z_down(ed, P, {0: 0.0, 1: 4.0, 2: 100.0}))
    assert row["bands"]["minus_v"]["face"] == pytest.approx((0.0 + 4.0) / 2)  # the 10.0 and 8.0 mm particles only


def test_the_axis_limit_is_exact_at_2_mm_with_a_length_of_10_mm_against_8():
    ed, _ = make([(0.0, -18.4, 0.0), (-8.0, 0.0, 0.0)], expected={"minus_v": 8.0, "minus_u": 6.0})  # d = 9.0 -> length 10.0
    assert ed.summary([], 0)["minus_v"]["axis_ok"] is True
    ed2, _ = make([(0.0, -18.401, 0.0), (-8.0, 0.0, 0.0)], expected={"minus_v": 8.0, "minus_u": 6.0})  # 2.001 mm: out
    assert ed2.summary([], 0)["minus_v"]["axis_ok"] is False


# -- the plate turned (yaw != 0) ------------------------------------------------------------------------------
# A plate-frame point (u, v) of a plate turned by yaw is centre + Rz(yaw) @ (u, v), written here with the rotation matrix. A sign error
# in the module's (uh, vh) is the identity at yaw 0, so only these tests (and the frame test below) can see it.

YAW_CENTRE = np.array([0.1, 0.2, 0.0])
PLATE_CASES = [
    (0.0, -12.0, 0.0), (1.0, -15.0, 0.0),  # the -v band: the top layer
    (0.0, -20.0, -2.0),  # the -v band, 2 mm below the layer
    (3.5, -12.0, 0.0),  # |u| > 3: not in the -v band
    (0.0, -9.0, 0.0),  # v above -9.4: not in the -v band
    (-8.0, 0.0, 0.0), (-9.0, 5.0, 0.0),  # the -u band: the top layer
    (-8.0, 0.0, -2.0),  # the -u band, 2 mm below the layer
    (-8.0, 9.5, 0.0),  # |v| > 9.4: not in the -u band
    (-2.0, 0.0, 0.0),  # u above -3: not in the -u band
]


def kitchen_turned(u_mm, v_mm, z_mm, yaw_rad, centre=YAW_CENTRE):
    """The point of a plate-frame (u, v, z) in mm, for a plate turned by yaw about z and placed at centre [m]."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return [centre[0] + 1e-3 * (u_mm * c - v_mm * s), centre[1] + 1e-3 * (u_mm * s + v_mm * c), centre[2] + 1e-3 * z_mm]


@pytest.mark.parametrize("yaw_deg", [30.0, -20.0, 90.0, 200.0])
def test_the_bands_follow_the_plate_when_it_is_turned(yaw_deg):
    yaw = math.radians(yaw_deg)
    P = np.array([kitchen_turned(u, v, z, yaw) for u, v, z in PLATE_CASES])
    ed = S.EdgeSag(P, YAW_CENTRE, yaw, EXPECTED)
    assert ed.bands["minus_v"].tolist() == [0, 1]
    assert ed.bands["minus_u"].tolist() == [5, 6]


@pytest.mark.parametrize("yaw_deg", [30.0, -20.0])
def test_a_turned_plate_gives_the_same_bands_far_group_and_sags_as_the_plate_at_yaw_zero(yaw_deg):
    yaw = math.radians(yaw_deg)
    knife = (np.array([0.5, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    cases = PLATE_CASES + [(30.0, 0.0, 5.0), (10.0, 0.0, 5.0)]  # 27 mm from the footprint (far); 7 mm (not far)
    flat = np.array([kitchen_turned(u, v, z, 0.0, centre=np.zeros(3)) for u, v, z in cases])
    turned = np.array([kitchen_turned(u, v, z, yaw) for u, v, z in cases])
    ref = S.EdgeSag(flat, np.zeros(3), 0.0, EXPECTED, knife_plane=knife)
    rot = S.EdgeSag(turned, YAW_CENTRE, yaw, EXPECTED, knife_plane=knife)
    assert ref.bands["minus_v"].tolist() == rot.bands["minus_v"].tolist() == [0, 1]
    assert ref.bands["minus_u"].tolist() == rot.bands["minus_u"].tolist() == [5, 6]
    assert ref.far.tolist() == rot.far.tolist() == [len(cases) - 2]
    sags = {i: 0.1 * (i + 1) for i in range(len(cases))}
    ref.record(0, z_down(ref, flat, sags))
    rot.record(0, z_down(rot, turned, sags))
    a, fa = ref.npz_arrays(1)
    b, fb = rot.npz_arrays(1)
    assert np.isfinite(a[0, 0, :2]).all() and np.isfinite(a[0, 1, :2]).all()  # max and mean of both bands are recorded
    np.testing.assert_allclose(a, b, equal_nan=True, atol=1e-12)  # near stays NaN where no particle is within 2 mm, the same in both
    np.testing.assert_allclose(fa, fb, equal_nan=True, atol=1e-12)


@pytest.mark.parametrize("a_deg, t_m", [(25.0, (0.3, -0.1, 0.05)), (-40.0, (-0.2, 0.25, -0.03))])
def test_the_bands_and_sags_are_the_same_in_the_solver_frame_through_t2_mpm_tofu_frame(a_deg, t_m):
    # The solver's frame is a rigid map solver_from_world = [Rz(a) | t]. A plate of yaw_s in the solver frame is a plate of yaw_s - a in
    # the kitchen (the u axis turns with the frame). The bands, far group and sags must not depend on which frame they are read in.
    a = math.radians(a_deg)
    m = np.eye(4)
    m[:3, :3] = [[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]]
    m[:3, 3] = t_m
    F = M.Frame(m)
    centre_s = np.array([0.05, -0.02, 0.01])
    yaw_s = math.radians(40.0)
    knife_point_s = np.array([0.5, -0.2, 0.1])
    knife_normal_s = np.array([0.6, 0.8, 0.0])
    cases = PLATE_CASES + [(30.0, 0.0, 5.0), (10.0, 0.0, 5.0)]
    P_s = np.array([kitchen_turned(u, v, z, yaw_s, centre=centre_s) for u, v, z in cases])
    P_w = F.to_world(P_s)
    centre_w = F.to_world(centre_s[None])[0]
    yaw_w = yaw_s - a
    knife_point_w = F.to_world(knife_point_s[None])[0]
    knife_normal_w = F.world_from_solver[:3, :3] @ knife_normal_s
    solver = S.EdgeSag(P_s, centre_s, yaw_s, EXPECTED, knife_plane=(knife_point_s, knife_normal_s))
    world = S.EdgeSag(P_w, centre_w, yaw_w, EXPECTED, knife_plane=(knife_point_w, knife_normal_w))
    assert solver.bands["minus_v"].tolist() == world.bands["minus_v"].tolist() == [0, 1]
    assert solver.bands["minus_u"].tolist() == world.bands["minus_u"].tolist() == [5, 6]
    assert solver.far.tolist() == world.far.tolist() == [len(cases) - 2]
    sags = {i: 0.1 * (i + 1) for i in range(len(cases))}
    solver.record(0, z_down(solver, P_s, sags))
    world.record(0, z_down(world, P_w, sags))
    a_arr, fa = solver.npz_arrays(1)
    b_arr, fb = world.npz_arrays(1)
    np.testing.assert_allclose(a_arr, b_arr, equal_nan=True, atol=1e-9)
    np.testing.assert_allclose(fa, fb, equal_nan=True, atol=1e-9)


def test_the_far_distance_from_the_footprint_is_euclidean_at_a_corner_not_the_larger_side():
    # A corner point 15 mm beyond the footprint in both u and v is 21.2 mm from it (Euclidean): far. The larger of the two sides is 15 mm
    # (not far), so a maximum in place of the hypot is caught here.
    knife = (np.array([0.5, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))  # the knife plane far from every point
    ed, _ = make([(18.0, 24.4, 5.0)], knife=knife)  # |u| = 3 + 15, |v| = 9.4 + 15
    assert ed.far.tolist() == [0]


def _contains_null(obj):
    if obj is None:
        return True
    if isinstance(obj, dict):
        return any(_contains_null(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_null(v) for v in obj)
    return False


def test_a_key_with_no_source_is_left_out_and_the_summary_has_no_null():
    # Two particles 2.6 mm and 4 mm from the -v edge: nothing within 2 mm, so the near stat has no source at any tick.
    ed, P = make([(0.0, -12.0, 0.0), (0.0, -13.4, 0.0)])
    ed.record(0, z_down(ed, P, {0: 0.1, 1: 0.2}))
    summary = ed.summary(gate_rows=[0], r3b_end_row=None)  # no R3b row either
    assert "near" not in summary["minus_v"]["gate"] and "mean" in summary["minus_v"]["gate"]
    assert "r3b_end" not in summary["minus_v"]
    assert "press_max" in summary["minus_v"] and "phase" not in summary["minus_v"]["press_max"]  # no phase_of_row given
    assert not _contains_null(summary)
    json.dumps(summary, allow_nan=False)


def test_a_summary_with_no_gate_rows_has_no_gate_key_and_no_far_key_without_a_far_particle():
    ed, P = make([(0.0, -12.0, 0.0)])
    ed.record(0, z_down(ed, P, {0: 0.1}))
    summary = ed.summary(gate_rows=[], r3b_end_row=0)
    assert "gate" not in summary["minus_v"] and summary["minus_v"]["r3b_end"]["max"] == pytest.approx(0.1)
    assert "far" not in summary and not _contains_null(summary)
