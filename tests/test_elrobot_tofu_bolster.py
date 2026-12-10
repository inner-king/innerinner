# SPDX-License-Identifier: Apache-2.0
"""CPU tests for scripts/elrobot/twoarm/tofu_bolster.py (coder 1, 2026-11-14; design 5.18): the tofu's corners in the world with yaw, the move
into the knife frame, the bolster clearance by hand (before, on and past the bolster face; under one rigid move of the knife and the tofu),
the tip reference x_0.5 and the tip and edge-lift clearances, the layout's edge points, the bolster path gap by hand (face, diagonal,
handle, overlap, three ticks), and the blade-axis deviation. Every input is synthetic; the layout file is read only when it is on this
machine, and then its edge points are checked against the blade's values."""

import json, os
import math
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import tofu_bolster as tb  # noqa: E402
from simfoundry.cutting.knife import KnifeGeometry  # noqa: E402

LAYOUT = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/layout_tofu.json'))
BLADE = KnifeGeometry(half_length=0.08, belly_length=0.064, tip_rise=0.016)  # the blade asset's values (research 2, line 195)
HX, HY, HZ = (0.5 * s for s in tb.TOFU_SIZE_M)
BOLSTER = {"x": [-0.012, 0.0], "y": [-0.006, 0.006], "z": [0.012, 0.045]}  # the layout's bolster_box_knife_m
HANDLE = {"x": [-0.122, -0.012], "y": [-0.008, 0.008], "z": [0.021, 0.045]}  # the layout's handle_box_knife_m
SEED = 20261114


def yaw_quat(deg):
    h = math.radians(deg) / 2.0
    return (0.0, 0.0, math.sin(h), math.cos(h))


def rigid(rng):
    Q, Rr = np.linalg.qr(rng.standard_normal((3, 3)))
    Q = Q * np.sign(np.diag(Rr))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    M = np.eye(4)
    M[:3, :3] = Q
    M[:3, 3] = rng.uniform(-0.2, 0.2, 3)
    return M


def pose_xyz(x=0.0, y=0.0, z=0.0):
    M = np.eye(4)
    M[:3, 3] = (x, y, z)
    return M


def tofu_box_knife(lo, hi):
    """The tofu's corners as a box in the knife frame (the knife frame is the world frame for these tests)."""
    return tb.box_corners({"x": [lo[0], hi[0]], "y": [lo[1], hi[1]], "z": [lo[2], hi[2]]})


# --- the tofu in the world, and the move into the knife frame ------------------------------------------------------------------------
def test_the_tofu_corners_at_yaw_zero_are_the_box_about_its_centre():
    c = np.array([0.1, 0.02, 0.05])
    V = tb.tofu_vertices_world(c, (0.0, 0.0, 0.0, 1.0))
    assert V.shape == (8, 3) and len({tuple(np.round(v, 12)) for v in V}) == 8
    np.testing.assert_allclose(V.min(axis=0), c - [HX, HY, HZ], atol=1e-12)
    np.testing.assert_allclose(V.max(axis=0), c + [HX, HY, HZ], atol=1e-12)


def test_at_yaw_ten_degrees_the_box_turns_about_its_centre_and_keeps_its_corner_distances():
    c = np.array([0.1, 0.02, 0.05])
    V = tb.tofu_vertices_world(c, yaw_quat(10.0))
    th = math.radians(10.0)
    spread = math.cos(th) * HX + math.sin(th) * HY  # the farthest corner's x offset after the turn, by hand
    assert V[:, 0].min() == pytest.approx(c[0] - spread, abs=1e-12)
    assert V[:, 0].max() == pytest.approx(c[0] + spread, abs=1e-12)
    dists = np.linalg.norm(V - c, axis=1)
    np.testing.assert_allclose(dists, math.sqrt(HX * HX + HY * HY + HZ * HZ), atol=1e-12)


def test_to_knife_frame_inverts_the_knife_pose():
    rng = np.random.default_rng(SEED)
    for _ in range(20):
        T = rigid(rng)
        P = rng.uniform(-0.3, 0.3, (9, 3))
        Pk = tb.to_knife_frame(P, T)
        np.testing.assert_allclose(Pk @ T[:3, :3].T + T[:3, 3], P, atol=1e-12)


def test_the_knife_frame_points_back_to_the_world_pose_at_the_origin():
    T = pose_xyz(0.2, -0.1, 0.05)
    np.testing.assert_allclose(tb.to_knife_frame([[0.2, -0.1, 0.05]], T), [[0.0, 0.0, 0.0]], atol=1e-15)


# --- the bolster clearance ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("min_x, want_mm", [(0.003, 3.0), (0.0, 0.0), (-0.002, -2.0)])
def test_the_bolster_clearance_is_positive_past_the_face_zero_on_it_and_negative_behind(min_x, want_mm):
    V = tofu_box_knife([min_x, -0.01, 0.0], [0.05, 0.01, 0.03])
    assert tb.bolster_clearance_mm(V) == pytest.approx(want_mm, abs=1e-9)


def test_the_bolster_face_position_shifts_the_clearance_by_its_offset():
    V = tofu_box_knife([0.003, -0.01, 0.0], [0.05, 0.01, 0.03])
    assert tb.bolster_clearance_mm(V, bolster_face_x_m=0.001) == pytest.approx(2.0, abs=1e-9)


def test_the_bolster_clearance_at_yaw_zero_and_ten_degrees_matches_the_hand_value():
    xc = 0.058  # the tofu's centre, in the knife frame, with the knife at the world origin
    V0 = tb.tofu_vertices_world([xc, 0.0, 0.0], yaw_quat(0.0))
    assert tb.bolster_clearance_mm(V0) == pytest.approx(1000.0 * (xc - HX), abs=1e-9)  # 9.842 mm
    th = math.radians(10.0)
    V10 = tb.tofu_vertices_world([xc, 0.0, 0.0], yaw_quat(10.0))
    want = 1000.0 * (xc - (math.cos(th) * HX + math.sin(th) * HY))  # 2.599 mm: the turn brings the far corner closer
    assert tb.bolster_clearance_mm(V10) == pytest.approx(want, abs=1e-9)
    assert tb.bolster_clearance_mm(V10) < tb.bolster_clearance_mm(V0)


def test_the_bolster_clearance_is_the_same_when_the_knife_and_the_tofu_move_together():
    rng = np.random.default_rng(SEED + 1)
    knife = pose_xyz(0.07, 0.01, 0.02)
    corners = tb.tofu_vertices_world([0.12, -0.01, 0.0], yaw_quat(7.0))
    base = tb.bolster_clearance_mm(tb.to_knife_frame(corners, knife))
    for _ in range(20):
        M = rigid(rng)  # the same rigid move of both: the knife-frame coordinates are unchanged
        moved = tb.bolster_clearance_mm(tb.to_knife_frame(corners @ M[:3, :3].T + M[:3, 3], M @ knife))
        assert moved == pytest.approx(base, abs=1e-9)


# --- the tip reference and the tip and edge-lift clearances --------------------------------------------------------------------------
def test_the_tip_reference_is_the_knife_frame_x_where_the_edge_stands_half_a_millimetre_up():
    x = tb.tip_reference_x_m(BLADE)
    # the edge starts its rise at x = 2 half - belly (0.096) and climbs as sqrt(height / tip_rise) of the belly
    closed_form = 2.0 * BLADE.half_length - BLADE.belly_length + BLADE.belly_length * math.sqrt(0.0005 / BLADE.tip_rise)
    assert closed_form == pytest.approx(0.1073137, abs=1e-7)
    assert x == pytest.approx(closed_form, abs=1e-9)
    assert x == pytest.approx(0.107314, abs=1e-4)
    assert float(BLADE.edge_height(x - BLADE.half_length)) == pytest.approx(0.0005, abs=1e-12)


@pytest.mark.parametrize("dx_mm, want_mm", [(-1.0, 1.0), (0.0, 0.0), (2.0, -2.0)])
def test_the_tip_clearance_is_positive_short_of_x_half_and_negative_past_it(dx_mm, want_mm):
    x_half = tb.tip_reference_x_m(BLADE)
    V = tofu_box_knife([0.0, -0.01, 0.0], [x_half + dx_mm / 1000.0, 0.01, 0.03])
    assert tb.tip_clearance_mm(V, BLADE) == pytest.approx(want_mm, abs=1e-9)


@pytest.mark.parametrize("far_x, want_mm", [(0.16, 16.0), (0.096, 0.0), (0.08, 0.0)])
def test_the_edge_lift_at_the_tofu_far_end_follows_the_edge_curve(far_x, want_mm):
    V = tofu_box_knife([0.0, -0.01, 0.0], [far_x, 0.01, 0.03])
    assert tb.edge_lift_at_tofu_tip_mm(V, BLADE) == pytest.approx(want_mm, abs=1e-6)


def test_the_edge_lift_at_x_half_is_half_a_millimetre():
    V = tofu_box_knife([0.0, -0.01, 0.0], [tb.tip_reference_x_m(BLADE), 0.01, 0.03])
    assert tb.edge_lift_at_tofu_tip_mm(V, BLADE) == pytest.approx(0.5, abs=1e-6)


def test_the_layout_edge_points_are_the_end_points_of_the_edge_curve():
    assert float(BLADE.edge_height(0.096 - BLADE.half_length)) == pytest.approx(0.0, abs=1e-15)  # the straight part ends here
    assert float(BLADE.edge_height(0.16 - BLADE.half_length)) == pytest.approx(0.016, abs=1e-15)  # the tip
    if not LAYOUT.exists():
        pytest.skip(f"{LAYOUT} is not on this machine")
    knife = json.loads(LAYOUT.read_text())["knife"]
    assert knife["edge_straight_knife_x_m"] == pytest.approx([0.0, 0.096], abs=1e-12)
    assert knife["edge_rises_to_tip_m"]["knife_x"] == pytest.approx(0.16, abs=1e-12)
    assert knife["edge_rises_to_tip_m"]["height"] == pytest.approx(0.016, abs=1e-12)
    assert knife["bolster_face_knife_x_m"] == pytest.approx(0.0, abs=1e-12)
    assert tb.tip_reference_x_m(BLADE) == pytest.approx(0.107314, abs=1e-4)


# --- the bolster path gap --------------------------------------------------------------------------------------------------------------
def test_the_path_gap_to_the_bolster_face_is_the_face_distance():
    # the tofu's near face is 3 mm past the bolster face (x = 0), and the two boxes overlap in y and z
    V = tofu_box_knife([0.003, -0.02, 0.0], [0.053, 0.02, 0.03])
    out = tb.bolster_path_gap_mm([np.eye(4)], V, {"bolster": BOLSTER, "handle": HANDLE})
    assert out["per_tick_mm"][0] == pytest.approx(3.0, abs=1e-9)
    assert out["part"] == ["bolster"] and out["min_mm"] == pytest.approx(3.0, abs=1e-9) and out["min_tick"] == 0


def test_the_path_gap_to_the_bolster_corner_is_the_diagonal_distance():
    # the nearest corners differ by (3, 4, 3) mm: sqrt(34) mm = 5.831 mm
    V = tofu_box_knife([0.003, 0.010, 0.048], [0.05, 0.05, 0.08])
    out = tb.bolster_path_gap_mm([np.eye(4)], V, {"bolster": BOLSTER, "handle": HANDLE})
    assert out["per_tick_mm"][0] == pytest.approx(math.sqrt(34.0), abs=1e-9)


def test_the_path_gap_to_the_handle_is_taken_when_the_tofu_sits_behind_the_bolster():
    # the tofu's near face is at x = -0.150; the handle's far face is at x = -0.122 and the bolster's at -0.012
    V = tofu_box_knife([-0.2, -0.01, 0.02], [-0.15, 0.01, 0.05])
    out = tb.bolster_path_gap_mm([np.eye(4)], V, {"bolster": BOLSTER, "handle": HANDLE})
    assert out["part"] == ["handle"] and out["per_tick_mm"][0] == pytest.approx(28.0, abs=1e-9)


def test_an_overlap_is_zero_and_the_smallest_tick_is_reported_over_three_ticks():
    V = tofu_box_knife([0.003, -0.02, 0.0], [0.053, 0.02, 0.03])  # 3 mm past the face, at the start
    seq = [pose_xyz(0.0), pose_xyz(0.002), pose_xyz(0.005)]  # the knife moves toward the tofu along x
    out = tb.bolster_path_gap_mm(seq, V, {"bolster": BOLSTER, "handle": HANDLE})
    np.testing.assert_allclose(out["per_tick_mm"], [3.0, 1.0, 0.0], atol=1e-9)
    assert out["min_mm"] == pytest.approx(0.0, abs=1e-12) and out["min_tick"] == 2
    assert out["part"] == ["bolster", "bolster", "bolster"]


def test_a_moving_tofu_is_taken_per_tick():
    V0 = tofu_box_knife([0.003, -0.02, 0.0], [0.053, 0.02, 0.03])
    V1 = tofu_box_knife([0.010, -0.02, 0.0], [0.060, 0.02, 0.03])  # the tofu has moved 7 mm further from the face
    out = tb.bolster_path_gap_mm([np.eye(4), np.eye(4)], np.stack([V0, V1]), {"bolster": BOLSTER, "handle": HANDLE})
    np.testing.assert_allclose(out["per_tick_mm"], [3.0, 10.0], atol=1e-9)
    assert out["min_tick"] == 0


# --- the blade's axis deviation -----------------------------------------------------------------------------------------------------
def test_the_blade_axis_deviation_is_the_projection_on_the_axis_not_the_offset_across_it():
    planned = np.zeros((4, 3))
    along = np.array([0.0, 1.2e-3, -2.5e-3, 0.4e-3])  # the deviation along the blade's axis, in metres
    actual = planned + np.stack([along, np.full(4, 5e-3), np.zeros(4)], axis=1)  # plus 5 mm across the axis, which does not count
    max_mm, tick = tb.blade_axis_deviation_mm(planned, actual, np.array([1.0, 0.0, 0.0]))
    assert max_mm == pytest.approx(2.5, abs=1e-9) and tick == 2


def test_the_blade_axis_deviation_uses_a_diagonal_axis():
    axis = np.array([0.6, 0.8, 0.0])
    planned = np.zeros((2, 3))
    actual = np.array([[0.0, 0.0, 0.0], [0.6e-3 * 2.0, 0.8e-3 * 2.0, 0.0]])  # a 2 mm move along the axis
    max_mm, tick = tb.blade_axis_deviation_mm(planned, actual, axis)
    assert max_mm == pytest.approx(2.0, abs=1e-9) and tick == 1


# --- input checks -----------------------------------------------------------------------------------------------------------------
def test_malformed_inputs_are_refused():
    with pytest.raises(ValueError):
        tb.tofu_vertices_world([0.0, 0.0, 0.0], (0.0, 0.0, 0.0, 0.0))  # a zero quaternion
    with pytest.raises(ValueError):
        tb.to_knife_frame([[0.0, 0.0, 0.0]], 2.0 * np.eye(4))  # a scaled matrix is not a pose
    with pytest.raises(ValueError):
        tb.box_corners({"x": [0.1, 0.0], "y": [0.0, 1.0], "z": [0.0, 1.0]})  # lo above hi
    with pytest.raises(ValueError):
        tb.tip_reference_x_m(KnifeGeometry(half_length=0.08))  # no belly: the edge never rises
    with pytest.raises(ValueError):
        tb.bolster_path_gap_mm([], np.zeros((8, 3)), {"bolster": BOLSTER, "handle": HANDLE})
    with pytest.raises(ValueError):
        tb.blade_axis_deviation_mm(np.zeros((2, 3)), np.zeros((2, 3)), np.array([2.0, 0.0, 0.0]))  # not a unit axis
    with pytest.raises(ValueError):
        tb.blade_axis_deviation_mm(np.zeros((2, 3)), np.zeros((3, 3)), np.array([1.0, 0.0, 0.0]))  # shapes differ
