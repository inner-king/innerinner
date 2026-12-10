# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the pure parts of the T2 runner (scripts/elrobot/twoarm/t2_runtime.py, W5-1, coder 1, 2026-11-15).

The frames (rig, kitchen, solver), the pedestal and cart boxes, the press plate's pose from the left hand, the controller's
observation from the 12 steps, the solver's frame, and the blow-up facts. The pose and frame tests use the real arm model
(elrobot_kin.Robot, arm_ik) and the real layout and cart files; they skip where those files are not on this machine, and
each of them checks the file's sha256 first. No simulator is imported.
"""

import hashlib, os
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import arm_ik as ik  # noqa: E402
import elrobot_kin as K  # noqa: E402
import press_control_mpm as pcm  # noqa: E402
import t2_runtime as T  # noqa: E402
import tofu_layout as tl  # noqa: E402
from simfoundry.cutting.two_tool_cosim import TwoToolStep  # noqa: E402

LAYOUT_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout_kitchen/stage2_board80_y0102_20261115/y0102_D020_psi180_lat30_lean20_d22/layout.json'
))
LAYOUT_SHA = "f81b6610aecea2f3c205b97753ab510417412b73ef205578601bbe3fb1fba3c6"
CART_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout_kitchen/stage2_board80_20261114/cart_D020.json'))
CART_SHA = "1a42ad82becf6a9f"  # the first 16 hex digits
needs_real = pytest.mark.skipif(not (LAYOUT_FILE.exists() and CART_FILE.exists()),
                                reason="the kitchen layout and the cart file are not on this machine")

# The coordinator's rig placement and the numbers the tests expect (the code reads the cart file for the placement).
TX, BASE_Y, PEDESTAL_TOP = -0.2289, -0.2516, 0.07104
BOARD_TOP_RIG = -0.06
CART = {"tx": TX, "base_y": BASE_Y, "cart_top_z": 0.0, "cart_x": [-0.4289, -0.0289], "cart_front_y": -0.3123,
        "cart_back_y": -0.195, "cart_floor_z": -0.91543}
LAYOUT_SYNTH = {"t2_candidate": {"board_top_z_rig_m": BOARD_TOP_RIG,
                                 "stale_t1_keys": ["clearance", "left_press.press", "randomisation.definition_B"]}}
UM = 1.0e-6  # one micrometre, in metres
MM_0_05 = 5.0e-5  # 0.05 mm, the tolerance the lead set for the plate and the solver frame


def _layout():
    lay, sha = tl.load_layout(LAYOUT_FILE)
    assert sha == LAYOUT_SHA, "the layout file is not the one the runner pins"
    return lay


def _cart_file():
    raw = CART_FILE.read_bytes()
    assert hashlib.sha256(raw).hexdigest().startswith(CART_SHA), "the cart file is not the one the placement was read from"
    return json.loads(raw)


def _robot():
    return K.Robot()


def _step(force_applied=None, rest="", press=None, advanced=True):
    """A TwoToolStep as the coupling gives it; ``press`` is the plate's reaction on the plate (world frame) or None."""
    if rest == "" and not advanced:
        rest = "not_near"
    press_force = None if press is None else np.asarray(press, dtype=float)
    return TwoToolStep(force=np.zeros(3), moment=np.zeros(3), point=np.zeros(3), advanced=advanced,
                       force_applied=None, moment_applied=None, rest_reason=rest, press_force=press_force)


# -- 0. the layout's stale keys ---------------------------------------------------------------


def test_the_layout_keys_that_hold_t1_numbers_are_refused_and_the_t2_keys_are_read():
    lay = LAYOUT_SYNTH
    assert T.layout_get(lay, "t2_candidate.board_top_z_rig_m") == BOARD_TOP_RIG
    with pytest.raises(T.LayoutKeyError, match="clearance"):
        T.layout_get(lay, "clearance.left_approach")
    with pytest.raises(T.LayoutKeyError):
        T.layout_get(lay, "randomisation.definition_B.c_min_mm")
    with pytest.raises(T.LayoutKeyError):
        T.layout_get(lay, "left_press.press")  # the stale key itself, a dict of T1 values


def test_a_key_that_only_starts_with_a_stale_name_is_not_refused():
    lay = {"left_press": {"press": {"x": 1}, "press_point_world_m": [1, 2, 3]},
           "t2_candidate": {"stale_t1_keys": ["left_press.press"]}}
    assert T.layout_get(lay, "left_press.press_point_world_m") == [1, 2, 3]


@needs_real
def test_the_real_layout_lists_its_stale_keys_and_the_runner_refuses_them():
    lay = _layout()
    stale = lay["t2_candidate"]["stale_t1_keys"]
    assert "clearance" in stale and "left_press.press" in stale and "f_down_definition" in stale
    for key in stale:
        with pytest.raises(T.LayoutKeyError):
            T.layout_get(lay, key)
    assert T.layout_get(lay, "left_press.q_left_press") is not None  # the press pose the runner needs
    assert T.layout_get(lay, "tofu.yaw_deg") == 0.0


# -- 1. the rig in the kitchen ----------------------------------------------------------------


def test_the_rig_placement_is_the_cart_file_s_tx_base_y_and_the_pedestal_height():
    rig = T.RigKitchen.from_cart(CART)
    assert np.allclose(rig.t, [TX, BASE_Y, PEDESTAL_TOP], atol=UM)


@needs_real
def test_the_real_cart_file_gives_the_rig_placement_the_coordinator_gave():
    c = _cart_file()
    rig = T.RigKitchen.from_cart(c)
    assert np.allclose(rig.t, [TX, BASE_Y, PEDESTAL_TOP], atol=UM)
    assert c["cart_top_z"] == 0.0 and c["tx"] == TX


def test_the_rig_board_top_maps_to_the_kitchen_as_the_placement_says():
    rig = T.RigKitchen.from_cart(CART)
    assert rig.point([0.0, 0.0, BOARD_TOP_RIG])[2] == pytest.approx(0.01104, abs=1e-12)


def test_the_rig_board_top_is_4_micrometres_below_the_p3_board_top_and_the_difference_is_pinned():
    """The placement gives -0.06 + 0.07104 = 0.01104 m; P3's measured board top is 0.011044 m. The solver's board plane uses P3's
    (solver_frame); this test pins the 4 µm, so that a change of either number is seen."""
    rig = T.RigKitchen.from_cart(CART)
    gap = rig.point([0.0, 0.0, BOARD_TOP_RIG])[2] - T.BOARD_TOP_P3_KITCHEN_M
    assert gap == pytest.approx(-4.0e-6, abs=1e-12)


def test_rig_and_kitchen_points_round_trip_and_arrays_map_row_by_row():
    rig = T.RigKitchen.from_cart(CART)
    p = np.array([[0.1, -0.2, 0.3], [0.0, 0.0, -0.06]])
    back = rig.point_to_rig(rig.point(p))
    assert np.allclose(back, p, atol=1e-15)
    assert np.allclose(rig.point(p)[1], rig.point(p[1]), atol=1e-15)


def test_a_pose_keeps_its_quaternion_because_the_turn_is_zero_and_the_quaternion_is_xyzw():
    rig = T.RigKitchen.from_cart(CART)
    quat = np.array([0.0, 0.6, 0.0, 0.8])
    p, q = rig.pose([0.1, 0.0, 0.0], quat)
    assert np.allclose(q, quat) and np.allclose(p, [0.1 + TX, BASE_Y, PEDESTAL_TOP])
    p_back, q_back = rig.pose_to_rig(p, q)
    assert np.allclose(p_back, [0.1, 0.0, 0.0], atol=1e-15) and np.allclose(q_back, quat)


# -- 2. the boxes -----------------------------------------------------------------------------


def test_the_cart_and_the_two_pedestals_have_the_coordinator_s_sizes_and_positions_on_a_synthetic_cart():
    boxes = {b["name"]: b for b in T.kitchen_boxes(CART, LAYOUT_SYNTH)}
    assert set(boxes) == {"cart", "pedestal_left", "pedestal_right"}
    cart = boxes["cart"]
    assert np.allclose(cart["size_m"], [0.4, 0.1173, 0.91543], atol=UM)
    assert np.allclose(cart["centre_m"], [TX, -0.25365, -0.45772], atol=UM)
    for side, sign in (("left", -1.0), ("right", 1.0)):
        b = boxes[f"pedestal_{side}"]
        assert np.allclose(b["size_m"], [0.1, 0.0673, PEDESTAL_TOP], atol=UM)
        assert b["centre_m"][0] == pytest.approx(TX + sign * 0.10, abs=UM)
        assert b["centre_m"][1] == pytest.approx(BASE_Y + 0.5 * (-0.0107 + 0.0566), abs=UM)
        assert b["centre_m"][2] == pytest.approx(0.5 * PEDESTAL_TOP, abs=UM)
        assert b["collision"] is True
    json.dumps(list(boxes.values()))  # the boxes go into the episode's json


def test_the_pedestal_top_is_the_rig_s_z_zero_in_the_kitchen_and_it_carries_the_board():
    boxes = {b["name"]: b for b in T.kitchen_boxes(CART, LAYOUT_SYNTH)}
    top = boxes["pedestal_left"]["centre_m"][2] + 0.5 * boxes["pedestal_left"]["size_m"][2]
    assert top == pytest.approx(PEDESTAL_TOP, abs=UM)
    assert top == pytest.approx(T.RigKitchen.from_cart(CART).point([0.0, 0.0, 0.0])[2], abs=UM)
    assert T.RigKitchen.from_cart(CART).point([0.0, 0.0, BOARD_TOP_RIG])[2] < top


def test_a_board_top_above_the_pedestal_top_is_refused():
    with pytest.raises(ValueError, match="not below the rig"):
        T.kitchen_boxes(CART, {"t2_candidate": {"board_top_z_rig_m": 0.01, "stale_t1_keys": []}})


@needs_real
def test_the_real_cart_file_gives_the_same_boxes_as_the_coordinator_numbers():
    boxes = {b["name"]: b for b in T.kitchen_boxes(_cart_file(), _layout())}
    assert np.allclose(boxes["cart"]["size_m"], [0.4, 0.1173, 0.91543], atol=UM)
    assert np.allclose(boxes["pedestal_left"]["size_m"], [0.1, 0.0673, PEDESTAL_TOP], atol=UM)
    assert boxes["pedestal_left"]["centre_m"][0] == pytest.approx(TX - 0.10, abs=UM)
    assert boxes["pedestal_right"]["centre_m"][0] == pytest.approx(TX + 0.10, abs=UM)


# -- 3. the press plate's pose from the hand --------------------------------------------------


@needs_real
def test_at_the_layout_s_press_pose_the_plate_is_at_the_press_point_and_at_the_tofu_s_yaw():
    lay, robot = _layout(), _robot()
    frame = T.calibrate_plate_frame(robot, lay)
    q = np.asarray(T.layout_get(lay, "left_press.q_left_press"), dtype=float)
    p_h, R0 = ik.hand_pose(robot, q, "left")
    plate = T.plate_pose_from_tool(frame, np.asarray(p_h) + ik.BASE_WORLD_M["left"], R0)
    pp0 = np.asarray(T.layout_get(lay, "left_press.press_point_world_m"))
    assert np.linalg.norm(plate.centre - pp0) < MM_0_05
    assert plate.yaw == pytest.approx(math.radians(lay["tofu"]["yaw_deg"]), abs=1e-9)
    assert T.face_tilt_rad(frame, R0) == pytest.approx(0.0, abs=1e-9)


@needs_real
def test_the_plate_corners_at_the_press_pose_are_the_request_s_corners_within_005_mm():
    """The request's plate corners, in the tofu frame's u (along the blade) and v (along the slices) from the press point:
    u -3.04 … +2.96 mm, v -9.36 … +9.42 mm. The plate's corners at the press point are ±3.0 and ±9.4 mm; the request's are
    the same corners with a centre about 0.03 mm off (the patch's own rounding), so each corner is within 0.05 mm."""
    lay, robot = _layout(), _robot()
    frame = T.calibrate_plate_frame(robot, lay)
    q = np.asarray(T.layout_get(lay, "left_press.q_left_press"), dtype=float)
    p_h, R0 = ik.hand_pose(robot, q, "left")
    plate = T.plate_pose_from_tool(frame, np.asarray(p_h) + ik.BASE_WORLD_M["left"], R0)
    pp0 = np.asarray(T.layout_get(lay, "left_press.press_point_world_m"))
    # In the tofu frame at yaw 0, u is world x and v is world y, so the corners relative to the press point are (u, v) directly.
    ours = [(float(c[0]), float(c[1])) for c in T.plate_corners(plate.centre, plate.yaw) - pp0]
    request = [(-3.04e-3, -9.36e-3), (-3.04e-3, 9.42e-3), (2.96e-3, -9.36e-3), (2.96e-3, 9.42e-3)]
    for ru, rv in request:
        assert any(abs(u - ru) < MM_0_05 and abs(v - rv) < MM_0_05 for u, v in ours), (ru, rv, ours)
    for u, v in ours:
        assert any(abs(u - ru) < MM_0_05 and abs(v - rv) < MM_0_05 for ru, rv in request), (u, v)


@needs_real
@pytest.mark.parametrize("deg", [10.0, -10.0])
def test_a_hand_turned_about_the_press_point_turns_the_plate_yaw_and_keeps_its_centre(deg):
    """The left hand turned by ±10° (the layout's yaw band) about the press point, solved by the real arm: the plate's yaw is
    turned by the same angle and its centre stays at the press point (the rigid turn of press_poses.patch_point)."""
    lay, robot = _layout(), _robot()
    frame = T.calibrate_plate_frame(robot, lay)
    q0 = np.asarray(T.layout_get(lay, "left_press.q_left_press"), dtype=float)
    p0_h, R0 = ik.hand_pose(robot, q0, "left")
    p0 = np.asarray(p0_h) + ik.BASE_WORLD_M["left"]
    pp0 = np.asarray(T.layout_get(lay, "left_press.press_point_world_m"))
    t = math.radians(deg)
    Rz = np.array([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]])
    q, res_mm, _, _ = ik.solve(robot, q0, pp0 + Rz @ (p0 - pp0), Rz @ R0, "left", pos_tol_m=1e-6, rot_tol_rad=1e-5)
    assert res_mm < 0.01  # the solve converged, so the hand is where the test put it
    p_h, R_h = ik.hand_pose(robot, q, "left")
    plate = T.plate_pose_from_tool(frame, np.asarray(p_h) + ik.BASE_WORLD_M["left"], R_h)
    assert np.linalg.norm(plate.centre - pp0) < MM_0_05
    assert plate.yaw == pytest.approx(t, abs=1e-6)


def test_the_centre_turns_with_the_tool_not_by_a_plain_shift():
    """The offset is rotated with the tool: a hand turned by 90° about z with the same tool point gives the face at R @ offset."""
    frame = T.PlateFrame(offset_tool=np.array([0.01, 0.0, 0.015]), u_tool=np.array([1.0, 0.0, 0.0]),
                         n_tool=np.array([0.0, 0.0, 1.0]), tofu_yaw_rad=0.0)
    Rz90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    plate = T.plate_pose_from_tool(frame, np.array([0.1, 0.2, 0.3]), Rz90)
    assert np.allclose(plate.centre, [0.1, 0.2, 0.3] + Rz90 @ [0.01, 0.0, 0.015], atol=1e-15)
    assert not np.allclose(plate.centre, np.array([0.1, 0.2, 0.3]) + [0.01, 0.0, 0.015], atol=1e-6)  # not a plain shift
    assert plate.yaw == pytest.approx(math.radians(90.0), abs=1e-12)


@needs_real
def test_a_tilted_hand_gives_the_tilt_of_its_face_and_the_pose_is_still_returned():
    lay, robot = _layout(), _robot()
    frame = T.calibrate_plate_frame(robot, lay)
    q = np.asarray(T.layout_get(lay, "left_press.q_left_press"), dtype=float)
    p_h, R0 = ik.hand_pose(robot, q, "left")
    a = math.radians(5.0)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]])
    tilted = Rx @ R0
    plate = T.plate_pose_from_tool(frame, np.asarray(p_h) + ik.BASE_WORLD_M["left"], tilted)
    assert np.isfinite(plate.centre).all() and math.isfinite(plate.yaw)
    assert T.face_tilt_rad(frame, tilted) == pytest.approx(a, abs=1e-9)


@needs_real
def test_an_upside_down_hand_is_as_level_as_the_layout_s_face():
    """A hand turned by 180° about x points its face's normal down (-z): the face is still level, so its tilt is 0, not pi."""
    lay, robot = _layout(), _robot()
    frame = T.calibrate_plate_frame(robot, lay)
    q = np.asarray(T.layout_get(lay, "left_press.q_left_press"), dtype=float)
    _, R0 = ik.hand_pose(robot, q, "left")
    flipped = np.diag([1.0, -1.0, -1.0]) @ R0  # a 180° turn about x in the world
    normal = flipped @ frame.n_tool
    assert normal[2] == pytest.approx(-1.0, abs=1e-9)
    assert T.face_tilt_rad(frame, flipped) == pytest.approx(0.0, abs=1e-9)


def test_the_plate_corners_are_signed_by_u_and_v_about_the_centre():
    corners = T.plate_corners([0.0, 0.0, 0.0], 0.0)
    assert np.allclose(corners[0], [-T.PLATE_HALF_U_M, -T.PLATE_HALF_V_M, 0.0])
    assert np.allclose(corners[3], [T.PLATE_HALF_U_M, T.PLATE_HALF_V_M, 0.0])
    quarter = T.plate_corners([0.0, 0.0, 0.0], math.pi / 2.0)
    assert np.allclose(quarter[3], [-T.PLATE_HALF_V_M, T.PLATE_HALF_U_M, 0.0], atol=1e-15)


# -- 4. the observation from the 12 steps ------------------------------------------------------


def _steps12(rest_at=None, press_z=2.5):
    steps = []
    for k in range(12):
        if rest_at is not None and k in rest_at:
            steps.append(_step(press=[0.0, 0.0, np.nan], rest="near", advanced=False))
        else:
            steps.append(_step(press=[0.0, 0.0, press_z + 0.1 * k]))
    return steps


def test_the_observation_is_the_12_reactions_with_the_rested_steps_nan_and_the_depth_signed_below_the_top():
    steps = _steps12(rest_at={3, 4})
    obs = T.build_obs(steps, plate_bottom_z_m=0.0505, first_top_z_m=0.0520)
    assert isinstance(obs, pcm.Obs)
    assert obs.reaction_steps_n[0] == pytest.approx(2.5) and obs.reaction_steps_n[11] == pytest.approx(2.5 + 1.1)
    assert math.isnan(obs.reaction_steps_n[3]) and math.isnan(obs.reaction_steps_n[4])
    assert obs.depth_steps_mm[0] == pytest.approx(1.5)  # the bottom 1.5 mm below the top: positive
    assert obs.rest_steps[3] == pcm.REST_NEAR and obs.rest_steps[0] == pcm.REST_MEASURED


def test_a_plate_bottom_above_the_top_gives_a_negative_depth():
    obs = T.build_obs(_steps12(), plate_bottom_z_m=0.0550, first_top_z_m=0.0520)
    assert all(d == pytest.approx(-3.0) for d in obs.depth_steps_mm)


def test_one_plate_bottom_per_step_is_taken_step_by_step():
    bottoms = np.linspace(0.0500, 0.0511, 12)
    obs = T.build_obs(_steps12(), plate_bottom_z_m=bottoms, first_top_z_m=0.0520)
    assert obs.depth_steps_mm[0] == pytest.approx(2.0) and obs.depth_steps_mm[11] == pytest.approx(0.9)


def test_a_tick_that_is_not_12_steps_is_refused_by_the_runner_s_own_check(monkeypatch):
    def no_obs(*args, **kwargs):
        raise AssertionError("the check must come before the observation is built")

    monkeypatch.setattr(pcm, "Obs", no_obs)
    with pytest.raises(ValueError, match="12 steps"):
        T.build_obs(_steps12()[:11], plate_bottom_z_m=0.05, first_top_z_m=0.052)
    with pytest.raises(ValueError, match="12 steps"):
        T.build_obs(_steps12() + [_step(press=[0, 0, 1.0])], plate_bottom_z_m=0.05, first_top_z_m=0.052)


def test_a_bottom_that_is_neither_one_value_nor_one_per_step_is_refused():
    with pytest.raises(ValueError, match="one value or one per step"):
        T.build_obs(_steps12(), plate_bottom_z_m=[0.05] * 5, first_top_z_m=0.052)


def test_a_measured_step_with_no_reaction_is_refused_because_the_observation_needs_one():
    steps = _steps12()
    steps[5] = _step(press=None, rest="", advanced=True)  # the solver ran, but this coupling has no plate: NaN with no reason
    with pytest.raises(ValueError, match="rest reason"):
        T.build_obs(steps, plate_bottom_z_m=0.05, first_top_z_m=0.052)


# -- 5. the solver's frame ---------------------------------------------------------------------


def _solver_block(size=(0.091836, 0.096315, 0.03)):
    return np.array([0.03, 0.03, 0.016]), np.asarray(size, dtype=float)


@needs_real
def test_the_solver_s_board_plane_is_the_block_s_board_plane_within_1e9_on_the_real_layout():
    lay = _layout()
    rig = T.RigKitchen.from_cart(CART)
    tofu = lay["tofu"]
    u, v, h = tofu["size_m"]["u_along_blade"], tofu["size_m"]["v_along_slices"], tofu["size_m"]["z"]
    block_min, block_size = _solver_block((u, v, h))
    centre = rig.point(tofu["centre_world_m"])
    S = T.solver_frame(centre, math.radians(tofu["yaw_deg"]), block_size, block_min)
    board = S @ np.array([centre[0], centre[1], T.BOARD_TOP_P3_KITCHEN_M, 1.0])
    assert board[2] == pytest.approx(block_min[2], abs=1e-9)


@needs_real
def test_the_tofu_s_four_corners_land_on_the_block_s_corners_and_the_plate_s_footprint_on_the_press_point():
    lay, robot = _layout(), _robot()
    rig = T.RigKitchen.from_cart(CART)
    tofu = lay["tofu"]
    u, v, h = tofu["size_m"]["u_along_blade"], tofu["size_m"]["v_along_slices"], tofu["size_m"]["z"]
    block_min, block_size = _solver_block((u, v, h))
    centre = rig.point(tofu["centre_world_m"])
    S = T.solver_frame(centre, math.radians(tofu["yaw_deg"]), block_size, block_min)
    for su in (-1.0, 1.0):
        for sv in (-1.0, 1.0):
            w = centre + np.array([su * 0.5 * u, sv * 0.5 * v, 0.0])
            s = (S @ np.append(w, 1.0))[:3]
            expect = block_min[:2] + np.array([0.5 * (su + 1.0) * u, 0.5 * (sv + 1.0) * v])
            assert np.allclose(s[:2], expect, atol=1e-9)
    # The plate's footprint in the solver: its corners are the press point's, which is 24.0 mm in from the blade's
    # near-to-far... u, and 24.5 mm from the near end (press_point_in_tofu_frame_mm), in the solver's x and y.
    frame = T.calibrate_plate_frame(robot, lay)
    q = np.asarray(T.layout_get(lay, "left_press.q_left_press"), dtype=float)
    p_h, R0 = ik.hand_pose(robot, q, "left")
    plate = T.plate_pose_from_tool(frame, np.asarray(p_h) + ik.BASE_WORLD_M["left"], R0)
    frame_mm = lay["left_press"]["press_point_in_tofu_frame_mm"]
    expect_centre = block_min[:2] + np.array([(float(frame_mm["u"]) + 0.5 * u * 1e3) * 1e-3,
                                              float(frame_mm["d_from_near_end"]) * 1e-3])
    s_centre = (S @ np.append(rig.point(plate.centre), 1.0))[:3]  # the plate's centre, rig to kitchen to solver
    assert np.allclose(s_centre[:2], expect_centre, atol=MM_0_05)
    s_corners = np.array([(S @ np.append(rig.point(c), 1.0))[:3] for c in T.plate_corners(plate.centre, plate.yaw)])
    s_corners_xy = s_corners[:, :2] - s_centre[:2]
    assert np.allclose(np.abs(s_corners_xy[:, 0]), T.PLATE_HALF_U_M, atol=MM_0_05)
    assert np.allclose(np.abs(s_corners_xy[:, 1]), T.PLATE_HALF_V_M, atol=MM_0_05)


def test_the_solver_frame_is_a_turn_about_z_and_its_inverse_round_trips_at_30_degrees():
    yaw = math.radians(30.0)
    centre = np.array([-0.2, 0.15, 0.03])
    block_min, block_size = _solver_block()
    S = T.solver_frame(centre, yaw, block_size, block_min)
    assert S[2, 2] == pytest.approx(1.0, abs=1e-15) and abs(S[2, 0]) < 1e-15 and abs(S[2, 1]) < 1e-15
    W = np.linalg.inv(S)
    p = np.array([-0.21, 0.12, 0.05])
    assert np.allclose(W @ (S @ np.append(p, 1.0)), np.append(p, 1.0), atol=1e-12)
    # The tofu's u (along world +x turned by its yaw) is the solver's x.
    u_world = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    assert np.allclose(S[:3, :3] @ u_world, [1.0, 0.0, 0.0], atol=1e-12)


def test_the_solver_frame_maps_the_tofu_centre_to_the_block_centre_at_any_yaw():
    yaw = math.radians(-12.0)
    centre = np.array([0.02, -0.11, T.BOARD_TOP_P3_KITCHEN_M + 0.5 * 0.03])  # on the board, half its height above it
    block_min, block_size = _solver_block()
    S = T.solver_frame(centre, yaw, block_size, block_min)
    assert np.allclose((S @ np.append(centre, 1.0))[:3], block_min + 0.5 * block_size, atol=1e-12)


# -- 6. facts, the blow-up, the margins, the input record -------------------------------------


def _pose_error(tool="knife", tools=None, t=0.0125, after=7):
    return {"tool": tool, "tools": tools or [tool], "t": t, "after_steps": after}


def test_a_pose_error_is_written_as_sim_blown_true_with_its_reason_and_record():
    facts = T.assemble_facts({"stopped": None}, pose_error=_pose_error(), pose_error_steps=3)
    assert facts["sim_blown"] is True
    assert facts["sim_blown_reason"] == "pose_error"
    assert facts["pose_error"] == {"tool": "knife", "tools": ["knife"], "t": 0.0125, "after_steps": 7, "count": 3}
    assert json.loads(json.dumps(facts))["pose_error"]["count"] == 3


def test_both_tools_at_one_step_are_both_kept_with_the_knife_first():
    facts = T.assemble_facts({}, pose_error=_pose_error(tool="knife", tools=["knife", "plate"]), pose_error_steps=1)
    assert facts["pose_error"]["tools"] == ["knife", "plate"] and facts["pose_error"]["tool"] == "knife"
    plate_only = T.assemble_facts({}, pose_error=_pose_error(tool="plate", tools=["plate"]), pose_error_steps=1)
    assert plate_only["pose_error"]["tool"] == "plate" and plate_only["pose_error"]["tools"] == ["plate"]


def test_without_a_pose_error_the_blow_flag_is_written_as_given():
    assert T.assemble_facts({}, blown=True)["sim_blown"] is True
    assert T.assemble_facts({}, blown=False)["sim_blown"] is False


def test_an_episode_with_neither_a_pose_error_nor_a_blow_flag_is_refused_not_left_unchecked():
    """The contract wants sim_blown on every episode; an empty one would make every MPM kind unchecked, so the runner's call is an
    error, not a silent gap."""
    with pytest.raises(ValueError, match="sim_blown"):
        T.assemble_facts({"stopped": None})
    with pytest.raises(ValueError, match="sim_blown"):
        T.assemble_facts({}, blown=None)


def test_a_pose_error_that_is_not_written_as_blown_fails_the_check_negative_control():
    with pytest.raises(AssertionError, match="sim_blown is not True"):
        T.check_blown_recorded({"pose_error": _pose_error(), "sim_blown": False, "sim_blown_reason": "pose_error"})
    with pytest.raises(AssertionError, match="sim_blown is not True"):
        T.check_blown_recorded({"pose_error": _pose_error()})  # sim_blown left out
    with pytest.raises(AssertionError, match="sim_blown_reason"):
        T.check_blown_recorded({"pose_error": _pose_error(), "sim_blown": True, "sim_blown_reason": "wall_band"})


def test_a_coupler_that_blew_must_be_written_as_blown():
    with pytest.raises(AssertionError, match="blew"):
        T.check_blown_recorded({"blown_reasons": ["wall_band"], "sim_blown": False})


def test_the_pose_error_record_refuses_values_that_are_not_finite_numbers_or_bools():
    with pytest.raises(ValueError):
        T.assemble_facts({}, pose_error=_pose_error(t=float("nan")), pose_error_steps=1)
    with pytest.raises(ValueError):
        T.assemble_facts({}, pose_error=_pose_error(t=True), pose_error_steps=1)
    with pytest.raises(ValueError):
        T.assemble_facts({}, pose_error=_pose_error(after=True), pose_error_steps=1)
    with pytest.raises(ValueError):
        T.assemble_facts({}, pose_error=_pose_error(tool="knife", tools=["plate"]), pose_error_steps=1)


def test_a_negative_after_steps_is_refused():
    with pytest.raises(ValueError, match="after_steps"):
        T.assemble_facts({}, pose_error=_pose_error(after=-1), pose_error_steps=1)


def test_a_pose_error_with_a_count_of_zero_is_refused():
    """The count is the coupler's pose_error_steps, which is at least 1 once a pose_error is set; 0 would mean the record is not
    the coupler's."""
    with pytest.raises(ValueError, match="pose_error_steps"):
        T.assemble_facts({}, pose_error=_pose_error(), pose_error_steps=0)


def test_the_batch_counts_split_by_reason_and_never_merge_them():
    records = [
        {"sim_blown": True, "sim_blown_reason": "pose_error", "pose_error": _pose_error(tools=["knife", "plate"]),
         "blown_reasons": []},
        {"sim_blown": True, "blown_reasons": ["wall_band"]},
        {"sim_blown": True, "pose_error": _pose_error(tool="plate", tools=["plate"]), "sim_blown_reason": "pose_error",
         "blown_reasons": ["nonfinite_wrench"]},
        {"sim_blown": False},
    ]
    counts = T.blown_counts(records)
    assert counts["episodes"] == 4
    assert counts["by_reason"] == {"pose_error": 2, "wall_band": 1, "nonfinite_wrench": 1}
    assert counts["pose_error_tools"] == {"knife": 1, "plate": 2}
    assert counts["blown_without_reason"] == 0
    assert "total" not in counts and "sim_blown_true" not in counts


def test_a_blown_episode_with_no_reason_is_counted_apart():
    counts = T.blown_counts([{"sim_blown": True}])
    assert counts["blown_without_reason"] == 1 and counts["by_reason"] == {}


def test_the_input_record_holds_both_the_asset_records_and_the_environment_and_needs_both():
    rec = T.input_record({"ok": True, "objects": []}, {"variables": {"OMNIGIBSON_DATA_PATH": None}, "cwd": "/x"})
    assert set(rec) == {"asset_identity", "input_environment"}
    json.dumps(rec)
    with pytest.raises(ValueError):
        T.input_record(None, {"cwd": "/x"})


def test_a_lower_bound_margin_is_measured_minus_threshold_so_a_holding_value_is_positive():
    """A3 (bolster clearance, at least 3 mm): measured 3.063 mm holds with a margin of 0.063 mm; A10 (at least 0): 0.196 mm."""
    out = T.margins({"A3": 3.0, "A10": 0.0}, {"A3": 3.063, "A10": 0.196}, {"A3": "min", "A10": "min"})
    assert out["A3"]["margin_mm"] == pytest.approx(0.063) and out["A10"]["margin_mm"] == pytest.approx(0.196)
    assert out["A3"]["sense"] == "min" and out["A3"]["threshold_mm"] == 3.0 and out["A3"]["measured_mm"] == 3.063


def test_an_upper_bound_margin_is_threshold_minus_measured():
    out = T.margins({"cap": 10.0}, {"cap": 9.089}, {"cap": "max"})
    assert out["cap"]["margin_mm"] == pytest.approx(0.911)


def test_a_margin_that_is_violated_is_negative_for_either_sense():
    out = T.margins({"lo": 3.0, "hi": 10.0}, {"lo": 2.9, "hi": 10.5}, {"lo": "min", "hi": "max"})
    assert out["lo"]["margin_mm"] == pytest.approx(-0.1) and out["hi"]["margin_mm"] == pytest.approx(-0.5)


def test_the_senses_are_required_and_must_name_the_same_margins():
    import inspect

    assert inspect.signature(T.margins).parameters["senses"].default is inspect.Parameter.empty  # no default sign
    with pytest.raises(TypeError):
        T.margins({"A3": 3.0}, {"A3": 3.063})
    with pytest.raises(ValueError, match="one threshold, one measured value and one sense"):
        T.margins({"A3": 3.0}, {"A3": 3.063}, {"A4": "min"})
    with pytest.raises(ValueError, match="one threshold, one measured value and one sense"):
        T.margins({"A3": 3.0}, {"A4": 0.1}, {"A3": "min"})
    with pytest.raises(ValueError, match="'min' or 'max'"):
        T.margins({"A3": 3.0}, {"A3": 3.063}, {"A3": "both"})


def test_the_margins_refuse_a_measured_nan():
    with pytest.raises(ValueError, match="not finite"):
        T.margins({"A3": 3.0}, {"A3": float("nan")}, {"A3": "min"})


# -- 7. the real files pinned --------------------------------------------------------------------


@needs_real
def test_the_layout_and_the_cart_are_the_files_the_runner_pins():
    assert hashlib.sha256(LAYOUT_FILE.read_bytes()).hexdigest() == LAYOUT_SHA
    assert hashlib.sha256(CART_FILE.read_bytes()).hexdigest().startswith(CART_SHA)
