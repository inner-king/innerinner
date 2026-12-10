# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the planned timeline of one tofu episode (scripts/elrobot/twoarm/tofu_plan.py and the press helpers in press_poses.py,
coder 2, 2026-11-14; C6): the phases and their planned counts, the observation and command of the press, the press on a measured box, the
right and left rows of the timeline, and the order rule. The press tests read research 1's layout and skip without it; the plan test runs
one seed through the whole planner and skips without the layout, the knife mount or the clearance archive."""

import sys, os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import dart_plan as dp  # noqa: E402
import elrobot_kin as K  # noqa: E402
import knife_mount as km  # noqa: E402
import press_checks  # noqa: E402
import press_poses as pp  # noqa: E402
import tofu_layout  # noqa: E402
import tofu_plan as tpl  # noqa: E402
import tofu_poses as tp  # noqa: E402
from exact_clearance import ExactClearance  # noqa: E402

LAYOUT_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/layout_tofu.json'))
KNIFE_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json'))
HULLS = TWOARM / "collider_hulls.npz"
needs_layout = pytest.mark.skipif(not LAYOUT_FILE.exists(), reason="research 1's layout_tofu.json is not on this machine")


def _layout():
    lay, _ = tofu_layout.load_layout(LAYOUT_FILE)
    return lay


def _layout_draws(lay):
    """The layout's own press: yaw 0, no placement offset, and the press point's u and its distance from the near end, read back from the
    layout's press point (the file rounds d_from_near_end to 17.5 mm; the point itself gives 17.4975 mm)."""
    c0 = np.asarray(tofu_layout.tofu_pose(lay)["centre_m"], dtype=float)
    pp0 = np.asarray(lay["left_press"]["press_point_world_m"], dtype=float)
    LY = tofu_layout.asset_size_m(lay)[0]
    d_mm = (pp0[1] - c0[1] + 0.5 * LY) * 1000.0
    u_mm = (pp0[0] - c0[0]) * 1000.0
    return {"yaw_deg": 0.0, "place_axis_mm": 0.0, "place_normal_mm": 0.0, "press_d_mm": float(d_mm), "press_lateral_mm": float(u_mm)}


def test_the_phases_have_the_designed_counts_and_the_planned_press_rows_are_eighteen():
    names = [name for _, name, _ in tpl.PHASES]
    assert names == ["S0", "P1", "P2a", "PRESS", "R1", "R2", "R3", "R3b", "R4", "L5"]
    counts = {name: n for _, name, n in tpl.PHASES}
    assert counts["S0"] == 3 and counts["P1"] == 15 and counts["P2a"] == 10 and counts["PRESS"] is None
    assert counts["R1"] == 15 and counts["R2"] == 10 and counts["R3"] == 3 and counts["R3b"] == 13 and counts["R4"] == 15
    assert counts["L5"] == 15  # the lift: one phase of 15 ticks, the jaws closed (C6 fix)
    assert [n for _, n in tpl.PRESS_PLANNED] == [3, 10, 5]


def test_the_observation_reads_the_last_three_steps_and_the_face_against_the_plan():
    pp_m = np.array([-0.005, 0.1175, -0.03])
    face = pp_m + np.array([0.0004, -0.0003, 0.0021])  # 0.4 mm and -0.3 mm lateral; 2.1 mm above the top face
    steps = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
    o = pp.observe(face, pp_m, h_mm=1.0, side_xy_mm=(0.0, 0.0), step_forces_N=steps, contact=True)
    assert o["side_error_mm"] == pytest.approx((0.4, -0.3))
    assert o["vertical_error_mm"] == pytest.approx(1.1)  # 2.1 mm above the top face, commanded 1 mm
    assert o["force_n"] == pytest.approx(np.mean([0.9, 1.0, 1.1]))  # the mean of the last three steps
    assert o["force_mean_n"] == pytest.approx(np.mean(steps)) and o["force_max_n"] == pytest.approx(1.1)
    assert o["contact"] is True and o["reached"] is False  # 1.2 mm from the target, which is 1 mm above the top face
    with pytest.raises(ValueError):
        pp.observe(face, pp_m, 1.0, (0.0, 0.0), [0.1, 0.2], False)


def test_the_press_force_does_not_depend_on_the_sign_of_the_contact_normals():
    n = np.array([[0.0, 0.6, 0.8], [1.0, 0.0, 0.0]])
    j = np.array([[0.0, 0.3, 0.4], [0.2, 0.1, -0.1]])
    dt = 1.0 / 120.0
    f = press_checks.normal_force_N(n, j, dt)
    assert f == pytest.approx(press_checks.normal_force_N(-n, j, dt))
    assert f == pytest.approx((abs(0.6 * 0.3 + 0.8 * 0.4) + abs(0.2)) / dt)  # |n . J| per contact, summed, over dt


@needs_layout
def test_the_layout_draws_reproduce_the_layout_press_point_and_joints():
    """The oracle at the layout's own draws: the press point, and the three press joints, are the layout's values."""
    robot = K.Robot()
    lay = _layout()
    press = pp.episode_press(robot, lay, _layout_draws(lay))
    assert np.allclose(press["pp"], lay["left_press"]["press_point_world_m"], atol=1e-6)
    for name, key in pp.LEFT_POSE_KEYS:
        assert np.allclose(press["q"][name], lay["left_press"][key], atol=1e-5), name


@needs_layout
def test_the_face_from_the_measured_tool_is_the_cpu_contact_face():
    robot = K.Robot()
    lay = _layout()
    offset = pp.patch_offset_tool(robot, lay)
    q = np.asarray(lay["left_press"]["q_left_press"], dtype=float) + np.array([0.02, -0.01, 0.0, 0.03, 0.0, -0.02, 0.01])
    p, R = tpl.left_tool(robot, q)
    assert np.allclose(pp.face_from_tool(p, R, offset), pp.patch_point(robot, q, offset), atol=1e-12)


@needs_layout
def test_a_command_without_a_side_correction_is_the_solve_at_its_height():
    robot = K.Robot()
    lay = _layout()
    q_top = np.asarray(lay["left_press"]["q_left_press"], dtype=float)
    goal, R = tpl.left_tool(robot, q_top)
    q1, r1, _ = pp.command_joints(robot, q_top + 0.01, goal, R, 2.0, (0.0, 0.0))
    q2, r2, _ = pp.solve_at_height(robot, q_top + 0.01, goal, R, 2.0)
    assert np.allclose(q1, q2, atol=1e-9) and r1 == pytest.approx(r2)


@needs_layout
def test_the_press_on_the_planned_box_is_the_planned_press_and_a_moved_box_moves_the_face_with_it():
    robot = K.Robot()
    lay = _layout()
    draws = _layout_draws(lay)
    press0 = pp.episode_press(robot, lay, draws)
    same = pp.press_on_measured(robot, press0, np.eye(3), np.zeros(3))
    for name, _ in pp.LEFT_POSE_KEYS:
        assert np.allclose(same["q"][name], press0["q"][name], atol=1e-6), name
    R_rel = Rot.from_rotvec([0.0, 0.0, np.radians(0.5)]).as_matrix()
    t_rel = np.array([0.0007, -0.0004, 0.0])
    moved = pp.press_on_measured(robot, press0, R_rel, t_rel)
    offset = pp.patch_offset_tool(robot, lay)
    assert np.allclose(moved["pp"], R_rel @ press0["pp"] + t_rel, atol=1e-12)
    face = pp.patch_point(robot, moved["q"]["press"], offset)
    assert np.linalg.norm(face - moved["pp"]) * 1000.0 <= 0.1  # the contact face lands on the moved press point (the solve's tolerance)
    lift = pp.patch_point(robot, moved["q"]["prepress"], offset)[2] - face[2]
    assert lift == pytest.approx(0.020, abs=2e-4)  # the prepress pose stands 20 mm above the press


def _synthetic_stems(q_hold, poses):
    """The stems' shape only: the clean segments as the rows and zero offsets (the timeline's counts and holds are what this checks)."""
    seg_R, w_R = dp.right_segment(poses["h60"], poses["h30"])
    q_prepress = np.asarray(q_hold, dtype=float)
    q_descent = np.repeat(q_prepress[None, :], 10, axis=0)
    seg_L, w_L = pp.approach_segment(q_prepress, q_descent)
    approach = {"seg_L": seg_L, "w_L": w_L, "seg_R": seg_R, "w_R": w_R}
    stems = {"left": SimpleNamespace(offsets=np.zeros((25, 2)), q_ticks=seg_L),
             "right": SimpleNamespace(offsets=np.zeros((25, 2)), q_ticks=seg_R)}
    return approach, stems


@needs_layout
def test_the_timeline_rows_have_the_phase_counts_and_hold_the_left_arm_closed_until_the_lift():
    robot = K.Robot()
    lay = _layout()
    poses = {step: q for step, t, q in tofu_layout.right_pose_list(lay) if t == 26}
    gear = tpl.left_gear(lay)
    assert gear == pytest.approx(2.2028)
    q_hold = np.asarray(lay["left_press"]["q_left_press"], dtype=float)
    approach, stems = _synthetic_stems(q_hold, poses)
    T_knife = km.load_knife_mount(str(KNIFE_FILE))["T"] if KNIFE_FILE.exists() else pytest.skip("the knife mount is not on this machine")
    legs = tpl.right_legs(robot, poses, T_knife, "vertical")
    by_code = tpl.timeline_rows(robot, poses, approach, stems, q_hold, gear, legs)
    assert set(by_code) == {0, 1, 2, *tpl.POST_PRESS_CODES}  # the rows the runner reads: the planned approach and every phase after the press
    counts = {0: 3, 1: 15, 2: 10, 5: 15, 6: 10, 7: 3, 8: 13, 9: 15, 11: 15}
    for code, n in counts.items():
        assert by_code[code]["exec"].shape == (n, 16), code
        assert by_code[code]["clean"].shape == (n, 16), code
        assert by_code[code]["dart"].shape == (n, 2, 2), code
    for code in (5, 6, 7, 8, 9):  # the right arm's motions: the left arm held at its press pose, closed
        rows = by_code[code]["exec"]
        assert np.allclose(rows[:, 0:7], q_hold) and np.allclose(rows[:, 7], gear), code
    l5 = by_code[11]["exec"]
    assert np.allclose(l5[:, 7], gear) and not np.allclose(l5[-1, 0:7], q_hold)  # the lift, the jaws still closed
    assert np.allclose(by_code[8]["exec"][-3:, 8:15], poses["h0"])  # the R3b hold keeps the h0 target
    assert np.allclose(by_code[9]["clean"][tpl.R4_FIRST_TICKS - 1][8:15], poses["h30_up"])
    tpl.check_retreat(by_code, poses["h30_up"])
    press_rows, press_names = tpl.press_planned_rows(robot, q_hold, np.repeat(q_hold[None, :], 10, axis=0), q_hold, gear)
    assert press_rows.shape == (18, 16) and len(press_names) == 18
    tpl.check_order(by_code, press_rows)


def test_the_order_rule_refuses_a_right_arm_that_moves_before_the_left_approach_ends():
    by_code = {0: {"clean": np.zeros((3, 16))}, 1: {"clean": np.zeros((15, 16))}, 2: {"clean": np.zeros((10, 16))}}
    by_code[1]["clean"][4, 9] = 0.5
    with pytest.raises(ValueError, match="zero pose"):
        tpl.check_order(by_code, np.zeros((18, 16)))


def test_assemble_refuses_a_phase_with_the_wrong_number_of_rows():
    by_code = {code: {"exec": np.zeros((n, 16))} for code, n in ((0, 3), (1, 15), (2, 10), (5, 15), (6, 10), (7, 3), (8, 13), (9, 15),
                                                                  (11, 15))}
    rows, names = tpl.assemble(by_code, np.zeros((18, 16)), ["P2s"] * 3 + ["P2b"] * 10 + ["P4"] * 5)
    assert rows.shape == (117, 16) and len(names) == 117
    by_code[1] = {"exec": np.zeros((14, 16))}
    with pytest.raises(ValueError, match="P1"):
        tpl.assemble(by_code, np.zeros((18, 16)), ["P2s"] * 3 + ["P2b"] * 10 + ["P4"] * 5)


@needs_layout
def test_one_seed_plans_both_variants_and_records_the_box_as_measured():
    knife = KNIFE_FILE
    if not (knife.exists() and HULLS.exists()):
        pytest.skip("the knife mount or the collider hulls are not on this machine")
    robot = K.Robot()
    lay = _layout()
    draws = _layout_draws(lay)
    T_knife = km.load_knife_mount(str(knife))["T"]
    poses = {step: q for step, t, q in tofu_layout.right_pose_list(lay) if t == 26}
    c0 = tofu_layout.tofu_pose(lay)["centre_m"]
    centre = tp.box_centre(c0, draws["yaw_deg"], draws["place_axis_mm"], draws["place_normal_mm"])
    quat = tofu_layout.tofu_pose(lay, yaw_deg=draws["yaw_deg"])["asset_quat_xyzw"]
    box_meas = {"centre_m": centre, "quat_xyzw": quat}
    clearance = ExactClearance(str(HULLS), T_G_knife=T_knife)
    res = tpl.plan_episode(robot, lay, draws, poses, seed=1, sigma_m=0.010, tau_s=0.5, clip_m=0.025, dt_s=0.1, T_knife=T_knife,
                           clearance=clearance, box_meas=box_meas)
    assert res["box"]["measured"] is True and res["box"]["diff_mm"] == pytest.approx(0.0, abs=1e-6)
    assert res["box"]["angle_deg"] == pytest.approx(0.0, abs=1e-6)
    for name in ("top", "bound"):
        v = res["variants"][name]
        assert v["rows"].shape == (117, 16) and len(v["names"]) == 117
        assert isinstance(v["gap"]["ok"], bool)
        assert v["gap"]["steps"] == 12 * 117  # every physics step of the timetable is checked, once
    assert res["bound_mm"] < 0.0


@needs_layout
def test_the_right_legs_are_the_vertical_legs_and_the_fallback_is_the_joint_line():
    if not KNIFE_FILE.exists():
        pytest.skip("the knife mount is not on this machine")
    robot = K.Robot()
    lay = _layout()
    poses = {step: q for step, t, q in tofu_layout.right_pose_list(lay) if t == 26}
    T_knife = km.load_knife_mount(str(KNIFE_FILE))["T"]
    vert = tpl.right_legs(robot, poses, T_knife, "vertical")
    assert vert["r3b"].shape == (10, 7) and vert["r4a"].shape == (10, 7)
    assert np.allclose(vert["r3b"][-1], poses["h0"]) and np.allclose(vert["r4a"][-1], poses["h30_up"])  # each leg ends at its pose
    assert vert["records"]["r3b"]["ok"] and vert["records"]["r4a"]["ok"]
    joint = tpl.right_legs(robot, poses, T_knife, "joint")
    assert np.allclose(joint["r3b"], np.array(tpl.linear(poses["h30"], poses["h0"], 10)))
    assert np.allclose(joint["r4a"], np.array(tpl.linear(poses["h0"], poses["h30_up"], 10)))
    assert joint["records"] == {"r3b": None, "r4a": None}
    with pytest.raises(ValueError):
        tpl.right_legs(robot, poses, T_knife, "sideways")


def test_the_post_press_codes_are_the_phases_after_the_press_in_order():
    """The runner repeats over these codes after the press; they are the phases of PHASES after PRESS, and code 10 is not one of them (the
    lift is one phase, code 11)."""
    assert tpl.POST_PRESS_CODES == (5, 6, 7, 8, 9, 11)
    codes = [code for code, _name, _n in tpl.PHASES]
    assert codes[codes.index(tpl.PRESS_CODE) + 1:] == list(tpl.POST_PRESS_CODES)
    assert 10 not in codes
