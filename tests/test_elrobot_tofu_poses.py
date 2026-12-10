# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the episode's right-arm poses (scripts/elrobot/twoarm/tofu_poses.py, coder 2, 2026-11-14; C4d, the code lead's continuous-slice
rule, and design 5.0).

The knife follows the tofu's yaw and dv, not du: a change of du moves the box alone and leaves every pose exactly as it was; a change of dv or
of yaw moves the box and every pose. The slice thickness is continuous and interpolated between the two outer slices of the layout's band: at
the ends, with no motion, the layout's own joints come back. A sweep of 0.5 mm steps over the band, at nine (dv, yaw) points, keeps every joint
inside its limits and its margin positive, and changes each joint by at most SWEEP_CONTINUITY_DEG between neighbouring steps (a loose bound; the
sweep prints the largest change and the smallest margin it measures). A thickness outside the ends, and a layout whose two ends hold their hands
differently, are refused. The middle slices are recorded by layout_family_check, not interpolated through. The grid and the real-layout tests
run when the layout file and the knife mount are on this machine."""

import itertools, os
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import arm_ik as ik  # noqa: E402
import dart_stream as ds  # noqa: E402
import elrobot_kin as K  # noqa: E402
import knife_mount as km  # noqa: E402
import tofu_layout  # noqa: E402
import tofu_poses as tp  # noqa: E402
import tofu_random as tr  # noqa: E402
from tofu_checks import blade_alignment  # noqa: E402

LAYOUT_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/layout_tofu.json'))
KNIFE_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json'))
needs_inputs = pytest.mark.skipif(not (LAYOUT_FILE.exists() and KNIFE_FILE.exists()),
                                  reason="the layout file or the knife mount is not on this machine")
SWEEP_STEP_MM = 0.5  # the sweep's step in the slice thickness (the code lead's request, 2026-11-14)
SWEEP_CONTINUITY_DEG = 1.5  # the loose bound on each joint's change between neighbouring sweep steps: a continuity check, not a tuned value


def _draws(**changes):
    """The episode's draws for the geometry tests: a 26 mm slice, yaw 5 deg, du -4 mm and dv 3 mm, with the given changes."""
    draws = {"slice_mm": 26.0, "yaw_deg": 5.0, "place_axis_mm": -4.0, "place_normal_mm": 3.0}
    draws.update(changes)
    return draws


def _inputs():
    """The layout's poses by slice, the interpolation ends, the knife mount, the nominal centre and the robot."""
    lay, _ = tofu_layout.load_layout(LAYOUT_FILE)
    by = tofu_layout.right_poses_by_slice(lay)
    band = lay["randomisation"]["validated_bands"]["slice_t_mm"]
    ends = tofu_layout.interpolation_slices(by, band)
    T_knife = km.load_knife_mount(str(KNIFE_FILE))["T"]
    return lay, by, band, ends, T_knife, tofu_layout.tofu_pose(lay)["centre_m"], K.Robot()


def test_a_knife_motion_with_no_yaw_and_no_shift_is_the_identity():
    Rz, t = tp.knife_motion([0.025, 0.14816, -0.045], 0.0, 0.0)
    assert np.allclose(Rz, np.eye(3)) and np.allclose(t, 0.0)


def test_the_knife_turns_about_the_centre_and_moves_dv_along_its_rotated_normal():
    c0 = np.array([0.025, 0.14816, -0.045])
    Rz, t = tp.knife_motion(c0, 90.0, 10.0)
    p_nom = c0 + np.array([0.02, 0.0, 0.0])  # 20 mm along +x from the centre
    moved = Rz @ p_nom + t
    # relative to the centre: (0.02, 0, 0) turns to (0, 0.02, 0), then dv = 10 mm along the rotated normal, which is (-0.01, 0, 0)
    assert np.allclose(moved, c0 + np.array([-0.01, 0.02, 0.0]), atol=1e-12)


def test_the_box_moves_by_du_and_dv_in_the_yaw_turned_frame():
    c0 = np.array([0.025, 0.14816, -0.045])
    assert np.allclose(tp.box_centre(c0, 0.0, 7.0, -10.0), c0 + np.array([7e-3, -10e-3, 0.0]))
    assert np.allclose(tp.box_centre(c0, 90.0, 7.0, -10.0), c0 + np.array([10e-3, 7e-3, 0.0]), atol=1e-12)


def test_a_change_of_du_moves_the_box_by_the_rotated_change_only():
    c0 = np.array([0.025, 0.14816, -0.045])
    d = tp.box_centre(c0, 7.0, 7.0, -4.0) - tp.box_centre(c0, 7.0, -7.0, -4.0)
    assert np.allclose(d, tp.rot_z(7.0) @ np.array([14e-3, 0.0, 0.0]))


@needs_inputs
def test_with_no_motion_the_single_slice_solve_returns_the_layout_poses():
    lay, by, _, _, T_knife, centre0, robot = _inputs()
    poses, record = tp.solve_right_poses(robot, by[26.0], T_knife, centre0, 0.0, 0.0)
    for s in tp.STEPS:
        assert np.allclose(poses[s], by[26.0][s], atol=1e-6), s
        assert record[s]["residual_mm"] < 1e-3


@needs_inputs
def test_at_the_ends_with_no_motion_the_geometry_returns_the_layouts_own_joints():
    _, by, band, ends, T_knife, centre0, robot = _inputs()
    for t in ends:
        _, poses, record = tp.episode_geometry(robot, by, T_knife, centre0,
                                               _draws(slice_mm=t, yaw_deg=0.0, place_normal_mm=0.0, place_axis_mm=0.0), band)
        for s in tp.STEPS:
            assert np.allclose(poses[s], by[t][s], atol=1e-6, rtol=0.0), (t, s)  # beta is 0 or 1: the layout's joints, unchanged
            assert record[s]["beta"] == pytest.approx(0.0 if t == ends[0] else 1.0)


@needs_inputs
def test_only_the_blade_axis_shift_moves_the_box_and_the_poses_stay_the_same():
    _, by, band, _, T_knife, centre0, robot = _inputs()
    c_a, poses_a, _ = tp.episode_geometry(robot, by, T_knife, centre0, _draws(place_axis_mm=-4.0), band)
    c_b, poses_b, _ = tp.episode_geometry(robot, by, T_knife, centre0, _draws(place_axis_mm=6.0), band)
    for s in tp.STEPS:
        assert np.array_equal(poses_a[s], poses_b[s]), s  # the knife does not follow du
    assert np.allclose(c_b - c_a, tp.rot_z(5.0) @ np.array([10e-3, 0.0, 0.0]), atol=1e-12)  # the box moves by the change of du


@needs_inputs
def test_a_change_of_the_normal_shift_moves_the_box_and_every_pose():
    _, by, band, _, T_knife, centre0, robot = _inputs()
    c_a, poses_a, _ = tp.episode_geometry(robot, by, T_knife, centre0, _draws(place_normal_mm=3.0), band)
    c_b, poses_b, _ = tp.episode_geometry(robot, by, T_knife, centre0, _draws(place_normal_mm=-6.0), band)
    assert not np.allclose(c_a, c_b)
    for s in tp.STEPS:
        assert not np.allclose(poses_a[s], poses_b[s], atol=1e-6), s  # the knife moves along its normal


@needs_inputs
def test_a_change_of_the_yaw_moves_the_box_and_every_pose():
    _, by, band, _, T_knife, centre0, robot = _inputs()
    c_a, poses_a, _ = tp.episode_geometry(robot, by, T_knife, centre0, _draws(yaw_deg=5.0), band)
    c_b, poses_b, _ = tp.episode_geometry(robot, by, T_knife, centre0, _draws(yaw_deg=-7.0), band)
    assert not np.allclose(c_a, c_b)  # the box turns about its centre with du and dv in it
    for s in tp.STEPS:
        assert not np.allclose(poses_a[s], poses_b[s], atol=1e-6), s  # the knife turns with the tofu


@needs_inputs
def test_the_27_corner_cases_at_both_ends_and_the_middle_solve_on_their_knife_goal_with_the_blade_parallel_and_inside_the_limits():
    lay, by, band, ends, T_knife, centre0, robot = _inputs()
    lim = robot.limits(K.ARM)
    b = tr.bands_from_layout(lay)  # the corners are the layout's interval ends (and the nominal case), not numbers of this test
    corners = list(itertools.product(b["du_mm"], b["dv_mm"], b["yaw_deg"])) + [(0.0, 0.0, 0.0)]
    margins, worst_goal_mm, worst_align = [], 0.0, 0.0
    for t in (ends[0], 0.5 * (ends[0] + ends[1]), ends[1]):
        steps, _ = tp.interpolated_steps(robot, by, T_knife, ends, t)
        for du, dv, yaw in corners:
            _, poses, record = tp.episode_geometry(robot, by, T_knife, centre0,
                                                   _draws(slice_mm=t, yaw_deg=yaw, place_axis_mm=du, place_normal_mm=dv), band)
            Rz, shift = tp.knife_motion(centre0, yaw, dv)
            for s in tp.STEPS:
                q = poses[s]
                margins.append(record[s]["margin_rad"])
                assert np.all(q >= lim[:, 0]) and np.all(q <= lim[:, 1]), (t, du, dv, yaw, s)
                goal = Rz @ steps[s][1] + shift  # the interpolated nominal knife point, moved by the knife's motion (world)
                p_base, _ = ik.hand_pose(robot, q, "right", T_knife)
                worst_goal_mm = max(worst_goal_mm, float(np.linalg.norm(goal - (np.asarray(p_base) + ik.BASE_WORLD_M["right"]))) * 1e3)
            start, end = tp.knife_edge_xy(robot, poses["h30"], T_knife)
            check = blade_alignment(tofu_layout.tofu_pose(lay, yaw)["asset_quat_xyzw"], start, end)
            worst_align = max(worst_align, check["angle_deg"])
            assert check["pass"], (t, du, dv, yaw, check)
    assert worst_goal_mm <= tp.POS_TOL_MM
    assert worst_align <= 0.05
    print(f"smallest joint margin over the 27 corner cases: {min(margins):.4f} rad")
    assert min(margins) > 0.0


@needs_inputs
def test_the_slice_thickness_sweeps_smoothly_between_the_ends_and_stays_inside_the_limits():
    lay, by, band, ends, T_knife, centre0, robot = _inputs()
    lim = robot.limits(K.ARM)
    grid = np.arange(ends[0], ends[1] + 1e-9, SWEEP_STEP_MM)
    worst_change, smallest_margin = 0.0, math.inf
    b = tr.bands_from_layout(lay)
    for dv, yaw in itertools.product((b["dv_mm"][0], 0.0, b["dv_mm"][1]), (b["yaw_deg"][0], 0.0, b["yaw_deg"][1])):
        previous = None
        for t in grid:
            _, poses, record = tp.episode_geometry(robot, by, T_knife, centre0,
                                                   _draws(slice_mm=float(t), yaw_deg=yaw, place_normal_mm=dv, place_axis_mm=0.0), band)
            for s in tp.STEPS:
                assert np.all(poses[s] >= lim[:, 0]) and np.all(poses[s] <= lim[:, 1]), (t, dv, yaw, s)
                smallest_margin = min(smallest_margin, record[s]["margin_rad"])
            if previous is not None:
                change = max(float(np.max(np.abs(poses[s] - previous[s]))) for s in tp.STEPS)
                worst_change = max(worst_change, change)
            previous = poses
    print(f"sweep of {len(grid)} slice thicknesses at 9 (dv, yaw) points: largest joint change between neighbouring "
          f"{SWEEP_STEP_MM} mm steps {math.degrees(worst_change):.4f} deg; smallest joint margin {smallest_margin:.5f} rad")
    assert math.degrees(worst_change) <= SWEEP_CONTINUITY_DEG
    assert smallest_margin > 0.0


@needs_inputs
def test_the_slice_thickness_need_not_be_a_whole_millimetre():
    _, by, band, ends, T_knife, centre0, robot = _inputs()
    _, poses, record = tp.episode_geometry(robot, by, T_knife, centre0, _draws(slice_mm=23.37), band)
    assert record["h0"]["beta"] == pytest.approx((23.37 - ends[0]) / (ends[1] - ends[0]))
    lim = robot.limits(K.ARM)
    assert all(np.all(poses[s] >= lim[:, 0]) and np.all(poses[s] <= lim[:, 1]) for s in tp.STEPS)


@needs_inputs
def test_a_thickness_outside_the_ends_is_refused():
    _, by, band, ends, T_knife, centre0, robot = _inputs()
    for t in (ends[0] - 0.1, ends[1] + 0.1):
        with pytest.raises(tp.PoseSolveError):
            tp.episode_geometry(robot, by, T_knife, centre0, _draws(slice_mm=t), band)


@needs_inputs
def test_a_pose_the_arm_cannot_reach_refuses_the_episode():
    _, by, _, _, T_knife, centre0, robot = _inputs()
    with pytest.raises(tp.PoseSolveError):
        tp.solve_right_poses(robot, by[26.0], T_knife, centre0, 0.0, 400.0)


@needs_inputs
def test_a_missing_nominal_pose_refuses_the_episode():
    _, by, _, _, T_knife, centre0, robot = _inputs()
    nominal = {s: q for s, q in by[26.0].items() if s != "h60_up"}
    with pytest.raises(tp.PoseSolveError):
        tp.solve_right_poses(robot, nominal, T_knife, centre0, 0.0, 0.0)


@needs_inputs
def test_a_layout_whose_ends_hold_their_hands_differently_is_refused():
    _, by, band, ends, T_knife, centre0, robot = _inputs()
    bad = {t: dict(poses) for t, poses in by.items()}
    wrist = np.array(bad[ends[1]]["h0"], dtype=float)
    wrist[6] += 0.02  # the last wrist joint turns the high end's hand by about a degree, against the low end's
    bad[ends[1]]["h0"] = wrist
    with pytest.raises(tofu_layout.LayoutError, match="hands"):
        tp.episode_geometry(robot, bad, T_knife, centre0, _draws(slice_mm=26.0), band)


@needs_inputs
def test_the_real_layouts_ends_hold_their_hands_within_the_tolerance():
    _, by, _, ends, T_knife, _, robot = _inputs()
    assert tp.frame_check(robot, by, T_knife, ends) <= tp.SLICE_FRAME_TOL_DEG


@needs_inputs
def test_the_real_layouts_middle_slices_are_recorded_by_the_family_check_and_not_interpolated_through():
    _, by, _, ends, _, _, _ = _inputs()
    family = tp.layout_family_check(by, ends)
    expected = {str(t) for t in by if ends[0] < t < ends[1]}
    for key, rec in family.items():  # the record of the middle slices against the outer interpolation, printed for the review
        steps = ", ".join(f"{s} {v:.4f}" for s, v in rec["max_joint_diff_deg_by_step"].items())
        print(f"layout family check, slice {key} mm (deg, largest joint difference per step): {steps}")
    assert set(family) == expected
    for key, rec in family.items():
        assert 0.0 < rec["beta"] < 1.0 and set(rec["max_joint_diff_deg_by_step"]) == set(tp.STEPS)
        assert all(np.isfinite(v) and v >= 0.0 for v in rec["max_joint_diff_deg_by_step"].values())


def test_a_middle_slice_on_the_straight_line_between_the_ends_has_no_family_difference():
    q_lo = np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7])
    q_hi = np.array([-0.3, 0.2, 0.1, -0.4, 0.5, -0.6, 0.2])
    by = {22.0: {s: q_lo for s in tp.STEPS}, 26.0: {s: 0.5 * (q_lo + q_hi) for s in tp.STEPS}, 30.0: {s: q_hi for s in tp.STEPS}}
    family = tp.layout_family_check(by, (22.0, 30.0))
    assert set(family) == {"26.0"} and family["26.0"]["beta"] == pytest.approx(0.5)
    assert all(v < 1e-9 for v in family["26.0"]["max_joint_diff_deg_by_step"].values())


REVIEW_CORNERS = [Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/review_codelead_1114/outer_family_corner_poses_lat25.json')),
                  Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/review_codelead_1114/outer_family_corner_poses_t26.json'))]


@needs_inputs
def test_the_zero_motion_vertical_leg_is_vertical_ends_at_the_end_pose_and_climbs_linearly():
    _, by, band, _, T_knife, centre0, robot = _inputs()
    _, poses, _ = tp.episode_geometry(robot, by, T_knife, centre0,
                                      _draws(slice_mm=26.0, yaw_deg=0.0, place_normal_mm=0.0, place_axis_mm=0.0), band)
    n = 10
    leg = tp.vertical_leg(robot, poses["h30"], poses["h0"], T_knife, n)
    base = ik.BASE_WORLD_M["right"]
    p0 = np.asarray(ik.hand_pose(robot, poses["h30"], "right", T_knife)[0], dtype=float) + base
    p1 = np.asarray(ik.hand_pose(robot, poses["h0"], "right", T_knife)[0], dtype=float) + base
    pts = np.array([np.asarray(ik.hand_pose(robot, q, "right", T_knife)[0], dtype=float) + base for q in leg["q"]])
    xy_dev_mm = float(np.max(np.abs(pts[:, :2] - p0[:2]))) * 1e3
    z_expect = p0[2] + (np.arange(1, n + 1) / n) * (p1[2] - p0[2])
    z_dev_mm = float(np.max(np.abs(pts[:, 2] - z_expect))) * 1e3
    print(f"zero motion, 26 mm: x,y deviation from the start {xy_dev_mm:.4f} mm; height from linear {z_dev_mm:.4f} mm; "
          f"largest position residual {float(leg['res_mm'].max()):.4f} mm; largest rotation residual {float(leg['res_rad'].max()):.2e} rad; "
          f"largest step {leg['max_step_deg']:.3f} deg")
    assert xy_dev_mm <= 0.1
    assert z_dev_mm <= 0.1
    assert np.array_equal(leg["q"][-1], poses["h0"])  # the last tick is the end pose, assigned
    assert float(leg["res_rad"].max()) <= 2e-3
    assert leg["ok"]


@pytest.mark.skipif(not (LAYOUT_FILE.exists() and KNIFE_FILE.exists() and all(f.exists() for f in REVIEW_CORNERS)),
                    reason="the layout, the knife mount or the code lead's corner files are not on this machine")
def test_the_legs_solve_at_all_97_corners_within_the_steps_and_the_joint_limits():
    robot = K.Robot()
    T_knife = km.load_knife_mount(str(KNIFE_FILE))["T"]
    lim = robot.limits(K.ARM)
    for f in REVIEW_CORNERS:
        d = json.loads(f.read_text(encoding="utf-8"))
        steps = d["steps"]
        worst_step, worst_dev, worst_last, over_3, min_margin, n_ok, failing = 0.0, 0.0, 0.0, 0, np.inf, 0, []
        for c in d["corners"]:
            S = {s: np.asarray(q, dtype=float) for s, q in zip(steps, c["qR"])}
            legs = [("R3b", tp.vertical_leg(robot, S["h30"], S["h0"], T_knife, 10)),
                    ("R4a", tp.vertical_leg(robot, S["h0"], S["h30_up"], T_knife, 5))]
            print(f"  corner {c['args']}: R3b largest step {legs[0][1]['max_step_deg']:.3f} deg (last {legs[0][1]['step_deg'][-1]:.3f}), "
                  f"largest deviation from the joint line {legs[0][1]['max_dev_from_line_deg']:.3f} deg, min margin "
                  f"{legs[0][1]['margin_rad'].min():.5f} rad; R4a largest step {legs[1][1]['max_step_deg']:.3f} deg (last "
                  f"{legs[1][1]['step_deg'][-1]:.3f}), largest deviation {legs[1][1]['max_dev_from_line_deg']:.3f} deg, min margin "
                  f"{legs[1][1]['margin_rad'].min():.5f} rad")
            for tag, leg in legs:
                worst_step = max(worst_step, leg["max_step_deg"])
                worst_last = max(worst_last, float(leg["step_deg"][-1]))
                worst_dev = max(worst_dev, leg["max_dev_from_line_deg"])
                over_3 += int(leg["max_step_deg"] > 3.0)
                min_margin = min(min_margin, float(leg["margin_rad"].min()))
                for q in leg["q"]:
                    assert np.all(q >= lim[:, 0]) and np.all(q <= lim[:, 1]), (c["args"], tag)
                if leg["ok"]:
                    n_ok += 1
                else:
                    failing.append((c["args"], tag))
        print(f"{f.name}: {len(d['corners'])} corners, {n_ok}/{2 * len(d['corners'])} legs ok; largest step between ticks "
              f"{worst_step:.3f} deg ({over_3} legs above 3 deg); largest step into the end pose {worst_last:.3f} deg; largest "
              f"deviation from the joint line {worst_dev:.3f} deg; smallest joint margin {min_margin:.5f} rad")
        assert worst_dev <= 1.0, worst_dev  # the solver's pull stays within a degree of the joint line: no drift along the leg
        assert not failing, failing[:3]


@needs_inputs
def test_a_leg_whose_end_is_far_off_the_path_is_not_ok():
    _, by, _, _, T_knife, _, robot = _inputs()
    S = np.asarray(by[26.0]["h30"], dtype=float)
    far = S.copy()
    far[0] += 2.0 * np.pi  # the same hand on another branch of the joint space, a full turn away: the last step cannot be within the bound
    leg = tp.vertical_leg(robot, S, far, T_knife, 10)
    assert not leg["ok"] and leg["max_step_deg"] > ds.MOTION_BOUND_DEG


def test_the_leg_needs_at_least_one_tick():
    with pytest.raises(ValueError):
        tp.vertical_leg(None, np.zeros(7), np.zeros(7), np.eye(4), 0)
