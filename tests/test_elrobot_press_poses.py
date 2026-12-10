# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the left press pose, its approach and the decided stems (scripts/elrobot/twoarm/press_poses.py, coder 2, 2026-11-14; C5, and
the code lead's contact-face fix of the same day).

The press point is the layout's at zero motion and turns with the yaw about the box centre. At zero motion the left poses are the layout's
(within the solve's tolerance). On the same inputs the pose matches the code lead's oracle (review_codelead_1114/left_press_oracle.py), and the
test prints the largest joint difference (one definition and one solver: about 1e-15 rad). The contact face is the tool point's offset from the
layout: at the layout's press pose the face is at the press point, and the descent and the press path put the face, not the tool, on the press
profile (the heights are read with patch_point). An unreachable press is refused. The controller's depth bound lies below the design's overpress
at the top of the force band. The approach's stem, the right arm's stem (decided with the left pressed) and the approach with the deepest press
keep the 10 mm gap, measured exactly. Every number the tests use comes from the layout file, the knife mount or the collider hulls; the oracle test needs the
code lead's review file."""

import importlib.util, os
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
import plan_gap as pg  # noqa: E402
import press_control as pcn  # noqa: E402
import press_poses as pp_mod  # noqa: E402
import tofu_dart  # noqa: E402
import tofu_layout  # noqa: E402
import tofu_poses as tp  # noqa: E402
import tofu_random as tr  # noqa: E402
from exact_clearance import ExactClearance  # noqa: E402

LAYOUT_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/layout_tofu.json'))
KNIFE_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json'))
HULLS = TWOARM / "collider_hulls.npz"
ORACLE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/review_codelead_1114/left_press_oracle.py'))
needs_inputs = pytest.mark.skipif(not (LAYOUT_FILE.exists() and KNIFE_FILE.exists() and HULLS.exists()),
                                  reason="the layout, the knife mount or the collider hulls are not on this machine")
needs_oracle = pytest.mark.skipif(not ORACLE.exists(), reason="the code lead's left press oracle is not on this machine")
SIGMA_M, TAU_S, CLIP_M, DT_S = 0.010, 0.5, 0.025, 0.1  # the runner's DART draws (design 4)


def _inputs():
    lay, _ = tofu_layout.load_layout(LAYOUT_FILE)
    T_knife = km.load_knife_mount(str(KNIFE_FILE))["T"]
    clearance = ExactClearance(str(HULLS), T_G_knife=T_knife)
    return lay, T_knife, clearance, K.Robot()


def _nominal_draws(lay, **changes):
    """The draws of the layout's own press point: zero shifts and yaw, the press point from the layout's tofu-frame fields."""
    frame = lay["left_press"]["press_point_in_tofu_frame_mm"]
    draws = {"slice_mm": 26.0, "yaw_deg": 0.0, "place_axis_mm": 0.0, "place_normal_mm": 0.0,
             "press_d_mm": float(frame["d_from_near_end"]), "press_lateral_mm": float(frame["u"])}
    draws.update(changes)
    return draws


def _contact_heights_mm(robot, qs, offset, top_z):
    """The contact face's height above the top face [mm] for each joint vector in qs."""
    return np.array([(pp_mod.patch_point(robot, q, offset)[2] - top_z) * 1e3 for q in qs])


@needs_inputs
def test_the_press_point_is_the_layouts_at_zero_motion():
    lay, _, _, _ = _inputs()
    c0 = tofu_layout.tofu_pose(lay)["centre_m"]
    d = _nominal_draws(lay)
    pp = pp_mod.press_point(lay, c0, 0.0, d["press_d_mm"], d["press_lateral_mm"])
    assert np.allclose(pp, lay["left_press"]["press_point_world_m"], atol=0.01e-3)  # the file rounds the point to 0.1 mm


@needs_inputs
def test_the_press_point_turns_with_the_yaw_about_the_box_centre():
    lay, _, _, _ = _inputs()
    c = tp.box_centre(tofu_layout.tofu_pose(lay)["centre_m"], 0.0, 3.0, -4.0)
    d = _nominal_draws(lay)
    p0 = pp_mod.press_point(lay, c, 0.0, d["press_d_mm"], d["press_lateral_mm"])
    p1 = pp_mod.press_point(lay, c, 30.0, d["press_d_mm"], d["press_lateral_mm"])
    r0, r1 = (p0 - c)[:2], (p1 - c)[:2]
    assert np.isclose(np.linalg.norm(r0), np.linalg.norm(r1), atol=1e-12)
    turned = np.degrees(np.arctan2(r1[1], r1[0]) - np.arctan2(r0[1], r0[0]))
    assert (turned - 30.0 + 180.0) % 360.0 - 180.0 == pytest.approx(0.0, abs=1e-9)


@needs_inputs
def test_the_left_poses_at_zero_motion_are_the_layouts_within_the_solve_tolerance():
    lay, _, _, robot = _inputs()
    out = pp_mod.episode_press(robot, lay, _nominal_draws(lay))
    diffs = {name: float(np.max(np.abs(out["q"][name] - np.asarray(lay["left_press"][key], dtype=float))))
             for name, key in pp_mod.LEFT_POSE_KEYS}
    print(f"zero motion, joints against the layout (rad): {', '.join(f'{k} {v:.2e}' for k, v in diffs.items())}")
    assert max(diffs.values()) <= 1e-4


@needs_inputs
def test_the_contact_face_is_the_press_point_at_the_layouts_press_pose():
    lay, _, _, robot = _inputs()
    offset = pp_mod.patch_offset_tool(robot, lay)
    p = pp_mod.patch_point(robot, lay["left_press"]["q_left_press"], offset)
    gap_mm = float(np.linalg.norm(p - np.asarray(lay["left_press"]["press_point_world_m"], dtype=float))) * 1e3
    tool_p, _ = ik.hand_pose(robot, np.asarray(lay["left_press"]["q_left_press"], dtype=float), "left")
    tool_above_mm = (float(tool_p[2]) - float(lay["left_press"]["press_point_world_m"][2])) * 1e3
    print(f"contact face vs layout press point {gap_mm:.4f} mm; tool frame {tool_above_mm:.3f} mm above the press point")
    assert gap_mm <= 0.05
    assert tool_above_mm > 1.0  # the tool frame is not the contact face: it sits above it at the press


@needs_inputs
@needs_oracle
def test_the_left_press_matches_the_code_leads_oracle_and_prints_the_largest_joint_difference():
    spec = importlib.util.spec_from_file_location("left_press_oracle", ORACLE)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    lay, _, _, robot = _inputs()
    b = tr.bands_from_layout(lay)
    corners = [(du, dv, yaw, d, u) for du in b["du_mm"] for dv in b["dv_mm"] for yaw in b["yaw_deg"] for d in b["press_d_mm"]
               for u in b["press_lateral_mm"]]  # the interval ends of the layout's bands: 32 corners
    names_here_to_oracle = {"press": "press", "prepress": "pre", "high": "high"}
    worst = {k: 0.0 for k in names_here_to_oracle}
    for du, dv, yaw, d, u in corners:
        ours = pp_mod.episode_press(robot, lay, _nominal_draws(lay, yaw_deg=yaw, place_axis_mm=du, place_normal_mm=dv, press_d_mm=d,
                                                               press_lateral_mm=u))["q"]
        theirs, _ = oracle.left_poses((du * 1e-3, dv * 1e-3, yaw, 0.0, d * 1e-3, u * 1e-3))
        for here, there in names_here_to_oracle.items():
            worst[here] = max(worst[here], float(np.max(np.abs(ours[here] - theirs[there]))))
    print(f"oracle comparison over {len(corners)} corners, largest joint difference (rad): "
          + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    assert max(worst.values()) <= 1e-4  # the definitions agree: a larger difference would need its reason recorded here


@needs_inputs
def test_an_unreachable_press_refuses_the_episode():
    lay, _, _, robot = _inputs()
    with pytest.raises(tp.PoseSolveError):
        pp_mod.episode_press(robot, lay, _nominal_draws(lay, place_normal_mm=400.0))


@needs_inputs
def test_the_descent_profile_is_on_the_contact_face_and_each_tick_solves():
    lay, _, _, robot = _inputs()
    out = pp_mod.episode_press(robot, lay, _nominal_draws(lay))
    offset = pp_mod.patch_offset_tool(robot, lay)
    q_desc, rmm, rrad = pp_mod.descent_clean(robot, out["q"]["prepress"], out["goal_tool"]["press"], out["R_goal"]["press"])
    assert q_desc.shape == (pcn.P2A_TICKS, 7)
    assert rmm.max() <= tp.POS_TOL_MM and rrad.max() <= tp.ROT_TOL_RAD
    heights = _contact_heights_mm(robot, q_desc, offset, out["pp"][2])
    profile = np.array([pcn.descent_height_mm(j) for j in range(pcn.P2A_TICKS)])
    print("contact face above the top face, descent ticks (mm): " + " ".join(f"{h:.2f}" for h in heights))
    assert np.max(np.abs(heights - profile)) <= 0.1
    assert heights[0] > 15.0 and heights[-1] == pytest.approx(pcn.HOVER_MIN_MM, abs=0.1)


@needs_inputs
def test_the_p2b_path_runs_on_the_contact_face_from_the_hover_to_the_depth_bound():
    lay, _, _, robot = _inputs()
    out = pp_mod.episode_press(robot, lay, _nominal_draws(lay))
    offset = pp_mod.patch_offset_tool(robot, lay)
    q_desc, _, _ = pp_mod.descent_clean(robot, out["q"]["prepress"], out["goal_tool"]["press"], out["R_goal"]["press"])
    q_path = pp_mod.p2b_rows(robot, q_desc[-1], out["goal_tool"]["press"], out["R_goal"]["press"], n=10)
    heights = _contact_heights_mm(robot, q_path, offset, out["pp"][2])
    targets = np.linspace(pcn.HOVER_MIN_MM, pp_mod.depth_bound_mm(), 11)[1:]
    assert np.max(np.abs(heights - targets)) <= 0.1
    assert heights[-1] == pytest.approx(pp_mod.depth_bound_mm(), abs=0.1)


@needs_inputs
def test_the_approach_is_the_joint_line_then_the_descent_with_the_base_weights():
    lay, _, _, robot = _inputs()
    out = pp_mod.episode_press(robot, lay, _nominal_draws(lay))
    q_desc, _, _ = pp_mod.descent_clean(robot, out["q"]["prepress"], out["goal_tool"]["press"], out["R_goal"]["press"])
    seg, w = pp_mod.approach_segment(out["q"]["prepress"], q_desc)
    n_ticks = 15 + pcn.P2A_TICKS
    assert seg.shape == (n_ticks, 7) and w.shape == (n_ticks,)
    assert np.allclose(seg[14], out["q"]["prepress"]) and np.allclose(w[:15], 1.0)
    assert w[15] == pytest.approx(1.0 - tofu_dart.min_jerk(0.1))  # P2a's first tick: 1 - min_jerk(1 / 10)
    assert w[-1] == pytest.approx(0.0)  # P2a's last tick: 1 - min_jerk(1)


@needs_inputs
def test_the_depth_bound_is_the_controllers_own_and_lies_below_the_design_overpress():
    lay, _, _, _ = _inputs()
    plan = pcn.PressPlan.first_episode()
    bound = pp_mod.depth_bound_mm(plan)
    assert bound == pytest.approx(-(pcn.P2B_EXTRA_MM + plan.f_lo_n / plan.k_limit_nmm + plan.p3_ticks * plan.v_mm_per_tick))
    overpress_mm = 1e3 * float(lay["spec_values_for_tofu_spec"]["overpress_m_for_force_N"]["0.5"])  # the design's, at the top of the band
    assert bound < -overpress_mm


@needs_inputs
def test_the_left_approach_stem_passes_the_gap_the_joint_limits_and_the_motion_bound():
    lay, T_knife, clearance, robot = _inputs()
    out = pp_mod.episode_press(robot, lay, _nominal_draws(lay))
    q_desc, _, _ = pp_mod.descent_clean(robot, out["q"]["prepress"], out["goal_tool"]["press"], out["R_goal"]["press"])
    seg, w = pp_mod.approach_segment(out["q"]["prepress"], q_desc)
    stem = pp_mod.decide_left_stem(1, robot, clearance, T_knife, seg, w, sigma_m=SIGMA_M, tau_s=TAU_S, clip_m=CLIP_M, dt_s=DT_S)
    assert stem.check.ok and stem.check.min_gap_mm >= ds.THRESHOLD_MM
    assert stem.ik_residual["max_mm"] <= ds.IK_RESIDUAL_MM and stem.motion.worst_deg <= ds.MOTION_BOUND_DEG


@needs_inputs
def test_the_right_stem_decided_with_the_left_pressed_keeps_ten_millimetres():
    lay, T_knife, clearance, robot = _inputs()
    out = pp_mod.episode_press(robot, lay, _nominal_draws(lay))
    poses = {s: q for s, t, q in tofu_layout.right_pose_list(lay) if t == 26}
    stem = pp_mod.decide_right_stem(1, robot, clearance, T_knife, poses["h60"], poses["h30"], out["q"]["press"],
                                    sigma_m=SIGMA_M, tau_s=TAU_S, clip_m=CLIP_M, dt_s=DT_S)
    assert stem.check.ok and stem.check.min_gap_mm >= ds.THRESHOLD_MM


@needs_inputs
def test_the_approach_with_its_stem_and_the_deepest_press_keep_ten_millimetres_with_the_right_arm_at_zero():
    lay, T_knife, clearance, robot = _inputs()
    out = pp_mod.episode_press(robot, lay, _nominal_draws(lay))
    q_desc, _, _ = pp_mod.descent_clean(robot, out["q"]["prepress"], out["goal_tool"]["press"], out["R_goal"]["press"])
    seg, w = pp_mod.approach_segment(out["q"]["prepress"], q_desc)
    stem = pp_mod.decide_left_stem(1, robot, clearance, T_knife, seg, w, sigma_m=SIGMA_M, tau_s=TAU_S, clip_m=CLIP_M, dt_s=DT_S)
    q_press_path = pp_mod.p2b_rows(robot, stem.q_ticks[-1], out["goal_tool"]["press"], out["R_goal"]["press"])
    left = np.vstack([stem.q_ticks, q_press_path])
    gear = float(lay["left_press"]["gear"])
    plan = np.array([[*q, gear, *np.zeros(7), gear] for q in left])
    phases = ["P1"] * 15 + ["P2a"] * pcn.P2A_TICKS + ["P2b"] * len(q_press_path)
    res = pg.check_plan(robot, clearance, T_knife, plan, phases)
    assert res["ok"], res["first_bad"]
    assert res["min_gap_mm"] >= ds.THRESHOLD_MM  # inf, when no step is within 60 mm, passes


@needs_inputs
def test_a_measured_box_moves_the_press_point_as_the_definition_places_it_at_that_centre_and_yaw():
    lay, _, _, _ = _inputs()
    c0 = tofu_layout.tofu_pose(lay)["centre_m"]
    d = _nominal_draws(lay)
    pp_plan = pp_mod.press_point(lay, c0, 0.0, d["press_d_mm"], d["press_lateral_mm"])
    yaw = 12.0
    c_meas = np.asarray(c0, dtype=float) + np.array([0.003, -0.002, 0.0])  # a measured box, turned and shifted
    R_rel, t_rel = pp_mod.rigid_box_motion(c0, tp.rot_z(0.0), c_meas, tp.rot_z(yaw))
    moved = pp_mod.moved_point(pp_plan, R_rel, t_rel)
    direct = pp_mod.press_point(lay, c_meas, yaw, d["press_d_mm"], d["press_lateral_mm"])
    assert np.allclose(moved, direct, atol=1e-12)


@needs_inputs
def test_the_depth_bound_solve_lands_on_the_contact_face_and_the_lift_rises_six_centimetres():
    lay, _, _, robot = _inputs()
    out = pp_mod.episode_press(robot, lay, _nominal_draws(lay))
    offset = pp_mod.patch_offset_tool(robot, lay)
    top = float(out["pp"][2])
    bound = pp_mod.depth_bound_mm()
    q_b, r_mm, r_rad = pp_mod.solve_at_height(robot, out["q"]["press"], out["goal_tool"]["press"], out["R_goal"]["press"], bound)
    assert r_mm <= tp.POS_TOL_MM and r_rad <= tp.ROT_TOL_RAD
    assert (pp_mod.patch_point(robot, q_b, offset)[2] - top) * 1e3 == pytest.approx(bound, abs=0.1)
    tool0, _ = ik.hand_pose(robot, out["q"]["press"], "left")
    goal0 = np.asarray(tool0, dtype=float) + ik.BASE_WORLD_M["left"]
    lift = pp_mod.lift_rows(robot, out["q"]["press"], goal0, out["R_goal"]["press"], 0.06, n=10)
    tool_end, _ = ik.hand_pose(robot, lift[-1], "left")
    assert (float(tool_end[2]) - float(tool0[2])) * 1e3 == pytest.approx(60.0, abs=0.1)
    zs = [float(ik.hand_pose(robot, q, "left")[0][2]) for q in lift]
    assert np.all(np.diff(zs) > 0.0)
