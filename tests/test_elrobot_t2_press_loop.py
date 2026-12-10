# SPDX-License-Identifier: Apache-2.0
"""The T2 press's per-tick call (scripts/elrobot/twoarm/t2_press_loop.py) on the pinned layout: the plate's frame is calibrated to the
layout's press pose (the plate's centre there is the layout's press point, its yaw the tofu's), a commanded height moves the plate by that
height, the plate poses follow the physics steps, and one controller call runs on fake physics steps.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_layout as L  # noqa: E402
import t2_press_loop as P  # noqa: E402


def _layout():
    if not L.LAYOUT.exists():
        pytest.skip("the pinned kitchen layout is not on this machine")
    layout, _ = L.load_pinned_layout()
    return layout


@pytest.fixture(scope="module")
def rig():
    import elrobot_kin as ek
    return P.make_press_rig(ek.Robot(), _layout())


def test_at_the_press_pose_the_plate_centre_is_the_layout_press_point(rig):
    pose = P.plate_pose_at(rig, _layout()["left_press"]["q_left_press"])
    assert np.allclose(pose.centre, rig.press_point_m, atol=1e-9, rtol=0.0)


def test_at_the_press_pose_the_plate_yaw_is_the_tofu_yaw(rig):
    pose = P.plate_pose_at(rig, _layout()["left_press"]["q_left_press"])
    assert pose.yaw == pytest.approx(np.deg2rad(_layout()["tofu"]["yaw_deg"]), abs=1e-9)


def test_a_zero_height_command_reproduces_the_press_pose(rig):
    q = np.asarray(_layout()["left_press"]["q_left_press"], dtype=float)
    q0, r_mm, r_rad = P.pp.command_joints(rig.robot, q, rig.goal_tool_m, rig.R_goal, 0.0)
    assert r_mm < 0.005 and not P.pp.command_missed(r_mm, r_rad)
    assert np.allclose(q0, q, atol=1e-4, rtol=0.0)


def test_a_commanded_height_moves_the_plate_by_that_height(rig):
    q = np.asarray(_layout()["left_press"]["q_left_press"], dtype=float)
    for h_mm in (1.0, 5.0, 20.0):
        q_h, r_mm, r_rad = P.pp.command_joints(rig.robot, q, rig.goal_tool_m, rig.R_goal, h_mm)
        assert not P.pp.command_missed(r_mm, r_rad), h_mm
        dz = P.plate_pose_at(rig, q_h).centre[2] - rig.press_point_m[2]
        assert dz == pytest.approx(h_mm * 1e-3, abs=1e-4), (h_mm, dz)  # within 0.1 mm of the commanded height


def test_the_plate_poses_of_a_tick_end_at_the_target_pose(rig):
    q0 = np.asarray(_layout()["left_press"]["q_left_press"], dtype=float)
    q1, _, _ = P.pp.command_joints(rig.robot, q0, rig.goal_tool_m, rig.R_goal, 2.0)
    poses, joints = P.tick_plate_poses(rig, q0, q1)
    assert len(poses) == len(joints) == P.PHYSICS_STEPS == 12
    assert np.allclose(joints[-1], q1, atol=1e-12, rtol=0.0)
    end = P.plate_pose_at(rig, q1)
    assert np.allclose(poses[-1].centre, end.centre, atol=1e-12, rtol=0.0) and poses[-1].yaw == pytest.approx(end.yaw, abs=1e-12)


def _steps(press_z, rest=""):
    return [SimpleNamespace(rest_reason=rest, press_force=np.array([0.0, 0.0, press_z])) for _ in range(12)]


def test_the_observation_depth_is_zero_at_the_press_point_and_the_reaction_is_the_steps_z(rig):
    poses = [SimpleNamespace(centre=rig.press_point_m.copy()) for _ in range(12)]
    obs = P.tick_observation(_steps(0.3), poses, rig, "rig")
    assert np.allclose(obs.depth_steps_mm, 0.0, atol=1e-9)
    assert np.allclose(obs.reaction_steps_n, 0.3)


def test_one_controller_call_commands_a_height_the_arm_reaches(rig):
    import press_control_mpm as pcm
    layout = _layout()
    q = np.asarray(layout["left_press"]["q_left_press"], dtype=float)
    plan = pcm.Plan()
    state, cmd0 = pcm.initial_state(plan)
    poses = [P.plate_pose_at(rig, q) for _ in range(12)]
    # a not-near tick: the solver rested, so its reactions are NaN; P2a's clock runs on and the height moves
    obs = P.tick_observation(_steps(float("nan"), rest="not_near"), poses, rig, "rig")
    res = P.press_command(rig, state, obs, plan, q)
    assert not res.missed
    reached = P.plate_pose_at(rig, res.q_left).centre[2] - rig.press_point_m[2]
    assert reached == pytest.approx(res.command.h_mm * 1e-3, abs=1e-4)  # the joints reach the commanded height within 0.1 mm


def test_an_unreachable_press_command_is_missed_and_a_reachable_one_is_not(rig):
    import dataclasses
    import press_control_mpm as pcm
    layout = _layout()
    q = np.asarray(layout["left_press"]["q_left_press"], dtype=float)
    plan = pcm.Plan()
    state, _ = pcm.initial_state(plan)
    poses = [P.plate_pose_at(rig, q) for _ in range(12)]
    obs = P.tick_observation(_steps(float("nan"), rest="not_near"), poses, rig, "rig")
    ok = P.press_command(rig, state, obs, plan, q)
    assert ok.missed is False
    far = dataclasses.replace(rig, goal_tool_m=rig.goal_tool_m + np.array([0.5, 0.0, 0.0]))  # a goal half a metre away: out of reach
    bad = P.press_command(far, state, obs, plan, q)
    assert bad.missed is True and bad.residual_mm > 0.005


def test_the_kitchen_poses_with_the_kitchen_top_give_the_rig_depth(rig):
    import elrobot_kin as ek  # noqa: F401  (the rig fixture already holds the robot)
    layout = _layout()
    t = np.array([-0.2289, -0.2516, 0.07104])
    rig_k = P.make_press_rig(rig.robot, layout, kitchen_t=t)
    poses_rig = [P.plate_pose_at(rig_k, layout["left_press"]["q_left_press"]) for _ in range(12)]
    poses_kit = [P.shift_plate_pose(p, t) for p in poses_rig]
    steps = _steps(0.3)
    d_rig = P.tick_observation(steps, poses_rig, rig_k, "rig").depth_steps_mm
    d_kit = P.tick_observation(steps, poses_kit, rig_k, "kitchen").depth_steps_mm
    assert np.allclose(d_rig, d_kit, atol=1e-9, rtol=0.0)
    assert np.allclose(d_kit, 0.0, atol=1e-6)  # on the top, both ways


def test_the_wrong_frame_label_is_71_mm_off(rig):
    layout = _layout()
    t = np.array([-0.2289, -0.2516, 0.07104])
    rig_k = P.make_press_rig(rig.robot, layout, kitchen_t=t)
    poses_kit = [P.shift_plate_pose(P.plate_pose_at(rig_k, layout["left_press"]["q_left_press"]), t) for _ in range(12)]
    wrong = P.tick_observation(_steps(0.3), poses_kit, rig_k, "rig").depth_steps_mm  # kitchen poses, rig top
    assert np.allclose(wrong, -1e3 * 0.07104, atol=1e-3)  # depth = top - bottom: the kitchen bottom is 71.04 mm above the rig top, so -71.04


def test_the_frame_is_required_and_checked(rig):
    layout = _layout()
    with pytest.raises(TypeError):
        P.tick_observation(_steps(0.3), [P.plate_pose_at(rig, layout["left_press"]["q_left_press"])] * 12, rig)  # no frame
    with pytest.raises(ValueError):
        P.tick_observation(_steps(0.3), [P.plate_pose_at(rig, layout["left_press"]["q_left_press"])] * 12, rig, "tool")
    with pytest.raises(ValueError):
        P.tick_observation(_steps(0.3), [P.plate_pose_at(rig, layout["left_press"]["q_left_press"])] * 12, rig, "kitchen")  # no kitchen origin


def test_the_depth_is_read_from_the_measured_poses_by_default(rig):
    assert P.OBSERVED_POSE_SOURCE == "measured"
    m, c = ["measured"], ["commanded"]
    assert P.observation_poses("measured", m, c) == m and P.observation_poses("commanded", m, c) == c
    with pytest.raises(ValueError):
        P.observation_poses("tool", m, c)


def _press_state(stage, failure=None, steps=(), f_touch=0.05):
    import press_control_mpm as pcm
    return pcm.State(stage=stage, failure=failure, gate_steps=tuple(steps), f_touch_n=f_touch)


def test_press_end_passes_at_the_gate_and_reports_the_gate():
    import press_control_mpm as pcm
    plan = pcm.Plan()
    end = P.press_end(_press_state("GATE", None, [(1.0, 0.5)] * 5), plan, np.zeros(7))
    assert end.ended is True and end.stopped is None and end.source is None
    assert end.gate["passed"] is True


def test_press_end_stops_with_the_gate_as_its_source_when_the_gate_fails():
    import press_control_mpm as pcm
    plan = pcm.Plan()
    st = _press_state("GATE", pcm.FAIL_OUT_OF_RANGE, [(1.5, 0.5)] * 5)  # 0.5 mm off d_press: out of the window
    end = P.press_end(st, plan, np.zeros(7))
    assert end.ended is True and end.stopped == pcm.FAIL_OUT_OF_RANGE and end.source == "gate"
    assert end.gate["passed"] is False


def test_press_end_names_the_controller_when_it_failed_before_the_gate():
    import press_control_mpm as pcm
    plan = pcm.Plan()
    end = P.press_end(_press_state("P2b", pcm.FAIL_TIME_OUT), plan, np.zeros(7))
    assert end.ended is True and end.stopped == pcm.FAIL_TIME_OUT and end.source == "controller" and end.gate is None


def test_press_end_goes_on_while_the_press_is_running_and_stops_at_the_cap():
    import press_control_mpm as pcm
    plan = pcm.Plan()
    running = P.press_end(_press_state("P2b"), plan, np.zeros(7))
    assert running.ended is False and running.stopped is None and running.source is None
    capped = P.press_end(_press_state("P2b"), plan, np.zeros(7), cap_hit=True)
    assert capped.ended is False and capped.stopped == P.PRESS_GUARD_STOP == "press_tick_cap" and capped.source == "guard"


def test_press_end_holds_a_copy_of_the_last_left_command():
    import press_control_mpm as pcm
    q = np.arange(7, dtype=float)
    end = P.press_end(_press_state("P2b"), pcm.Plan(), q)
    end.q_hold[0] = 99.0
    assert q[0] == 0.0 and np.array_equal(end.q_hold[1:], q[1:])
