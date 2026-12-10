# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the arms' IK (scripts/elrobot/twoarm/arm_ik.py, coder 2, 2026-11-14; review C10b).

What is asserted, and what is not:
- Zero offsets return the clean joints exactly.
- The zero pose and the left grasp pose converge on the 5x5 grid of +-25 mm board-plane offsets. At the zero pose the arm is nearly
  singular (the sixth singular value of the hand Jacobian is 1.1e-3, against 3.9e-2 at a generic pose), so the joints move up to 65
  degrees there; the 25-degree bound is therefore asserted at the grasp pose only.
- The right cut poses (layout_recommend_v4_cuts80.json, right_poses[0] at h60 and right_poses[1] at h30) converge on the offsets they can
  reach. The unreachable ones are not hidden: the solve returns the residual it stopped with, and the test asserts that residual.
  At both poses the unreachable offsets need rev_motor_04 beyond its limit (100.5 degrees, from the URDF): the joint is at its limit at
  the end of the solve, and the same solve without the limits converges in 3 to 4 iterations.
The URDF, the knife mount and the layout are skipped when they are not on this machine."""

import hashlib, os
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import arm_ik as ik  # noqa: E402
import arm_poses  # noqa: E402
import elrobot_kin as K  # noqa: E402
import knife_mount  # noqa: E402

URDF = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_src/elrobot_follower.urdf'))
KNIFE_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json'))
LAYOUT = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/robot/figs/layout_recommend_v4_cuts80.json'))
TOOL_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/review_codelead_1114/tool_frame_in_gripper_base.json'))
TOOL_SHA = "f00a52ec44483c8c491fc76bbe6d563163ec4dc8707bf2e95bc2bb564c6b3244"
needs_urdf = pytest.mark.skipif(not URDF.exists(), reason="the research-1 URDF is not on this machine")
needs_knife = pytest.mark.skipif(not (URDF.exists() and KNIFE_FILE.exists()), reason="the knife mount file is not on this machine")
needs_layout = pytest.mark.skipif(not (URDF.exists() and LAYOUT.exists()), reason="the cut layout is not on this machine")
needs_tool_file = pytest.mark.skipif(not TOOL_FILE.exists(), reason="the tool frame record is not on this machine")


@pytest.fixture(scope="module")
def robot():
    return K.Robot()


@pytest.fixture(scope="module")
def knife_T():
    return knife_mount.load_knife_mount(str(KNIFE_FILE))["T"] if KNIFE_FILE.exists() else None


def _grid(values):
    return [(float(x), float(y)) for x in values for y in values]


GRID_5 = np.linspace(-0.025, 0.025, 5)


def _solve_at(robot, q_clean, side, tool, x, y):
    p0, R0 = ik.hand_pose(robot, q_clean, side, tool)
    goal = p0 + ik.BASE_WORLD_M[side] + np.array([x, y, 0.0])
    return ik.solve(robot, q_clean, goal, R0, side, tool)


@needs_urdf
def test_zero_offsets_return_the_clean_joints(robot, knife_T):
    q_clean = np.array([[0.0] * 7, [0.1, -0.2, 0.3, 0.0, 0.5, -0.4, 0.2]])
    zeros = np.zeros((2, 2))
    for side, tool in (("left", None), ("right", knife_T)):
        if side == "right" and tool is None:
            continue
        q_cmd, diag = ik.offset_plan(robot, side, q_clean, zeros, np.ones(2), tool_T=tool)
        assert np.array_equal(q_cmd, q_clean)
        assert np.all(diag["iterations"] == 0)


@needs_urdf
def test_the_zero_pose_converges_on_the_grid_inside_the_limits(robot):
    lo, hi = robot.limits(ik.ARM)[:, 0], robot.limits(ik.ARM)[:, 1]
    for side, tool in (("left", None), ("right", np.eye(4))):
        for x, y in _grid(GRID_5):
            q, rmm, rrad, _ = _solve_at(robot, np.zeros(7), side, tool, x, y)
            assert rmm <= 0.1 and rrad <= 0.002, (side, x, y, rmm, rrad)
            assert np.all(q >= lo - 1e-12) and np.all(q <= hi + 1e-12)


@needs_urdf
def test_the_left_grasp_pose_converges_on_the_grid_within_25_degrees(robot):
    q_clean = np.array([-1.12165, -0.126434, 0.448884, 0.597335, 0.025809, 0.637459, -2.02819])  # layout q_left_grasp
    lo, hi = robot.limits(ik.ARM)[:, 0], robot.limits(ik.ARM)[:, 1]
    for x, y in _grid(GRID_5):
        q, rmm, rrad, _ = _solve_at(robot, q_clean, "left", None, x, y)
        assert rmm <= 0.1 and rrad <= 0.002, (x, y, rmm, rrad)
        assert np.degrees(np.max(np.abs(q - q_clean))) <= 25.0
        assert np.all(q >= lo - 1e-12) and np.all(q <= hi + 1e-12)


@needs_layout
@needs_knife
@pytest.mark.parametrize("idx", [0, 1], ids=["h60", "h30"])
def test_the_right_cut_pose_converges_on_the_reachable_offsets(robot, knife_T, idx):
    """Offsets with y >= 0 are reachable at both cut poses (h60 also at y = -12.5 mm); see the module note on the limit."""
    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    q_clean = np.array(layout["right_poses"][idx]["q_right"])
    lo, hi = robot.limits(ik.ARM)[:, 0], robot.limits(ik.ARM)[:, 1]
    for x in GRID_5:
        for y in GRID_5[GRID_5 >= 0.0]:
            q, rmm, rrad, _ = _solve_at(robot, q_clean, "right", knife_T, float(x), float(y))
            assert rmm <= 0.1 and rrad <= 0.002, (idx, x, y, rmm, rrad)
            assert np.degrees(np.max(np.abs(q - q_clean))) <= 25.0
            assert np.all(q >= lo - 1e-12) and np.all(q <= hi + 1e-12)


@needs_layout
@needs_knife
def test_an_offset_beyond_the_joint_limit_reports_its_residual_and_the_limit_it_hits(robot, knife_T):
    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    lo, hi = robot.limits(ik.ARM)[:, 0], robot.limits(ik.ARM)[:, 1]
    for idx in (0, 1):
        q_clean = np.array(layout["right_poses"][idx]["q_right"])
        q, rmm, rrad, it = _solve_at(robot, q_clean, "right", knife_T, -0.025, -0.025)
        assert rmm > 0.1 and it == ik.MAX_ITERATIONS  # reported, not hidden
        assert np.all(q >= lo - 1e-12) and np.all(q <= hi + 1e-12)
        j = K.ARM.index("rev_motor_04")
        assert abs(q[j] - hi[j]) < 1e-9 or abs(q[j] - lo[j]) < 1e-9


@needs_urdf
def test_the_same_input_gives_the_same_output(robot):
    q_clean = np.array([0.05, -0.1, 0.2, 0.0, 0.3, -0.2, 0.1])
    a = ik.solve(robot, q_clean, [0.0, 0.2, 0.1], np.eye(3), "left")
    b = ik.solve(robot, q_clean, [0.0, 0.2, 0.1], np.eye(3), "left")
    assert np.array_equal(a[0], b[0]) and a[1:] == b[1:]


@needs_urdf
def test_an_unconverged_solve_reports_its_own_residual(robot):
    q_clean = np.zeros(7)
    p0, R0 = ik.hand_pose(robot, q_clean, "left")
    goal = p0 + ik.BASE_WORLD_M["left"] + np.array([0.025, 0.025, 0.0])
    q, rmm, rrad, it = ik.solve(robot, q_clean, goal, R0, "left", max_iterations=1)
    assert it == 1 and rmm > 0.1
    p, R = ik.hand_pose(robot, q, "left")
    assert rmm == pytest.approx(float(np.linalg.norm(goal - ik.BASE_WORLD_M["left"] - p)) * 1000.0)


@needs_urdf
def test_the_right_hand_is_the_knife_edge_midpoint_on_the_gripper_base(robot):
    q7 = np.zeros(7)
    T, _ = robot.fk({**{n: 0.0 for n in K.ARM}, "rev_motor_08": 0.0})
    G = T["Gripper_Base_v1_1"]
    point, rot = ik.hand_pose(robot, q7, "right", np.eye(4))
    assert np.allclose(point, (G @ np.array([ik.KNIFE_EDGE_X, 0.0, 0.0, 1.0]))[:3], atol=1e-12)
    assert np.allclose(rot, G[:3, :3], atol=1e-12)


@needs_urdf
def test_the_left_hand_agrees_with_the_arm_poses_of_the_gripper_base_and_the_tool_constant(robot):
    q7 = np.array([0.1, -0.2, 0.3, 0.0, 0.5, -0.4, 0.2])
    poses = arm_poses.arm_link_poses(robot, q7, 0.0, ik.BASE_WORLD_M["left"])
    K_left = poses["Gripper_Base_v1_1"] @ ik.T_G_TOOL_LEFT
    point_world, rot = ik.hand_pose(robot, q7, "left")
    assert np.allclose(point_world + ik.BASE_WORLD_M["left"], K_left[:3, 3], atol=1e-12)
    assert np.allclose(rot, K_left[:3, :3], atol=1e-12)


def test_a_side_other_than_right_or_left_is_refused():
    with pytest.raises(ValueError):
        ik.solve(object(), np.zeros(7), [0, 0, 0], np.eye(3), "middle")


def test_the_right_hand_needs_the_knife_mount():
    with pytest.raises(ValueError):
        ik._tool("right", None)


@needs_tool_file
def test_the_tool_constant_is_the_recorded_matrix_of_the_recorded_file():
    assert hashlib.sha256(TOOL_FILE.read_bytes()).hexdigest() == TOOL_SHA
    recorded = np.array(json.loads(TOOL_FILE.read_text(encoding="utf-8"))["T_G_tool"], dtype=float)
    assert np.array_equal(ik.T_G_TOOL_LEFT, recorded)
