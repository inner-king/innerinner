# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the press's IK tolerance (coder 2, 2026-11-14; the code lead's review of crash check 2 and its spec of the same day).

The press's left solves used arm_ik's 0.1 mm stop. A hand within 0.1 mm of its goal returns the joints it started from, so each solve was a
dead band: the tool moved in 0.1 mm jumps while the controller asked for 0.014 mm per tick. The press now solves to 1 um
(press_poses.PRESS_POS_TOL_M) wherever it steps the left arm: the plan's P2a descent and P2b path, the P2s/P2b/P3/P4 commands (command_joints),
and the depth bound (solve_at_height). The L5 lift and the measured-box poses keep arm_ik's defaults. A command the solve misses by more than
5 um stops the episode before its tick. Asserted here:
- crash check 2's press schedule (three side corrections at the hover, the descent in 0.0143 mm steps to -0.2 mm, then a climb) realises each
  height and side correction within 2 um, every tick moves the joints, and the same schedule with arm_ik's default tolerance does not: most of
  its ticks hold the joints bit for bit (the counterexample);
- the plan's P2a descent and P2b path are solved to the press's tolerance, and a command outside the workspace is refused;
- command_missed judges against the press's check, and the runner judges and records its commands with it.
The URDF and the layout are skipped when they are not on this machine."""

import sys, os
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import arm_ik as ik  # noqa: E402
import elrobot_kin as K  # noqa: E402
import press_control as pcn  # noqa: E402
import press_poses as pp_mod  # noqa: E402
import tofu_layout  # noqa: E402

URDF = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_src/elrobot_follower.urdf'))
LAYOUT_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/layout_tofu.json'))
needs_layout = pytest.mark.skipif(not (URDF.exists() and LAYOUT_FILE.exists()), reason="the URDF or the layout is not on this machine")

SIDE_CORRECTIONS_MM = ((0.0126, 0.0159), (0.0199, 0.0271), (0.0246, 0.0359))  # crash check 2's three side corrections (P2s)
STEP_MM = 0.0143  # the descent per tick (crash check 2's controller: 0.014327 mm)


def _nominal_draws(lay):
    """The draws of the layout's own press point: zero shifts and yaw (as the press tests use them)."""
    frame = lay["left_press"]["press_point_in_tofu_frame_mm"]
    return {"slice_mm": 26.0, "yaw_deg": 0.0, "place_axis_mm": 0.0, "place_normal_mm": 0.0,
            "press_d_mm": float(frame["d_from_near_end"]), "press_lateral_mm": float(frame["u"])}


def _press_fixture():
    robot = K.Robot()
    lay, _ = tofu_layout.load_layout(LAYOUT_FILE)
    press = pp_mod.episode_press(robot, lay, _nominal_draws(lay))
    goal = np.asarray(press["goal_tool"]["press"], dtype=float).reshape(3)
    R = np.asarray(press["R_goal"]["press"], dtype=float).reshape(3, 3)
    q0 = np.asarray(press["q"]["press"], dtype=float).reshape(7)
    return robot, goal, R, q0, lay, press


def _schedule():
    """(h_mm, side_xy_mm) per tick: the three side corrections at the hover, the descent in STEP_MM steps to -0.2 mm (84 ticks), then a climb."""
    rows = [(1.0, s) for s in SIDE_CORRECTIONS_MM]
    side = SIDE_CORRECTIONS_MM[-1]
    h = 1.0
    while h > -0.2:
        h -= STEP_MM
        rows.append((h, side))
    for _ in range(20):
        h += STEP_MM
        rows.append((h, side))
    return rows


def _target(goal, h, side):
    """The world point the press asks for: the press point moved by the side correction (mm) and raised by h (mm)."""
    return goal + np.array([side[0] * 1e-3, side[1] * 1e-3, h * 1e-3])


def _track(robot, q0, goal, R, schedule, solve_tick):
    """Run a schedule: solve_tick(q, goal, R, h, side) -> (q, residual_mm, residual_rad), each tick from the last. Returns the hand's world point
    per tick and the residuals per tick."""
    q = q0.copy()
    points, residuals = [], []
    for h, side in schedule:
        q, r_mm, r_rad = solve_tick(q, goal, R, h, side)
        p, _ = ik.hand_pose(robot, q, "left")
        points.append(np.asarray(p, dtype=float) + ik.BASE_WORLD_M["left"])
        residuals.append((r_mm, r_rad))
    return points, residuals


def _press_tick(robot):
    """The runner's command: press_poses.command_joints, with the press's tolerances."""
    return lambda q, goal, R, h, side: pp_mod.command_joints(robot, q, goal, R, h, side)


def _default_tick(robot):
    """The same command with arm_ik's default tolerance (the stop at 0.1 mm), as the runner made it before the change."""
    def solve(q, goal, R, h, side):
        q, r_mm, r_rad, _ = ik.solve(robot, q, _target(goal, h, side), R, "left")
        return np.asarray(q, dtype=float), float(r_mm), float(r_rad)
    return solve


def test_the_press_tolerances_and_their_check_are_the_code_leads_values():
    assert pp_mod.PRESS_POS_TOL_M == 1e-6 and pp_mod.PRESS_ROT_TOL_RAD == 1e-5
    assert pp_mod.PRESS_CHECK_POS_MM == pytest.approx(5 * pp_mod.PRESS_POS_TOL_M * 1e3)  # five times the solve's position tolerance
    assert pp_mod.PRESS_CHECK_ROT_RAD == pytest.approx(10 * pp_mod.PRESS_ROT_TOL_RAD)  # ten times its rotation tolerance


def test_command_missed_judges_against_the_press_check_and_not_the_old_stop():
    assert not pp_mod.command_missed(0.0, 0.0)
    assert not pp_mod.command_missed(pp_mod.PRESS_CHECK_POS_MM, pp_mod.PRESS_CHECK_ROT_RAD)  # equal to the check is not missed
    assert pp_mod.command_missed(1.01 * pp_mod.PRESS_CHECK_POS_MM, 0.0)
    assert pp_mod.command_missed(0.0, 1.01 * pp_mod.PRESS_CHECK_ROT_RAD)
    assert pp_mod.command_missed(0.0995, 0.0)  # a residual the old 0.1 mm stop accepted is missed by the press


@needs_layout
def test_the_press_schedule_realises_each_height_and_side_correction_within_2_micrometres():
    robot, goal, R, q0, _, _ = _press_fixture()
    schedule = _schedule()
    points, residuals = _track(robot, q0, goal, R, schedule, _press_tick(robot))
    for (h, side), p, (r_mm, r_rad) in zip(schedule, points, residuals):
        assert not pp_mod.command_missed(r_mm, r_rad), (h, r_mm, r_rad)
        err = p - _target(goal, h, side)
        assert np.all(np.abs(err) <= 2e-6), (h, side, err)  # the height and the side correction, each axis
    heights = [p[2] for p in points]
    for k in range(1, len(schedule)):
        dh = (schedule[k][0] - schedule[k - 1][0]) * 1e-3
        assert abs((heights[k] - heights[k - 1]) - dh) <= 2e-6, (k, schedule[k][0])


@needs_layout
def test_every_tick_of_the_schedule_moves_the_joints_with_the_press_tolerance():
    """A 0.0143 mm command step changes the joint target on every tick (the largest joint change is above 1e-8 rad, where the dead band
    left the joints where they were)."""
    robot, goal, R, q0, _, _ = _press_fixture()
    q_prev = q0.copy()
    for k, (h, side) in enumerate(_schedule()):
        q, _, _ = pp_mod.command_joints(robot, q_prev, goal, R, h, side)
        assert np.max(np.abs(q - q_prev)) > 1e-8, (k, h, side)
        q_prev = q


@needs_layout
def test_the_same_schedule_with_arm_ik_default_tolerance_misses_by_tens_of_micrometres():
    robot, goal, R, q0, _, _ = _press_fixture()
    schedule = _schedule()
    points, _ = _track(robot, q0, goal, R, schedule, _default_tick(robot))
    worst = max(abs(p[2] - _target(goal, h, side)[2]) for (h, side), p in zip(schedule, points))
    assert worst >= 5e-5, worst  # 50 um: the 0.1 mm stop holds the joints still until the hand is that far off


@needs_layout
def test_with_arm_ik_default_tolerance_most_ticks_hold_the_joints_bit_for_bit():
    """The counterexample in joints: a command the 0.1 mm stop accepts returns the joints it started from, to the last bit, tick after tick."""
    robot, goal, R, q0, _, _ = _press_fixture()
    q_prev = q0.copy()
    still = 0
    for h, side in _schedule():
        q, _, _, _ = ik.solve(robot, q_prev, _target(goal, h, side), R, "left")
        q = np.asarray(q, dtype=float)
        still += int(q.tobytes() == q_prev.tobytes())
        q_prev = q
    assert still >= 70, still


@needs_layout
def test_the_planned_p2a_descent_is_solved_to_the_press_tolerance():
    """The plan's P2a descent is the solve the runner executes as its approach: every tick's residual is within 1 um, and the default
    tolerance on the same ticks leaves residuals far larger (the dead band of the old plan)."""
    robot, goal, R, _, lay, press = _press_fixture()
    q_desc, rmm, rrad = pp_mod.descent_clean(robot, press["q"]["prepress"], goal, press["R_goal"]["press"])
    assert np.all(rmm <= 1e-3) and np.all(rrad <= 1e-5), (rmm, rrad)
    q_run = np.asarray(press["q"]["prepress"], dtype=float)
    default_mm = []
    for j in range(pcn.P2A_TICKS):
        q, r_mm, _, _ = ik.solve(robot, q_run, goal + np.array([0.0, 0.0, pcn.descent_height_mm(j) * 1e-3]), press["R_goal"]["press"], "left")
        q_run = np.asarray(q, dtype=float)
        default_mm.append(r_mm)
    assert max(default_mm) > 5e-3, max(default_mm)


@needs_layout
def test_the_planned_p2b_path_is_solved_to_the_press_tolerance():
    robot, goal, R, _, _, press = _press_fixture()
    q_desc, _, _ = pp_mod.descent_clean(robot, press["q"]["prepress"], goal, press["R_goal"]["press"])
    n = 10
    q_path = pp_mod.p2b_rows(robot, q_desc[-1], goal, R, n=n)
    heights = np.linspace(pcn.HOVER_MIN_MM, pp_mod.depth_bound_mm(None), n + 1)[1:]
    for q, h in zip(q_path, heights):
        p, _ = ik.hand_pose(robot, q, "left")
        err = np.asarray(p, dtype=float) + ik.BASE_WORLD_M["left"] - (goal + np.array([0.0, 0.0, h * 1e-3]))
        assert np.linalg.norm(err) <= 2e-6, (h, err)


@needs_layout
def test_a_command_outside_the_workspace_is_refused():
    robot, goal, R, q0, _, _ = _press_fixture()
    _, r_mm, r_rad = pp_mod.command_joints(robot, q0, goal, R, 1.0, (500.0, 0.0))  # the goal 0.5 m from the press point
    assert r_mm > 5.0 and pp_mod.command_missed(r_mm, r_rad)


def test_the_runner_judges_and_records_its_press_commands_with_the_press_check():
    src = (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")
    assert "press_poses.command_missed(r_mm, r_rad)" in src
    assert "tofu_poses.POS_TOL_MM or r_rad > tofu_poses.ROT_TOL_RAD" not in src
    assert '"ik_tolerance"' in src and '"ik_residual_max"' in src
