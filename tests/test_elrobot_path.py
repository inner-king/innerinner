# SPDX-License-Identifier: Apache-2.0
"""The ElRobot's planned knife motions (scripts/cutting/elrobot_path.py), checked on the CPU against the generator's own motion code.

What is checked: the planned move is the pose list tofu_og_cut.move_knife makes, and the planned cook is the list cook makes; a dice
stroke's bottoms are its rests and slide, with the hover the descent starts from at least 10 mm above them; the executed bottoms start on
a tick of the run's step count and keep their length; the executed poses are the planned ones and the joints the online solve gives for
them (1e-9 rad), and the retiming's joints replay from the same start; a plan without its holds fails the tick check.

Geometry: research 3's first v6 bottom (tests/fixtures/elrobot_v6_first_bottom_120hz.npz, poses 0..699) and the mount, base and home
joints of the v6 turn fixture (tests/fixtures/elrobot_v6_turn_120hz.npz); both are from the same source (md5 47bf646c...).
"""

import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "cutting")]

import elrobot_onearm as EO  # noqa: E402
import elrobot_path as P  # noqa: E402
import elrobot_retime as R  # noqa: E402
import tofu_og_cut as T  # noqa: E402
from simfoundry.cutting.knife import KnifeTrajectory  # noqa: E402

DT = 1.0 / 120.0
EVERY = 12
FIRST_BOTTOM = ROOT / "tests" / "fixtures" / "elrobot_v6_first_bottom_120hz.npz"
TURN = ROOT / "tests" / "fixtures" / "elrobot_v6_turn_120hz.npz"
W = np.eye(4)


class FakeRun:
    """The run's surface the motion code uses: the knife follows every command exactly, the arm keeps the warm start, and each step is logged."""

    def __init__(self, q0, knife0, solve_E, every=EVERY, k=0):
        self.dt, self.every, self.k = DT, every, k
        self.arm = types.SimpleNamespace(q_prev=np.asarray(q0, float).copy())
        self.K = np.asarray(knife0, float).copy()
        self.solve_E = solve_E
        self.phase, self.hud, self.rows = "start", "", []
        self.log = []

    def knife_pose(self):
        return self.K.copy()

    def step(self, E_cmd, gripper, K_cmd=None, extra=None):
        E_cmd = np.asarray(E_cmd, float)
        q = self.solve_E(self.arm.q_prev, E_cmd)
        self.arm.q_prev = q
        self.k += 1
        self.log.append({"k": self.k, "E": E_cmd.copy(), "K": None if K_cmd is None else np.asarray(K_cmd, float).copy(),
                         "q": q.copy(), "phase": self.phase, "extra": extra})
        if K_cmd is not None:
            self.K = np.asarray(K_cmd, float).copy()
        return self.K


def _fixture():
    zb = np.load(FIRST_BOTTOM, allow_pickle=True)
    zt = np.load(TURN, allow_pickle=True)
    K_in_E = EO.knife_in_tool(zt["mount_T"])
    base = EO.base_pose(zt["base_pos_m"], float(zt["base_yaw_rad"]))

    def solve(q, E):
        return EO.solve_tool_pose(q, base, E)[0]

    return zb, zt, K_in_E, solve


def _q_at(zb, zt, solve, upto):
    """The joints after the fixture's poses 0..upto-1 from the home joints: the arm's warm start at pose ``upto``."""
    E_in_K = np.linalg.inv(EO.knife_in_tool(zt["mount_T"]))
    q = zt["q_home0"].astype(float)
    for k in range(upto):
        q = solve(q, zb["poses_world"][k] @ E_in_K)
    return q


def _dice_traj(zb, *, slip=0.0):
    """The dice cut at the first bottom: the edge over its xy, the hover 12 mm above the top, the board 1 mm under the bottom."""
    bottom = zb["poses_world"][597]
    cut = (bottom[0, 3], bottom[1, 3], math.atan2(bottom[1, 0], bottom[0, 0]))
    top_z = zb["poses_world"][495][2, 3] - 0.012
    board_z = bottom[2, 3] - T.BOARD_GAP
    if slip > 0.0:
        kw = {"slip": slip, "slip_dir": (math.cos(cut[2]), math.sin(cut[2])), "tick": DT * EVERY}
    else:
        kw = {"dwell": 2 * DT * EVERY}
    return KnifeTrajectory.strokes([cut], top_z=top_z, board_z=board_z, start_time=0.0, clearance=0.012, board_gap=T.BOARD_GAP,
                                   descend_speed=0.05, settle=0.05, **kw)


def _stroke_unit(zb, zt, K_in_E, solve, planner, *, slip=0.0, k=3):
    """The approach to the cut's start, then the dice cut, both through the planner, from the fixture's pose 495 (its hover)."""
    traj = _dice_traj(zb, slip=slip)
    run = FakeRun(_q_at(zb, zt, solve, 495), zb["poses_world"][495], solve, k=k)
    start = T.knife_world(traj.state(0.0)[0], W)
    planner.move(run, K_in_E, start, 0.0, speed=0.05, ang_speed=0.8, settle=0.2, phase="approach")
    planner.cook(run, K_in_E, traj, W, lead=0.1, after=0.2, gripper=0.0, to_world=T.knife_world, bottoms=True)
    return run


def test_the_planned_move_is_the_pose_list_move_knife_makes():
    """A fake run with the generator's own move_knife: the commands it makes are the planned move's poses, step for step."""
    K0 = np.eye(4)
    K0[:3, 3] = [0.0, 0.0, 0.12]
    K1 = np.eye(4)
    K1[:3, 3] = [0.05, 0.02, 0.07]
    K1[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # a quarter turn: the rotation sets the move's time
    run = FakeRun(np.zeros(7), K0, lambda q, E: q)
    T.move_knife(run, np.eye(4), K1, 0.0, speed=0.15, ang_speed=0.8, settle=0.3, phase="approach")
    plan = P.move_plan(K0, K1, dt=DT, speed=0.15, ang_speed=0.8, settle=0.3, phase="approach")
    assert len(run.log) == len(plan.poses)
    assert all(np.allclose(e["K"], p, atol=1e-12) for e, p in zip(run.log, plan.poses))
    assert [e["phase"] for e in run.log] == list(plan.labels)


def test_the_planned_cook_is_the_pose_list_cook_makes():
    zb, zt, K_in_E, solve = _fixture()
    traj = _dice_traj(zb)
    start = T.knife_world(traj.state(0.0)[0], W)
    run = FakeRun(np.zeros(7), start, lambda q, E: q)
    T.cook(run, K_in_E, traj, W, lead=0.1, after=0.2)
    plan = P.stroke_plan(traj, lambda p: T.knife_world(p, W), dt=DT, lead=0.1, after=0.2, bottoms=True, K_now=start)
    # the plan leads with the knife now (the hover the cut starts from); the rest is move_knife's cook, step for step
    assert np.allclose(plan.poses[0], start, atol=1e-12) and plan.labels[0] == "hover"
    assert len(run.log) == len(plan.poses) - 1
    assert all(np.allclose(e["K"], p, atol=1e-12) for e, p in zip(run.log, plan.poses[1:]))
    assert [e["phase"] for e in run.log] == list(plan.labels[1:])


def test_a_dice_stroke_bottoms_are_its_rests_and_slide_with_the_hover_10_mm_up():
    zb, _, _, _ = _fixture()
    for slip, ticks in ((0.0, 2), (0.02, 3)):
        traj = _dice_traj(zb, slip=slip)
        start = T.knife_world(traj.state(0.0)[0], W)
        plan = P.stroke_plan(traj, lambda p: T.knife_world(p, W), dt=DT, lead=0.1, after=0.2, bottoms=True, K_now=start)
        starts = [i for i in range(1, len(plan.frozen)) if plan.frozen[i] and not plan.frozen[i - 1]]
        assert len(starts) == 1 and len(plan.hovers) == 1
        assert abs(int(np.sum(plan.frozen)) - ticks * EVERY) <= 1, f"a {ticks}-tick bottom holds {ticks * EVERY} steps"
        hover, bottom = plan.poses[plan.hovers[0]], plan.poses[starts[0]]
        assert hover[2, 3] - bottom[2, 3] >= R.HOVER_CLEARANCE_M, "the descent starts 10 mm or more above the bottom"
        assert np.all(plan.poses[plan.frozen][:, 2, 3] <= bottom[2, 3] + 1e-9), "the bottom is at the bottom's height"


def test_the_executed_bottoms_start_on_a_tick_keep_their_length_and_the_joints_are_the_planned_ones():
    zb, zt, K_in_E, solve = _fixture()
    planner = P.ElRobotPlanner(solve)
    run = _stroke_unit(zb, zt, K_in_E, solve, planner)
    plan, res, q0 = planner.last["plan"], planner.last["result"], planner.last["q0"]
    n = len(plan.poses)
    tail = run.log[-n:]  # the cut's executed steps, in order
    assert [e["k"] for e in tail] == list(range(tail[0]["k"], tail[0]["k"] + n))
    assert all(np.allclose(e["E"], k @ np.linalg.inv(K_in_E), atol=1e-12) for e, k in zip(tail, plan.poses)), "each executed command is planned"
    starts = [i for i in range(1, n) if plan.frozen[i] and not plan.frozen[i - 1]]
    assert len(starts) == 1
    assert tail[starts[0]]["k"] % EVERY == 0, f"the bottom starts at step {tail[starts[0]]['k']}, not on a tick"
    rec = [r for r in planner.records if r["phase"] == "stroke"][0]
    assert rec["bottoms"] == [[starts[0], int(np.sum(plan.frozen))]], "the record states the bottom as it runs"
    assert int(np.sum(plan.frozen)) in (2 * EVERY, 3 * EVERY, 2 * EVERY + 1, 3 * EVERY - 1, 2 * EVERY - 1, 3 * EVERY + 1)
    # joints: the online solve of the executed commands is the planned one (replayed from the joints the cut began with)
    q = q0
    for e in tail:
        q = solve(q, e["E"])
        assert np.max(np.abs(q - e["q"])) <= 1e-9, "the executed joints differ from the planned chain"
    # the retiming's own chain, before the holds, replays from the same start within 1e-9 rad
    q = q0
    for j, p in enumerate(res.poses):
        q = solve(q, p @ np.linalg.inv(K_in_E))
        assert np.max(np.abs(q - res.q[j])) <= 1e-9, f"the retiming's joints differ at pose {j}"


def test_mutant_no_holds_is_caught_by_the_tick_check(tmp_path):
    src = (ROOT / "scripts" / "cutting" / "elrobot_path.py").read_text(encoding="utf-8")
    old = "            retimed = _with_holds(retimed, padded)\n"
    assert src.count(old) == 1
    path = tmp_path / "elrobot_path_mutant.py"
    path.write_text(src.replace(old, "            pass\n"), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("elrobot_path_mutant", path)
    mut = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mut)
    zb, zt, K_in_E, solve = _fixture()
    planner = mut.ElRobotPlanner(solve)
    _stroke_unit(zb, zt, K_in_E, solve, planner)
    plan, k0 = planner.last["plan"], planner.last["k0"]
    first = next(i for i in range(1, len(plan.frozen)) if plan.frozen[i] and not plan.frozen[i - 1])
    assert (k0 + first) % EVERY != 0, "without the holds the bottom is off the tick: the mutant must fail the tick check"


def test_the_single_cook_is_one_unit_whose_bottom_is_its_lowest_height_and_its_lift_is_not_retimed():
    """Through the generator's own calls (T.cook, T.move_knife) on a run with a planner: the cook is one unit whose bottom is its poses at
    the lowest height (held on a tick from the approach's end), and the lift after it is planned from the last command but not retimed
    (recorded so); the next move is a retimed unit again."""
    zb, zt, K_in_E, solve = _fixture()
    planner = P.ElRobotPlanner(solve)
    traj = _dice_traj(zb)
    start = T.knife_world(traj.state(0.0)[0], W)
    run = FakeRun(_q_at(zb, zt, solve, 495), start, solve, k=3)
    run.planner = planner
    T.cook(run, K_in_E, traj, W, lead=0.1, after=0.2)
    rec = [r for r in planner.records if r["phase"] == "stroke"][-1]
    assert len(rec["bottoms"]) == 1 and rec["bottoms"][0][1] > 0, "the lowest height is one bottom"
    plan, k0 = planner.last["plan"], planner.last["k0"]
    start_index, length = rec["bottoms"][0]
    assert (k0 + start_index) % EVERY == 0, "the bottom starts on a tick"
    assert int(np.sum(plan.frozen)) == length
    up = T.knife_world(traj.state(traj.duration)[0], W)
    up[2, 3] += 0.03
    n_before = len(planner.records)
    T.move_knife(run, K_in_E, up, 0.0, speed=0.10, settle=0.1, phase="lift")
    assert len(planner.records) == n_before + 1 and planner.records[-1]["retimed"] is False, "the lift after a single cook: not retimed"
    T.move_knife(run, K_in_E, up, 0.0, speed=0.10, settle=0.1, phase="approach")
    assert len(planner.records) == n_before + 2 and planner.records[-1].get("retimed", True), "the next move is a retimed unit again"
