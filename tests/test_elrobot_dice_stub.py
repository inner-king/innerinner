# SPDX-License-Identifier: Apache-2.0
"""The dice's ElRobot path run directly on the CPU (tofu_policy_episodes.dice_expert with a stub simulator and a fake run).

The stub simulator holds a particle block over research 3's first v6 bottom (tests/fixtures/elrobot_v6_first_bottom_120hz.npz); the fake run
follows every commanded knife pose exactly and keeps the arm's warm start. What is checked: the cut's bottom starts on a tick of the run's
step count and keeps its length; the ticks' holds stay at the hover, 10 mm or more above the bottom; the new direction's turn is one of
turn_candidates and is recorded; the end lift is not retimed (it runs as move_knife would plan it); the Franka path (no planner) is
unchanged in what it calls. Main opens the ElRobot's --mode dice (test_dice_dwell_slip.py; the cap: test_elrobot_zcap.py).
"""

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
import tofu_policy_episodes as G  # noqa: E402
from simfoundry.cutting.knife import CHEF_KNIFE  # noqa: E402

DT = 1.0 / 120.0
EVERY = 12
HZ = 10
FIRST_BOTTOM = ROOT / "tests" / "fixtures" / "elrobot_v6_first_bottom_120hz.npz"
TURN = ROOT / "tests" / "fixtures" / "elrobot_v6_turn_120hz.npz"
W = np.eye(4)


class FakeSim:
    """What dice_expert reads from the simulator: the food's particles, the board's height, the knife geometry, and the cut count."""

    def __init__(self, particles, board_z):
        self.particles, self.board_z, self.knife_geometry = particles, board_z, CHEF_KNIFE
        self.n_cuts = 0

    def positions(self):
        return self.particles


class FakeRun:
    def __init__(self, q0, knife0, solve_E, k=0):
        self.dt, self.every, self.k = DT, EVERY, k
        self.arm = types.SimpleNamespace(q_prev=np.asarray(q0, float).copy())
        self.K = np.asarray(knife0, float).copy()
        self.solve_E = solve_E
        self.phase, self.hud, self.rows = "start", "", []
        self.log = []
        self.planner = None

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


def _setup(length=0.06, seed=0):
    zb = np.load(FIRST_BOTTOM, allow_pickle=True)
    zt = np.load(TURN, allow_pickle=True)
    K_in_E = EO.knife_in_tool(zt["mount_T"])
    base = EO.base_pose(zt["base_pos_m"], float(zt["base_yaw_rad"]))

    def solve(q, E):
        return EO.solve_tool_pose(q, base, E)[0]

    bottom = zb["poses_world"][597]
    yaw = math.atan2(bottom[1, 0], bottom[0, 0])
    top_z = zb["poses_world"][495][2, 3] - 0.012
    board_z = bottom[2, 3] - T.BOARD_GAP
    rng = np.random.default_rng(seed)
    e_u, e_v = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    along = rng.uniform(-length / 2, length / 2, 400)
    across = rng.uniform(-0.02, 0.02, 400)
    z = rng.uniform(board_z + 0.002, top_z - 0.002, 400)
    particles = np.array([bottom[0, 3], bottom[1, 3], 0.0]) + along[:, None] * e_u + across[:, None] * e_v
    particles[:, 2] = z
    sim = FakeSim(particles, board_z)
    args = types.SimpleNamespace(robot="elrobot", policy_hz=HZ, dice_descend=0.05, approach_ang_speed=0.8)
    q0 = np.zeros(7)
    q = zt["q_home0"].astype(float)
    E_in_K = np.linalg.inv(K_in_E)
    for k in range(495):  # the warm start at the fixture's hover, pose 495
        q = solve(q, zb["poses_world"][k] @ E_in_K)
    return zb, K_in_E, solve, sim, args, yaw, q


def test_the_elrobot_dice_cut_is_planned_retimed_and_held_on_the_tick():
    zb, K_in_E, solve, sim, args, yaw, q = _setup()
    run = FakeRun(q, zb["poses_world"][495], solve, k=3)
    run.planner = P.ElRobotPlanner(solve)
    plan = [(yaw, 0.0, 0.02)]
    out = G.dice_expert(run, sim, W, K_in_E, (1,), plan, args, 1.0 / HZ)
    assert len(out["strokes"]) == 1
    entry = out["strokes"][0]
    assert entry["bottom_ticks"] == 2 and entry["slip_m"] == 0.0, "the food fits the span: a dwell of two ticks"
    recs = run.planner.records
    names = [r["phase"] for r in recs]
    assert "turn" in names and "stroke" in names and "lift" in names
    turn = [r for r in recs if r["phase"] == "turn"][0]
    assert turn["candidate"] in ("direct", "lift_turn", "split45")
    stroke = [r for r in recs if r["phase"] == "stroke"][0]
    (start, length), = stroke["bottoms"]
    assert abs(length - 2 * EVERY) <= 1, f"a two-tick bottom holds {2 * EVERY} steps, got {length}"
    last = run.planner.last
    assert last is not None
    final = last["plan"]
    # the cut is the last unit before the end lift: its executed steps are the final plan's, in order
    bottom_idx = [i for i in range(1, len(final.frozen)) if final.frozen[i] and not final.frozen[i - 1]]
    assert len(bottom_idx) == 1
    tail = run.log[-(len(final.poses) + 0):]
    assert [e["k"] for e in tail] == list(range(tail[0]["k"], tail[0]["k"] + len(tail)))
    first_bottom_k = tail[bottom_idx[0]]["k"]
    assert first_bottom_k % EVERY == 0, f"the bottom starts at step {first_bottom_k}, not on a tick"
    bottom_z = final.poses[bottom_idx[0]][2, 3]
    holds = [i for i, lab in enumerate(final.labels) if lab == "hold"]
    for i in holds:
        assert final.poses[i][2, 3] - bottom_z >= R.HOVER_CLEARANCE_M, "a tick hold is at the hover, 10 mm or more above the bottom"


def test_the_end_lift_after_the_cut_is_not_retimed():
    """The planner's move is spied: the dice's new-direction lift and the end lift both go through it (every unit starts from the last
    command); the end lift is the one unit run as planned, not retimed."""
    zb, K_in_E, solve, sim, args, yaw, q = _setup()
    run = FakeRun(q, zb["poses_world"][495], solve, k=3)
    run.planner = P.ElRobotPlanner(solve)
    calls = []
    move = run.planner.move

    def spy(run_, K_in_E_, K_target, gripper, **kw):
        calls.append(kw["phase"])
        return move(run_, K_in_E_, K_target, gripper, **kw)

    run.planner.move = spy
    G.dice_expert(run, sim, W, K_in_E, (1,), [(yaw, 0.0, 0.02)], args, 1.0 / HZ)
    assert "lift" in calls, "the new direction's lift is a retimed unit"
    assert calls[-1] == "lift", "the end lift is the planner's too (it starts from the last command)"
    end = run.planner.records[-1]
    assert end["phase"] == "lift" and end["retimed"] is False, "the end lift after the cut is not retimed"
    assert all(r.get("retimed", True) for r in run.planner.records[:-1]), "every other unit is retimed"


def test_the_franka_dice_path_runs_the_original_calls_without_a_planner():
    zb, K_in_E, solve, sim, args, yaw, q = _setup()
    args.robot = "franka"
    run = FakeRun(q, zb["poses_world"][495], solve, k=3)
    G.dice_expert(run, sim, W, K_in_E, (1,), [(yaw, 0.0, 0.02)], args, 1.0 / HZ)
    assert run.planner is None
    assert run.log, "the Franka dice ran its moves and cut through the original code"
    phases = [e["phase"] for e in run.log]
    assert "turn" in phases and "stroke" in phases and "lift" in phases
