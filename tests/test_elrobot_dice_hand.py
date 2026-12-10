# SPDX-License-Identifier: Apache-2.0
"""The ElRobot's hand in the dice clearance and the tie-break (tofu_policy_episodes.dice_clearance, dice_knife_plan) on the CPU.

With DICE_HAND holding the hand points (elrobot_hand, sha-checked), dice_clearance is elrobot_hand's clearance with those points, not the
Franka's ball round the handle, and the tie-break reads the hand's centre (handle_centre is not called). With DICE_HAND empty (the Franka)
the ball and handle_centre are used as before. A copy of the generator that keeps the ball on the ElRobot must fail.
"""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "cutting")]

import elrobot_hand as EH  # noqa: E402
import tofu_policy_episodes as G  # noqa: E402
from simfoundry.cutting.knife import CHEF_KNIFE, KnifePose  # noqa: E402
import simfoundry.cutting.og_cosim as OGC  # noqa: E402

W = np.eye(4)
YAW = 0.3
C = (0.0, 0.0)


def _sim():
    return types.SimpleNamespace(knife_geometry=CHEF_KNIFE, board_z=0.0105,
                                 block_min=np.array([-0.05, -0.05, 0.0105]), block_max=np.array([0.05, 0.05, 0.05]))


def _hand_world(hand):
    """The hand points in the world for the planned press (the knife at C, the food's middle at u_t = 0)."""
    e_u = np.array([np.cos(YAW), np.sin(YAW), 0.0])
    o = np.array([C[0], C[1], 0.0105]) - 0.0 * e_u
    Rk = np.stack(KnifePose(origin=o, yaw=YAW, pitch=0.0, roll=0.0).axes(), axis=1)
    return o + np.asarray(hand, float) @ Rk.T


def _near_hand_obstacles(hand):
    """A box 5 mm away from the hand point nearest the blade's top: the hand is close to it, the ball round the handle is not."""
    pts = _hand_world(hand)
    p = pts[np.argmax(pts[:, 2])]
    lo = p + np.array([0.005, -0.001, -0.001])
    return [("box", lo, lo + np.array([0.02, 0.02, 0.02]))]


@pytest.fixture
def points():
    return EH.load_points()[0]


def test_the_hand_points_replace_the_ball_on_the_elrobot(points, monkeypatch):
    sim = _sim()
    obstacles = _near_hand_obstacles(points)
    monkeypatch.setitem(G.DICE_HAND, "points", points)
    got = G.dice_clearance(W, sim, C, YAW, 0.0, obstacles)
    want = EH.clearance_with_hand(W, sim.knife_geometry, sim.board_z, C, YAW, 0.0, obstacles, points)
    assert got == want, "the ElRobot's dice clearance is elrobot_hand's, with the hand's points"
    monkeypatch.setitem(G.DICE_HAND, "points", None)
    ball = G.dice_clearance(W, sim, C, YAW, 0.0, obstacles)
    assert abs(got - ball) > 1e-4, "the hand and the ball give different clearances here: the test can tell them apart"
    assert got < 0.01, "the hand is 5 mm from the box: its clearance is that (the ball is far from it)"


def test_the_franka_clearance_is_the_ball_and_does_not_touch_the_hand_module(points, monkeypatch):
    monkeypatch.setitem(G.DICE_HAND, "points", None)

    def boom(*a, **k):
        raise AssertionError("the Franka path must not read the hand points")

    monkeypatch.setattr(EH, "clearance_with_hand", boom)
    v = G.dice_clearance(W, _sim(), C, YAW, 0.0, _near_hand_obstacles(points))
    assert not np.isnan(v), "the ball gives a clearance (a number, or +inf with no obstacle)"


def test_the_tie_break_reads_the_hand_centre_not_the_handle(points, monkeypatch):
    sim = _sim()
    obstacles = _near_hand_obstacles(points)

    def no_handle(*a, **k):
        raise AssertionError("the ElRobot's tie-break does not read the handle's centre")

    monkeypatch.setattr(OGC, "handle_centre", no_handle)
    monkeypatch.setitem(G.DICE_HAND, "points", points)
    plan = G.dice_knife_plan(W, sim, (1, 1), obstacles, np.zeros(2), YAW)
    assert len(plan) == 2 and all(len(p) == 3 for p in plan)


def test_the_mutant_that_keeps_the_ball_on_the_elrobot_fails(points, tmp_path, monkeypatch):
    src = (ROOT / "scripts" / "cutting" / "tofu_policy_episodes.py").read_text(encoding="utf-8")
    old = '    if DICE_HAND["points"] is not None:\n        return EH.clearance_with_hand('
    assert src.count(old) == 1
    path = tmp_path / "tofu_policy_episodes_ball.py"
    path.write_text(src.replace(old, '    if False:\n        return EH.clearance_with_hand('), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("tofu_policy_episodes_ball", path)
    mut = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mut)
    sim = _sim()
    obstacles = _near_hand_obstacles(points)
    monkeypatch.setitem(mut.DICE_HAND, "points", points)
    want = EH.clearance_with_hand(W, sim.knife_geometry, sim.board_z, C, YAW, 0.0, obstacles, points)
    assert mut.dice_clearance(W, sim, C, YAW, 0.0, obstacles) != want, "the mutant keeps the ball: the hand check must fail it"


def test_the_setup_hand_record_names_the_points_and_both_clearances():
    rec = G.hand_model_record()
    assert rec["points_sha256"] == EH.POINTS_SHA256 and rec["points"] == EH.POINTS_FILE.name
    assert rec["need_sampled_mm"] == pytest.approx(20.0)
    assert "sampled" in rec["clearance"]
    cover = getattr(EH, "HAND_COVER_M", None)
    if cover is None:
        assert rec["need_guaranteed_mm"] is None and "waits" in rec["clearance"]
    else:
        assert rec["need_guaranteed_mm"] == pytest.approx(round(20.0 - 1e3 * cover, 1))
