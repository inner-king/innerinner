# SPDX-License-Identifier: Apache-2.0
"""The ElRobot dice's knife height cap and tofu spot shift as pure functions (elrobot_zcap), the base file's z_cap_m (load_base), and the
planner's turn without its lift_turn candidate. No simulator; the scene-level control is test_elrobot_zcap_control.py."""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "cutting")]

import elrobot_onearm as EO  # noqa: E402
import elrobot_retime as R  # noqa: E402
import elrobot_zcap as ZC  # noqa: E402

GOOD_BASE = {"pos_m": [-0.27, -0.18, 0.0853], "yaw_rad": -0.18, "q_home0": [0.0] * 7, "lift_m": 0.045}


def _pose(z, x=0.0):
    K = np.eye(4)
    K[0, 3], K[2, 3] = x, z
    return K


# ---- the cap ----

def test_read_cap_is_none_without_the_key_and_the_value_with_it():
    assert ZC.read_cap({"lift_m": 0.04}) is None
    assert ZC.read_cap({"z_cap_m": 0.1, "z_cap_frame": "knife origin above S.board_top"}) == {
        "z_cap_m": 0.1, "frame": "knife origin above S.board_top"}


@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan"), float("inf"), True, "0.1", None, [0.1]])
def test_read_cap_refuses_a_value_that_is_not_a_finite_positive_number(bad):
    with pytest.raises(ZC.CapError):
        ZC.read_cap({"z_cap_m": bad})


def test_load_base_returns_the_cap_and_refuses_a_bad_one(tmp_path):
    p = tmp_path / "base.json"
    p.write_text(json.dumps(GOOD_BASE))
    assert EO.load_base(p)["z_cap"] is None
    p.write_text(json.dumps({**GOOD_BASE, "z_cap_m": 0.1}))
    assert EO.load_base(p)["z_cap"]["z_cap_m"] == 0.1
    p.write_text(json.dumps({**GOOD_BASE, "z_cap_m": -0.1}))
    with pytest.raises(EO.BaseError, match="z_cap_m"):
        EO.load_base(p)


def test_capped_takes_the_min_of_z_only_and_copies():
    K = _pose(0.2, x=0.3)
    K[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    out = ZC.capped(K, 0.15)
    assert out[2, 3] == 0.15 and out[0, 3] == 0.3 and np.array_equal(out[:3, :3], K[:3, :3])
    assert K[2, 3] == 0.2, "the input is not changed"
    assert ZC.capped(K, 0.25)[2, 3] == 0.2, "below the cap: unchanged"
    assert ZC.capped(K, None) is K, "no cap: the pose itself"


def test_start_home_moves_home0_by_the_jitter_then_caps():
    h = ZC.start_home(_pose(0.10, x=0.2), [0.01, -0.02, 0.015], 0.11)
    assert np.allclose(h[:3, 3], [0.21, -0.02, 0.11]), "0.115 capped at 0.11; x and y moved"
    assert np.allclose(ZC.start_home(_pose(0.10), [0.0, 0.0, -0.01], 0.11)[:3, 3], [0.0, 0.0, 0.09])
    assert np.allclose(ZC.start_home(_pose(0.10), [0.0, 0.0, 0.05], None)[:3, 3], [0.0, 0.0, 0.15])


def test_turn_lift_is_the_room_under_the_cap_and_leaves_lift_turn_out_without_room():
    assert ZC.turn_lift(None, 0.05, 0.06) == (ZC.LIFT_TURN_M, True)
    assert ZC.turn_lift(0.20, 0.05, 0.06) == (ZC.LIFT_TURN_M, True), "room above: the dice's 0.04"
    lift, use = ZC.turn_lift(0.08, 0.05, 0.06)
    assert math.isclose(lift, 0.02) and use, "min(0.04, cap - the higher end)"
    lift, use = ZC.turn_lift(0.06, 0.05, 0.06)
    assert lift == 0.0 and not use, "an end at the cap: no rise, the candidate is left out (path_check_v8.retime_episode)"


def test_cap_abs_is_the_board_top_plus_z():
    assert math.isclose(ZC.cap_abs(0.0105, 0.10), 0.1105)


def test_a_move_that_starts_above_the_cap_and_comes_down_is_no_breach_a_rise_above_it_is():
    """The stub episode's case (11-30): the knife measured 1.5 mm above the cap, each move's first commands start there and come down."""
    g = ZC.CapGuard(0.10, 0.0, z_start=0.1015)
    for z in (0.1015, 0.1012, 0.1005, 0.1000, 0.1000):  # a descending move from the measured start, then a hold at the cap; the knife
        g.track(z, "home", z_measured=z + 0.0002)  # follows 0.2 mm above its commands (lagging on the way down)
    r = g.record()
    assert r["ok"] and r["breaches"] == 0 and math.isclose(r["z_max_above_board_m"], 0.1015) and r["z_max_phase"] == "home"
    assert math.isclose(r["z_start_above_board_m"], 0.1015)
    assert r["steps_measured_above_cap"] == 5, "the measured knife stood above the cap on every step of the descent (a record)"
    g.track(0.1003, "lift", z_measured=0.1000)  # a command that rises above the cap, above the last command and the knife
    r = g.record()
    assert not r["ok"] and r["breaches"] == 1 and r["first_breach"]["phase"] == "lift"
    h = ZC.CapGuard(0.10, 0.0, z_start=0.09)
    h.track(0.1002, "turn", z_measured=0.0995)  # the first command above the cap and above the knife: a breach
    assert not h.record()["ok"]


def test_the_guard_records_the_highest_commanded_origin_and_flags_a_breach():
    g = ZC.CapGuard(0.11, 0.01)
    assert g.record()["ok"] and g.record()["z_max_above_board_m"] is None
    for z, ph in ((0.05, "home"), (0.11, "lift"), (0.03, "stroke")):
        g.track(z, ph)
    r = g.record()
    assert r["ok"] and math.isclose(r["z_max_above_board_m"], 0.10) and r["z_max_phase"] == "lift" and r["steps"] == 3
    g.track(0.11 + 2 * ZC.GUARD_TOL_M, "turn")  # above the cap and above the last command: a rise
    assert not g.record()["ok"] and g.record()["z_max_phase"] == "turn" and g.record()["first_breach"]["phase"] == "turn"
    free = ZC.CapGuard(None, 0.01)
    free.track(5.0, "lift")
    assert free.record()["ok"] and free.record()["cap_above_board_m"] is None


# ---- the rule's file ----

def test_check_rule_computes_the_md5_and_refuses_a_mismatch_or_a_missing_key(tmp_path):
    rule = tmp_path / "RULE.md"
    rule.write_text("rule v8a\n")
    md5 = hashlib.md5(rule.read_bytes()).hexdigest()
    rec = ZC.check_rule({"rule_md5": md5, "rule": "v8a (RULE_v8_ko.md)"}, rule)
    assert rec == {"path": str(rule), "md5": md5, "rule": "v8a (RULE_v8_ko.md)"}, "the label is kept as written"
    with pytest.raises(ZC.CapError, match="md5"):
        ZC.check_rule({"rule_md5": "0" * 32}, rule)
    with pytest.raises(ZC.CapError, match="no rule_md5"):
        ZC.check_rule({}, rule)
    with pytest.raises(ZC.CapError, match="cannot be read"):
        ZC.check_rule({"rule_md5": md5}, tmp_path / "missing.md")


# ---- the tofu spot ----

def test_shift_frames_translates_the_solver_frame_and_the_centre_only():
    W0 = np.eye(4)
    W0[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    W0[:3, 3] = [0.1, 0.2, 0.3]
    W1, c1 = ZC.shift_frames(W0, np.array([1.0, 2.0, 3.0]), [0.06, -0.02])
    assert np.array_equal(W1[:3, :3], W0[:3, :3])
    assert np.allclose(W1[:3, 3], [0.16, 0.18, 0.3]) and np.allclose(c1, [1.06, 1.98, 3.0])
    p_s = np.array([0.01, 0.02, 0.0, 1.0])
    assert np.allclose(W1 @ p_s - W0 @ p_s, [0.06, -0.02, 0.0, 0.0]), "every solver point moves by the spot in the world"


def test_board_centre_is_the_bounding_box_centre_not_the_mean():
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0], [0.9, 1.9, 0.0], [0.95, 1.95, 0.0]])
    assert ZC.board_centre_xy(v) == [0.5, 1.0]


# ---- the planner's turn without lift_turn ----

def test_the_planner_turn_leaves_lift_turn_out_when_asked(monkeypatch):
    import types

    import elrobot_path as PL

    seen = {}
    real = R.retime_turn

    def spy(cands, *a, **k):
        seen["names"] = [c[0] for c in cands]
        return real(cands, *a, **k)

    monkeypatch.setattr(R, "retime_turn", spy)
    planner = PL.ElRobotPlanner(lambda q, E: np.asarray(q, float))  # a solve that keeps the joints: no speed at all

    class Run:
        dt, every, k, phase = 1.0 / 120.0, 12, 0, "start"
        arm = types.SimpleNamespace(q_prev=np.zeros(7))

        def knife_pose(self):
            return _pose(0.05)

        def step(self, E, gripper, K_cmd=None, extra=None):
            self.k += 1

    target = _pose(0.06, x=0.05)
    for use, want in ((True, True), (False, False)):
        planner.turn(Run(), np.eye(4), target, lift_m=0.01, speed=0.15, ang_speed=0.4, rest_s=0.1, settle=0.0, gripper=None,
                     use_lift_turn=use)
        assert ("lift_turn" in seen["names"]) is want
        assert planner.records[-1]["lift_turn_m"] == (0.01 if use else None)


# ---- dice_expert under a cap that binds (the v8a seeds never reach it at the rise, the turn's end or the end lift) ----

def _dice_run(cap, end_lift=0.08):
    """One cut of the dice stub (test_elrobot_dice_stub's fixture: research 3's v6 bottom), its commanded knife origins' heights."""
    import elrobot_path as PL
    import test_elrobot_dice_stub as DS
    import tofu_policy_episodes as G

    zb, K_in_E, solve, sim, args, yaw, q = DS._setup()
    run = DS.FakeRun(q, zb["poses_world"][495], solve, k=3)
    run.planner = PL.ElRobotPlanner(solve)
    G.dice_expert(run, sim, DS.W, K_in_E, (1,), [(yaw, 0.0, 0.02)], args, 1.0 / 120.0, cap=cap, end_lift=end_lift)
    z = np.array([(e["E"] @ K_in_E)[2, 3] for e in run.log])
    return z, [e["phase"] for e in run.log], zb["poses_world"][495][2, 3]


def test_the_cap_binds_at_the_rise_the_turns_end_and_the_end_lift_and_no_command_goes_above_it():
    z_free, ph_free, hover = _dice_run(None)
    cap = hover + 0.015  # 15 mm over the hover: the rise and the turn's end (start + 0.04) and the end lift (+0.08) all reach above
    assert z_free.max() > cap + 0.01, "the premise: without a cap the knife goes above this height"
    z, ph, _ = _dice_run(cap)
    assert z.max() <= cap + ZC.GUARD_TOL_M, f"a commanded knife origin {z.max() - cap:.6f} m above the cap"
    for phase in ("lift", "turn", "hold"):  # each capped waypoint is reached: the cap binds there, it is not just never approached
        at = z[[i for i, p in enumerate(ph) if p == phase]]
        assert np.isclose(at.max(), cap, atol=1e-9), f"{phase} ends at {at.max() - cap:.6f} m from the cap"
    end = z[-int(round(0.2 * 120)):]  # the end lift's settle (0.2 s) sits at its capped target
    assert np.allclose(end, cap, atol=1e-9)


# ---- the episode's guard sits in EpisodeRun.step: the commanded knife origin (hand command x knife in the hand), with the phase ----

def test_episode_run_step_feeds_the_guard_with_the_commanded_knife_origin(monkeypatch):
    from types import SimpleNamespace

    import tofu_policy_episodes as G

    run = G.EpisodeRun.__new__(G.EpisodeRun)  # without the simulator: the attributes step() reads (test_dice_dwell_slip's pattern)
    run.arm = SimpleNamespace()
    run.rows, run.rec, run.cmd_steps, run.tracker, run.mount_check = [], None, None, None, None
    run.overview_every, run.edge_min, run.S = 0, math.inf, None
    run.K_in_E = _pose(0.01)  # the knife's origin 1 cm above the hand's
    run.phase = "lift"
    monkeypatch.setattr(G.T.Run, "step", lambda self, E_cmd, gripper, K_cmd=None, extra=None: (self.rows.append({}), np.eye(4))[1])
    run.step(_pose(0.05), None)  # no guard yet: nothing is tracked, nothing fails
    run.zcap_guard = ZC.CapGuard(0.10, 0.0)
    for z, phase in ((0.05, "home"), (0.089, "lift"), (0.02, "stroke")):
        run.phase = phase
        run.step(_pose(z), None)
    r = run.zcap_guard.record()
    assert r["steps"] == 3 and math.isclose(r["z_max_above_board_m"], 0.099) and r["z_max_phase"] == "lift" and r["ok"]
    assert r["z_measured_max_above_board_m"] == 0.0, "the measured knife is step()'s returned pose (the stub's: at the origin)"
    run.phase = "turn"
    run.step(_pose(0.0901), None)  # the knife's origin 0.1001 m: above the cap
    assert not run.zcap_guard.record()["ok"] and run.zcap_guard.record()["z_max_phase"] == "turn"


def test_the_pedestal_object_is_named_by_the_constant():
    spec = EO.pedestal_spec([-0.27, -0.18, 0.0853], -0.18)
    assert EO.pedestal_object_config(spec)["name"] == EO.PEDESTAL_NAME


# ---- the Franka's dice path is the base's: the same commands as 31f8b72's dice_expert ----

def test_the_franka_dice_commands_are_31f8b72s(tmp_path):
    """dice_expert with the Franka (no planner) commands exactly what 31f8b72's did, on the dice stub's fixture; tofu_og_cut is as at
    31f8b72 too. (test_onearm_franka_identity's comparison with b8255ea is red since 30536c6, so this is the Franka's check here.)"""
    import importlib.util
    import subprocess

    import test_elrobot_dice_stub as DS
    import tofu_policy_episodes as G

    for path in ("scripts/cutting/tofu_og_cut.py",):
        # scrub-induced: the publish scrub rewrote the authors' paths in this file, so it differs from 31f8b72 by construction; what is held is
        # that the file differs from it in no line that is not such a path (every changed line mentions SIMFOUNDRY_ or /path/to).
        diff = subprocess.run(["git", "diff", "-U0", "31f8b72", "--", path], cwd=ROOT, capture_output=True).stdout.decode("utf-8")
        changed = [ln for ln in diff.splitlines() if ln[:1] in "+-" and ln[:3] not in ("+++", "---")]
        assert all(("SIMFOUNDRY_" in ln or "/path/to" in ln or "/home/" in ln) for ln in changed), f"{path} changed since 31f8b72"
    old_src = subprocess.run(["git", "show", "31f8b72:scripts/cutting/tofu_policy_episodes.py"], cwd=ROOT, capture_output=True,
                             check=True).stdout
    old_path = tmp_path / "tofu_policy_episodes_31f8b72.py"
    old_path.write_bytes(old_src)
    spec = importlib.util.spec_from_file_location("tofu_policy_episodes_31f8b72", old_path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    logs = []
    for mod in (G, old):
        zb, K_in_E, solve, sim, args, yaw, q = DS._setup()
        args.robot = "franka"
        run = DS.FakeRun(q, zb["poses_world"][495], solve, k=3)
        mod.dice_expert(run, sim, DS.W, K_in_E, (1,), [(yaw, 0.0, 0.02)], args, 1.0 / DS.HZ)
        logs.append(run.log)
    assert len(logs[0]) == len(logs[1]) and logs[0]
    for a, b in zip(*logs):
        assert np.array_equal(a["E"], b["E"]) and a["phase"] == b["phase"]
