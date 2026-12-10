# SPDX-License-Identifier: Apache-2.0
"""The one-arm ElRobot's joint policy (elrobot_joint_policy and the generator's --mode policy --action-mode joint).

Pure checks first (numpy). Then the generator on the CPU stub with a fake policy server that answers fixed joint targets: the joints
handed to the drive each step equal the interpolation formula, no inverse kinematics is solved in the policy's ticks, the state
sent is the meta's columns, and the record. The Franka's policy loop is compared with the base statement by statement by
test_tofu_policy_probe.py and test_tofu_policy_visual_background.py.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "cutting" / "policy")]

import elrobot_joint_policy as JP  # noqa: E402
from policy_wire import pack  # noqa: E402

LIMITS = np.array([[-1.0, 1.0]] * 7)


def _meta_file(tmp_path, keep=False, **change):
    meta = {"schema": JP.SCHEMA, "keep_fingers": keep, "state_columns": JP.state_columns(keep), "finger_ptp_m": [1e-5, 2e-5]}
    meta.update(change)
    path = tmp_path / "joint_state.json"
    path.write_text(json.dumps(meta))
    return path


# ---- the pure parts ----

def test_the_state_columns_put_the_fingers_first_so_the_servers_last_n_is_the_whole_state():
    assert JP.state_columns(False) == list(range(7)) and JP.state_columns(True) == [7, 8, 0, 1, 2, 3, 4, 5, 6]
    tick = np.arange(16, dtype=np.float32)
    for keep in (False, True):
        st = JP.policy_state(tick, {"state_columns": JP.state_columns(keep)})
        n = len(st)
        assert np.array_equal(st[len(st) - n:], st) and st.dtype == np.float32
    assert JP.policy_state(tick, {"state_columns": JP.state_columns(True)}).tolist() == [7, 8, 0, 1, 2, 3, 4, 5, 6]


def test_the_meta_is_read_and_checked(tmp_path):
    meta = JP.load_meta(_meta_file(tmp_path, keep=True))
    assert meta["keep_fingers"] is True and len(meta["sha256"]) == 64 and meta["finger_ptp_m"] == [1e-5, 2e-5]


@pytest.mark.parametrize("change", [{"schema": "other/v1"}, {"keep_fingers": "no"}, {"state_columns": list(range(7, 14))},
                                    {"keep_fingers": True}, {"state_columns": None}])
def test_a_meta_that_is_not_the_converters_is_refused(tmp_path, change):
    with pytest.raises(JP.MetaError):
        JP.load_meta(_meta_file(tmp_path, **change))
    with pytest.raises(JP.MetaError):
        JP.load_meta(tmp_path / "missing.json")


def test_the_ramp_is_the_line_and_ends_on_the_target_itself():
    a, b = np.linspace(-0.3, 0.4, 7), np.linspace(0.5, -0.2, 7)
    got = JP.ramp(a, b, 12)
    assert len(got) == 12 and np.array_equal(got[-1], b)
    for j in range(1, 12):
        assert np.array_equal(got[j - 1], a + (j / 12) * (b - a))
    assert np.array_equal(JP.ramp(a, b, 1), [b])


def test_a_target_outside_the_limits_is_cut_to_them():
    q = np.array([0.0, 1.5, -2.0, 0.5, 1.0, -1.0, 0.2])
    cut, was = JP.clip_to_limits(q, LIMITS)
    assert was and cut.tolist() == [0.0, 1.0, -1.0, 0.5, 1.0, -1.0, 0.2]
    assert JP.clip_to_limits(cut, LIMITS)[1] is False


def test_only_seven_finite_numbers_are_an_action():
    assert np.array_equal(JP.read_action(pack(np.arange(7, dtype=np.float32))), np.arange(7.0))
    for bad in (("error", "no such camera"), pack(np.arange(9, dtype=np.float32)), pack(np.full(7, np.nan, np.float32)), "ok"):
        with pytest.raises(RuntimeError):
            JP.read_action(bad)


class _Run:
    """The parts of the generator's run the episode uses: every command and step is kept. The hand's height is the first joint."""

    def __init__(self, every=4, blow_after=None):
        self.every, self.auto, self.phase = every, True, "?"
        self.K_in_E = np.eye(4)
        self.coupler = SimpleNamespace(blown=False)
        self.commands, self.steps, self.captures = [], [], 0
        self.blow_after = blow_after
        self.arm = SimpleNamespace(q_last=np.full(7, 0.1), command_joints=lambda q: self.commands.append(np.array(q)),
                                   hand_pose=self._hand)

    def _hand(self, q):
        T = np.eye(4)
        T[2, 3] = q[0]
        return T

    def capture(self):
        self.captures += 1
        if self.blow_after is not None and self.captures > self.blow_after:
            self.coupler.blown = True
        return {"state": np.arange(16, dtype=np.float32) + self.captures, "cuts_done": 0}

    def step(self, E, gripper):
        assert gripper == "close" and np.array_equal(E, self._hand(self.commands[-1])), "the step's hand target is its command's"
        self.steps.append(E)


class _Conn:
    def __init__(self, targets):
        self.targets, self.sent = list(targets), []

    def send(self, msg):
        self.sent.append(msg)

    def recv(self):
        return "ok" if self.sent[-1] == {"cmd": "reset"} else pack(np.asarray(self.targets.pop(0), np.float32))


def _targets():
    return [np.full(7, 0.3), np.array([0.5, 2.0, 0.1, 0.1, 0.1, 0.1, 0.1]), np.full(7, 0.2)]


def test_the_episode_commands_the_ramps_from_the_arms_last_command():
    run, conn = _Run(), _Conn(_targets())
    meta = {"state_columns": JP.state_columns(True)}
    outcome, arrays, cap = JP.run_episode(run, conn, meta, LIMITS, 3, lambda tick, st: {"cmd": "act", "state": st}, "close")
    t = [np.asarray(np.float32(x), float) for x in _targets()]  # the server's float32
    t[1] = np.clip(t[1], -1.0, 1.0)
    want = JP.ramp(np.full(7, 0.1), t[0], 4) + JP.ramp(t[0], t[1], 4) + JP.ramp(t[1], t[2], 4)
    assert len(run.commands) == 12 and all(np.array_equal(a, b) for a, b in zip(run.commands, want))
    assert outcome == {"joint_clipped_ticks": 1, "joint_target_change_max_rad": pytest.approx(0.8, abs=1e-6), "policy_ticks": 3}
    assert arrays["policy_target"].shape == (3, 7) and arrays["policy_target"].dtype == np.float32
    assert np.allclose(arrays["policy_target_change_max_rad"], [0.2, 0.7, 0.8], atol=1e-6)
    assert cap is None and run.auto is True and run.phase == "policy"
    assert conn.sent[0] == {"cmd": "reset"} and len(conn.sent) == 4
    assert np.array_equal(conn.sent[1]["state"], np.float32([8, 9, 1, 2, 3, 4, 5, 6, 7]))


def test_the_cap_counts_the_steps_that_command_the_knife_above_it_and_cuts_nothing():
    run, conn = _Run(), _Conn(_targets())
    _, _, cap = JP.run_episode(run, conn, {"state_columns": JP.state_columns(False)}, LIMITS, 3, lambda t, s: {"state": s}, "close",
                               cap=0.25, cap_tol=1e-6)
    above = [c[0] - 0.25 for c in run.commands if c[0] - 0.25 > 1e-6]
    assert cap == {"steps_commanded_over": len(above), "max_commanded_over_mm": round(1e3 * max(above), 3), "judged": False}
    assert len(above) > 0 and max(c[0] for c in run.commands) == pytest.approx(0.5)
    run2 = _Run()
    _, _, none = JP.run_episode(run2, _Conn(_targets()), {"state_columns": JP.state_columns(False)}, LIMITS, 3, lambda t, s: {}, "close",
                                cap=10.0)
    assert none == {"steps_commanded_over": 0, "max_commanded_over_mm": 0.0, "judged": False}


def test_a_blown_solver_ends_the_episode_before_the_ticks_steps():
    run = _Run(blow_after=2)
    outcome, arrays, _ = JP.run_episode(run, _Conn(_targets()), {"state_columns": JP.state_columns(False)}, LIMITS, 3,
                                        lambda t, s: {}, "close")
    assert outcome["policy_ticks"] == 2 and len(run.commands) == 8 and len(arrays["policy_target"]) == 2


# ---- the generator ----

torch_stub = pytest.mark.usefixtures("needs_the_generator")


@pytest.fixture(scope="module")
def needs_the_generator():
    """Named first in each test of this part: the base files' fixture runs the generator."""
    pytest.importorskip("torch")
    from test_onearm_elrobot_generator import SCENE

    if not SCENE.is_dir():
        pytest.skip("the scene of the source run is not on this machine")


@pytest.fixture(scope="module")
def policy_base(needs_the_generator, tmp_path_factory):
    from test_onearm_positive_episode import STUB_LIFT_M, _base_file

    return _base_file(tmp_path_factory.mktemp("policy_base"), STUB_LIFT_M)


def _policy_argv(out, base, meta, *extra, mode="policy", action="joint"):
    from test_onearm_elrobot_generator import _argv

    a = _argv(out, "--robot", "elrobot", "--robot-base-json", str(base), "--episode-s", "0.5", *extra)
    a[a.index("--mode") + 1] = mode
    a[a.index("--seeds") + 2] = "1"
    a += ["--action-mode", action]
    if meta is not None:
        a += ["--joint-state-meta", str(meta)]
    return a


class _Server:
    """A fake policy server: the targets are the arm's reset posture plus a small step per tick; the third is far outside the limits."""

    def __init__(self):
        self.messages, self.targets, self.base = [], [], None
        self.drive, self.solves_at_reset, self.solves = [], None, 0

    def send(self, msg):
        self.messages.append(msg)
        if msg["cmd"] == "reset":
            self.solves_at_reset, self.drive_at_reset = self.solves, len(self.drive)

    def recv(self):
        if self.messages[-1]["cmd"] == "reset":
            return "ok"
        k = len(self.targets)
        q = np.float32(self.drive[self.drive_at_reset - 1] + 0.01 * (k + 1))  # near the posture at the reset, so only the third is cut
        if k == 2:
            q = np.float32(np.full(7, 40.0))
        self.targets.append(q)
        return pack(q)


@pytest.fixture(scope="module")
def policy_run(needs_the_generator, policy_base, tmp_path_factory):
    import multiprocessing.connection

    import elrobot_onearm as EO
    import onearm_stub_env as OS

    tmp = tmp_path_factory.mktemp("policy_run")
    meta = _meta_file(tmp, keep=True)
    server = _Server()
    real_apply, real_solve = EO.ElRobotDrive.apply_action, EO.solve_tool_pose

    def apply_action(self, action):
        server.drive.append(np.array(action["q"], dtype=float))
        return real_apply(self, action)

    def solve(*a, **k):
        server.solves += 1
        return real_solve(*a, **k)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(multiprocessing.connection, "Client", lambda address, authkey: server)
        mp.setattr(EO.ElRobotDrive, "apply_action", apply_action)
        mp.setattr(EO, "solve_tool_pose", solve)
        cap = OS.run_to_episode(_policy_argv(tmp / "out", policy_base, meta), name="gen_joint_policy")
    cap.update(server=server, meta=meta, out=tmp / "out")
    return cap


def test_the_drive_gets_the_ramps_of_the_servers_targets(policy_run):
    import elrobot_onearm as EO

    s = policy_run["server"]
    z = np.load(policy_run["npz"])
    every = 12  # 120 Hz physics, 10 Hz ticks
    got = s.drive[s.drive_at_reset:]
    limits = EO.joint_limits()
    previous, want = s.drive[s.drive_at_reset - 1], []
    for q in s.targets:
        target = np.clip(np.asarray(q, float), limits[:, 0], limits[:, 1])
        want += JP.ramp(previous, target, every)
        previous = target
    assert len(s.targets) == 5 and len(got) == len(want) == 5 * every
    assert all(np.array_equal(a, b) for a, b in zip(got, want)), "each step's drive joints are the ramp's, bit for bit"
    assert np.array_equal(z["joint_cmd_steps"], np.asarray(want, np.float32))
    assert z["policy_target"].shape == (5, 7) and len(z["policy_target_change_max_rad"]) == 5
    assert np.array_equal(z["joint_cmd"][1:], np.asarray(want, np.float32)[every - 1::every][:4]), "the tick's command is the last target"


def test_no_inverse_kinematics_is_solved_in_the_policys_ticks(policy_run):
    s = policy_run["server"]
    assert s.solves_at_reset > 0 and s.solves == s.solves_at_reset


def test_the_state_sent_is_the_metas_columns_and_the_cameras_are_sent(policy_run):
    s = policy_run["server"]
    acts = [m for m in s.messages if m["cmd"] == "act"]
    assert len(acts) == 5
    state = np.frombuffer(acts[0]["state"][2], dtype=acts[0]["state"][0])
    z = np.load(policy_run["npz"])
    assert len(state) == 9 and np.array_equal(state, z["state"][0][JP.state_columns(True)])
    assert "front" in acts[0] and "wrist" in acts[0]


def test_the_record_of_a_policy_episode(policy_run):
    ep = policy_run["episode"]
    o = ep["outcome"]
    assert ep["mode"] == "policy" and o["joint_clipped_ticks"] == 1 and o["policy_ticks"] == 5 and o["floor_hits"] == 0
    assert o["ik_over_limit_ticks"] == 0 and o["joint_target_change_max_rad"] > 0.5, "the third target is cut to the limits"
    assert "rule_self_eye" not in o and "self_eye" not in ep and "timing" in o
    z = np.load(policy_run["npz"])  # the measured joints of every step, which safety_posthoc.py measures after the run
    assert z["step_q"].shape == (len(z["joint_cmd_steps"]), 7) == (o["physics_steps"], 7)
    j = policy_run["setup"]["joint_policy"]
    assert j["interpolation"] == JP.INTERPOLATION and j["state_meta"]["sha256"] == JP.load_meta(policy_run["meta"])["sha256"]
    assert policy_run["setup"]["args"]["joint_state_meta"] == str(policy_run["meta"])


def test_the_policys_ticks_have_no_ik_residual_and_none_counts_as_over(policy_run):
    """A joint command solves nothing, so its tick has no residual: the outcome counts no tick over the limit for it (and does not
    stop on the missing keys)."""
    import elrobot_onearm as EO

    o = policy_run["episode"]["outcome"]
    assert o["ik_over_limit_ticks"] == 0 and o["ticks"] == 5
    assert EO.over_limit_steps([np.nan, 0.5], [np.nan, 0.0]).tolist() == [False, True]


@pytest.mark.parametrize("change, words", [
    (dict(meta=None), "needs --joint-state-meta"),
    (dict(action="absolute"), "runs the expert stroke or the dice"),
    (dict(action="delta"), "runs the expert stroke or the dice"),
    (dict(extra=("--edge-floor-mm", "1.0")), "--edge-floor-mm"),
    (dict(mode="expert"), "are the ElRobot policy's"),
    (dict(meta="bad"), "not a elrobot_joint_state/v1"),
])
def test_the_joint_policys_refusals_come_before_the_environment(needs_the_generator, policy_base, tmp_path, capsys, change, words):
    from onearm_generator_harness import Stop, run_to_environment
    from onearm_stub_env import GEN

    meta = change.get("meta", "good")
    if meta == "good":
        meta = _meta_file(tmp_path)
    elif meta == "bad":
        meta = _meta_file(tmp_path, schema="x")
    argv = _policy_argv(tmp_path / "out", policy_base, meta, *change.get("extra", ()), mode=change.get("mode", "policy"),
                        action=change.get("action", "joint"))
    built = []

    def environment(configs):
        built.append(configs)
        raise Stop()

    with pytest.raises(SystemExit) as err:
        run_to_environment(GEN, argv, name="gen_joint_refused", environment=environment)
    assert err.value.code == 2 and built == [] and words in capsys.readouterr().err


@pytest.mark.parametrize("flags", [["--action-mode", "joint"], ["--joint-state-meta", "x.json"]])
def test_the_joint_options_are_refused_for_the_franka(needs_the_generator, tmp_path, capsys, flags):
    from onearm_generator_harness import Stop, run_to_environment
    from onearm_stub_env import GEN
    from test_onearm_elrobot_generator import _argv

    a = _argv(tmp_path / "out", *flags)
    a[a.index("--mode") + 1] = "policy"

    def environment(configs):
        raise Stop()

    with pytest.raises(SystemExit) as err:
        run_to_environment(GEN, a, name="gen_joint_franka", environment=environment)
    assert err.value.code == 2 and "need --robot elrobot" in capsys.readouterr().err


def test_a_capped_base_runs_the_policy_and_the_cap_is_recorded_not_judged(needs_the_generator, tmp_path, monkeypatch):
    """The v8a base carries z_cap_m (the dice's). The policy takes it, judged on dicing; the cap's numbers are records only."""
    import multiprocessing.connection

    import elrobot_zcap_control as Z
    import onearm_stub_env as OS
    import test_elrobot_dice_stub_episode as STUB

    if not (Z.available() and STUB.CAM.is_file()):
        pytest.skip("the v8a files, the boardfit scene or the camera are not here")
    server = _Server()
    import elrobot_onearm as EO

    real_apply = EO.ElRobotDrive.apply_action

    def apply_action(self, action):
        server.drive.append(np.array(action["q"], dtype=float))
        return real_apply(self, action)

    STUB.tracker_calls.__wrapped__(monkeypatch)
    monkeypatch.setattr(multiprocessing.connection, "Client", lambda address, authkey: server)
    monkeypatch.setattr(EO.ElRobotDrive, "apply_action", apply_action)
    argv = Z.argv(tmp_path / "out", seeds=(0, 1), mode="policy") + ["--top-camera", str(STUB.CAM), "--cameras", "top,wrist",
                                                                   "--action-mode", "joint", "--dice-eval", "--episode-s", "0.5",
                                                                   "--joint-state-meta", str(_meta_file(tmp_path)),
                                                                   "--max-dig-mm", "5"]  # the fake targets dip the edge 2.4 mm
    cap = OS.run_to_episode(argv, name="gen_joint_capped")
    o = cap["episode"]["outcome"]
    zc = o["zcap"]
    assert zc["judged"] is False and zc["cap_above_board_m"] == pytest.approx(0.10)
    assert zc["steps_commanded_over"] > 0 and zc["max_commanded_over_mm"] > 0, "the far target lifts the knife over the cap"
    assert "dice_basic" in o and cap["setup"]["joint_policy"]["z_cap"].startswith("commands above it counted")
    assert zc["ok"] is False and zc["breaches"] > 0, "the premise: the dice's own rule would call this a breach"
    readings = cap["generator_module"].success(o, cap["args"])
    assert readings is True, "the premise: the readings alone are a success"
    assert o["success"] is True, "the cap is a record in the policy mode, not a verdict"
