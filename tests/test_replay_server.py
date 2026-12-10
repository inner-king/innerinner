# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""replay_server.py: the demonstration's joint commands served as a policy would (EVAL_RULE section 1 ceiling, C1), on a fake episode."""

import json
import sys
import threading
from multiprocessing.connection import Client, Listener
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "cutting" / "policy")]
import replay_server as RS  # noqa: E402
from policy_wire import error_text, pack, unpack  # noqa: E402

N = 6


def _episode(tmp_path, n=N):
    cmd = (np.arange(n)[:, None] * 0.1 + np.arange(7)[None, :] * 0.01).astype(np.float32)  # each tick's command distinct
    state = np.zeros((n, 16), np.float32)
    state[:, :7] = cmd + 0.001  # the joints a little behind their command
    state[:, 7:9] = 0.02  # the fingers
    p = tmp_path / "ep_01000.npz"
    np.savez(p, joint_cmd=cmd, state=state, t=np.arange(n) * 0.1)
    return p, cmd, state


def _msg(joints, fingers=True, cameras=("top", "wrist")):
    st = np.concatenate([[0.02, 0.02], joints]) if fingers else np.asarray(joints)
    m = {"cmd": "act", "state": pack(np.asarray(st, np.float32)), "env_state": pack(np.zeros(0, np.float32)), "cuts_done": 0}
    for c in cameras:
        m[c] = pack(np.zeros((4, 4, 3), np.uint8))
    if set(cameras) != {"front", "wrist"}:
        m["cameras"] = list(cameras)
    return m


def test_the_action_of_tick_i_is_the_next_command_and_the_last_one_after_the_end(tmp_path):
    p, cmd, state = _episode(tmp_path)
    r = RS.Replay(*RS.load_episode(p)[:2])
    assert RS.handle(r, {"cmd": "reset"}) == "ok"
    served = [unpack(RS.handle(r, _msg(state[min(i, N - 1), :7]))) for i in range(N + 4)]
    for i, a in enumerate(served):
        assert a.dtype == np.float32 and a.shape == (7,)
        assert np.array_equal(a, cmd[min(i + 1, N - 1)]), f"tick {i}"
    rec = r.finish()[0]
    assert rec["ticks_served"] == N + 4 and rec["demo_ticks"] == N and rec["ticks_after_demo"] == 5  # ticks N-1 .. N+3 take joint_cmd[-1]


def test_the_record_measures_the_state_against_the_demonstration_and_finds_a_one_tick_lag(tmp_path):
    p, cmd, state = _episode(tmp_path)
    r = RS.Replay(*RS.load_episode(p)[:2])
    r.reset()
    for i in range(N):
        r.act(_msg(state[i, :7]))
    rec = r.finish()[0]
    assert rec["tick0_abs_diff_rad"] == [0.0] * 7 and rec["max_abs_diff_rad"] == 0.0 and rec["first_tick_lag"]["best"] == 0
    r.reset()  # a runner one tick late: its tick t is the demonstration's t - 1
    for i in range(N):
        r.act(_msg(state[max(i - 1, 0), :7]))
    rec = r.finish()[1]
    assert rec["tick0_abs_diff_rad"] == [0.0] * 7, "tick 0 alone cannot see it"
    assert rec["max_abs_diff_rad"] == pytest.approx(0.1, abs=1e-6) and rec["first_tick_lag"]["best"] == -1
    assert rec["first_tick_lag"]["judged"] is False


def test_the_state_without_fingers_reads_the_same_joints(tmp_path):
    p, cmd, state = _episode(tmp_path)
    r = RS.Replay(*RS.load_episode(p)[:2])
    r.reset()
    r.act(_msg(state[0, :7], fingers=False))
    assert r.finish()[0]["tick0_abs_diff_rad"] == [0.0] * 7


def test_a_wrong_camera_set_a_short_state_and_act_before_reset_are_refused(tmp_path):
    p, cmd, state = _episode(tmp_path)
    r = RS.Replay(*RS.load_episode(p)[:2])
    assert "act before reset" in error_text(RS.handle(r, _msg(state[0, :7])))
    r.reset()
    assert "a camera is not replaced" in error_text(RS.handle(r, _msg(state[0, :7], cameras=("front", "wrist"))))
    bad = _msg(state[0, :7])
    bad["state"] = pack(np.zeros(3, np.float32))
    assert "3 entries" in error_text(RS.handle(r, bad))
    assert r.tick == 0, "a refused message does not move the tick"
    assert error_text(RS.handle(r, {"cmd": "nope"})) and error_text(RS.handle(r, "act"))


def test_a_file_that_is_not_an_elrobot_episode_is_refused(tmp_path):
    np.savez(tmp_path / "franka.npz", cmd=np.zeros((5, 9)), state=np.zeros((5, 16)))
    with pytest.raises(RS.ReplayError, match="no joint_cmd"):
        RS.load_episode(tmp_path / "franka.npz")
    np.savez(tmp_path / "short.npz", joint_cmd=np.zeros((5, 7)), state=np.zeros((4, 16)))
    with pytest.raises(RS.ReplayError, match="state has shape"):
        RS.load_episode(tmp_path / "short.npz")
    assert RS.main(["--episode", str(tmp_path / "franka.npz")]) == 2


def test_over_the_socket_as_the_runner_talks_and_the_log_is_written(tmp_path):
    p, cmd, state = _episode(tmp_path)
    c, demo, sha = RS.load_episode(p)
    log = tmp_path / "replay.json"
    with Listener(("127.0.0.1", 0), authkey=b"tofu") as listener:
        th = threading.Thread(target=RS.serve, args=(listener, RS.Replay(c, demo), log, {"episode_sha256": sha}), kwargs={"clients": 1})
        th.start()
        with Client(listener.address, authkey=b"tofu") as conn:
            conn.send({"cmd": "reset"})
            assert conn.recv() == "ok"
            got = []
            for i in range(N + 2):
                conn.send(_msg(state[min(i, N - 1), :7]))
                got.append(unpack(conn.recv()))
        th.join(timeout=10)
    assert not th.is_alive()
    assert np.array_equal(np.asarray(got), cmd[np.minimum(np.arange(N + 2) + 1, N - 1)])
    doc = json.loads(log.read_text())
    assert doc["episode_sha256"] == sha and len(doc["episodes"]) == 1 and doc["episodes"][0]["ticks_after_demo"] == 3


class _ReplayConn:
    """The runner's connection, answered by replay_server.handle in process. The demonstration is made at the reset from the arm's posture
    then (so its commands stay within the limits), seven ticks long; --episode-s 1.0 asks ten ticks, three after the demonstration."""

    def __init__(self, drive):
        self.drive, self.replay, self.reply, self.cmd = drive, None, None, None

    def send(self, msg):
        if msg["cmd"] == "reset" and self.replay is None:
            q0 = self.drive[-1]
            self.cmd = (q0[None, :] + 0.01 * np.arange(1, 8)[:, None]).astype(np.float32)
            demo = np.vstack([q0[None, :], self.cmd[:-1]]).astype(np.float64)
            self.replay = RS.Replay(self.cmd, demo)
        self.reply = RS.handle(self.replay, msg)

    def recv(self):
        return self.reply

    def close(self):
        pass


def test_the_runner_in_policy_mode_drives_the_demonstrations_next_commands_and_holds_the_last(tmp_path, monkeypatch):
    """The ceiling's path on the CPU stub (--mode policy --dice-eval --action-mode joint --cameras top,wrist): the drive gets the ramps
    of joint_cmd[i + 1], ticks past the demonstration hold joint_cmd[-1], and the record sees the runner's tick 0 as the demonstration's."""
    import multiprocessing.connection

    import elrobot_joint_policy as JP
    import elrobot_onearm as EO
    import elrobot_zcap_control as Z
    import onearm_stub_env as OS
    import test_elrobot_dice_stub_episode as STUB
    from test_elrobot_joint_policy import _meta_file

    pytest.importorskip("torch")
    from test_onearm_elrobot_generator import SCENE

    if not (SCENE.is_dir() and Z.available() and STUB.CAM.is_file()):
        pytest.skip("the scene of the source run, the v8a files or the camera are not here")
    drive, real_apply = [], EO.ElRobotDrive.apply_action

    def apply_action(self, action):
        drive.append(np.array(action["q"], dtype=float))
        return real_apply(self, action)

    conn = _ReplayConn(drive)
    STUB.tracker_calls.__wrapped__(monkeypatch)
    monkeypatch.setattr(multiprocessing.connection, "Client", lambda address, authkey: conn)
    monkeypatch.setattr(EO.ElRobotDrive, "apply_action", apply_action)
    argv = Z.argv(tmp_path / "out", seeds=(0, 1), mode="policy") + ["--top-camera", str(STUB.CAM), "--cameras", "top,wrist",
                                                                   "--action-mode", "joint", "--dice-eval", "--episode-s", "1.0",
                                                                   "--joint-state-meta", str(_meta_file(tmp_path, keep=True))]
    cap = OS.run_to_episode(argv, name="gen_replay_ceiling")
    z = np.load(cap["npz"])
    targets = z["policy_target"].astype(np.float32)
    n = len(targets)
    want = conn.cmd[np.minimum(np.arange(n) + 1, len(conn.cmd) - 1)]
    assert n == 10 and np.array_equal(targets, want), "tick i drives joint_cmd[i + 1], then joint_cmd[-1]"
    assert cap["episode"]["outcome"]["joint_clipped_ticks"] == 0
    rec = conn.replay.finish()[0]
    assert rec["ticks_served"] == 10 and rec["ticks_after_demo"] == 4
    # the server measures the state the runner sent at its tick 0 (the npz's state[0]) against the demonstration's tick 0, here the posture
    # commanded at the reset: their difference is the drive's tracking (about 1.5 mrad on the stub), which a real demonstration's tick 0
    # shares, since both are measured joints
    q0 = np.vstack([conn.cmd[:1] - 0.01])[0].astype(np.float64)
    assert np.allclose(rec["tick0_abs_diff_rad"], np.abs(z["state"][0, :7].astype(np.float64) - conn.replay.demo[0]), atol=2e-6)
    assert max(rec["tick0_abs_diff_rad"]) < 5e-3 and np.allclose(conn.replay.demo[0], q0, atol=1e-6)
    every = 12
    assert np.allclose(np.asarray(drive[-n * every:])[every - 1::every], want, atol=1e-6), "each tick's last step is its target"
    assert JP.N_JOINTS == 7
