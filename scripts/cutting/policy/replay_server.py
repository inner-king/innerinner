# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Serves one ElRobot demonstration's joint commands back to tofu_policy_episodes.py --mode policy --action-mode joint, as a policy would.

The evaluation's ceiling (EVAL_RULE section 1, research 1's EVAL_READINESS spec 2): the runner in policy mode, fed the demonstration's own
actions, must succeed where the demonstration did. A failure there is the policy path's, not a policy's. It also covers C1 (FRANKA_DIAG):
after the demonstration's last command the server keeps sending that command until the runner's --episode-s ends, so the arm holds still.

The protocol is policy_server.py's (multiprocessing.connection, authkey b"tofu"): {"cmd": "reset"} -> "ok"; an act message -> the next
action, packed as policy_wire.pack; a malformed message -> policy_wire's error reply, and nothing is substituted. The action of tick i
is joint_cmd[min(i + 1, N - 1)], the dataset's rule (dice_to_lerobot.py, ElRobot, --pad-end-s): the same action the policy was trained
to give at that tick, and joint_cmd[-1] from the demonstration's last tick on.

The record (--log, rewritten after every episode): per episode the ticks served, N, the ticks after the demonstration's end, and the
largest |state received - the demonstration's state| per joint, at tick 0 and over the ticks the demonstration covers. Tick 0 says
whether the runner's first tick is the demonstration's first tick (both start at home0, but no one has checked they are the same
instant). The lag that best matches the first ticks is recorded too, judged by nobody.

No torch, no LeRobot: numpy and the standard library, so it runs in either environment and the tests reach it.
    python replay_server.py --episode <run>/ep_01000.npz --port 6000 --log ceiling_replay.json
"""

import argparse
import hashlib
import json
import sys
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy_wire import CameraError, error_reply, pack, select_cameras, unpack  # noqa: E402

N_JOINTS = 7
CAMERAS = ("top", "wrist")  # the ElRobot dicing policy's cameras (EVAL_RULE section 0)
LAG_TICKS = 3  # [hand] the lags (-3 .. 3 ticks) the first-tick alignment is tried at
LAG_WINDOW = 20  # [hand] the first ticks the lag is matched over


class ReplayError(ValueError):
    """The demonstration file is not an ElRobot episode with joint commands, or a message is not what the runner sends."""


def load_episode(path):
    """(joint_cmd (N, 7) float32, the demonstration's tick joints (N, 7) float64, the file's sha256).

    Raises:
        ReplayError: when the npz has no joint_cmd or state, their lengths differ, or there are fewer than two ticks.
    """
    raw = Path(path).read_bytes()
    with np.load(path) as z:
        if "joint_cmd" not in z.files or "state" not in z.files:
            raise ReplayError(f"{path}: no joint_cmd / state: not an ElRobot episode of the runner")
        cmd = np.asarray(z["joint_cmd"], np.float32)
        state = np.asarray(z["state"], np.float64)
    if cmd.ndim != 2 or cmd.shape[1] != N_JOINTS or len(cmd) < 2:
        raise ReplayError(f"{path}: joint_cmd has shape {cmd.shape}, not (N >= 2, {N_JOINTS})")
    if state.ndim != 2 or len(state) != len(cmd) or state.shape[1] < N_JOINTS:
        raise ReplayError(f"{path}: state has shape {state.shape}, not ({len(cmd)}, >= {N_JOINTS})")
    return cmd, state[:, :N_JOINTS], hashlib.sha256(raw).hexdigest()


class Replay:
    """The served actions and the record of one demonstration; one episode per reset."""

    def __init__(self, joint_cmd, demo_joints, cameras=CAMERAS):
        self.cmd = np.asarray(joint_cmd, np.float32)
        self.demo = np.asarray(demo_joints, np.float64)
        self.n = len(self.cmd)
        self.cameras = sorted(cameras)
        self.episodes = []
        self.tick = None
        self.received = []

    def reset(self):
        self._close()
        self.tick, self.received = 0, []

    def act(self, msg):
        """The action of the current tick (float32 (7,)); the tick moves on.

        Raises:
            CameraError: the cameras are not top and wrist (policy_wire.select_cameras).
            ReplayError: no reset came first, or the state is not one with the seven joints last.
        """
        if self.tick is None:
            raise ReplayError("act before reset: the runner resets each episode first")
        select_cameras(msg, self.cameras)
        state = np.asarray(unpack(msg["state"]), np.float64).reshape(-1)
        if state.size < N_JOINTS or not np.all(np.isfinite(state)):
            raise ReplayError(f"the state has {state.size} entries (or a non-finite one): the policy's state ends with the {N_JOINTS} joints")
        self.received.append(state[-N_JOINTS:].copy())  # elrobot_joint_policy.state_columns: the joints are the last seven
        action = self.cmd[min(self.tick + 1, self.n - 1)].copy()
        self.tick += 1
        return action

    def _close(self):
        if self.tick is not None and self.received:
            self.episodes.append(self.record())
        self.tick, self.received = None, []

    def record(self):
        """The current episode's record."""
        got = np.asarray(self.received, np.float64).reshape(-1, N_JOINTS)
        k = min(len(got), self.n)
        diff = np.abs(got[:k] - self.demo[:k]) if k else np.zeros((0, N_JOINTS))
        lags = {}
        for lag in range(-LAG_TICKS, LAG_TICKS + 1):  # received tick t against the demonstration's tick t + lag
            t = np.arange(max(0, -lag), min(len(got), self.n - lag, LAG_WINDOW))
            if len(t):
                lags[lag] = float(np.abs(got[t] - self.demo[t + lag]).max())
        best = min(lags, key=lambda g: (lags[g], abs(g))) if lags else None
        return {"ticks_served": int(len(got)), "demo_ticks": int(self.n), "ticks_after_demo": int(max(0, len(got) - (self.n - 1))),
                "tick0_abs_diff_rad": diff[0].round(6).tolist() if k else None,
                "max_abs_diff_rad_per_joint": diff.max(axis=0).round(6).tolist() if k else None,
                "max_abs_diff_rad": float(diff.max()) if k else None,
                "first_tick_lag": {"best": best, "max_abs_diff_rad_by_lag": {str(g): round(v, 6) for g, v in lags.items()},
                                   "window_ticks": LAG_WINDOW, "judged": False}}

    def finish(self):
        """Close the current episode (the client left) and return every episode's record."""
        self._close()
        return list(self.episodes)


def handle(replay, msg):
    """The reply to one message (the server loop's body, without the socket)."""
    if not isinstance(msg, dict) or "cmd" not in msg:
        return error_reply(f"not a message of the runner: {type(msg).__name__}")
    if msg["cmd"] == "reset":
        replay.reset()
        return "ok"
    if msg["cmd"] != "act":
        return error_reply(f"unknown cmd {msg['cmd']!r}")
    try:
        return pack(replay.act(msg))
    except (CameraError, ReplayError, KeyError) as err:
        return error_reply(err)


def write_log(path, header, episodes):
    if path is not None:
        Path(path).write_text(json.dumps({**header, "episodes": episodes}, indent=1))


def serve(listener, replay, log=None, header=None, clients=None):
    """Answer clients one after the other (``clients``: stop after that many; None: forever)."""
    header = header or {}
    served = 0
    while clients is None or served < clients:
        conn = listener.accept()
        while True:
            try:
                msg = conn.recv()
            except (EOFError, ConnectionResetError):
                break
            reply = handle(replay, msg)
            if isinstance(reply, tuple) and len(reply) == 2:
                print(f"refused: {reply[1]}", flush=True)
            conn.send(reply)
            if isinstance(msg, dict) and msg.get("cmd") == "reset":
                write_log(log, header, replay.episodes)
        episodes = replay.finish()
        write_log(log, header, episodes)
        last = episodes[-1] if episodes else {}
        print(f"client gone: {len(episodes)} episode(s); last served {last.get('ticks_served')} of N {last.get('demo_ticks')}, "
              f"tick 0 max diff {max(last.get('tick0_abs_diff_rad') or [float('nan')]):.3g} rad", flush=True)
        served += 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episode", required=True, type=Path, help="the demonstration's ep_<seed>.npz")
    ap.add_argument("--port", type=int, default=6000)
    ap.add_argument("--log", type=Path, default=None, help="the record (json), rewritten after every episode")
    args = ap.parse_args(argv)
    try:
        cmd, demo, sha = load_episode(args.episode)
    except (OSError, ReplayError) as err:
        print(f"refused: {err}", file=sys.stderr)
        return 2
    header = {"schema": "replay_server/v1", "episode": str(args.episode), "episode_sha256": sha, "demo_ticks": len(cmd),
              "action_rule": "joint_cmd[min(tick + 1, N - 1)]"}
    with Listener(("127.0.0.1", args.port), authkey=b"tofu") as listener:
        print(f"replaying {args.episode} (N {len(cmd)}, sha256 {sha[:12]}): ready", flush=True)
        serve(listener, Replay(cmd, demo), args.log, header)
    return 0


if __name__ == "__main__":
    sys.exit(main())
