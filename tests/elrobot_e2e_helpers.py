# SPDX-License-Identifier: Apache-2.0
"""The two simfoundry-env steps of scripts/cutting/policy/elrobot_e2e_smoke.sh (not a test module).

  episodes <dir>                  three small fake ElRobot dice episodes (64 x 64 images) with their setup.json
  run <out> <joint meta> <port>   the generator on the CPU stub in --mode policy against the real policy server on 127.0.0.1:<port>,
                                  and the check that the joints handed to the drive are the ramps of the server's targets
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting")]

TICKS, SIZE = 24, 64


def episodes(folder):
    import elrobot_onearm as EO

    folder = Path(folder)
    folder.mkdir(parents=True)
    (folder / "setup.json").write_text(json.dumps({"args": {"robot": "elrobot", "policy_hz": 10.0, "physics_hz": 120.0}}))
    lim = EO.joint_limits()
    mid = 0.5 * (lim[:, 0] + lim[:, 1])
    rng = np.random.default_rng(0)
    for k in range(3):
        wave = np.sin(np.linspace(0.0, 2.0, TICKS + 1))[:, None] * rng.uniform(0.02, 0.05, 7)
        cmd = (mid + 0.1 * k * 0.1 + wave).astype(np.float32)
        state = np.zeros((TICKS, 16), np.float32)
        state[:, :7] = cmd[:-1] + rng.normal(0.0, 1e-3, (TICKS, 7)).astype(np.float32)
        state[:, 7] = -0.0253 + rng.normal(0.0, 3e-6, TICKS)
        state[:, 8] = 0.0253 + rng.normal(0.0, 3e-6, TICKS)
        np.savez(folder / f"ep_{k:05d}.npz", state=state, joint_cmd=cmd[1:], cmd=np.zeros((TICKS, 9), np.float32),
                 t=np.arange(TICKS) * 0.1, tick_cuts_done=np.zeros(TICKS, np.int16), block=np.zeros(7, np.float32),
                 images_front=rng.integers(0, 255, (TICKS, SIZE, SIZE, 3), np.uint8),
                 images_wrist=rng.integers(0, 255, (TICKS, SIZE, SIZE, 3), np.uint8))
    print(f"3 fake episodes of {TICKS} ticks in {folder}")


def run(out, meta, port):
    import pytest

    import elrobot_joint_policy as JP
    import elrobot_onearm as EO
    import onearm_stub_env as OS
    from test_elrobot_joint_policy import _policy_argv
    from test_onearm_positive_episode import STUB_LIFT_M, _base_file

    out = Path(out)
    base = _base_file(out / "base", STUB_LIFT_M)
    drive, real = [], EO.ElRobotDrive.apply_action

    def apply_action(self, action):
        drive.append(np.array(action["q"], dtype=float))
        return real(self, action)

    argv = _policy_argv(out / "run", base, meta, "--policy-port", str(port))
    argv[argv.index("--episode-s") + 1] = "0.3"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(EO.ElRobotDrive, "apply_action", apply_action)
        cap = OS.run_to_episode(argv, name="gen_e2e_policy")
    z = np.load(cap["npz"])
    targets, every = z["policy_target"].astype(float), 12
    n = len(targets)
    policy = np.asarray(drive[-n * every:])
    limits = EO.joint_limits()
    previous, want = drive[-n * every - 1], []
    for q in targets:
        want += JP.ramp(previous, q, every)
        previous = q
    assert n == 3, n
    assert np.allclose(policy, want, atol=1e-6, rtol=0), np.abs(policy - np.asarray(want)).max()  # the npz keeps float32 targets
    assert np.array_equal(z["joint_cmd_steps"], policy.astype(np.float32))
    assert np.all(targets >= limits[:, 0] - 1e-6) and np.all(targets <= limits[:, 1] + 1e-6)
    print("policy ticks", n, "drive steps", len(policy), "largest target change per tick (rad)",
          [round(float(v), 4) for v in z["policy_target_change_max_rad"]], "clipped",
          cap["episode"]["outcome"]["joint_clipped_ticks"])
    print("first target", np.round(targets[0], 4).tolist())


if __name__ == "__main__":
    if sys.argv[1] == "episodes":
        episodes(sys.argv[2])
    elif sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        raise SystemExit(__doc__)
