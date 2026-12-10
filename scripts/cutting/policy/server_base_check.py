# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The policy server on a base ElRobot checkpoint, end to end on the CPU (no simulator, no GPU, nothing downloaded).

Run it with the lerobot environment's Python (the converter, lerobot-train and the server need it), outside pytest (a pytest would need the
whole of LeRobot; the log of the run is the record):

    CUDA_VISIBLE_DEVICES= python server_base_check.py --work /path/to/new/scratch [--steps 3] [--log run.log]

It writes three fake ElRobot episodes with the real camera sizes (top 224x304, wrist 224x224, policy_hz 10, joint state of 7 and a
joint command), a final selection of them, converts them with dice_to_lerobot.py (--no-pad-end), trains ``--steps`` steps (default 3, about a
minute) with train_dice.sh on the CPU, serves the checkpoint with policy_server.py WITHOUT --dice-variant, and checks the server as
the generator talks to it:
  1. state of 7 + top + wrist -> a finite action of 7 numbers;
  2. the same observation with cuts_done 0 and cuts_done 3 -> the same action (the base policy does not read the count), after a reset each;
  3. front + wrist -> an error reply, nothing substituted.
Exit code 0 when all three hold. The log has every step (the --log file, also printed).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from policy_wire import error_text, pack, unpack  # noqa: E402

TICKS, TOP, WRIST = 12, (224, 304), (224, 224)


def make_episodes(folder):
    """Three fake ElRobot dice episodes: joint state (columns 0-6) following a joint command, still fingers, top and wrist frames."""
    folder.mkdir(parents=True)
    (folder / "setup.json").write_text(json.dumps({"args": {"robot": "elrobot", "policy_hz": 10.0, "physics_hz": 120.0, "background": "mailbox"}}))
    mid = np.linspace(-0.4, 0.4, 7)  # seven joints at made-up angles [rad]: the check is about the wire, not the arm
    rng = np.random.default_rng(0)
    paths = []
    for k in range(3):
        wave = np.sin(np.linspace(0.0, 2.0, TICKS + 1))[:, None] * rng.uniform(0.02, 0.05, 7)
        cmd = (mid + wave).astype(np.float32)
        state = np.zeros((TICKS, 16), np.float32)
        state[:, :7] = cmd[:-1] + rng.normal(0.0, 1e-3, (TICKS, 7)).astype(np.float32)
        state[:, 7], state[:, 8] = -0.0253, 0.0253
        path = folder / f"ep_{k:05d}.npz"
        np.savez(path, state=state, joint_cmd=cmd[1:], cmd=np.zeros((TICKS, 9), np.float32), t=np.arange(TICKS) * 0.1,
                 tick_cuts_done=np.arange(TICKS) // 4, block=np.zeros(7, np.float32),
                 images_top=rng.integers(0, 255, (TICKS, *TOP, 3), np.uint8), images_wrist=rng.integers(0, 255, (TICKS, *WRIST, 3), np.uint8))
        (folder / f"ep_{k:05d}.json").write_text(json.dumps({"seed": k}))
        paths.append(path)
    rows = [{"seed": k, "role": "train", "npz": str(p), "npz_sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for k, p in enumerate(paths)]
    selection = folder / "selection_fake.json"
    selection.write_text(json.dumps({"status": "final", "background_index": 0, "seed_range": [0, 999], "rows": rows}))
    (folder / "accepted.txt").write_text("\n".join(str(p) for p in paths) + "\n")
    return folder / "accepted.txt", selection


def message(cuts_done=0, cameras=("top", "wrist")):
    rng = np.random.default_rng(1)
    msg = {"cmd": "act", "state": pack(np.full(7, 0.1, np.float32)), "env_state": pack(np.zeros(7, np.float32)), "cuts_done": cuts_done}
    sizes = {"top": TOP, "wrist": WRIST, "front": WRIST}
    for name in cameras:
        msg[name] = pack(rng.integers(0, 255, (*sizes[name], 3), np.uint8))
    if sorted(cameras) != ["front", "wrist"]:
        msg["cameras"] = list(cameras)
    return msg


def act(port, **kw):
    with Client(("127.0.0.1", port), authkey=b"tofu") as c:
        c.send({"cmd": "reset"})
        assert c.recv() == "ok"
        c.send(message(**kw))
        return c.recv()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True, help="a new folder")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--port", type=int, default=0, help="0: a free port")
    ap.add_argument("--log", type=Path, default=None)
    args = ap.parse_args()
    log = open(args.log, "w") if args.log else None

    def say(*a):
        text = " ".join(str(x) for x in a)
        print(text, flush=True)
        if log:
            log.write(text + "\n")
            log.flush()

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", HF_HOME=str(args.work / "hf"))
    accepted, selection = make_episodes(args.work / "run")
    say("== convert")
    subprocess.run([sys.executable, HERE / "dice_to_lerobot.py", "--list", accepted, "--selection", selection, "--root", args.work / "ds",
                    "--variant", "base", "--skip-ticks", "1", "--no-pad-end", "--knife", "v4_handmade"], check=True, env=env)
    say(f"== train {args.steps} steps on the CPU")
    bin_dir = Path(sys.executable).parent
    train = subprocess.run(["bash", HERE / "train_dice.sh", "base", "chk", args.work / "ds", str(args.steps), "2", "--num_workers=0",
                            "--dataset.image_transforms.enable=false", "--log_freq=1"],
                           env=dict(env, LEROBOT_BIN=str(bin_dir), OUT_ROOT=str(args.work), POLICY_DEVICE="cpu", SAVE_FREQ=str(args.steps)))
    log_text = (args.work / "train_dicebasechk.log").read_text()
    if train.returncode or "DONE rc=0" not in log_text.splitlines()[-1]:
        say(log_text[-2000:])
        raise SystemExit("the training did not finish")
    ckpt = args.work / "train" / "act_dicebasechk" / "checkpoints" / "last" / "pretrained_model"
    port = args.port or next(p for p in range(6830, 6900) if _free(p))
    say(f"== server on {port}, no --dice-variant")
    server = subprocess.Popen([sys.executable, HERE / "policy_server.py", "--ckpt", str(ckpt), "--port", str(port), "--device", "cpu"],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    results = {}
    try:
        for line in server.stdout:
            if line.startswith("ready"):
                break
        else:
            raise SystemExit("the server exited before it was ready")
        time.sleep(0.2)
        first = act(port)
        results["state 7 + top + wrist -> 7 finite numbers"] = error_text(first) is None and unpack(first).shape == (7,) and bool(np.isfinite(unpack(first)).all())
        say("action:", np.round(unpack(first), 4) if error_text(first) is None else error_text(first))
        a0, a3 = act(port, cuts_done=0), act(port, cuts_done=3)
        results["cuts_done 0 and 3 give the same action"] = error_text(a0) is None and error_text(a3) is None and np.array_equal(unpack(a0), unpack(a3))
        refused = act(port, cameras=("front", "wrist"))
        results["front + wrist is refused"] = error_text(refused) is not None
        say("front + wrist reply:", str(refused)[:160])
    finally:
        server.terminate()
        server.wait(timeout=20)
    for name, ok in results.items():
        say("PASS" if ok else "FAIL", name)
    say("ALL-PASS" if all(results.values()) else "FAILED")
    raise SystemExit(0 if all(results.values()) else 1)


def _free(port):
    import socket

    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


if __name__ == "__main__":
    main()
