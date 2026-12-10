# SPDX-License-Identifier: Apache-2.0
"""Top + wrist smoke on the CPU, end to end: episodes -> LeRobot dataset -> one ACT training step -> policy server -> camera checks.

Nothing here needs a simulator or a GPU. Run it with the lerobot environment's Python (the converter and the training need it):

    CUDA_VISIBLE_DEVICES= python smoke_top_wrist.py --work /path/to/scratch [--port 6741]

It writes three synthetic episodes (top 224x304, wrist 224x224, policy_hz 10), converts them with npz_to_lerobot.py, trains one
step with lerobot-train on the CPU (the image flags of train_act.sh), serves the checkpoint with policy_server.py, and checks the
server: a top+wrist message is answered with nine numbers; a front+wrist message is refused with an error reply. Exit code 0
when all of that holds.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TICKS = 12


def make_episodes(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "setup.json").write_text(json.dumps({"args": {"policy_hz": 10.0}, "scene_changes": {}, "grasp": {}}))
    names = []
    for k in range(3):
        rng = np.random.default_rng(k)
        state = np.zeros((TICKS, 16), np.float32)
        state[:, 7:16] = rng.normal(0.0, 0.1, (TICKS, 9))
        data = {"state": state, "cmd": rng.normal(0.0, 0.1, (TICKS, 9)).astype(np.float32),
                "block": rng.normal(0.0, 0.1, 7).astype(np.float32), "t": 5.0 + 0.1 * np.arange(TICKS),
                "tick_cuts_done": np.arange(TICKS) // 4,
                "images_top": rng.integers(0, 256, (TICKS, 224, 304, 3), dtype=np.uint8),
                "images_wrist": rng.integers(0, 256, (TICKS, 224, 224, 3), dtype=np.uint8)}
        p = folder / f"ep_{k:05d}.npz"
        np.savez(p, **data)
        (folder / f"ep_{k:05d}.json").write_text(json.dumps({"outcome": {"success": True}}))
        names.append(str(p))
    accepted = folder / "accepted.txt"
    accepted.write_text("\n".join(names) + "\n")
    return accepted


def run(cmd, **kw):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--port", type=int, default=6741)
    args = ap.parse_args()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    accepted = make_episodes(work / "episodes")
    run([sys.executable, HERE / "npz_to_lerobot.py", "--list", accepted, "--root", work / "ds", "--kinds", "image",
         "--vcodec", "h264"], env=env)
    trainer = Path(sys.executable).with_name("lerobot-train")  # the lerobot environment's own command
    run([trainer if trainer.exists() else "lerobot-train", f"--dataset.repo_id=local/tofu_image", f"--dataset.root={work / 'ds' / 'tofu_image'}",
         "--policy.type=act", "--policy.push_to_hub=false", "--policy.device=cpu", "--policy.chunk_size=20",
         "--policy.n_action_steps=10", f"--output_dir={work / 'train'}", "--steps=1", "--batch_size=2", "--save_freq=1",
         "--log_freq=1", "--wandb.enable=false", "--seed=0", "--num_workers=10", "--dataset.image_transforms.enable=true"],
        env=env)
    ckpt = next((work / "train" / "checkpoints").glob("*/pretrained_model"))
    server = subprocess.Popen([sys.executable, HERE / "policy_server.py", "--ckpt", str(ckpt), "--port", str(args.port),
                               "--device", "cpu"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    try:
        for line in server.stdout:
            if line.startswith("ready"):
                break
        else:
            raise SystemExit("the server exited before it was ready")
        time.sleep(0.2)
        ok = subprocess.run([sys.executable, HERE / "server_check.py", str(args.port), "--camera", "top=224x304",
                             "--camera", "wrist=224x224"], env=env).returncode == 0
        refused = subprocess.run([sys.executable, HERE / "server_check.py", str(args.port)], env=env).returncode == 1
    finally:
        server.terminate()
    print("top+wrist answered:", ok, "| front+wrist refused:", refused, flush=True)
    raise SystemExit(0 if ok and refused else 1)


if __name__ == "__main__":
    main()
