# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""continue_dice.sh: a train_dice.sh run resumed from its last checkpoint (EVAL_READINESS spec 4).

Fake lerobot-train for the refusals and the arguments; the real LeRobot on the CPU, when its environment is here, for 3 steps then a
resume to 5 (the checkpoint's step and the appended log), and train_dice.sh refusing the same tag again.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
POLICY = REPO / "scripts" / "cutting" / "policy"
CONT, TRAIN = POLICY / "continue_dice.sh", POLICY / "train_dice.sh"
LEROBOT_BIN = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/envs/lerobot/bin'))
BASH = shutil.which("bash") or "/bin/bash"


def _fake_bin(tmp_path):
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    (b / "lerobot-train").write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "{tmp_path}/lerobot-train.args"\necho trained\n')
    (b / "lerobot-train").chmod(0o755)
    return b


def _run_folder(tmp_path, name="act_dicebaset1"):
    d = tmp_path / "runs" / "train" / name
    pm = d / "checkpoints" / "000005" / "pretrained_model"
    pm.mkdir(parents=True)
    (pm / "train_config.json").write_text("{}")
    (d / "checkpoints" / "last").symlink_to("000005")
    return d


def _cont(tmp_path, *args):
    env = {"PATH": "/usr/bin:/bin", "LEROBOT_BIN": str(_fake_bin(tmp_path)), "HOME": str(tmp_path)}
    res = subprocess.run([BASH, str(CONT), *map(str, args)], env=env, capture_output=True, text=True)
    p = tmp_path / "lerobot-train.args"
    return res, (p.read_text().splitlines() if p.exists() else None)


def test_it_resumes_the_last_checkpoint_and_appends_to_the_runs_log(tmp_path):
    d = _run_folder(tmp_path)
    log = tmp_path / "runs" / "train_dicebaset1.log"
    log.write_text("the first run's lines\n")
    res, args = _cont(tmp_path, d, 100000)
    assert res.returncode == 0, res.stderr
    cfg = d / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    assert args == [f"--config_path={cfg}", "--resume=true", "--steps=100000"]
    lines = log.read_text().splitlines()
    assert lines[0] == "the first run's lines", "appended, never truncated"
    assert lines[1].startswith(f"RESUME from checkpoint 000005 of {d}") and lines[2] == "trained"
    assert lines[-1].startswith("TRAIN-dicebaset1-RESUME-DONE rc=0")


def test_without_steps_the_configured_total_is_kept(tmp_path):
    d = _run_folder(tmp_path)
    res, args = _cont(tmp_path, d)
    assert res.returncode == 0 and not any(a.startswith("--steps") for a in args)


@pytest.mark.parametrize("case", ["no_checkpoint", "not_a_run_folder", "bad_steps"])
def test_what_cannot_be_resumed_is_refused_and_nothing_runs(tmp_path, case):
    if case == "no_checkpoint":
        d = tmp_path / "runs" / "train" / "act_dicebaset1"
        d.mkdir(parents=True)
        res, args = _cont(tmp_path, d)
    elif case == "not_a_run_folder":
        d = _run_folder(tmp_path, name="something")
        res, args = _cont(tmp_path, d)
    else:
        res, args = _cont(tmp_path, _run_folder(tmp_path), "10k")
    assert res.returncode == 2 and "refused" in res.stderr and args is None


def test_the_script_parses():
    subprocess.run(["bash", "-n", str(CONT)], check=True, env=dict(os.environ))


def test_three_steps_then_a_resume_to_five_on_the_real_lerobot(tmp_path):
    """The real LeRobot on the CPU: SAVE_FREQ 3 saves step 3; the resume starts from it (its log says so) and saves step 5; the same tag
    again is refused by train_dice.sh and the run's checkpoints stay."""
    if not (LEROBOT_BIN / "lerobot-train").exists():
        pytest.skip("the lerobot environment is not on this machine")
    sim_py = sys.executable
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", HF_HOME=str(tmp_path / "hf"),
               OPENBLAS_NUM_THREADS="1", PYTHONPATH=str(REPO))
    subprocess.run([sim_py, str(REPO / "tests" / "elrobot_e2e_helpers.py"), "episodes", str(tmp_path / "run")], check=True, env=env)
    eps = sorted((tmp_path / "run").glob("ep_*.npz"))
    (tmp_path / "accepted.txt").write_text("\n".join(map(str, eps)) + "\n")
    rows = [{"role": "train", "npz": str(p), "npz_sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in eps]
    (tmp_path / "selection.json").write_text(json.dumps({"status": "final", "rows": rows}))
    subprocess.run([str(LEROBOT_BIN / "python"), str(POLICY / "dice_to_lerobot.py"), "--list", str(tmp_path / "accepted.txt"),
                    "--root", str(tmp_path / "ds"), "--variant", "base", "--skip-ticks", "1", "--selection", str(tmp_path / "selection.json"),
                    "--no-pad-end", "--knife", "v4_handmade"], check=True, env=env, capture_output=True)
    out = tmp_path / "out"
    tenv = dict(env, LEROBOT_BIN=str(LEROBOT_BIN), OUT_ROOT=str(out), POLICY_DEVICE="cpu", SAVE_FREQ="3")
    extra = ["--num_workers=0", "--dataset.image_transforms.enable=false", "--log_freq=1"]
    subprocess.run([BASH, str(TRAIN), "base", "rs", str(tmp_path / "ds"), "3", "2", *extra], env=tenv, check=True)
    log = out / "train_dicebasers.log"
    assert log.read_text().splitlines()[-1].startswith("TRAIN-dicebasers-DONE rc=0"), log.read_text()[-2000:]
    run = out / "train" / "act_dicebasers"
    assert (run / "checkpoints" / "000003").is_dir() and os.readlink(run / "checkpoints" / "last") == "000003"
    res = subprocess.run([BASH, str(CONT), str(run), "5"], env=tenv, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    text = log.read_text()
    assert text.splitlines()[-1].startswith("TRAIN-dicebasers-RESUME-DONE rc=0"), text[-3000:]
    assert "RESUME from checkpoint 000003" in text and "TRAIN-dicebasers-DONE rc=0" in text, "one log, the resume appended"
    assert (run / "checkpoints" / "000005").is_dir() and os.readlink(run / "checkpoints" / "last") == "000005"
    state = json.loads((run / "checkpoints" / "000005" / "training_state" / "training_step.json").read_text())
    assert state["step"] == 5
    again = subprocess.run([BASH, str(TRAIN), "base", "rs", str(tmp_path / "ds"), "3", "2", *extra], env=tenv, capture_output=True, text=True)
    assert again.returncode == 2 and "exists" in again.stderr and (run / "checkpoints" / "000005").is_dir()
