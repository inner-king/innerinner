#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Dry-run check before an evaluation, r2 (teammate, 12-10 21:2x): compare_eval_args_r1.py (e86aa594) compared the command line's text, so a flag the
evaluation leaves at the runner's default (tofu: --material, default firm_tofu, which the demonstrations' setup.json records) read as "missing". r2 compares
what the runner would RECORD: the dry-run's RUNNER_ARGS_SAMPLE is parsed by the runner itself (tests/onearm_generator_harness.run_to_environment at the given
worktree, stub simulator, CPU, stops at og.Environment) and turned into setup.json args by the runner's own setup_args(); that record is compared key by key
with the demonstration chunk's setup.json args. Only the evaluation's own keys are left out (mode, dice_eval, action_mode, joint_state_meta, episode_s,
policy_port, seeds, out) and the dice-mode-only dice_board_gap_mm (the runner refuses it outside --mode dice). Any other key that differs, or that one side has
and the other has not, is a difference. Exit 1 on any difference.
usage: compare_eval_args_r2.py <dry-run output file> <demo chunk setup.json> <worktree>   (run with CUDA_VISIBLE_DEVICES= ; ~5 s)"""
import json
import shlex
import sys
from pathlib import Path

dry, demo_p, wt = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]).resolve()
line = next(l for l in dry.read_text().splitlines() if "RUNNER_ARGS_SAMPLE:" in l).split("RUNNER_ARGS_SAMPLE:", 1)[1]
tok = ["12345" if t == "PORT" else t for t in shlex.split(line)]  # the sample's port placeholder
import tempfile  # noqa: E402
TMP = tempfile.mkdtemp(prefix="compare_eval_r2_")
tok += ["--out", TMP]  # the wrapper adds --out per chunk; a scratch folder here (nothing is written before og.Environment)
sys.path[:0] = [str(wt / "tests"), str(wt / "scripts" / "cutting"), str(wt)]
import onearm_stub_env as OS  # noqa: E402
from onearm_generator_harness import Stop, run_to_environment  # noqa: E402


def env(configs):
    raise Stop()


cap = run_to_environment(OS.GEN, tok, name="compare_eval_args_r2", environment=env)
norm = lambda v: json.loads(json.dumps(v, default=str))  # noqa: E731  (Path -> str, tuple -> list, as setup.json holds them)
got = norm(cap["setup_args"])
demo = json.loads(demo_p.read_text())["args"]
EVAL_ONLY = {"mode", "dice_eval", "action_mode", "joint_state_meta", "episode_s", "policy_port", "seeds", "out", "dice_board_gap_mm"}
bad = []
for k in sorted(set(got) | set(demo)):
    if k in EVAL_ONLY:
        continue
    if k not in got:
        bad.append(f"{k}: not in the evaluation's record (demos: {demo[k]!r})")
    elif k not in demo:
        bad.append(f"{k}: not in the demonstrations' record (evaluation: {got[k]!r})")
    elif got[k] != demo[k] and not (isinstance(got[k], (int, float)) and isinstance(demo[k], (int, float)) and float(got[k]) == float(demo[k])):
        bad.append(f"{k}: evaluation {got[k]!r} vs demos {demo[k]!r}")
n = len((set(got) | set(demo)) - EVAL_ONLY)
print(f"compared {n} recorded keys (runner {OS.GEN}); " + ("ALL EQUAL" if not bad else "DIFFER:\n  " + "\n  ".join(bad)))
sys.exit(1 if bad else 0)
