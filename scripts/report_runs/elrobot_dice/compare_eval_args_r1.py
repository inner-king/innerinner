#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Dry-run check before an evaluation (teammate, 12-10; VEG_EVAL_RULE r2 / teammate's review): the evaluation wrapper's RUNNER_ARGS_SAMPLE (from its --dry-run output)
against a demonstration chunk's setup.json args, flag by flag. Every flag in FLAGS must be in the sample and equal to the demos' value (the evaluation-only flags
-- mode, policy port, seeds, episode-s, joint-state-meta, dice-eval, action-mode -- are not compared). Exit 1 on any difference.
usage: compare_eval_args_r1.py <dry-run output file> <demo chunk setup.json>"""
import json, shlex, sys
FLAGS = ["--knife", "--knife-material", "--robot-material", "--wrist-mount-json", "--wrist-focal-mm", "--wrist-render-16-9-resize", "--dice", "--food-height",
         "--food-footprint-mm", "--material", "--robot-base-json", "--robot-base-rule", "--tofu-yaw-file", "--tofu-yaw-rule", "--top-camera", "--top-size", "--cameras",
         "--floor-plane-visible", "--skybox", "--scene", "--photo", "--background", "--visual-background-root", "--dx", "--robot-standoff", "--robot-side",
         "--fit-support", "--approach-ang-speed", "--dice-descend", "--food-on-board", "--level-board", "--clear"]
line = next(l for l in open(sys.argv[1]) if "RUNNER_ARGS_SAMPLE:" in l).split("RUNNER_ARGS_SAMPLE:", 1)[1]
tok = shlex.split(line); args = json.load(open(sys.argv[2]))["args"]
def val(flag):
    if flag not in tok:
        return None
    i = tok.index(flag); out = []
    for t in tok[i + 1:]:
        if t.startswith("--"):
            break
        out.append(t)
    return out
bad = []
for f in FLAGS:
    k = f[2:].replace("-", "_"); demo = args.get(k); got = val(f)
    if demo in (None, False) and got is None:
        continue  # not used by the demos and not given to the evaluation
    if got is None:
        bad.append(f"{f}: missing in the evaluation (demos: {demo!r})"); continue
    if isinstance(demo, bool):
        ok = demo is True and got == []
    elif isinstance(demo, list):
        try:
            ok = [float(x) for x in got] == [float(x) for x in demo]
        except (TypeError, ValueError):
            ok = got == [str(x) for x in demo]
    elif demo == [] or (f == "--clear" and demo == []):
        ok = got == []
    else:
        try:
            ok = len(got) == 1 and float(got[0]) == float(demo)
        except (TypeError, ValueError):
            ok = len(got) == 1 and got[0] == str(demo)
    if not ok:
        bad.append(f"{f}: evaluation {got!r} vs demos {demo!r}")
print("compared", len(FLAGS), "flags;", "ALL EQUAL" if not bad else "DIFFER:\n  " + "\n  ".join(bad)); sys.exit(1 if bad else 0)
