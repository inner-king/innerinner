#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Dry-run check before a FOOD MATRIX evaluation (teammate, 12-10): compare_eval_args_r1.py (e86aa594) with the flag list taken from the row's argument file
instead of a fixed list, so every flag the demonstrations ran with (--food-shape, --no-photo-fit, --material, the scene, ...) is compared. Every flag of the
argument file other than the two demonstration-only items (--mode, --dice-board-gap-mm) must be in the evaluation's RUNNER_ARGS_SAMPLE with the value that the
demonstration chunk's setup.json records. Exit 1 on any difference.
usage: compare_eval_args_food_r1.py <dry-run output file> <demo chunk setup.json> <row argument file>"""
import json, shlex, sys
line = next(l for l in open(sys.argv[1]) if "RUNNER_ARGS_SAMPLE:" in l).split("RUNNER_ARGS_SAMPLE:", 1)[1]
tok = shlex.split(line); args = json.load(open(sys.argv[2]))["args"]
FLAGS = [t for t in (l.strip() for l in open(sys.argv[3])) if t.startswith("--") and t not in ("--mode", "--dice-board-gap-mm")]
if len(FLAGS) != len(set(FLAGS)):
    sys.exit("the argument file repeats a flag")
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
    k = f[2:].replace("-", "_")
    if k == "no_photo_fit":
        k = "no_photo_fit" if "no_photo_fit" in args else "photo_fit"
    if k not in args:
        bad.append(f"{f}: setup.json args has no {k}"); continue
    demo = args[k]; got = val(f)
    if k == "photo_fit":  # recorded as photo_fit False when --no-photo-fit was given
        ok = demo is False and got == []
    elif got is None:
        bad.append(f"{f}: missing in the evaluation (demos: {demo!r})"); continue
    elif isinstance(demo, bool):
        ok = demo is True and got == []
    elif isinstance(demo, list):
        try:
            ok = [float(x) for x in got] == [float(x) for x in demo]
        except (TypeError, ValueError):
            ok = got == [str(x) for x in demo]
    else:
        try:
            ok = len(got) == 1 and float(got[0]) == float(demo)
        except (TypeError, ValueError):
            ok = len(got) == 1 and got[0] == str(demo)
    if not ok:
        bad.append(f"{f}: evaluation {got!r} vs demos {demo!r}")
print("compared", len(FLAGS), "flags;", "ALL EQUAL" if not bad else "DIFFER:\n  " + "\n  ".join(bad)); sys.exit(1 if bad else 0)
