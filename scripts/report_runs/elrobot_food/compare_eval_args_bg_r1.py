#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""compare_eval_args_r2.py (6bee9f2e, unchanged) for an evaluation on a background the demonstrations did not use (FOOD_UNSEEN_BG_r1_ko.md 3a4a41c6,
teammate 12-11): the food rows' demonstrations are kitchen_mesh only, so the evaluation's record is compared with a kitchen_mesh demonstration and
exactly two keys must differ, with exactly these values:
  background            evaluation <BG>                      demos 'kitchen_mesh'
  background_placement  evaluation <the row's placement>     demos None, or not recorded
Any other difference, a missing one of the two, or another value is a failure (exit 1). r2's own output is printed in full first.
usage: compare_eval_args_bg_r1.py <dry-run output> <demo chunk setup.json> <worktree> <background> <placement json>
"""
import os
import re
import subprocess
import sys

R2 = "<LOGS>/one_arm_elrobot/dice_runner/compare_eval_args_r2.py"

dry, demo, wt, bg, place = sys.argv[1:6]
p = subprocess.run([sys.executable, "-I", R2, dry, demo, wt], capture_output=True, text=True, cwd="/tmp",
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"})
out = p.stdout
print(out, end="")
if p.returncode not in (0, 1) or "compared " not in out:
    print(p.stderr[-2000:], file=sys.stderr)
    sys.exit(f"compare r2 did not run (rc {p.returncode})")
lines = [l.strip() for l in out.splitlines()[out.splitlines().index(next(l for l in out.splitlines() if l.startswith("compared "))) + 1:] if l.strip()]
want = {
    "background": {f"background: evaluation {bg!r} vs demos 'kitchen_mesh'"},
    "background_placement": {f"background_placement: evaluation {place!r} vs demos None",
                             f"background_placement: not in the demonstrations' record (evaluation: {place!r})"},
}
seen, bad = set(), []
for l in lines:
    k = re.match(r"([A-Za-z0-9_]+):", l)
    k = k.group(1) if k else None
    if k in want and l in want[k] and k not in seen:
        seen.add(k)
    else:
        bad.append(l)
missing = sorted(set(want) - seen)
if bad or missing:
    print("BG COMPARE FAILED:" + "".join(f"\n  unexpected: {l}" for l in bad) + "".join(f"\n  missing expected difference: {k}" for k in missing))
    sys.exit(1)
print(f"BG COMPARE OK: only background ({bg}) and background_placement ({place}) differ from the kitchen_mesh demonstration")
