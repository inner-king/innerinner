#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent §2 recount of a merged all-vegetable dataset (teammate, 12-19; PLAN_policy_r1_ko.md §2; RUN_RECORD §1.14).

Reads the merged files directly (data parquet, episodes parquet, tasks parquet, info.json) and the selections, not merge_allveg_r3.py's
MERGE-OK line. Checks, per vegetable in allveg_sources.json:
  - its episode range holds as many episodes as the selection's role=="train" accepted rows, and every frame of those episodes carries
    the task "cut the <fix_of or key> on the board into 3 pieces" (read from the data parquet's task_index through tasks.parquet);
  - none of the selection's holdout seeds is among the merged input's episode_sources seeds;
then: total episodes and frames in info.json equal the data parquet's distinct episode_index count and row count; per-episode frame counts
from the data equal episodes parquet "length"; no meta/smoke.json or meta/holdout.json; the rows md5 recorded equals the rows file now.
Prints RECOUNT-OK or RECOUNT-FAIL lines; ends with os._exit after a flush (pyarrow exit abort on this env).
usage: recount_merged_r1.py <merged dice_base>"""
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
meta = root / "meta"
bad = []
src = json.loads((meta / "allveg_sources.json").read_text())
info = json.loads((meta / "info.json").read_text())
rows = json.loads(Path(src["rows_json"]).read_text())["rows"]
if hashlib.md5(Path(src["rows_json"]).read_bytes()).hexdigest() != src["rows_json_md5"]:
    bad.append("rows file md5 changed since the merge")
for f in ("smoke.json", "holdout.json"):
    if (meta / f).exists():
        bad.append(f"meta/{f} present")
data = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(root / "data" / "**" / "*.parquet"), recursive=True))])
tasks = pd.read_parquet(meta / "tasks.parquet")
task_of = {int(i): t for t, i in zip(tasks.index, tasks["task_index"])} if "task_index" in tasks else {}
eps = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(meta / "episodes" / "**" / "*.parquet"), recursive=True))])
n_ep = data["episode_index"].nunique()
if n_ep != info["total_episodes"] or len(data) != info["total_frames"]:
    bad.append(f"info {info['total_episodes']} / {info['total_frames']} vs data {n_ep} / {len(data)}")
per_len = data.groupby("episode_index").size()
for _, e in eps.iterrows():
    if int(per_len.get(int(e["episode_index"]), -1)) != int(e["length"]):
        bad.append(f"episode {int(e['episode_index'])}: data {per_len.get(int(e['episode_index']))} rows, episodes length {int(e['length'])}")
out = []
for key, v in src["vegetables"].items():
    sel = json.loads(Path(v["selection"]).read_text())
    train = sorted(r["seed"] for r in sel["rows"] if r.get("role") == "train" and r.get("state") == "accepted")
    hold = sorted(r["seed"] for r in sel["rows"] if r.get("role") == "holdout")
    lo, hi = v["episodes"]
    sub = data[(data["episode_index"] >= lo) & (data["episode_index"] <= hi)]
    want = f"cut the {rows[key].get('fix_of') or key} on the board into 3 pieces"
    got = sorted({task_of.get(int(i), f"?{i}") for i in sub["task_index"].unique()})
    srcs = json.loads((Path(v["root"]) / "dice_base" / "meta" / "episode_sources.json").read_text())
    seeds = sorted(e["seed"] for e in srcs.values())
    if sub["episode_index"].nunique() != len(train) or hi - lo + 1 != len(train):
        bad.append(f"{key}: {sub['episode_index'].nunique()} episodes in range {lo}-{hi}, selection train {len(train)}")
    if got != [want]:
        bad.append(f"{key}: tasks {got}, want [{want!r}]")
    if seeds != train:
        bad.append(f"{key}: input seeds {seeds} != selection train {train}")
    if set(hold) & set(seeds):
        bad.append(f"{key}: holdout seeds {sorted(set(hold) & set(seeds))} in the training input")
    out.append(f"{key}: episodes {lo}-{hi} ({len(train)}), frames {len(sub)}, task {got[0]!r}, holdout {hold} not in train")
print("\n".join(out))
print("RECOUNT-FAIL\n" + "\n".join(bad) if bad else f"RECOUNT-OK episodes {n_ep} frames {len(data)}")
sys.stdout.flush()
os._exit(1 if bad else 0)
