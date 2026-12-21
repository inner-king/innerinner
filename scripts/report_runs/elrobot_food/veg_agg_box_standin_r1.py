#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Aggregate of the cucumber-material BOX STAND-IN demonstrations (teammate, 12-10): pulls each server's veg_pilot_r1/runs (read-only rsync) into
<DATA>/simfoundry_train_20261210/veg_box_standin_runs/<server>/, runs the standard selection (dice_select, background index 0, board gap -1.0, knife v5b_visual)
over every run folder with episodes (pv1b, pv2 and the demo chunks; the plan-only pv0g folders have none), prints counts, the cut seed and the open seeds.
usage: veg_agg_box_standin_r1.py [--no-pull]"""
import argparse, json, subprocess, sys, time
from pathlib import Path
SERVERS = {"<server>": "<ip>", "<server>": "<ip>", "<server>": "<ip>", "<server>": "<ip>"}
SRC = "<LOGS>/onearm_dice_policy/veg_pilot_r1/runs/"
DST = Path("<DATA>/simfoundry_train_20261210/veg_box_standin_runs")
OUT = Path("<LOGS>/onearm_dice_policy/veg_pilot_r1/agg_box_standin")
WT = "<REPO>"; PY = "<CONDA>/envs/simfoundry/bin/python"
ap = argparse.ArgumentParser(); ap.add_argument("--no-pull", action="store_true"); a = ap.parse_args()
if not a.no_pull:
    for name, ip in SERVERS.items():
        (DST / name).mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["rsync", "-a", "--no-motd", "-e", "ssh -o BatchMode=yes -o ConnectTimeout=15", f"<user>@{ip}:{SRC}", str(DST / name) + "/"], capture_output=True, text=True)
        print("pull", name, "rc", r.returncode, (r.stderr or "").strip()[:100])
runs = sorted({p.parent for p in DST.glob("*/*/ep_*.json") if (p.parent / "setup.json").is_file()}, key=lambda p: p.name)
stamp = time.strftime("%Y%m%d_%H%M%S"); out = OUT / stamp; out.mkdir(parents=True, exist_ok=True)
cp = subprocess.run([PY, "-I", f"{WT}/scripts/cutting/policy/dice_select.py", "--board-gap-mm", "-1.0", "--knife", "v5b_visual", "--background-index", "0", str(out)] + [str(r) for r in runs],
                    capture_output=True, text=True, env={"PYTHONPATH": WT, "CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"})
(out / "dice_select.stdout").write_text(cp.stdout + "\n--- stderr\n" + cp.stderr)
sel = sorted(out.glob("selection_*.json"))
if not sel:
    sys.exit(f"dice_select failed rc {cp.returncode}: {(cp.stderr or cp.stdout)[-300:]}")
d = json.loads(sel[-1].read_text())
acc = [r["seed"] for r in d["rows"] if r["state"] == "accepted"]
print(json.dumps({"stamp": stamp, "runs": len(runs), "status": d["status"], "counts": d["counts"], "accepted": len(acc), "cut_seed": acc[-1] if acc else None,
                  "rejected": [(r["seed"], r["reason"]) for r in d["rows"] if r["state"] == "rejected"],
                  "open_before_cut": [r["seed"] for r in d["rows"] if r["state"] in ("pending", "missing")], "selection": str(sel[-1])}, indent=1))
