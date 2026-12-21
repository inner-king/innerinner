#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Interim / final aggregate of the realwrist demonstrations (teammate, 2026-12-10; teammate's pre-registration: per server acceptance rate and
reasons, per background accepted count, wall median per server, every 30 min). CPU only.
  1. pulls each lab server's chunk folders (rsync, read-only on the server) into <DATA>/simfoundry_train_20261210/demos/<demo folder of the background> (chunk names are unique per server),
     logs into agg/server_logs/<server>/<bg>/;
  2. runs the standard selection (dice_select: per background, in seed order, the first 75 accepted train + the next 3 holdout; board gap -1.0, knife v5b_visual)
     over all chunk folders into agg/<stamp>/<bg>/;
  3. prints and writes agg/<stamp>/AGG.json: per background counts, per server episodes / accepted / rate / reasons / wall median per episode.
usage: agg_realwrist_r1.py [--no-pull] [--servers <server>=<ip> <server>=<ip>]"""
import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

D0 = Path("<LOGS>/one_arm_elrobot/dice_runner")
DEMOS = D0 / "demos"  # <server>'s own chunks (on /)
MERGED = Path("<DATA>/simfoundry_train_20261210/demos")  # the other servers' chunks are pulled here, on /data (teammate 11:0x: not through /)
PLAN = json.loads((D0 / "realwrist_chunk_plan_r1.json").read_text())["plan"]
PY = "<CONDA>/envs/simfoundry/bin/python"
WT = "<REPO>"
BGS = {"kitchen_mesh": 0, "kitchen_p1": 1}
S7 = "9bcf90f"


def demo_dir(bg):
    return f"demo_{S7}_{bg}_v5b_visual_mat_realwrist_r1"


def chunk_server():
    out = {}
    for srv, per_bg in PLAN.items():
        for bg, v in per_bg.items():
            for start, _count in v["chunks"]:
                out[(bg, int(start))] = srv
    return out


def pull(servers):
    for name, ip in servers.items():
        for bg in BGS:
            src = f"<user>@{ip}:{DEMOS}/{demo_dir(bg)}/"
            logs = D0 / "agg" / "server_logs" / name / bg
            logs.mkdir(parents=True, exist_ok=True)
            (MERGED / demo_dir(bg)).mkdir(parents=True, exist_ok=True)
            r = subprocess.run(["rsync", "-a", "--no-motd", "-e", "ssh -o BatchMode=yes", "--exclude=demo.log", "--exclude=pids.log", "--exclude=host_*", src, str(MERGED / demo_dir(bg)) + "/"],
                               capture_output=True, text=True)
            r2 = subprocess.run(["rsync", "-a", "--no-motd", "-e", "ssh -o BatchMode=yes", "--include=demo.log", "--include=pids.log", "--include=host_*", "--exclude=*", src, str(logs) + "/"],
                                capture_output=True, text=True)
            print(f"pull {name} {bg}: rc {r.returncode}/{r2.returncode} {(r.stderr or '').strip()[:120]}")


def chunk_walls(log_path):
    """minutes per episode of each finished chunk of one demo.log: {chunk: (seconds_per_episode, count)}"""
    out, begin = {}, {}
    if not Path(log_path).is_file():
        return out
    for line in Path(log_path).read_text(errors="replace").splitlines():
        m = re.match(r"\[(\d{4}-\d\d-\d\d_\d\d:\d\d:\d\d)\] (?:host=\S+ )?chunk=(\S+) start=(\d+) count=(\d+) begin", line)
        if m:
            begin[m.group(2)] = (time.mktime(time.strptime(m.group(1), "%Y-%m-%d_%H:%M:%S")), int(m.group(4)))
        m = re.match(r"\[(\d{4}-\d\d-\d\d_\d\d:\d\d:\d\d)\] (?:host=\S+ )?chunk=(\S+) kind=gpu pid=\d+ exit=0", line)
        if m and m.group(2) in begin:
            t0, n = begin[m.group(2)]
            out[m.group(2)] = ((time.mktime(time.strptime(m.group(1), "%Y-%m-%d_%H:%M:%S")) - t0) / n, n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pull", action="store_true")
    ap.add_argument("--servers", nargs="*", default=["<server>=<ip>", "<server>=<ip>"])
    a = ap.parse_args()
    servers = dict(s.split("=") for s in a.servers)
    if not a.no_pull:
        pull(servers)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    cs = chunk_server()
    res = {"stamp": stamp, "backgrounds": {}}
    for bg, idx in BGS.items():
        root = DEMOS / demo_dir(bg)
        runs = sorted((p for base in (DEMOS, MERGED) for p in (base / demo_dir(bg)).glob("chunk_*") if p.is_dir() and (p / "setup.json").is_file()), key=lambda p: p.name)  # a chunk that has just started has no setup.json yet
        out = D0 / "agg" / stamp / bg
        out.mkdir(parents=True, exist_ok=True)
        if not any(r.glob("ep_*.json") for r in runs):
            res["backgrounds"][bg] = {"episodes": 0}
            continue
        env = {"PYTHONPATH": WT, "CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"}
        cp = subprocess.run([PY, "-I", f"{WT}/scripts/cutting/policy/dice_select.py", "--board-gap-mm", "-1.0", "--knife", "v5b_visual", "--background-index", str(idx), str(out)] + [str(r) for r in runs],
                            capture_output=True, text=True, env=env)
        sel = sorted(out.glob("selection_*.json"))
        (out / "dice_select.stdout").write_text(cp.stdout + "\n--- stderr\n" + cp.stderr)
        if not sel:
            res["backgrounds"][bg] = {"error": (cp.stderr or cp.stdout)[-400:], "rc": cp.returncode}
            print(bg, "dice_select failed rc", cp.returncode, (cp.stderr or cp.stdout)[-300:])
            continue
        d = json.loads(sel[-1].read_text())
        per = {}
        for r in d["rows"]:
            m = re.search(r"chunk_(\d+)", r["episode_json"] or "")
            srv = cs.get((bg, int(m.group(1))), "?") if m else "?"
            p = per.setdefault(srv, {"episodes": 0, "accepted": 0, "reasons": {}})
            if r["state"] in ("accepted", "rejected"):
                p["episodes"] += 1
                if r["state"] == "accepted":
                    p["accepted"] += 1
                else:
                    p["reasons"][r["reason"]] = p["reasons"].get(r["reason"], 0) + 1
        walls = {}
        for srv in PLAN:
            lp = (root / "demo.log") if srv == "<server>" else (D0 / "agg" / "server_logs" / srv / bg / "demo.log")
            vals = [s for s, _n in chunk_walls(lp).values()]
            walls[srv] = {"chunks_done": len(vals), "median_s_per_episode": round(statistics.median(vals), 1) if vals else None}
        for srv, p in per.items():
            p["rate"] = round(p["accepted"] / p["episodes"], 3) if p["episodes"] else None
        res["backgrounds"][bg] = {"counts": d["counts"], "train": d["train_count"], "holdout": d["holdout_count"], "status": d["status"], "per_server": per, "wall": walls,
                                  "selection": str(sel[-1])}
    (D0 / "agg" / stamp / "AGG.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
