# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One command from the converted ElRobot asset to the final asset (coder 2, 2026-11-13).

The finish steps are CPU only and each writes in place, so running them again on a finished file would apply them twice.
This driver therefore starts from the unfinished converted USD (the run folder's copy made before the tool frame), copies
the whole asset folder to a new output folder, restores that unfinished USD into the copy, and runs the steps once, in
this order, each through its own CLI (so each keeps its own checks, backup and summary):

  1. clip_jaw_colliders.py      the jaw collision hulls clipped to the pad planes, with the band corners (flat pad face)
  2. apply_collision_filter.py  the self-collision filters (self_collision_filter.yaml)
  3. finish_asset.py            the tool frame (tool_frame) on Gripper_Base, from the elrobot_import.yaml gripper section

fix_collision_scale.py is not part of this chain: the premade convex collisions are written in metres by the conversion, so
the scale fix is not needed for these assets (the 1000x collider scale was a pre-premade problem, see the 11-12 notes).

Usage (CPU, the simfoundry-editor env; one command, dry run first):
  python -I -B finish_elrobot.py --run-dir <run folder with elrobot.before_tool_frame.usda> \
      --asset-dir <converted asset folder (has objects/)> --out-dir <new final folder> --config elrobot_import.yaml \
      --filters self_collision_filter.yaml [--dry-run]
The output folder must not exist yet. The summary is written to <out-dir>/../finish_<name>_summary.json.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_step(name, script, args, log):
    cmd = [PY, "-I", "-B", str(HERE / script)] + args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    log.append({"step": name, "script": script, "args": args, "rc": proc.returncode,
                "stdout_tail": proc.stdout.strip().splitlines()[-6:], "stderr_tail": proc.stderr.strip().splitlines()[-6:]})
    print(f"[{name}] rc={proc.returncode}", flush=True)
    for line in proc.stdout.strip().splitlines()[-6:]:
        print("   " + line, flush=True)
    if proc.returncode != 0:
        for line in proc.stderr.strip().splitlines()[-6:]:
            print("   ERR " + line, flush=True)
        raise SystemExit(f"step {name} failed (rc {proc.returncode}); nothing after it was run")


def main(argv=None):
    ap = argparse.ArgumentParser(description="One command: converted ElRobot asset -> final asset.")
    ap.add_argument("--run-dir", required=True, help="the run folder; must hold elrobot.before_tool_frame.usda")
    ap.add_argument("--asset-dir", required=True, help="the converted asset folder (copied, not edited)")
    ap.add_argument("--out-dir", required=True, help="the new final asset folder (must not exist)")
    ap.add_argument("--config", required=True, help="elrobot_import.yaml")
    ap.add_argument("--filters", required=True, help="self_collision_filter.yaml")
    ap.add_argument("--dry-run", action="store_true", help="run every check on the unfinished USD and write nothing")
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    raw = run_dir / "elrobot.before_tool_frame.usda"
    if not raw.exists():
        raise SystemExit(f"missing {raw}")
    out_dir = Path(args.out_dir)
    log = []
    t0 = time.strftime("%F %T")
    raw_sha = sha256_of(raw)
    rel_usd = Path("objects/robot/elrobot/usd/elrobot.usda")
    summaries = run_dir / "finish_steps"

    if args.dry_run:
        # the checks read the unfinished USD in place; nothing is copied or written
        work_usd = raw
    else:
        summaries.mkdir(parents=True, exist_ok=True)
        if out_dir.exists():
            raise SystemExit(f"{out_dir} exists; choose a new output folder")
        shutil.copytree(args.asset_dir, out_dir)
        shutil.copy2(raw, out_dir / rel_usd)
        work_usd = out_dir / rel_usd
        if sha256_of(work_usd) != raw_sha:
            raise SystemExit("the restored USD does not match the run's unfinished copy")

    common = ["--usd", str(work_usd)]
    dry = ["--dry-run"] if args.dry_run else []
    backups = run_dir / "finish_steps"
    run_step("clip_jaw_colliders", "clip_jaw_colliders.py",
             common + ["--backup", str(backups / "before_clip.usda"), "--report", str(summaries / "clip.json")] + dry, log)
    run_step("apply_collision_filter", "apply_collision_filter.py",
             common + ["--config", args.filters, "--backup", str(backups / "before_filters.usda"),
                       "--summary", str(summaries / "filters.json")] + dry, log)
    run_step("finish_asset", "finish_asset.py",
             common + ["--config", args.config, "--backup", str(backups / "before_tool_frame.usda"),
                       "--summary", str(summaries / "tool_frame.json")] + dry, log)

    final = {"time": t0, "dry_run": bool(args.dry_run), "raw_usd": str(raw), "raw_sha256": raw_sha,
             "asset_dir": args.asset_dir, "out_dir": str(out_dir), "steps": log}
    if not args.dry_run:
        final["final_usd"] = str(work_usd)
        final["final_sha256"] = sha256_of(work_usd)
    (run_dir / "finish_elrobot_summary.json").write_text(json.dumps(final, indent=1), encoding="utf-8")
    print("done:", "dry run, nothing written" if args.dry_run else str(work_usd), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
