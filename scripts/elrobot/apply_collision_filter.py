# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Writes the ElRobot's self-collision filters (self_collision_filter.yaml) into the converted USD (coder 2, 2026-11-12).

Each filtered pair goes into both links as UsdPhysics filtered pairs (physics:filteredPairs), so PhysX does not generate
contacts between them. The rule and the measured depths are in the YAML. Checks before anything is written: every link
exists and is a rigid body, and the filters add up to the expected set of targets on each link. The original file is copied
to --backup first. After the write the file is reopened and read back.

Usage:
  python -I -B apply_collision_filter.py --usd <elrobot.usda> --config self_collision_filter.yaml \\
      --backup <copy.usda> --summary <json> [--dry-run]
"""

import argparse
import collections
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import yaml
from pxr import Sdf, Usd, UsdPhysics


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def expected_targets(filters):
    expected = collections.defaultdict(set)
    for f in filters:
        expected[f["a"]].add(f["b"])
        expected[f["b"]].add(f["a"])
    return expected


def apply(usd_path, config_path, backup_path, dry_run=False):
    usd_path, backup_path = Path(usd_path), Path(backup_path)
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    filters = config["filters"]
    expected = expected_targets(filters)
    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    if not root.IsValid():
        raise SystemExit(f"{usd_path} has no default prim")
    summary = {
        "time": time.strftime("%F %T"),
        "usd": str(usd_path),
        "config": str(config_path),
        "dry_run": dry_run,
        "sha256_before": sha256_of(usd_path),
        "pairs": len(filters),
        "links": {},
        "pxr": ".".join(str(v) for v in Usd.GetVersion()),
    }
    problems = []
    for link, others in sorted(expected.items()):
        prim = stage.GetPrimAtPath(root.GetPath().AppendChild(link))
        if not prim.IsValid():
            problems.append(f"{link}: no such link under {root.GetPath()}")
            continue
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            problems.append(f"{link}: not a rigid body")
            continue
        api = UsdPhysics.FilteredPairsAPI.Apply(prim)
        rel = api.CreateFilteredPairsRel()
        for other in sorted(others):
            rel.AddTarget(root.GetPath().AppendChild(other))
        targets = sorted(t.name for t in rel.GetTargets())
        summary["links"][link] = targets
        if targets != sorted(others):
            problems.append(f"{link}: targets {targets}, expected {sorted(others)}")
    summary["checks_passed"] = not problems
    summary["problems"] = problems
    if problems or dry_run:
        summary["written"] = False
        return summary

    if backup_path.exists():
        raise SystemExit(f"backup {backup_path} exists: refusing to overwrite it")
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(usd_path, backup_path)
    summary["backup"] = str(backup_path)
    summary["backup_sha256"] = sha256_of(backup_path)
    stage.GetRootLayer().Save()
    summary["sha256_after"] = sha256_of(usd_path)
    reopened = Usd.Stage.Open(str(usd_path))
    readback = {}
    for link, others in expected.items():
        prim = reopened.GetPrimAtPath(root.GetPath().AppendChild(link))
        readback[link] = sorted(t.name for t in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets())
    summary["reopened_targets_match"] = all(readback[l] == sorted(o) for l, o in expected.items())
    summary["written"] = True
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write the ElRobot's self-collision filters into its USD.")
    ap.add_argument("--usd", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--backup", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    summary = apply(args.usd, args.config, args.backup, dry_run=args.dry_run)
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    for p in summary["problems"]:
        print("PROBLEM:", p, flush=True)
    print(f"pairs {summary['pairs']}, links {len(summary['links'])}: checks_passed={summary['checks_passed']} "
          f"written={summary['written']} dry_run={summary['dry_run']}", flush=True)
    return 0 if summary["checks_passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
