#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Merge the per-vegetable training datasets into the one dataset of the all-vegetable policies (allveg/PLAN_policy_r1_ko.md §2, 2cdfe3fe; teammate).
r3 (12-19 01:3x) [사후]: r2 (fb0725e0) plus the vegetable NAME in the task text read from teammate's rows file, not the key: a fixed row is keyed
"<veg>_gap2" (allveg_rows_r2.py, PLAN_demo_r1 §4) and carries "fix_of": "<veg>", so the text is template.format(key=rows[key].get("fix_of") or key)
("cut the carrot on the board ...", never "carrot_gap2"). The spec names the rows file ("rows_json"); every key must be one of its rows, and the
task names must be distinct (a vegetable and its own fix in one merge are refused). allveg_sources.json records rows_json, its md5 and task_name.
eval_allveg_r3.sh builds SmolVLA's --task with the same rule from the same rows file.
r3 [사후] also: meta/elrobot_joint_state.json is no longer compared byte for byte. Its measured fields differ between vegetables though the layout is
the same (cucumber finger_ptp_m 3.3e-6 / 3.1e-6 m, zucchini 7.5e-6 / 8.5e-6 m; "episodes" is each input's count), so r2 would refuse every real
merge. Every field except finger_ptp_m and episodes must be equal (schema, keep_fingers, state_columns, names, ptp_limit_m, action, variant,
skip_ticks: what elrobot_joint_policy.load_meta and the runner read are schema, keep_fingers and state_columns). The merged file is the first input's
with finger_ptp_m = the per-finger maximum over the inputs (each still under ptp_limit_m, else keep_fingers would differ and the features with it),
episodes = the merged total, and "allveg_inputs" = each vegetable's finger_ptp_m and episodes.

Input is a spec json: {"variant": "orig" | "dp224", "task_template": "cut the {key} on the board into 3 pieces", "rows_json": "<allveg_rows_*.json>",
                        "vegetables": [{"key": "cucumber", "root": "<folder holding dice_base>", "selection": "<selection json>", "e_json": "<E_<key>.json>"}, ...]}
in the plan's order.
r2 (12-18 22:3x): r1 (b05539b3) plus os._exit(0) right after MERGE-OK, so the exit code is the merge's: pandas.read_parquet left pyarrow to abort
("terminate called without an active exception", rc 134) in 3 of 30 plain interpreter exits of a tasks.parquet read on this env, 0 of 60 with os._exit. Each root is one dice_to_lerobot.py conversion (the diffusion copy: dp224_convert_r1.py) of that vegetable's TRAIN rows.

Checks before merging (any failure stops, nothing is written to --out):
  - no meta/smoke.json and no meta/holdout.json in any input;
  - the selection's status is "final" (provisional is refused unless --allow-provisional, which only a dry run uses), and the seeds of its
    role=="train" accepted rows equal the seeds of the dataset's meta/episode_sources.json (all role "train"), and total_episodes equals their number;
  - every input has exactly one task, the same fps, robot_type and feature dict (names, dtypes, shapes), and byte-identical meta/elrobot_joint_state.json
    (the evaluation reads the joint layout from it);
  - r2 (teammate): meta/end_pad.json exists with source "--e-file", and its e_file sha256 and E_s equal the spec's e_json (the vegetable's E file),
    so a copy converted without --e-file (no end pad) or with another vegetable's E cannot slip in.
The merge itself: each input is staged (meta copied, data and videos hard-linked, the input untouched), its one task text is replaced by the template
with the vegetable's key (the converter writes the tofu sentence, dice_to_lerobot.py:61; SmolVLA reads this text), then LeRobot 0.6.1
aggregate_datasets writes <out>/dice_base (statistics are pooled by aggregate_stats). Then elrobot_joint_state.json is copied in, and
meta/allveg_sources.json records per vegetable: input root, info.json sha256, selection path and md5, end_pad.json, task text, merged episode range.
After merging: the merged dataset is opened with LeRobotDataset, and the first frame of each vegetable's first and last episode must carry that
vegetable's task text; per-vegetable episode counts must add up.
usage: merge_allveg_r3.py --spec spec.json --out <new folder> [--allow-provisional]"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def fail(msg):
    sys.exit(f"MERGE-REFUSED: {msg}")


def feature_sig(info):
    return {k: (v.get("dtype"), tuple(v.get("shape") or ())) for k, v in info["features"].items()}


def check_input(v, allow_provisional):
    ds = Path(v["root"]) / "dice_base"
    meta = ds / "meta"
    for bad in ("smoke.json", "holdout.json"):
        if (meta / bad).exists():
            fail(f"{v['key']}: {meta / bad} exists")
    info = json.loads((meta / "info.json").read_text())
    sel = json.loads(Path(v["selection"]).read_text())
    if sel.get("status") != "final" and not allow_provisional:
        fail(f"{v['key']}: selection status {sel.get('status')!r}, not final")
    train_seeds = sorted(r["seed"] for r in sel["rows"] if r.get("role") == "train" and r.get("state") == "accepted")
    src = json.loads((meta / "episode_sources.json").read_text())
    roles = {e.get("role") for e in src.values()}
    ds_seeds = sorted(e["seed"] for e in src.values())
    if roles != {"train"}:
        fail(f"{v['key']}: episode_sources roles {roles}, expected only train")
    if ds_seeds != train_seeds:
        fail(f"{v['key']}: dataset seeds {ds_seeds} != selection train seeds {train_seeds}")
    if info["total_episodes"] != len(train_seeds):
        fail(f"{v['key']}: total_episodes {info['total_episodes']} != {len(train_seeds)} train rows")
    if not v.get("e_json"):
        fail(f"{v['key']}: the spec names no e_json")
    if not (meta / "end_pad.json").is_file():
        fail(f"{v['key']}: no meta/end_pad.json")
    ep = json.loads((meta / "end_pad.json").read_text())
    e_doc = json.loads(Path(v["e_json"]).read_text())
    if ep.get("source") != "--e-file" or (ep.get("e_file") or {}).get("sha256") != sha256(v["e_json"]) or ep.get("E_s") != e_doc.get("E_s"):
        fail(f"{v['key']}: end_pad.json (source {ep.get('source')!r}, e_file sha256 {(ep.get('e_file') or {}).get('sha256')}, E_s {ep.get('E_s')}) "
             f"does not match {v['e_json']} (sha256 {sha256(v['e_json'])}, E_s {e_doc.get('E_s')})")
    tasks = pd.read_parquet(meta / "tasks.parquet")
    if len(tasks) != 1:
        fail(f"{v['key']}: {len(tasks)} tasks, expected exactly one")
    return ds, info, sel


def stage(ds, dst, new_task):
    """meta copied, data and videos hard-linked; the one task text replaced in tasks.parquet and in the episodes' metadata."""
    dst.mkdir(parents=True)
    shutil.copytree(ds / "meta", dst / "meta")
    for sub in ("data", "videos"):
        if (ds / sub).exists():  # hard links when the input is on the same disk, else a plain copy (the input is never written either way)
            if subprocess.run(["cp", "-al", str(ds / sub), str(dst / sub)], capture_output=True).returncode != 0:
                shutil.rmtree(dst / sub, ignore_errors=True)
                subprocess.run(["cp", "-a", str(ds / sub), str(dst / sub)], check=True)
    t = pd.read_parquet(dst / "meta" / "tasks.parquet")
    old = t.index[0]
    t.index = pd.Index([new_task], name=t.index.name)
    t.to_parquet(dst / "meta" / "tasks.parquet")
    for f in sorted((dst / "meta" / "episodes").rglob("*.parquet")):
        e = pd.read_parquet(f)
        if not all(list(x) == [old] for x in e["tasks"]):
            fail(f"{f}: an episode's tasks is not [{old!r}]")
        e["tasks"] = [[new_task] for _ in range(len(e))]
        e.to_parquet(f)
    return old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-provisional", action="store_true", help="dry runs only: accept provisional selections")
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    out = Path(a.out)
    if out.exists():
        fail(f"{out} exists (a merge is written once)")
    vegs = spec["vegetables"]
    keys = [v["key"] for v in vegs]
    if len(set(keys)) != len(keys) or not all(k.isidentifier() for k in keys):
        fail(f"keys must be distinct plain names: {keys}")
    rows = json.loads(Path(spec["rows_json"]).read_text())["rows"]
    if any(k not in rows for k in keys):
        fail(f"keys not in {spec['rows_json']}: {[k for k in keys if k not in rows]}")
    names = {k: rows[k].get("fix_of") or k for k in keys}  # r3: the vegetable's name in the task text
    if len(set(names.values())) != len(keys):
        fail(f"task names are not distinct: {names}")
    checked = [check_input(v, a.allow_provisional) for v in vegs]
    sig0, info0 = feature_sig(checked[0][1]), checked[0][1]
    MEASURED = ("finger_ptp_m", "episodes")  # r3: measured per input; everything else is the layout and must be equal
    joints = [json.loads((ds / "meta" / "elrobot_joint_state.json").read_text()) for ds, _, _ in checked]
    layout = lambda j: {k: x for k, x in j.items() if k not in MEASURED}
    for v, (ds, info, _) in zip(vegs, checked):
        if feature_sig(info) != sig0 or info["fps"] != info0["fps"] or info.get("robot_type") != info0.get("robot_type"):
            fail(f"{v['key']}: features/fps/robot_type differ from {vegs[0]['key']}")
    for v, j in zip(vegs, joints):
        if layout(j) != layout(joints[0]):
            fail(f"{v['key']}: elrobot_joint_state.json layout differs from {vegs[0]['key']}: "
                 f"{sorted(k for k in layout(j).keys() | layout(joints[0]).keys() if j.get(k) != joints[0].get(k))}")
    joint_merged = dict(joints[0], finger_ptp_m=[max(x) for x in zip(*(j["finger_ptp_m"] for j in joints))],
                        episodes=sum(j["episodes"] for j in joints),
                        allveg_inputs={v["key"]: {"finger_ptp_m": j["finger_ptp_m"], "episodes": j["episodes"]} for v, j in zip(vegs, joints)})
    if any(x >= joint_merged["ptp_limit_m"] for x in joint_merged["finger_ptp_m"]):
        fail(f"merged finger_ptp_m {joint_merged['finger_ptp_m']} not under ptp_limit_m {joint_merged['ptp_limit_m']}")
    joint0 = (json.dumps(joint_merged, indent=1) + "\n").encode()

    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out.mkdir(parents=True)
    tmp = Path(tempfile.mkdtemp(prefix="stage_", dir=out))
    roots, sources, start = [], {}, 0
    for v, (ds, info, sel) in zip(vegs, checked):
        task = spec["task_template"].format(key=names[v["key"]])
        st = tmp / v["key"] / "dice_base"
        old = stage(ds, st, task)
        roots.append(st)
        n = info["total_episodes"]
        sources[v["key"]] = {"root": str(Path(v["root"]).resolve()), "info_json_sha256": sha256(ds / "meta" / "info.json"),
                             "selection": str(Path(v["selection"]).resolve()), "selection_md5": md5(v["selection"]),
                             "selection_status": sel.get("status"), "task_name": names[v["key"]], "task": task, "replaced_task": old,
                             "episodes": [start, start + n - 1], "end_pad": json.loads((ds / "meta" / "end_pad.json").read_text())
                             if (ds / "meta" / "end_pad.json").exists() else None}
        start += n
    dst = out / "dice_base"
    aggregate_datasets(repo_ids=[f"local/allveg_{k}" for k in keys], aggr_repo_id="local/dice_base", roots=roots, aggr_root=dst)
    (dst / "meta" / "elrobot_joint_state.json").write_bytes(joint0)
    (dst / "meta" / "allveg_sources.json").write_text(json.dumps(
        {"variant": spec.get("variant"), "task_template": spec["task_template"], "order": keys, "vegetables": sources,
         "rows_json": str(Path(spec["rows_json"]).resolve()), "rows_json_md5": md5(spec["rows_json"]),
         "spec": str(Path(a.spec).resolve()), "spec_md5": md5(a.spec), "stats": "LeRobot 0.6.1 aggregate_stats over the inputs"}, indent=1))
    shutil.rmtree(tmp)

    info = json.loads((dst / "meta" / "info.json").read_text())
    if info["total_episodes"] != start:
        fail(f"merged total_episodes {info['total_episodes']} != {start}")
    d = LeRobotDataset("local/dice_base", root=dst)
    ep = pd.concat([pd.read_parquet(f) for f in sorted((dst / "meta" / "episodes").rglob("*.parquet"))]).sort_values("episode_index")
    report = {}
    for k, s in sources.items():
        lo, hi = s["episodes"]
        got = {tuple(x) for x in ep[(ep.episode_index >= lo) & (ep.episode_index <= hi)]["tasks"]}
        if got != {(s["task"],)}:
            fail(f"{k}: merged episodes {lo}-{hi} carry tasks {got}")
        for e_i in (lo, hi):
            frm = int(ep[ep.episode_index == e_i]["dataset_from_index"].iloc[0])
            item = d[frm]
            if item["task"] != s["task"] or int(item["episode_index"]) != e_i:
                fail(f"{k}: frame {frm} task {item['task']!r} episode {int(item['episode_index'])}")
        report[k] = {"episodes": hi - lo + 1, "task": s["task"]}
    print("MERGE-OK " + json.dumps({"out": str(dst), "total_episodes": info["total_episodes"], "total_frames": info["total_frames"],
                                    "info_json_sha256": sha256(dst / "meta" / "info.json"),
                                    "joint_state_meta_sha256": sha256(dst / "meta" / "elrobot_joint_state.json"), "per_vegetable": report}))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # r2 (kept in r3): skip interpreter teardown (pyarrow abort); a failure inside main() still exits non-zero through SystemExit / the traceback
