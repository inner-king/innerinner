#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# r2 rows (teammate 12-19 01:4x, PLAN §4 fixes): the only change from the previous version is the rows file allveg_rows_r1.json -> allveg_rows_r2.json (r1 rows unchanged + "<veg>_gap2" rows).
# All-vegetable demonstrations: the pick of one vegetable (teammate, 2026-12-18; PLAN_demo_r1_ko.md 2d7b891e, DECISIONS_coord_r1_ko.md 8f22a89d).
# r1 review fixes (teammate, 12-18 22:xx, before any run): board gap and knife read from the row; E (longest picked + 5 s) in pick_<N>.json.
# r2 (12-18 22:xx, before any run): the pick is dice_select of teammate/allveg-quota de0c914 (436e58b + --quota-train/--quota-holdout) with
#   quota N-2 + 2, so the selection json itself is final at N with 2 holdout (the two largest accepted seeds) and dice_to_lerobot takes it;
#   E_<veg>.json = allveg_episode_s_r1.py over that selection (eval_episode_s.compute: the longest train + 5 s, VEG_EVAL_RULE r2 section 4), checked
#   against the selection's own max_episode_s; exit 7 when it is not. The prefix checks below stay as a second count.
# usage: allveg_select_r3.sh <veg> <N target, e.g. 25> <run dir>...      (CPU only, nice 19)
# 1. dice_select.py (demo_selection.judge: basic, held, no blow-up, safety, camera) over the run dirs, in the row's tree (436e58b), into
#    allveg_r1/selections/<veg>_<stamp>/, run from the allveg-quota tree with --quota-train N-2 --quota-holdout 2 (r2); every seed gets its own state.
# 2. The pick for N: the first N accepted seeds in seed order, from seed 0. "final at N" = every seed before the N-th accepted one is
#    accepted or rejected (none pending, missing, not run). Pilot = accepted among seeds 0-4 (threshold 3).
# 3. Every run dir with a picked episode: setup.json args equal the row's argument file (all the flags compared below), runner commit = the row's,
#    not dirty, ONE runner generator_sha256 over all; the row's base / yaw / args md5 still the pinned ones.
# Writes pick_<N>.txt (the N npz paths, seed order), pick_<N>.json and, when every check passes, E_<veg>.json; exit 0 only when final at N
# (the selection's own status final, quota N-2 + 2, its train + holdout = the prefix pick) and every check passes.
set -u
X=$(cd "$(dirname "$0")" && pwd); VEG=${1:?veg}; N=${2:?N}; shift 2; [ $# -gt 0 ] || { echo "no run dirs" >&2; exit 1; }
PY=${CONDA}/envs/simfoundry/bin/python
read -r A AM B BM Y YM WT C <<< "$($PY -I -c "import json,sys; r=json.load(open(sys.argv[1]))['rows'][sys.argv[2]]; print(r['args'], r['args_md5'], r['base'], r['base_md5'], r['yaw'], r['yaw_md5'], r['tree'], r['commit'])" $X/allveg_rows_r2.json "$VEG")" || exit 1
[ "$(env -u GIT_DIR git -C "$WT" rev-parse HEAD)" = "$C" ] && [ -z "$(env -u GIT_DIR git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "$WT not clean at $C" >&2; exit 4; }
GAP=$(grep -A1 -x -- --dice-board-gap-mm "$A" | tail -1); KNIFE=$(grep -A1 -x -- --knife "$A" | tail -1)  # from the row (teammate review: a fixed row may use -2.0)
[[ "$GAP" =~ ^-?[0-9.]+$ && -n "$KNIFE" ]] || { echo "board gap / knife not read from $A" >&2; exit 1; }
SELWT=${REPO}; SELC=de0c914
case "$(env -u GIT_DIR git -C "$SELWT" rev-parse --short=7 HEAD)" in $SELC) ;; *) echo "$SELWT is not at $SELC" >&2; exit 4 ;; esac
[ -z "$(env -u GIT_DIR git -c filter.lfs.process= -c filter.lfs.required=false -C "$SELWT" status --porcelain --untracked-files=no)" ] || { echo "$SELWT has modified files" >&2; exit 4; }
[ "$N" -ge 3 ] || { echo "N must be at least 3" >&2; exit 1; }
O=$X/selections/${VEG}_$(date +%Y%m%d_%H%M%S); mkdir -p "$O/sel"
(cd "$SELWT" && env -u GIT_DIR CUDA_VISIBLE_DEVICES= nice -n 19 $PY scripts/cutting/policy/dice_select.py --board-gap-mm "$GAP" --knife "$KNIFE" --background-index 0 --quota-train $((N - 2)) --quota-holdout 2 "$O/sel" "$@") > "$O/select.log" 2>&1
NF=$(ls "$O"/sel/selection_*.json 2>/dev/null | wc -l); [ "$NF" -eq 1 ] || { echo "$NF selection files (log $O/select.log): stop" >&2; tail -5 "$O/select.log" >&2; exit 6; }
SEL=$(ls "$O"/sel/selection_*.json)
$PY -I - "$SEL" "$N" "$A" "$AM" "$B" "$BM" "$Y" "$YM" "$C" "$O" "$VEG" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
sel, n, a, am, b, bm, y, ym, commit, out, veg = sys.argv[1:]
n = int(n); d = json.loads(Path(sel).read_text()); bad = []
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
for f, m in ((a, am), (b, bm), (y, ym)):
    if md5(f) != m: bad.append(f"md5 of {f}")
rows = sorted(d["rows"], key=lambda r: r["seed"])
pick, before = [], []
for r in rows:
    if len(pick) == n: break
    before.append((r["seed"], r["state"]))
    if r["state"] == "accepted": pick.append(r)
open_states = [(s, st) for s, st in before if st not in ("accepted", "rejected")]
final = len(pick) == n and not open_states
seeds = [s for s, _ in before]
if seeds and seeds != list(range(seeds[0], seeds[0] + len(seeds))): bad.append(f"seed gaps before the cut: {seeds[:3]}...")
if seeds and seeds[0] != 0: bad.append(f"first seed {seeds[0]}, not 0")
st = {r["seed"]: r["state"] for r in rows}
pilot = sum(st.get(s) == "accepted" for s in range(5)); pilot_seen = sum(s in st for s in range(5))
toks = [t for t in Path(a).read_text().split("\n") if t]
def tv(flag, k=1, cast=str):
    i = toks.index(flag); v = [cast(x) for x in toks[i + 1:i + 1 + k]]; return v if k > 1 else v[0]
want = {"dice": tv("--dice", 2, int), "material": tv("--material"), "food_shape": tv("--food-shape"), "scene": tv("--scene"), "robot_base_json": tv("--robot-base-json"),
        "tofu_yaw_file": tv("--tofu-yaw-file"), "knife": tv("--knife"), "wrist_mount_json": tv("--wrist-mount-json"), "wrist_focal_mm": tv("--wrist-focal-mm", 1, float),
        "wrist_render_16_9_resize": True, "img": tv("--img", 1, int), "no_photo_fit": "--no-photo-fit" in toks, "knife_material": tv("--knife-material"),
        "robot_material": tv("--robot-material"), "background": tv("--background"), "food_albedo": tv("--food-albedo"), "dx": tv("--dx", 1, float),
        "dice_board_gap_mm": tv("--dice-board-gap-mm", 1, float)}
runs = sorted({str(Path(r["episode_json"]).parent) for r in pick}); gens = set()
for run in runs:
    s = json.loads((Path(run) / "setup.json").read_text()); ar = s.get("args") or {}; ru = s.get("runner") or {}
    diff = {k: (ar.get(k), v) for k, v in want.items() if ar.get(k) != v}
    if diff or ru.get("commit") != commit or ru.get("dirty") is not False:
        bad.append(f"{run}: {diff or ''} commit {ru.get('commit')} dirty {ru.get('dirty')}")
    gens.add(ru.get("generator_sha256"))
if len(gens) > 1: bad.append(f"runner generator_sha256 differs: {sorted(map(str, gens))}")
full = {}
for run in runs:  # the whole argument set, seeds and output folder aside, must be one and the same over every picked run
    ar = dict(json.loads((Path(run) / "setup.json").read_text()).get("args") or {}); [ar.pop(k, None) for k in ("seeds", "out")]
    full.setdefault(json.dumps(ar, sort_keys=True), []).append(run)
if d["status"] != "final" or d["quota"] != {"train": n - 2, "holdout": 2, "stop": n} or not d.get("max_episode_s"):
    bad.append(f"selection status {d['status']} quota {d['quota']} (want final at {n - 2} + 2)")
if [r["seed"] for r in d["rows"] if r.get("role") in ("train", "holdout")] != [r["seed"] for r in pick]:
    bad.append("the selection's train + holdout seeds are not the prefix pick")
if len(full) > 1:
    ks = [json.loads(k) for k in full]; dk = sorted(k for k in set().union(*ks) if len({json.dumps(x.get(k), sort_keys=True) for x in ks}) > 1)
    bad.append(f"{len(full)} different argument sets over the runs (keys {dk[:6]})")
import numpy as np
lens = []
for r in pick:  # the longest of all N, for the record only; E comes from the selection (train only)
    t = np.asarray(np.load(str(Path(r["episode_json"]).with_suffix(".npz")))["t"], dtype=float); lens.append(float(t[-1] - t[0] + (t[1] - t[0])))
doc = dict(veg=veg, max_episode_s_all_n=(max(lens) if lens else None), E_note="E is E_<veg>.json (train only), not this", selection=sel, selection_md5=md5(sel), selection_status=d["status"], selection_quota=d["quota"], counts=d["counts"], n_target=n, n_picked=len(pick),
           final_at_n=final, open_before_cut=open_states, cut_seed=(before[-1][0] if before else None), pilot_accepted_0_4=pilot, pilot_seen_0_4=pilot_seen,
           runs_checked=len(runs), generator_sha256=sorted(map(str, gens)), picked=[dict(seed=r["seed"], npz=str(Path(r["episode_json"]).with_suffix(".npz"))) for r in pick],
           checks="OK" if not bad else bad)
Path(out, f"pick_{n}.json").write_text(json.dumps(doc, indent=1))
Path(out, f"pick_{n}.txt").write_text("".join(p["npz"] + "\n" for p in doc["picked"]))
print(f"{veg}: picked {len(pick)}/{n}, final at {n} {final}, cut at seed {doc['cut_seed']}, pilot {pilot}/{pilot_seen}, selection {d['status']}, "
      f"counts {d['counts']}, runs {len(runs)}, checks {'OK' if not bad else 'FAILED ' + '; '.join(bad[:4])}")
sys.exit(0 if final and not bad else 1)
PYEOF
RC=$?
if [ "$RC" -eq 0 ]; then  # E: the reviewed food tool's copy (eval_episode_s.compute over this selection, train only), then checked against the selection's own number
  (cd "$SELWT" && env -u GIT_DIR CUDA_VISIBLE_DEVICES= nice -n 19 $PY -I "$X/allveg_episode_s_r2.py" "$SELWT" --key "$VEG" --selection "$SEL" --out "$O/E_$VEG.json") >> "$O/select.log" 2>&1 || RC=7
  [ "$RC" -eq 0 ] && { $PY -I -c "import json,sys; e=json.load(open(sys.argv[1])); d=json.load(open(sys.argv[2])); sys.exit(0 if abs(e['E_s'] - round(d['max_episode_s']['s'] + 5.0, 6)) < 1e-9 and e['longest']['seed'] == d['max_episode_s']['seed'] else 1)" "$O/E_$VEG.json" "$SEL" || RC=7; }
  [ "$RC" -eq 0 ] && echo "E $(tail -1 "$O/select.log")" || echo "E not written or not the selection's (log $O/select.log)" >&2
fi
echo "out $O"; exit $RC
