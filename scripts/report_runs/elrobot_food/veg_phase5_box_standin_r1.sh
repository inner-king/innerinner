#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Cucumber-material BOX STAND-IN (VEG_EVAL_RULE r2): selection -> E (veg_episode_s_box_standin) -> datasets, on ${SERVER}. The run folders of all servers are under
# RUNS (pulled to ${SERVER} by veg_agg_box_standin_r1.py, copied here at the same path). Converter: --pad-end-s E (teammate decision 3), never --smoke.
# Stops at the first failed check. usage: veg_phase5_box_standin_r1.sh
set -u
set -o pipefail
RBV=${VP5_RB:-${DATA}/simfoundry_train_20261210/train_veg_box_standin_r1}
RUNS=${DATA}/simfoundry_train_20261210/veg_box_standin_runs
WT=${REPO}; EVAL_SHA=9bcf90f3eeca081b3598c704a51020029b23ec1b
PY=${CONDA}/envs/simfoundry/bin/python; LB=${VP5_LB:-${CONDA}/envs/r3_lerobot/bin}
V=${LOGS}/onearm_dice_policy/veg_pilot_r1
mkdir -p $RBV/log; L=$RBV/log/veg_phase5.log
log() { echo "[$(date +%F_%T)] $*" | tee -a $L; }
AV=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9); [ "$AV" -ge 15 ] || { log "/data < 15 GB: stop"; exit 7; }
[ -z "$(env -u GIT_DIR git -C $WT status --porcelain --untracked-files=no)" ] && [ "$(env -u GIT_DIR git -C $WT rev-parse HEAD)" = "$EVAL_SHA" ] || { log "WT not clean at $EVAL_SHA: stop"; exit 4; }
RUNDIRS=$(ls -d $RUNS/*/*/ 2>/dev/null | while read d; do d=${d%/}; ls $d/ep_*.json > /dev/null 2>&1 && [ -f $d/setup.json ] && echo $d; done)
log "run folders with episodes: $(echo "$RUNDIRS" | wc -l)"
mkdir -p $RBV/selection
[ -z "$(ls $RBV/selection/selection_*.json 2>/dev/null)" ] || { log "$RBV/selection is not empty: stop (a new RB for a second run)"; exit 6; }
(cd $WT && env -u GIT_DIR CUDA_VISIBLE_DEVICES= nice -n 19 $PY scripts/cutting/policy/dice_select.py --board-gap-mm -1.0 --knife v5b_visual --background-index 0 $RBV/selection $RUNDIRS) 2>&1 | tee $RBV/log/select.log | tail -2
NF=$(ls $RBV/selection/selection_*.json 2>/dev/null | wc -l); [ "$NF" -eq 1 ] || { log "$NF selection files, not exactly 1: stop"; exit 6; }
SEL=$(ls $RBV/selection/selection_*.json); log "SEL $SEL md5 $(md5sum < $SEL | cut -c1-32)"
$PY -I - "$SEL" "$EVAL_SHA" <<'PYEOF' 2>&1 | tee -a $L || { log "selection checks failed: stop"; exit 6; }
import hashlib, json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text()); c = d.get("code") or {}; bad = []
print("status", d["status"], "train", d["train_count"], "holdout", d["holdout_count"], "max_episode_s", (d["max_episode_s"] or {}).get("s"), "commit", c.get("commit"), "dirty", c.get("dirty"), "counts", d["counts"])
if d["status"] != "final" or d["train_count"] != 75 or d["holdout_count"] != 3 or not d["max_episode_s"] or c.get("commit") != sys.argv[2] or c.get("dirty") is not False:
    bad.append("selection")
runs = sorted({str(Path(r["episode_json"]).parent) for r in d["rows"] if r.get("role") in ("train", "holdout")})
gens = set()
for run in runs:
    s = json.loads((Path(run) / "setup.json").read_text()); a = s.get("args") or {}
    base = a.get("robot_base_json"); wm = a.get("wrist_mount_json")
    ok = (a.get("dice") == [2, 0] and a.get("material") == "cucumber" and a.get("food_footprint_mm") == [30.0, 60.0] and a.get("food_height") == 0.015
          and base and hashlib.md5(Path(base).read_bytes()).hexdigest() == "4d4e472c6abab61bf372f57a12357da5"
          and wm and hashlib.md5(Path(wm).read_bytes()).hexdigest() == "e65a0f4e118a0eea075895ba0df27bae" and a.get("wrist_focal_mm") == 17.07221546875
          and a.get("wrist_render_16_9_resize") is True and not a.get("render_16_9_resize") and a.get("img") == 224
          and (s.get("floor_plane_visible") or {}).get("value") is False and (s.get("skybox") or {}).get("mode") == "og"
          and (s.get("runner") or {}).get("commit") == sys.argv[2] and (s.get("runner") or {}).get("dirty") is False)
    yaw = a.get("tofu_yaw_file")
    ok = ok and bool(yaw) and hashlib.md5(Path(yaw).read_bytes()).hexdigest() == "7d0a1a14f6e942894e50d93deee6bcdd"
    gens.add((s.get("runner") or {}).get("generator_sha256"))
    if not ok:
        bad.append(run)
if len(gens) != 1:  # VEG_EVAL_RULE r2: one runner (its sha256) across every run, the pilot's seeds 0-5 included
    bad.append(f"runner generator_sha256 differs across runs: {sorted(map(str, gens))}")
print("runs checked", len(runs), "generator_sha256", sorted(map(str, gens))); print("CHECKS", "OK" if not bad else "FAILED " + "; ".join(bad[:5])); sys.exit(1 if bad else 0)
PYEOF
T=$(basename $SEL .json | sed 's/selection_//')
cp $RBV/selection/accepted_$T.txt $RBV/train_list_box_standin.txt; cp $RBV/selection/holdout_$T.txt $RBV/holdout_list_box_standin.txt
[ "$(wc -l < $RBV/train_list_box_standin.txt)" -eq 75 ] && [ "$(wc -l < $RBV/holdout_list_box_standin.txt)" -eq 3 ] || { log "list counts not 75 / 3: stop"; exit 6; }
# E (VEG_EVAL_RULE r2: the longest of the 75 train + 5 s, holdout left out) by eval_episode_s.compute with backgrounds (0,)
env -u GIT_DIR CUDA_VISIBLE_DEVICES= $PY -I $V/veg_episode_s_box_standin_r1.py $WT --selection $SEL --out $RBV/E_box_standin.json 2>&1 | tee -a $L || { log "E failed: stop"; exit 6; }
E=$($PY -I -c "import json,sys; print(json.load(open(sys.argv[1]))['E_s'])" $RBV/E_box_standin.json); log "E_s $E (sha256 $(sha256sum < $RBV/E_box_standin.json | cut -c1-16))"
cd $WT/scripts/cutting/policy
C="--selection $SEL --variant base --pad-end-s $E --knife v5b_visual"
log "convert train"; CUDA_VISIBLE_DEVICES= nice -n 19 $LB/python dice_to_lerobot.py --list $RBV/train_list_box_standin.txt --root $RBV/ds_box_standin $C 2>&1 | tee $RBV/log/convert_train.log | tail -3 || { log "convert train failed: stop"; exit 6; }
log "convert holdout"; CUDA_VISIBLE_DEVICES= nice -n 19 $LB/python dice_to_lerobot.py --list $RBV/holdout_list_box_standin.txt --root $RBV/ds_box_standin_holdout $C --holdout 2>&1 | tee $RBV/log/convert_holdout.log | tail -3 || { log "convert holdout failed: stop"; exit 6; }
$PY -I - "$RBV" "$E" <<'PYEOF' 2>&1 | tee -a $L || { log "end checks failed: stop"; exit 6; }
import json, sys
from pathlib import Path
rb, E = Path(sys.argv[1]), float(sys.argv[2]); bad = []
for name, want in (("ds_box_standin", 75), ("ds_box_standin_holdout", None)):
    meta = rb / name / "dice_base" / "meta"; info = json.loads((meta / "info.json").read_text()); f = info.get("features") or {}
    n = info.get("total_episodes"); w = (f.get("observation.images.wrist") or {}).get("shape"); t = (f.get("observation.images.top") or {}).get("shape")
    pad = json.loads((meta / "end_pad.json").read_text())
    print(name, "episodes", n, "wrist", w, "top", t, "end_pad E_s", pad.get("E_s"), "source", pad.get("source"))
    if (want is not None and n != want) or (want is None and not (n and n <= 3)) or list(w or []) != [224, 224, 3] or list(t or []) != [224, 304, 3] or pad.get("E_s") != E:
        bad.append(name)
print("END CHECKS", "OK" if not bad else "FAILED " + ", ".join(bad)); sys.exit(1 if bad else 0)
PYEOF
log "veg phase 5 done"
