#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# FOOD MATRIX (FOOD_MATRIX_PILOT_r2; teammate, 12-10): veg_phase5_box_standin_r1.sh (teammate PASS, 85fc482e) for one food row of food_rows_r1.json:
# selection over the row's run folders (pulled to RUNS/<key>/${SERVER}/) -> E (food_episode_s_r1.py: longest of the 75 train + 5 s) -> datasets (--pad-end-s E, never --smoke).
# The box-only checks are replaced by: every train / holdout run's setup.json args equal the row's argument file (seeds and out aside), one runner sha256.
# Stops at the first failed check. usage: food_phase5_r1.sh <row key>
set -u
set -o pipefail
KEY=${1:?row key}
RUNS=${DATA}/simfoundry_train_20261210/food_runs/$KEY
FV=${LOGS}/onearm_dice_policy/food_matrix_r1
ROWARGS=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['rows'][sys.argv[2]]['args'])" $FV/food_rows_r1.json $KEY) || exit 1
WT=${REPO}; EVAL_SHA=9bcf90f3eeca081b3598c704a51020029b23ec1b
# a row may name its own tree + commit (the B rows' material presets); only commits in this hardcoded list (as run_eval_food_r1.sh / ceiling_food_r1.sh)
FOOD_COMMITS_OK="9bcf90f3eeca081b3598c704a51020029b23ec1b b27d56a2e6be4be76fe8a23faee5d5f48e3accd8 436e58b6f1695247def0841436d2ff5bb5a56339"  # 436e58b (--food-albedo, r3 v2): teammate review PASS, teammate code PASS 12-10 22:4x  # b27d56a (teammate/food-presets): teammate review PASS 12-10 17:3x
read -r ROW_TREE ROW_COMMIT < <(python3 -I -c "import json,sys; r=json.load(open(sys.argv[1]))['rows'][sys.argv[2]]; print(r.get('tree') or '-', r.get('commit') or '-')" ${LOGS}/onearm_dice_policy/food_matrix_r1/food_rows_r1.json "$KEY") || { echo "no row $KEY"; exit 1; }
if [ "${ROW_COMMIT:--}" != - ]; then
  case " $FOOD_COMMITS_OK " in *" $ROW_COMMIT "*) WT=$ROW_TREE; EVAL_SHA=$ROW_COMMIT ;; *) echo "row $KEY names commit $ROW_COMMIT, not in FOOD_COMMITS_OK: stop"; exit 4 ;; esac
fi
# the RB names the commit (teammate 17:3x: a food's demonstrations, ceiling, training and evaluation are one commit, named in the folders)
RBV=${FP5_RB:-${DATA}/simfoundry_train_20261210/train_food_${KEY}_${EVAL_SHA:0:7}_r1}
PY=${CONDA}/envs/simfoundry/bin/python; LB=${VP5_LB:-${CONDA}/envs/r3_lerobot/bin}
V=${LOGS}/onearm_dice_policy/veg_pilot_r1
mkdir -p $RBV/log; L=$RBV/log/food_phase5.log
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
$PY -I - "$SEL" "$EVAL_SHA" "$ROWARGS" <<'PYEOF' 2>&1 | tee -a $L || { log "selection checks failed: stop"; exit 6; }
import hashlib, json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text()); c = d.get("code") or {}; bad = []
print("status", d["status"], "train", d["train_count"], "holdout", d["holdout_count"], "max_episode_s", (d["max_episode_s"] or {}).get("s"), "commit", c.get("commit"), "dirty", c.get("dirty"), "counts", d["counts"])
if d["status"] != "final" or d["train_count"] != 75 or d["holdout_count"] != 3 or not d["max_episode_s"] or c.get("commit") != sys.argv[2] or c.get("dirty") is not False:
    bad.append("selection")
runs = sorted({str(Path(r["episode_json"]).parent) for r in d["rows"] if r.get("role") in ("train", "holdout")})
gens = set()
toks = [t for t in Path(sys.argv[3]).read_text().split("\n") if t]
def tv(flag, n=1, cast=str):
    i = toks.index(flag); v = [cast(x) for x in toks[i + 1:i + 1 + n]]; return v if n > 1 else v[0]
want = {"dice": tv("--dice", 2, int), "material": tv("--material"), "food_shape": tv("--food-shape"), "scene": tv("--scene"), "robot_base_json": tv("--robot-base-json"),
        "tofu_yaw_file": tv("--tofu-yaw-file"), "knife": tv("--knife"), "wrist_mount_json": tv("--wrist-mount-json"), "wrist_focal_mm": tv("--wrist-focal-mm", 1, float),
        "wrist_render_16_9_resize": True, "img": tv("--img", 1, int), "no_photo_fit": "--no-photo-fit" in toks, "knife_material": tv("--knife-material"),
        "robot_material": tv("--robot-material"), "background": tv("--background")}
print("row wants", {k: (v if not isinstance(v, str) or len(v) < 40 else "..." + v[-30:]) for k, v in want.items()})
for run in runs:
    s = json.loads((Path(run) / "setup.json").read_text()); a = s.get("args") or {}
    ok = all(a.get(k) == v for k, v in want.items()) and (s.get("runner") or {}).get("commit") == sys.argv[2] and (s.get("runner") or {}).get("dirty") is False \
         and (s.get("floor_plane_visible") or {}).get("value") is False and (s.get("skybox") or {}).get("mode") == "og"
    gens.add((s.get("runner") or {}).get("generator_sha256"))
    if not ok:
        bad.append(run)
if len(gens) != 1:  # VEG_EVAL_RULE r2: one runner (its sha256) across every run, the pilot's seeds 0-5 included
    bad.append(f"runner generator_sha256 differs across runs: {sorted(map(str, gens))}")
print("runs checked", len(runs), "generator_sha256", sorted(map(str, gens))); print("CHECKS", "OK" if not bad else "FAILED " + "; ".join(bad[:5])); sys.exit(1 if bad else 0)
PYEOF
T=$(basename $SEL .json | sed 's/selection_//')
cp $RBV/selection/accepted_$T.txt $RBV/train_list.txt; cp $RBV/selection/holdout_$T.txt $RBV/holdout_list.txt
[ "$(wc -l < $RBV/train_list.txt)" -eq 75 ] && [ "$(wc -l < $RBV/holdout_list.txt)" -eq 3 ] || { log "list counts not 75 / 3: stop"; exit 6; }
# E (VEG_EVAL_RULE r2: the longest of the 75 train + 5 s, holdout left out) by eval_episode_s.compute with backgrounds (0,)
env -u GIT_DIR CUDA_VISIBLE_DEVICES= $PY -I $FV/food_episode_s_r1.py $WT --key $KEY --selection $SEL --out $RBV/E_food.json 2>&1 | tee -a $L || { log "E failed: stop"; exit 6; }
E=$($PY -I -c "import json,sys; print(json.load(open(sys.argv[1]))['E_s'])" $RBV/E_food.json); log "E_s $E (sha256 $(sha256sum < $RBV/E_food.json | cut -c1-16))"
cd $WT/scripts/cutting/policy
C="--selection $SEL --variant base --pad-end-s $E --knife v5b_visual"
log "convert train"; CUDA_VISIBLE_DEVICES= nice -n 19 $LB/python dice_to_lerobot.py --list $RBV/train_list.txt --root $RBV/ds_food $C 2>&1 | tee $RBV/log/convert_train.log | tail -3 || { log "convert train failed: stop"; exit 6; }
log "convert holdout"; CUDA_VISIBLE_DEVICES= nice -n 19 $LB/python dice_to_lerobot.py --list $RBV/holdout_list.txt --root $RBV/ds_food_holdout $C --holdout 2>&1 | tee $RBV/log/convert_holdout.log | tail -3 || { log "convert holdout failed: stop"; exit 6; }
$PY -I - "$RBV" "$E" <<'PYEOF' 2>&1 | tee -a $L || { log "end checks failed: stop"; exit 6; }
import json, sys
from pathlib import Path
rb, E = Path(sys.argv[1]), float(sys.argv[2]); bad = []
for name, want in (("ds_food", 75), ("ds_food_holdout", None)):
    meta = rb / name / "dice_base" / "meta"; info = json.loads((meta / "info.json").read_text()); f = info.get("features") or {}
    n = info.get("total_episodes"); w = (f.get("observation.images.wrist") or {}).get("shape"); t = (f.get("observation.images.top") or {}).get("shape")
    pad = json.loads((meta / "end_pad.json").read_text())
    print(name, "episodes", n, "wrist", w, "top", t, "end_pad E_s", pad.get("E_s"), "source", pad.get("source"))
    if (want is not None and n != want) or (want is None and not (n and n <= 3)) or list(w or []) != [224, 224, 3] or list(t or []) != [224, 304, 3] or pad.get("E_s") != E:
        bad.append(name)
print("END CHECKS", "OK" if not bad else "FAILED " + ", ".join(bad)); sys.exit(1 if bad else 0)
PYEOF
log "food phase 5 done ($KEY)"
