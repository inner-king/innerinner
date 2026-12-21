#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# TRAIN_LAUNCH_20261210_r2 sections 4-5 for the realwrist demonstrations (teammate, 12-10): selection -> e.json -> the three datasets. The "merged folder" is not a
# copy: dice_select gets the chunk folders of ${SERVER} (/) and the other servers' chunks pulled to /data (agg_realwrist_r1.py) together (TRAIN_LAUNCH r2 section 2).
# Stops at the first failed check. usage: phase5_select_convert_realwrist_r1.sh [--select-only]
set -u
set -o pipefail  # a failed step piped into tee must stop the script
RB=${P5_RB:-${DATA}/simfoundry_train_20261210/train_main_realwrist_r1}  # P5_RB: a test folder only
DR=${LOGS}/one_arm_elrobot/dice_runner
KNIFE=v5b_visual
PY=${CONDA}/envs/simfoundry/bin/python
LB=${LOGS}/tofu_policy/envs/lerobot/bin
WT=${REPO}
EVAL_SHA=9bcf90f3eeca081b3598c704a51020029b23ec1b
L=$RB/log/phase5.log; mkdir -p $RB/log
log() { echo "[$(date +%F_%T)] $*" | tee -a $L; }
AV_DATA=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9); AV_ROOT=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
log "avail /data ${AV_DATA} GB, / ${AV_ROOT} GB"; { [ "$AV_DATA" -ge 15 ] && [ "$AV_ROOT" -ge 15 ]; } || { log "disk < 15 GB: stop"; exit 7; }
[ -z "$(env -u GIT_DIR git -C $WT status --porcelain)" ] && [ "$(env -u GIT_DIR git -C $WT rev-parse HEAD)" = "$EVAL_SHA" ] || { log "WT not clean at $EVAL_SHA: stop"; exit 4; }
log "WT $WT at $EVAL_SHA, clean"
# 5.1 selection per background
for pair in "kitchen_mesh:0" "kitchen_p1:1"; do IFS=: read bg b <<< "$pair"
  N=demo_9bcf90f_${bg}_v5b_visual_mat_realwrist_r1
  CH=$(ls -d $DR/demos/$N/chunk_* ${DATA}/simfoundry_train_20261210/demos/$N/chunk_* 2>/dev/null | while read c; do [ -d "$c" ] && [ -f "$c/setup.json" ] && echo "$c"; done)
  log "$bg: $(echo "$CH" | wc -l) chunk folders"
  mkdir -p $RB/selection/$bg
  (cd $WT && env -u GIT_DIR CUDA_VISIBLE_DEVICES= taskset -c 12-13 nice -n 19 $PY scripts/cutting/policy/dice_select.py \
      --board-gap-mm -1.0 --knife $KNIFE --background-index $b $RB/selection/$bg $CH) 2>&1 | tee $RB/log/select_$bg.log | tail -2
done
for bg in kitchen_mesh kitchen_p1; do
  NF=$(ls $RB/selection/$bg/selection_*.json 2>/dev/null | wc -l)
  [ "$NF" -eq 1 ] || { log "$RB/selection/$bg holds $NF selection files, not exactly 1: stop"; exit 6; }
done
SEL0=$(ls $RB/selection/kitchen_mesh/selection_*.json); SEL1=$(ls $RB/selection/kitchen_p1/selection_*.json)
log "SEL0 $SEL0 md5 $(md5sum < $SEL0 | cut -c1-32)"; log "SEL1 $SEL1 md5 $(md5sum < $SEL1 | cut -c1-32)"
md5sum $SEL0 $SEL1 | tee $RB/log/selections.md5
$PY -I - "$SEL0" "$SEL1" "$EVAL_SHA" <<'PYEOF' 2>&1 | tee -a $L || exit 6
import hashlib, json, sys
from pathlib import Path
want = {"wrist_mount_md5": "e65a0f4e118a0eea075895ba0df27bae", "focal": 17.07221546875}
bad = []
for p in sys.argv[1:3]:
    d = json.loads(Path(p).read_text())
    c = d.get("code") or {}
    print(p, "status", d["status"], "train", d["train_count"], "holdout", d["holdout_count"], "max_episode_s", (d["max_episode_s"] or {}).get("s"), "commit", c.get("commit"), "dirty", c.get("dirty"))
    if d["status"] != "final" or d["train_count"] != 75 or d["holdout_count"] != 3 or not d["max_episode_s"] or c.get("commit") != sys.argv[3] or c.get("dirty") is not False:
        bad.append(f"{p}: selection check")
    runs = {str(Path(r["episode_json"]).parent) for r in d["rows"] if r.get("role") in ("train", "holdout")}
    for run in sorted(runs):
        s = json.loads((Path(run) / "setup.json").read_text()); a = s.get("args") or {}
        wm = a.get("wrist_mount_json")
        ok = (wm and hashlib.md5(Path(wm).read_bytes()).hexdigest() == want["wrist_mount_md5"] and a.get("wrist_focal_mm") == want["focal"]
              and a.get("wrist_render_16_9_resize") is True and not a.get("render_16_9_resize") and a.get("img") == 224
              and (s.get("floor_plane_visible") or {}).get("value") is False and (s.get("skybox") or {}).get("mode") == "og"
              and (s.get("runner") or {}).get("commit") == sys.argv[3] and (s.get("runner") or {}).get("dirty") is False)
        if not ok:
            bad.append(f"{run}: chunk setup check")
    print(p, "chunks checked", len(runs))
print("CHECKS", "OK" if not bad else "FAILED " + "; ".join(bad))
sys.exit(1 if bad else 0)
PYEOF
log "selection checks OK: SEL0=$SEL0 SEL1=$SEL1"
T0=$(basename $SEL0 .json | sed 's/selection_//'); T1=$(basename $SEL1 .json | sed 's/selection_//')
cat $(dirname $SEL0)/accepted_$T0.txt $(dirname $SEL1)/accepted_$T1.txt > $RB/train_list.txt
cat $(dirname $SEL0)/holdout_$T0.txt  $(dirname $SEL1)/holdout_$T1.txt  > $RB/holdout_list.txt
log "lists: $(wc -l < $RB/train_list.txt) train / $(wc -l < $RB/holdout_list.txt) holdout"
[ "$(wc -l < $RB/train_list.txt)" -eq 150 ] && [ "$(wc -l < $RB/holdout_list.txt)" -eq 6 ] || { log "list counts not 150 / 6: stop"; exit 6; }
[ "${1:-}" = "--select-only" ] && { log "select-only: stop here"; exit 0; }
# 5.2 E
(cd $WT && CUDA_VISIBLE_DEVICES= taskset -c 12-13 nice -n 19 $PY scripts/cutting/policy/eval_episode_s.py --selection $SEL0 $SEL1 --out $RB/e.json) 2>&1 | tee $RB/log/e.log
[ -f $RB/e.json ] || { log "no e.json: stop"; exit 6; }
sha256sum $RB/e.json | tee $RB/log/e.sha256
# 5.3 datasets
cd $WT/scripts/cutting/policy
C="--selection $SEL0 --selection $SEL1 --variant base --e-file $RB/e.json --knife $KNIFE"
log "convert train"; CUDA_VISIBLE_DEVICES= taskset -c 12-15 nice -n 19 $LB/python dice_to_lerobot.py --list $RB/train_list.txt   --root $RB/ds_main         $C 2>&1 | tee $RB/log/convert_train.log | tail -3 || { log "convert train failed: stop"; exit 6; }
log "convert holdout"; CUDA_VISIBLE_DEVICES= taskset -c 12-15 nice -n 19 $LB/python dice_to_lerobot.py --list $RB/holdout_list.txt --root $RB/ds_main_holdout $C --holdout 2>&1 | tee $RB/log/convert_holdout.log | tail -3 || { log "convert holdout failed: stop"; exit 6; }
head -q -n 3 $(dirname $SEL0)/accepted_$T0.txt  >  $RB/c2_train12_list.txt
head -q -n 3 $(dirname $SEL1)/accepted_$T1.txt >> $RB/c2_train12_list.txt
log "convert c2 smoke"; CUDA_VISIBLE_DEVICES= taskset -c 12-15 nice -n 19 $LB/python dice_to_lerobot.py --list $RB/c2_train12_list.txt --root $RB/ds_c2_train12_smoke $C --smoke 2>&1 | tee $RB/log/convert_c2.log | tail -3 || { log "convert c2 failed: stop"; exit 6; }
# 5.3 end checks (TRAIN_LAUNCH r2): episode counts, the image shapes of info.json, the end pad's e-file sha256
$PY -I - "$RB" <<'PYEOF' 2>&1 | tee -a $L || { log "end checks failed: stop"; exit 6; }
import hashlib, json, sys
from pathlib import Path
rb = Path(sys.argv[1]); e_sha = hashlib.sha256((rb / "e.json").read_bytes()).hexdigest(); bad = []
for name, want in (("ds_main", 150), ("ds_main_holdout", None), ("ds_c2_train12_smoke", 6)):
    meta = rb / name / "dice_base" / "meta"
    info = json.loads((meta / "info.json").read_text()); feats = info.get("features") or {}
    n = info.get("total_episodes"); w = (feats.get("observation.images.wrist") or {}).get("shape"); t = (feats.get("observation.images.top") or {}).get("shape")
    pad = json.loads((meta / "end_pad.json").read_text()) if (meta / "end_pad.json").is_file() else {}
    pe = ((pad.get("e_file") or {}).get("sha256"))
    print(name, "episodes", n, "wrist", w, "top", t, "end_pad e_file sha256 == e.json", pe == e_sha)
    if (want is not None and n != want) or (want is None and not (n and n <= 6)) or list(w or []) != [224, 224, 3] or list(t or []) != [224, 304, 3] or pe != e_sha:
        bad.append(name)
print("END CHECKS", "OK" if not bad else "FAILED " + ", ".join(bad)); sys.exit(1 if bad else 0)
PYEOF
log "phase 5 done"
