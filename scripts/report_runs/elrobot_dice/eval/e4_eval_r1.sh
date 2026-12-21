#!/usr/bin/env bash
# E4 (RULE_E4_r1_ko.md 0a5e2ac9): the seed 2 dicing ACT's 100000-step checkpoint on the two training backgrounds, 40 episodes, as seeds 0 and 1 (run_eval_r12.sh, one option list).
# usage: e4_eval_r1.sh MD5 [dry]    MD5 = model.safetensors' md5 as teammate reported it
set -u
H=$(cd "$(dirname "$0")" && pwd); LOG=$H/e4_eval_r1.log; MD5=${1:?md5}; DRY=${2:-}
D0=${LOGS}/one_arm_elrobot/dice_runner; RB=${DATA}/simfoundry_train_20261210/train_main_realwrist_r1; WT=${REPO}
CK=${E4_CK:-$RB/out/train/act_dicebase_main_seed2/checkpoints/100000/pretrained_model}; PM=${LOGS}/one_arm_elrobot/placement; export PYTHONDONTWRITEBYTECODE=1; unset GIT_DIR
say() { echo "[$(date +%F_%T)] $*" | tee -a "$LOG"; }
stop() { say "STOP: $*"; exit 1; }
[ "$(md5sum < "$CK/model.safetensors" | cut -c1-32)" = "$MD5" ] || stop "checkpoint md5"
[ "$(df --output=avail -BG /data | tail -1 | tr -dc 0-9)" -ge 10 ] && [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 10 ] || stop "under 10 GB"
for BG in kitchen_mesh kitchen_p1; do
  A=("$WT" $BG "$CK" $RB/ds_main $RB/e.json v5b_visual --knife-material realistic_stainless --robot-material white_painted
     --wrist-mount-json $PM/wrist_mount_real_20261208.json --wrist-focal-mm 17.07221546875 --wrist-render-16-9-resize)
  bash $D0/run_eval_r12.sh "${A[@]}" --dry-run > "$H/dry_$BG.out" 2>&1 || stop "$BG dry run: $(tail -1 "$H/dry_$BG.out")"
  # the runner arguments are seed 1's own (port, output folder and seeds aside)
  [ "$(grep RUNNER_ARGS "$H/dry_$BG.out")" = "$(grep RUNNER_ARGS "$H/seed1_dry_$BG.out")" ] || stop "$BG arguments are not seed 1's"
  [ -n "$DRY" ] && { say "dry $BG OK: $(head -1 "$H/dry_$BG.out" | grep -o 'ck_md5.*')"; continue; }
  say "$BG start"; bash $D0/run_eval_r12.sh "${A[@]}" > "$H/run_$BG.out" 2>&1; RC=$?; say "$BG exit $RC $(tail -1 "$H/run_$BG.out")"
  [ $RC = 0 ] || stop "$BG"
done
say "DONE"
