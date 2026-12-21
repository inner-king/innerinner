#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# One food row on B (mailbox, seeds 2900-2919) and D' (droid2_270, 4900-4919), FOOD_UNSEEN_BG_r1_ko.md (3a4a41c6), teammate 12-11.
# usage: unseen_bg_go_r1.sh <row> check|run
#   check: for both backgrounds the ceiling --dry-run, the evaluation --dry-run and compare_eval_args_bg_r1.py against the row's kitchen_mesh demonstration
#          (only background and background_placement may differ). No GPU, no lock.
#   run:   check, then both ceilings first (the positive control: the row's kitchen_mesh seed-0 demonstration replayed on the background), then the
#          evaluation of each background whose ceiling verdict is PASS. A FAIL ceiling: that cell is "배경 준비 실패", never replayed again, not evaluated.
# r2 (teammate 12-11 10:4x, deadline 13:30): r1 plus (a) UNSEEN_BGS="droid2_270" etc. runs only those backgrounds (default both), (b) a background whose
#   ceiling verdict already exists is not replayed again (the verdict was copied with its bundle from the server that ran it: FOOD_UNSEEN_BG "다시 돌리지 않음"),
#   (c) cucumber_recon_end60's policy server python = r3_lerobot where it exists, else the teammate env (same lerobot 0.6.1 policy code md5 82aab161).
#   Used to move cucumber_recon_end60's D' from ${SERVER} (its B runs past ~12:00) to ${SERVER}. Log: unseen_bg_r1/<row>.r2.log
# r3 (teammate 12-11 10:5x): r2 plus UNSEEN_SEED_START=S (food rows only): the evaluation is run_eval_food_r3.sh --seed-start S (one chunk of 10, folder
#   <cell>_part<S>), so one D' cell can run as two halves on two servers. Logs and check files carry _part<S>. Without it: r2 with run_eval_food_r3.sh (= r2).
# rows: luncheon_jiwoo_v2, luncheon_jiwoo, cucumber_recon_end60_v2, cucumber_recon_end60, veg_box_standin. Log: food_matrix_r1/unseen_bg_r1/<row>.log
set -u
ROW=${1:?row}; MODE=${2:?check|run}
L=${LOGS}; FV=$L/onearm_dice_policy/food_matrix_r1; VP=$L/onearm_dice_policy/veg_pilot_r1
D=$L/one_arm_elrobot/dice_runner; T=${DATA}/simfoundry_train_20261210
PY=${CONDA}/envs/simfoundry/bin/python
R3ENV=$L/tofu_policy/envs/lerobot/bin/python   # lerobot 0.6.1, policy code md5 82aab161 = r3_lerobot's (checked on ${SERVER} 12-11 09:3x)
BGS=(${UNSEEN_BGS:-mailbox droid2_270})
mkdir -p $FV/unseen_bg_r1; PART=${UNSEEN_SEED_START:+_part$UNSEEN_SEED_START}
[ -z "$PART" ] || [ "$ROW" != veg_box_standin ] || { echo "UNSEEN_SEED_START is for food rows" >&2; exit 1; }
G=$FV/unseen_bg_r1/$ROW$PART.r3.log
log() { echo "[$(date +%T)] $*" | tee -a $G; }
gpu_free() { [ ! -e $L/GPU_LOCK ] && [ -z "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ]; }
case "$ROW" in
  luncheon_jiwoo_v2) C=436e58b; WT=${REPO}; LPY=$R3ENV
    SEL=selection_20261211_035411.json; DEMO=$T/food_runs/luncheon_jiwoo_v2/${SERVER}/luncheon_jiwoo_v2_demo_s00000_${SERVER}_20261211_014400 ;;
  luncheon_jiwoo) C=b27d56a; WT=${REPO}; LPY=$R3ENV
    SEL=selection_20261210_204621.json; DEMO=$T/food_runs/luncheon_jiwoo/${SERVER}/luncheon_jiwoo_demo_s00000_${SERVER}_20261210_191833 ;;
  cucumber_recon_end60_v2) C=436e58b; WT=${REPO}; LPY=$R3ENV
    SEL=selection_20261211_032722.json; DEMO=$T/food_runs/cucumber_recon_end60_v2/${SERVER}/recon_cucumber_end60_v2_demo_s00000_${SERVER}_20261210_230836 ;;
  cucumber_recon_end60) C=9bcf90f; WT=${REPO}; LPY=$([ -x ${CONDA}/envs/r3_lerobot/bin/python ] && echo ${CONDA}/envs/r3_lerobot/bin/python || echo $R3ENV)  # mesh eval: r3_lerobot
    SEL=selection_20261210_195544.json; DEMO=$T/food_runs/cucumber_recon_end60/${SERVER}/recon_cucumber_end60_pv1_${SERVER}_20261210_165959 ;;
  veg_box_standin) WT=${REPO}
    LPY=$([ -x ${CONDA}/envs/r3_lerobot/bin/python ] && echo ${CONDA}/envs/r3_lerobot/bin/python || echo $R3ENV)  # mesh eval: r3_lerobot (${SERVER} only)
    RB=$T/train_veg_box_standin_r1; SELP=$RB/selection/$(ls $RB/selection | grep -E '^selection_.*\.json$' | sort | tail -1)
    DEMO=$T/veg_box_standin_runs/${SERVER}/pv1b_box_standin_${SERVER}_20261210_141903
    DEMO_SETUP=$VP/runs/demo_box_standin_s00006_${SERVER}_20261210_145048/setup.json  # the setup its mesh evaluation was compared with
    CK=$RB/out/train/act_dicebase_box_standin/checkpoints/last/pretrained_model; DS=$RB/ds_box_standin; EJ=$RB/E_box_standin.json
    OPTS=(--knife-material realistic_stainless --robot-material white_painted --wrist-mount-json $L/one_arm_elrobot/placement/wrist_mount_real_20261208.json
          --wrist-focal-mm 17.07221546875 --wrist-render-16-9-resize) ;;
  *) echo "unknown row $ROW" >&2; exit 1 ;;
esac
if [ "$ROW" != veg_box_standin ]; then
  RB=$T/train_food_${ROW}_${C}_r1; SELP=$RB/selection/$SEL; DEMO_SETUP=$DEMO/setup.json
  CK=$RB/out/train/act_dicebase_food/checkpoints/last/pretrained_model; DS=$RB/ds_food; EJ=$RB/E_food.json
fi
META=$DS/dice_base/meta/elrobot_joint_state.json
export LC_ALL=C FOOD_LPY=$LPY VEG_LPY=$LPY
place() { $PY -I -c "import json,sys; print(json.load(open(sys.argv[1]))['rows'][sys.argv[2]][sys.argv[3]]['path'])" $FV/food_bg_placements_r1.json $ROW $1; }
ceil() {  # bg [--dry-run]
  if [ "$ROW" = veg_box_standin ]; then CT_SEL=$SELP CT_META=$META $VP/ceiling_veg_box_standin_r2.sh $1 ${2:-}
  else CT_SEL=$SELP CT_META=$META $FV/ceiling_food_r2.sh $ROW $1 ${2:-}; fi
}
evalr() {  # bg [--dry-run]
  cd $WT || return 4
  if [ "$ROW" = veg_box_standin ]; then $VP/run_eval_veg_box_standin_r2.sh $WT $1 $CK $DS $EJ v5b_visual "${OPTS[@]}" ${2:-}
  else $FV/run_eval_food_r3.sh $ROW $WT $1 $CK $DS $EJ v5b_visual ${UNSEEN_SEED_START:+--seed-start $UNSEEN_SEED_START} ${2:-}; fi
}
ceil_verdict() {  # bg -> the verdict file
  if [ "$ROW" = veg_box_standin ]; then ls $VP/ceilings_box_standin/ceiling_veg_box_standin_9bcf90f_$1_seed*.verdict.txt 2>/dev/null
  else ls $FV/ceilings/ceiling_food_${ROW}_${C}_$1_seed*.verdict.txt 2>/dev/null; fi
}

log "start $MODE row $ROW on $(hostname) WT $WT ($(git -C $WT rev-parse --short HEAD)) CK $(md5sum < $CK/model.safetensors | cut -c1-8) LPY $LPY"
for bg in "${BGS[@]}"; do
  O=$FV/unseen_bg_r1/${ROW}_${bg}$PART
  ceil $bg --dry-run > $O.ceil_dry.out 2>&1 || { log "$bg ceiling dry-run FAILED: $(tail -2 $O.ceil_dry.out | tr '\n' ' ')"; exit 2; }
  evalr $bg --dry-run > $O.eval_dry.out 2>&1 || { log "$bg eval dry-run FAILED: $(tail -2 $O.eval_dry.out | tr '\n' ' ')"; exit 2; }
  $PY -I $FV/compare_eval_args_bg_r1.py $O.eval_dry.out $DEMO_SETUP $WT $bg "$(place $bg)" > $O.cmp.out 2>&1 || { log "$bg compare FAILED: $(tail -3 $O.cmp.out | tr '\n' ' ')"; exit 3; }
  log "$bg checks OK: $(grep -o 'seed=[0-9]* ticks=[0-9]* episode_s=[0-9.]*' $O.ceil_dry.out) | $(grep -o 'out=[^ ]*' $O.eval_dry.out | head -1) | $(grep -o 'compared [0-9]* recorded keys' $O.cmp.out); $(tail -1 $O.cmp.out | cut -c1-60)"
done
[ "$MODE" = run ] || { log "check done"; exit 0; }

for bg in "${BGS[@]}"; do
  V=$(ceil_verdict $bg); if [ -n "$V" ]; then log "$bg ceiling verdict exists, not replayed again: $V: $(head -c 200 $V)"; continue; fi
  until gpu_free; do sleep 20; done
  log "$bg ceiling start"
  ceil $bg > $FV/unseen_bg_r1/${ROW}_${bg}$PART.ceil.out 2>&1; RC=$?
  V=$(ceil_verdict $bg); log "$bg ceiling rc $RC verdict $V: $(head -c 300 $V 2>/dev/null)"
done
for bg in "${BGS[@]}"; do
  V=$(ceil_verdict $bg)
  if ! head -1 $V 2>/dev/null | grep -q '^PASS'; then log "$bg: ceiling not PASS -> 배경 준비 실패, not evaluated"; continue; fi
  until gpu_free; do sleep 20; done
  log "$bg evaluation start"
  evalr $bg > $FV/unseen_bg_r1/${ROW}_${bg}$PART.eval_run.out 2>&1; RC=$?
  DD=$(grep -o 'out=[^ ]*' $FV/unseen_bg_r1/${ROW}_${bg}$PART.eval_dry.out | head -1 | cut -d= -f2)
  log "$bg EVAL DONE rc=$RC eval dir $DD $(grep -h '^end:' $DD/eval.log 2>/dev/null | tail -1)"
done
log "all done"
