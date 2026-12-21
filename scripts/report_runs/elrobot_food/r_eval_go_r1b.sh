#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Cucumber R v1 (cucumber_recon_end60, 9bcf90f) policy evaluation, 20 episodes on ${SERVER} (teammate, 12-10): waits until the tofu main kitchen_p1 chain on this
# server has ended (eval_hw_r2/chain_main.log "evaluation end"), the GPU_LOCK is gone and the GPU is empty, then run_eval_food_r1.sh --dry-run,
# compare_eval_args_food_r1.py (the row's flags) AND compare_eval_args_r2.py (every recorded key) against a demonstration chunk's setup.json, and only on two
# ALL EQUAL the evaluation. Log: RB/log/eval_go.log.
set -u
FV=${LOGS}/onearm_dice_policy/food_matrix_r1; D=${LOGS}/one_arm_elrobot/dice_runner
RB=${DATA}/simfoundry_train_20261210/train_food_cucumber_recon_end60_9bcf90f_r1; WT=${REPO}
PY=${CONDA}/envs/simfoundry/bin/python; G=$RB/log/eval_go.log
CK=$RB/out/train/act_dicebase_food/checkpoints/last/pretrained_model
DEMO=$(ls -d ${DATA}/simfoundry_train_20261210/food_runs/cucumber_recon_end60/${SERVER}/recon_cucumber_end60_demo_s*_${SERVER}_*/ | head -1)setup.json
log() { echo "[$(date +%T)] $*" >> $G; }
log "r1b: waiting for a free GPU only (demo setup $DEMO)"
# r1b (23:08): no wait for the chain's end: its GPU step is over (teammate 23:08) and its CPU safety tail does not hold the GPU
until [ ! -e ${LOGS}/GPU_LOCK ] && [ -z "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ]; do sleep 30; done
log "tofu chain ended, GPU free"
export LC_ALL=C FOOD_LPY=${CONDA}/envs/r3_lerobot/bin/python
A=(cucumber_recon_end60 $WT kitchen_mesh $CK $RB/ds_food $RB/E_food.json v5b_visual)
cd $WT || exit 4
$FV/run_eval_food_r1.sh "${A[@]}" --dry-run > $RB/log/eval_dry.out 2>&1 || { log "dry-run failed: stop"; exit 2; }
python3 $FV/compare_eval_args_food_r1.py $RB/log/eval_dry.out $DEMO $(python3 -c "import json;print(json.load(open('$FV/food_rows_r1.json'))['rows']['cucumber_recon_end60']['args'])") > $RB/log/eval_cmp_food.out 2>&1 || { log "compare (row flags) DIFFER: stop"; exit 3; }
(cd /tmp && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 $PY -I $D/compare_eval_args_r2.py $RB/log/eval_dry.out $DEMO $WT) > $RB/log/eval_cmp_r2.out 2>&1 || { log "compare r2 (all keys) DIFFER: stop"; exit 3; }
log "dry-run + both compares ALL EQUAL ($(head -1 $RB/log/eval_cmp_food.out); $(tail -1 $RB/log/eval_cmp_r2.out | cut -c1-40)); eval start"
$FV/run_eval_food_r1.sh "${A[@]}" > $RB/log/eval_run.out 2>&1; RC=$?
log "EVAL DONE rc=$RC"
