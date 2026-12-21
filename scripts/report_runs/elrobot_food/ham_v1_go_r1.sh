#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Ham v1 (luncheon_jiwoo, b27d56a) on ${SERVER} (teammate, 12-10): waits until the tofu main kitchen_mesh chain on this server has ended, the GPU_LOCK is gone and
# the GPU is empty; then food_train_r1.sh (ACT 20k; the teammate lerobot env, as this server has no r3_lerobot), waits for its DONE rc=0 and the lock release;
# then run_eval_food_r1.sh --dry-run, compare_eval_args_food_r1.py (row flags) and compare_eval_args_r2.py (every recorded key), and only on two ALL EQUAL the
# 20-episode evaluation. Log: RB/log/ham_go.log.
set -u
FV=${LOGS}/onearm_dice_policy/food_matrix_r1; D=${LOGS}/one_arm_elrobot/dice_runner
RB=${DATA}/simfoundry_train_20261210/train_food_luncheon_jiwoo_b27d56a_r1; WT=${REPO}
LB=${LOGS}/tofu_policy/envs/lerobot/bin; PY=${CONDA}/envs/simfoundry/bin/python; G=$RB/log/ham_go.log
DEMO=$(ls -d ${DATA}/simfoundry_train_20261210/food_runs/luncheon_jiwoo/${SERVER}/luncheon_jiwoo_demo_s*_${SERVER}_*/ | head -1)setup.json
log() { echo "[$(date +%T)] $*" >> $G; }
gpu_free() { [ ! -e ${LOGS}/GPU_LOCK ] && [ -z "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ]; }
log "waiting for the tofu chain on this server (demo setup $DEMO)"
until grep -q "kitchen_mesh evaluation end" $D/eval_hw_r2/chain_main.log 2>/dev/null; do sleep 60; done
until gpu_free; do sleep 30; done
log "tofu chain ended, GPU free: training"
cd $FV && FOOD_LB=$LB ./food_train_r1.sh luncheon_jiwoo >> $G 2>&1 || { log "training launch failed: stop"; exit 5; }
L=$RB/out/train_dicebase_food.log
until grep -q 'TRAIN-dicebase_food-DONE' $L 2>/dev/null; do sleep 60; done
grep -q 'TRAIN-dicebase_food-DONE rc=0' $L || { log "training DONE rc != 0: stop"; exit 6; }
until gpu_free; do sleep 30; done
log "training done ($(grep -o 'DONE rc=[0-9]* [0-9:]*' $L)); evaluation checks"
export LC_ALL=C FOOD_LPY=$LB/python
CK=$RB/out/train/act_dicebase_food/checkpoints/last/pretrained_model
A=(luncheon_jiwoo $WT kitchen_mesh $CK $RB/ds_food $RB/E_food.json v5b_visual)
cd $WT || exit 4
$FV/run_eval_food_r1.sh "${A[@]}" --dry-run > $RB/log/eval_dry.out 2>&1 || { log "dry-run failed: stop"; exit 2; }
python3 $FV/compare_eval_args_food_r1.py $RB/log/eval_dry.out $DEMO $(python3 -c "import json;print(json.load(open('$FV/food_rows_r1.json'))['rows']['luncheon_jiwoo']['args'])") > $RB/log/eval_cmp_food.out 2>&1 || { log "compare (row flags) DIFFER: stop"; exit 3; }
(cd /tmp && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 $PY -I $D/compare_eval_args_r2.py $RB/log/eval_dry.out $DEMO $WT) > $RB/log/eval_cmp_r2.out 2>&1 || { log "compare r2 (all keys) DIFFER: stop"; exit 3; }
log "dry-run + both compares ALL EQUAL; eval start"
$FV/run_eval_food_r1.sh "${A[@]}" > $RB/log/eval_run.out 2>&1; RC=$?
log "EVAL DONE rc=$RC"
