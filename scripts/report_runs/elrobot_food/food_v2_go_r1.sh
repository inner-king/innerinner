#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# One v2 food row (436e58b, --food-albedo material) on one server (teammate, 12-11; FOOD_MATRIX_PILOT_r3): r_v2_go_r1.sh (teammate PASS, d3487ffe) with the
# row key and the server name as arguments, nothing else changed. usage: food_v2_go_r1.sh <row key> <this server's name, e.g. ${SERVER}>
# A ceiling FAIL stops here: whether repeats count is the teammate's decision per row (R v2: 03:5x rule, r_v2_cont_r1.sh). food_phase5_r1.sh (CPU) -> waits for RESERVE_${SERVER} (hardware's queue stops starting jobs here), no GPU_LOCK and an empty
# GPU -> ceiling_food_r1.sh (CT_SEL = the phase-5 selection, CT_META = the new dataset's joint-state meta), verdict PASS -> food_train_r1.sh (ACT 20k, the
# teammate lerobot env) -> DONE rc=0 and lock release -> run_eval_food_r1.sh --dry-run + compare_eval_args_food_r1.py + compare_eval_args_r2.py, only on two
# ALL EQUAL the 20-episode evaluation. Stops at the first failure. Log: RB/log/rv2_go.log.
set -u
KEY=${1:?row key}; HOST=${2:?server name}
FV=${LOGS}/onearm_dice_policy/food_matrix_r1; D=${LOGS}/one_arm_elrobot/dice_runner
RB=${DATA}/simfoundry_train_20261210/train_food_${KEY}_436e58b_r1; WT=${REPO}
LB=${LOGS}/tofu_policy/envs/lerobot/bin; PY=${CONDA}/envs/simfoundry/bin/python
mkdir -p $RB/log; G=$RB/log/v2_go.log
log() { echo "[$(date +%T)] $*" >> $G; }
gpu_free() { [ ! -e ${LOGS}/GPU_LOCK ] && [ -z "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ]; }
log "phase 5 start"
cd $FV && VP5_LB=$LB ./food_phase5_r1.sh $KEY > $RB/log/phase5.out 2>&1 || { log "phase 5 rc != 0: stop"; exit 5; }
grep -q 'END CHECKS OK' $RB/log/phase5.out || { log "phase 5 without END CHECKS OK: stop"; exit 5; }
SEL=$(ls $RB/selection/selection_*.json); META=$RB/ds_food/dice_base/meta/elrobot_joint_state.json
log "phase 5 END CHECKS OK; SEL $SEL md5 $(md5sum < $SEL | cut -c1-32); E $(cat $RB/E_food.json | tr -d '\n' | cut -c1-200)"
log "waiting for an empty GPU and no GPU_LOCK (hardware sets RESERVE_$HOST so no new queue job starts here)"
until gpu_free; do sleep 30; done; sleep 45; until gpu_free; do sleep 30; done
log "GPU free: ceiling"
cd $FV && CT_SEL=$SEL CT_META=$META ./ceiling_food_r1.sh $KEY > $RB/log/ceiling.out 2>&1; RC=$?
V=$(ls $FV/ceilings/ceiling_food_${KEY}_436e58b_kitchen_mesh_seed*.verdict.txt 2>/dev/null | head -1)
log "ceiling rc $RC verdict file $V: $(head -c 300 $V 2>/dev/null)"
[ $RC -eq 0 ] && grep -q PASS "$V" 2>/dev/null || { log "ceiling not PASS: stop"; exit 6; }
until gpu_free; do sleep 30; done
log "training"
cd $FV && FOOD_LB=$LB ./food_train_r1.sh $KEY >> $G 2>&1 || { log "training launch failed: stop"; exit 5; }
L=$RB/out/train_dicebase_food.log
until grep -q 'TRAIN-dicebase_food-DONE' $L 2>/dev/null; do sleep 60; done
grep -q 'TRAIN-dicebase_food-DONE rc=0' $L || { log "training DONE rc != 0: stop"; exit 6; }
until gpu_free; do sleep 30; done
log "training done ($(grep -o 'DONE rc=[0-9]* [0-9:]*' $L)); evaluation checks"
export LC_ALL=C FOOD_LPY=$LB/python
CK=$RB/out/train/act_dicebase_food/checkpoints/last/pretrained_model
DEMO=$(ls -d ${DATA}/simfoundry_train_20261210/food_runs/$KEY/*/*_demo_s*/ | head -1)setup.json  # any pulled folder: setup args differ only in seeds/out
A=($KEY $WT kitchen_mesh $CK $RB/ds_food $RB/E_food.json v5b_visual)
cd $WT || exit 4
$FV/run_eval_food_r1.sh "${A[@]}" --dry-run > $RB/log/eval_dry.out 2>&1 || { log "dry-run failed: stop"; exit 2; }
python3 $FV/compare_eval_args_food_r1.py $RB/log/eval_dry.out $DEMO $(python3 -c "import json;print(json.load(open('$FV/food_rows_r1.json'))['rows']['$KEY']['args'])") > $RB/log/eval_cmp_food.out 2>&1 || { log "compare (row flags) DIFFER: stop"; exit 3; }
(cd /tmp && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 $PY -I $D/compare_eval_args_r2.py $RB/log/eval_dry.out $DEMO $WT) > $RB/log/eval_cmp_r2.out 2>&1 || { log "compare r2 (all keys) DIFFER: stop"; exit 3; }
log "dry-run + both compares ALL EQUAL; eval start"
$FV/run_eval_food_r1.sh "${A[@]}" > $RB/log/eval_run.out 2>&1; RC=$?
log "EVAL DONE rc=$RC"
