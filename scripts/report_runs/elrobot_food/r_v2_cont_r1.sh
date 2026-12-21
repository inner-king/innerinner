#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Cucumber R v2 after the ceiling (teammate, 12-11; teammate 03:5x, a [post hoc] rule fixed before repeats 2 and 3 were known): the ceiling replay
# is repeated 3 times (ceilings_repeat_r1..3, same inputs); the original run (FAIL) does not count. 2 or more PASS of the 3 -> the FAIL bundle is MOVED
# to ceilings_fail_r1/ (not deleted), repeat 1's bundle (the first PASS, chosen before 2 and 3 were seen) is copied into ceilings/, and r_v2_go_r1.sh's
# steps from training on run unchanged. 1 or fewer -> stop (R v2 dropped, ham v2 next). Every record states "ceiling replay k/4 PASS (incl. the original)".
set -u
KEY=cucumber_recon_end60_v2
FV=${LOGS}/onearm_dice_policy/food_matrix_r1; D=${LOGS}/one_arm_elrobot/dice_runner
RB=${DATA}/simfoundry_train_20261210/train_food_${KEY}_436e58b_r1; WT=${REPO}
LB=${LOGS}/tofu_policy/envs/lerobot/bin; PY=${CONDA}/envs/simfoundry/bin/python
G=$RB/log/rv2_go.log
log() { echo "[$(date +%T)] $*" >> $G; }
gpu_free() { [ ! -e ${LOGS}/GPU_LOCK ] && [ -z "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ]; }
N=ceiling_food_${KEY}_436e58b_kitchen_mesh_seed0
until [ "$(grep -c '^repeat [23] ' $RB/log/ceiling_repeats.log 2>/dev/null)" = 2 ]; do sleep 30; done
P=0; for i in 1 2 3; do head -1 $FV/ceilings_repeat_r$i/$N.verdict.txt 2>/dev/null | grep -q '^PASS' && P=$((P+1)); done
log "ceiling repeats: $P/3 PASS -> ceiling replay $P/4 PASS (incl. the original FAIL)"
[ $P -ge 2 ] || { log "repeats PASS <= 1: R v2 stops (teammate rule)"; exit 7; }
head -1 $FV/ceilings_repeat_r1/$N.verdict.txt | grep -q '^PASS' || { log "repeat 1 is not PASS: stop"; exit 7; }
mkdir -p $FV/ceilings_fail_r1 && [ -z "$(ls $FV/ceilings_fail_r1)" ] || { log "ceilings_fail_r1 not empty: stop"; exit 7; }
mv $FV/ceilings/$N $FV/ceilings/$N.* $FV/ceilings_fail_r1/ || { log "move failed: stop"; exit 7; }
cp -a $FV/ceilings_repeat_r1/$N $FV/ceilings_repeat_r1/$N.* $FV/ceilings/ || { log "copy failed: stop"; exit 7; }
log "FAIL bundle moved to ceilings_fail_r1/; repeat 1 bundle copied to ceilings/ (verdict md5 $(md5sum < $FV/ceilings/$N.verdict.txt | cut -c1-32))"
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
DEMO=$(ls -d ${DATA}/simfoundry_train_20261210/food_runs/$KEY/${SERVER}/*_demo_s*_${SERVER}_*/ | head -1)setup.json
A=($KEY $WT kitchen_mesh $CK $RB/ds_food $RB/E_food.json v5b_visual)
cd $WT || exit 4
$FV/run_eval_food_r1.sh "${A[@]}" --dry-run > $RB/log/eval_dry.out 2>&1 || { log "dry-run failed: stop"; exit 2; }
python3 $FV/compare_eval_args_food_r1.py $RB/log/eval_dry.out $DEMO $(python3 -c "import json;print(json.load(open('$FV/food_rows_r1.json'))['rows']['$KEY']['args'])") > $RB/log/eval_cmp_food.out 2>&1 || { log "compare (row flags) DIFFER: stop"; exit 3; }
(cd /tmp && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 $PY -I $D/compare_eval_args_r2.py $RB/log/eval_dry.out $DEMO $WT) > $RB/log/eval_cmp_r2.out 2>&1 || { log "compare r2 (all keys) DIFFER: stop"; exit 3; }
log "dry-run + both compares ALL EQUAL; eval start"
$FV/run_eval_food_r1.sh "${A[@]}" > $RB/log/eval_run.out 2>&1; RC=$?
log "EVAL DONE rc=$RC"
