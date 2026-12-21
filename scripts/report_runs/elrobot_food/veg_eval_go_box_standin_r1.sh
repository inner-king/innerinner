#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Cucumber-box stand-in evaluation, 20 episodes (seeds 900-919, kitchen_mesh) on ${SERVER} (teammate, 12-10; VEG_EVAL_RULE r2): waits for the training's DONE rc=0 line,
# then run_eval_veg_box_standin_r1.sh (e370cd8d) --dry-run with the demonstrations' materials and wrist camera, compare_eval_args_r1.py (e86aa594) against a demo
# chunk's setup.json, and only on ALL EQUAL the real run. Every step's output in RB/log/eval_*.
set -u
L=${LOGS}; RB=${DATA}/simfoundry_train_20261210/train_veg_box_standin_r1; V=$L/onearm_dice_policy/veg_pilot_r1
WT=${REPO}
TL=$RB/out/train_dicebase_box_standin.log
CK=$RB/out/train/act_dicebase_box_standin/checkpoints/last/pretrained_model
DEMO_SETUP=$V/runs/demo_box_standin_s00006_${SERVER}_20261210_145048/setup.json
OPTS=(--knife-material realistic_stainless --robot-material white_painted --wrist-mount-json $L/one_arm_elrobot/placement/wrist_mount_real_20261208.json
      --wrist-focal-mm 17.07221546875 --wrist-render-16-9-resize)
until grep -q 'TRAIN-dicebase_box_standin-DONE' $TL 2>/dev/null; do sleep 30; done
grep -q 'TRAIN-dicebase_box_standin-DONE rc=0' $TL || { echo "[$(date +%T)] training DONE rc != 0: stop" >> $RB/log/eval_go.log; exit 1; }
sleep 90  # the lock release watcher polls every 60 s
echo "[$(date +%T)] training done; ckpt $(readlink -f $CK)" >> $RB/log/eval_go.log
cd $WT || exit 4
export LC_ALL=C VEG_LPY=${CONDA}/envs/r3_lerobot/bin/python
A=($WT kitchen_mesh $CK $RB/ds_box_standin $RB/E_box_standin.json v5b_visual "${OPTS[@]}")
$V/run_eval_veg_box_standin_r1.sh "${A[@]}" --dry-run > $RB/log/eval_dry.out 2>&1 || { echo "[$(date +%T)] dry-run failed: stop" >> $RB/log/eval_go.log; exit 2; }
python3 $L/one_arm_elrobot/dice_runner/compare_eval_args_r1.py $RB/log/eval_dry.out $DEMO_SETUP > $RB/log/eval_compare.out 2>&1 || { echo "[$(date +%T)] compare DIFFER: stop" >> $RB/log/eval_go.log; exit 3; }
echo "[$(date +%T)] dry-run + compare ALL EQUAL; eval start" >> $RB/log/eval_go.log
$V/run_eval_veg_box_standin_r1.sh "${A[@]}" > $RB/log/eval_run.out 2>&1; RC=$?
echo "[$(date +%T)] EVAL DONE rc=$RC" >> $RB/log/eval_go.log
