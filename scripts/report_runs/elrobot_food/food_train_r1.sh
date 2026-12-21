#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# FOOD MATRIX ACT (teammate, 12-10; FOOD_MATRIX_PILOT_r2): the box stand-in's training (veg_pilot_r1/veg_train_launch_box_standin_r1.sh 9804dc9e + its lock release)
# for one food row: RB = ${DATA}/simfoundry_train_20261210/train_food_<key>_<commit7>_r1 (food_phase5_r1.sh's), dataset RB/ds_food, ACT batch 32, 20k steps, SAVE_FREQ 10000
# -> 010000, 020000, output RB/out/train/act_dicebase_food. The lerobot bin folder is given (FOOD_LB, e.g. ${SERVER} ${CONDA}/envs/r3_lerobot/bin),
# never defaulted, and its lerobot-train shebang must resolve (12-10: a dangling shebang gave rc 126 for 14 min). The GPU_LOCK line is released by a background
# watcher when the DONE line appears, only if the lock still holds the training's own line.
# Run after food_phase5_r1.sh's end checks and the food ceiling PASS (ceiling_food_r1.sh).
# usage: FOOD_LB=<lerobot bin> food_train_r1.sh <row key>
set -u
KEY=${1:?row key}
C7=$(python3 -I -c "import json,sys; print((json.load(open(sys.argv[1]))['rows'][sys.argv[2]].get('commit') or '9bcf90f')[:7])" ${LOGS}/onearm_dice_policy/food_matrix_r1/food_rows_r1.json "$KEY") || { echo "no row $KEY"; exit 1; }
RBV=${DATA}/simfoundry_train_20261210/train_food_${KEY}_${C7}_r1  # the RB names the commit, as food_phase5_r1.sh
read -r ROW_TREE ROW_COMMIT < <(python3 -I -c "import json,sys; r=json.load(open(sys.argv[1]))['rows'][sys.argv[2]]; print(r.get('tree') or '-', r.get('commit') or '-')" ${LOGS}/onearm_dice_policy/food_matrix_r1/food_rows_r1.json "$KEY")
WT=${REPO}; [ "$ROW_COMMIT" != - ] && WT=$ROW_TREE  # one tree per food (teammate 17:3x)
[ "$(env -u GIT_DIR git -C $WT rev-parse HEAD | cut -c1-7)" = "$C7" ] && [ -z "$(env -u GIT_DIR git -C $WT status --porcelain --untracked-files=no)" ] || { echo "$WT is not $C7, clean: stop"; exit 4; }
LB=${FOOD_LB:?FOOD_LB = the lerobot env bin folder}; LOCK=${LOGS}/GPU_LOCK
FV=${LOGS}/onearm_dice_policy/food_matrix_r1
[ -d $RBV/ds_food/dice_base ] && [ ! -e $RBV/ds_food/dice_base/meta/smoke.json ] || { echo "no RB/ds_food/dice_base (run food_phase5_r1.sh first)"; exit 6; }
[ -x $LB/python ] && [ -x $LB/lerobot-train ] || { echo "no $LB/python or lerobot-train"; exit 6; }
SB=$(head -1 $LB/lerobot-train | sed 's/^#!//' | cut -d' ' -f1); [ -x "$SB" ] || { echo "lerobot-train shebang $SB does not resolve: stop"; exit 6; }
C=$(ls $FV/ceilings/ceiling_food_${KEY}_*_kitchen_mesh_seed*.verdict.txt 2>/dev/null); [ "$(echo "$C" | grep -c .)" = 1 ] && head -1 "$C" | grep -q '^PASS' || { echo "the food ceiling verdict is not one PASS ($C): stop"; exit 10; }
[ -n "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ] && { echo "a GPU job is running: stop"; exit 2; }
AV=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9); [ "$AV" -ge 15 ] || { echo "/data < 15 GB: stop"; exit 7; }
[ -e $RBV/out/train/act_dicebase_food ] && { echo "the run folder exists: stop"; exit 3; }
mkdir -p $RBV/log
LINE="teammate | 음식 $KEY ACT 20k (train_food_${KEY}_r1) | start $(date +%H:%M) | max 120 min"
( set -o noclobber; echo "$LINE" > $LOCK ) 2>/dev/null || { echo "GPU_LOCK held: $(cat $LOCK)"; exit 2; }
echo "$LINE" > $RBV/log/train_gpu_lock_line.txt
{ echo "versions $(date +%F_%T) ceiling $C"; $LB/python -c "import lerobot, torch, sys; print('lerobot', getattr(lerobot, '__version__', '?'), 'torch', torch.__version__, 'cuda', torch.version.cuda, 'python', sys.version.split()[0])"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > $RBV/log/train_versions.txt 2>&1
cd $WT/scripts/cutting/policy || { rm -f $LOCK; exit 4; }
LEROBOT_BIN=$LB OUT_ROOT=$RBV/out POLICY_DEVICE=cuda SAVE_FREQ=10000 setsid bash train_dice.sh base _food $RBV/ds_food 20000 32 > $RBV/log/train_launch.out 2>&1 < /dev/null &
echo "train pid $! $(date +%F_%T)" | tee -a $RBV/log/train.pids
L=$RBV/out/train_dicebase_food.log
setsid bash -c "until grep -q 'TRAIN-dicebase_food-DONE' $L 2>/dev/null; do sleep 60; done
if [ \"\$(cat $LOCK 2>/dev/null)\" = \"\$(cat $RBV/log/train_gpu_lock_line.txt)\" ]; then rm -f $LOCK; echo \"[\$(date +%F_%T)] released the training's GPU_LOCK line (\$(grep -o 'DONE rc=[0-9]*' $L | tail -1))\" >> $RBV/log/train_lock_release.log
else echo \"[\$(date +%F_%T)] lock holds another line, left as is: \$(cat $LOCK 2>/dev/null)\" >> $RBV/log/train_lock_release.log; fi" > /dev/null 2>&1 < /dev/null &
echo "lock release watcher pid $!" | tee -a $RBV/log/train.pids
