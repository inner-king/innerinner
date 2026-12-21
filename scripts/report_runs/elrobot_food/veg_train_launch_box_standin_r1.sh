#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Cucumber-material BOX STAND-IN ACT (VEG_EVAL_RULE r2): ${SERVER}, r3_lerobot, ACT batch 32, 20k steps (the tofu settings but the steps), SAVE_FREQ 10000 -> 010000, 020000.
# Run after veg_phase5_box_standin_r1.sh's end checks and the veg ceiling PASS. The 1000-step stop decision (20k or 10k by 18:45) is written by the caller.
set -u
RBV=${DATA}/simfoundry_train_20261210/train_veg_box_standin_r1
WT=${REPO}; LB=${CONDA}/envs/r3_lerobot/bin; LOCK=${LOGS}/GPU_LOCK
[ -n "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ] && { echo "a GPU job is running: stop"; exit 2; }
AV=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9); [ "$AV" -ge 15 ] || { echo "/data < 15 GB: stop"; exit 7; }
[ -e $RBV/out/train/act_dicebase_box_standin ] && { echo "the run folder exists: stop"; exit 3; }
LINE="teammate | 야채 box_standin ACT 20k (train_veg_box_standin_r1) | start $(date +%H:%M) | max 120 min"
( set -o noclobber; echo "$LINE" > $LOCK ) 2>/dev/null || { echo "GPU_LOCK held: $(cat $LOCK)"; exit 2; }
echo "$LINE" > $RBV/log/train_gpu_lock_line.txt
{ echo "versions $(date +%F_%T)"; $LB/python -c "import lerobot, torch, sys; print('lerobot', getattr(lerobot, '__version__', '?'), 'torch', torch.__version__, 'cuda', torch.version.cuda, 'python', sys.version.split()[0])"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > $RBV/log/train_versions.txt 2>&1
cd $WT/scripts/cutting/policy || exit 4
LEROBOT_BIN=$LB OUT_ROOT=$RBV/out POLICY_DEVICE=cuda SAVE_FREQ=10000 setsid bash train_dice.sh base _box_standin $RBV/ds_box_standin 20000 32 > $RBV/log/train_launch.out 2>&1 < /dev/null &
echo "train pid $! $(date +%F_%T)" | tee -a $RBV/log/train.pids
