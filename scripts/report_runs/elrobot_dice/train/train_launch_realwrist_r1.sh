#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# TRAIN_LAUNCH_20261210_r2 section 6.1 (teammate, 12-10): ACT 100k on the realwrist dataset, ${SERVER} GPU. Run only after phase 5's end checks and both 5a ceilings PASS.
set -u
RB=${DATA}/simfoundry_train_20261210/train_main_realwrist_r1
WT=${REPO}
LB=${LOGS}/tofu_policy/envs/lerobot/bin
LOCK=${LOGS}/GPU_LOCK
[ -n "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ] && { echo "a GPU job is running: stop"; exit 2; }
AV_DATA=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9); [ "$AV_DATA" -ge 15 ] || { echo "/data < 15 GB: stop"; exit 7; }
[ -e $RB/out/train/act_dicebase_main ] && { echo "the run folder exists: stop (continue_dice.sh resumes)"; exit 3; }
LINE="teammate | ACT 본 학습 100k realwrist (train_main_realwrist_r1) | start $(date +%H:%M) | max 420 min"
( set -o noclobber; echo "$LINE" > $LOCK ) 2>/dev/null || { echo "GPU_LOCK held: $(cat $LOCK)"; exit 2; }
echo "$LINE" > $RB/log/train_gpu_lock_line.txt
{ echo "versions $(date +%F_%T)"; $LB/python -c "import lerobot, torch, sys; print('lerobot', getattr(lerobot, '__version__', '?'), 'torch', torch.__version__, 'cuda', torch.version.cuda, 'python', sys.version.split()[0])"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > $RB/log/train_versions.txt 2>&1
cd $WT/scripts/cutting/policy || exit 4
LEROBOT_BIN=$LB OUT_ROOT=$RB/out POLICY_DEVICE=cuda SAVE_FREQ=10000 setsid bash train_dice.sh base _main $RB/ds_main 100000 32 > $RB/log/train_launch.out 2>&1 < /dev/null &
P=$!; echo "train pid $P $(date +%F_%T)" | tee -a $RB/log/train.pids
