#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# E4 (12-17): ACT training seed 2 on ${SERVER}. = ${SERVER}_${SERVER}_prep_r1/train_launch_seed1_${SERVER}_r1.sh with the tag, --seed=2, the log names, the lock line and the wrapper path changed.
set -u
RB=${DATA}/simfoundry_train_20261210/train_main_realwrist_r1
WT=${REPO}
LB=${LOGS}/tofu_policy/envs/lerobot/bin
LOCK=${LOGS}/GPU_LOCK
mkdir -p $RB/log
[ -n "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ] && { echo "a GPU job is running: stop"; nvidia-smi --query-compute-apps=pid,name --format=csv,noheader; exit 2; }
AV_DATA=$(df -BG --output=avail /data | tail -1 | tr -dc 0-9); AV_ROOT=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
{ [ "$AV_DATA" -ge 15 ] && [ "$AV_ROOT" -ge 15 ]; } || { echo "/data ${AV_DATA} GB or / ${AV_ROOT} GB < 15 GB: stop"; exit 7; }
[ -e $RB/out/train/act_dicebase_main_seed2 ] && { echo "the run folder exists: stop (continue_dice.sh resumes)"; exit 3; }
[ "$(env -u GIT_DIR git -C $WT rev-parse HEAD)" = 9bcf90f3eeca081b3598c704a51020029b23ec1b ] && [ -z "$(env -u GIT_DIR git -C $WT status --porcelain --untracked-files=no)" ] || { echo "worktree not clean 9bcf90f: stop"; exit 4; }
[ "$(sha256sum $RB/e.json | cut -c1-64)" = 093b353eb2acc5a9c6df2a7ef2180c4eb246b553a23c1665f97d251cac3eb272 ] || { echo "e.json sha256 mismatch: stop"; exit 5; }
LINE="teammate | E4 ACT 학습 seed 2, 100k realwrist (train_main_realwrist_r1, ${SERVER}) | start $(date +%H:%M) | max 420 min"
( set -o noclobber; echo "$LINE" > $LOCK ) 2>/dev/null || { echo "GPU_LOCK held: $(cat $LOCK)"; exit 2; }
echo "$LINE" > $RB/log/train_gpu_lock_line_seed2.txt
{ echo "versions $(date +%F_%T)"; $LB/python -c "import lerobot, torch, sys; print('lerobot', getattr(lerobot, '__version__', '?'), 'torch', torch.__version__, 'cuda', torch.version.cuda, 'python', sys.version.split()[0])"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > $RB/log/train_versions_seed2.txt 2>&1
cd $WT/scripts/cutting/policy || exit 4
LEROBOT_BIN=$LB OUT_ROOT=$RB/out POLICY_DEVICE=cuda SAVE_FREQ=10000 setsid bash ${LOGS}/e4_act_seed2_20261217/train_wrapper_r1.sh "$LOCK" "$LINE" \
  base _main_seed2 $RB/ds_main 100000 32 --seed=2 > $RB/log/train_launch_seed2.out 2>&1 < /dev/null &
P=$!; echo "train wrapper pid $P (session leader; train_dice.sh is its child) $(date +%F_%T)" | tee -a $RB/log/train_seed2.pids
