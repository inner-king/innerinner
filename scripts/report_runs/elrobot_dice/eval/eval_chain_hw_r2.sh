#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Tonight's tofu evaluation on one server (a team member, 12-10; EVAL_DISTRIBUTION_20261210_r2_ko.md 87b2d8b0, its "명령" section verbatim):
# for each background in order: run_eval_r12.sh --check-ckpt -> --dry-run -> compare_eval_args_r2.py (ALL EQUAL; r2 = parsed-args compare, teammate 12-10 21:3x) -> the evaluation (foreground);
# any non-zero step stops the chain (no retry here: a crash is re-run only on the teammate's decision, since the eval folder name is fixed).
# usage (on the server, under setsid): eval_chain_hw_r2.sh <tag main|seed1> <work tree> <CKPT> <background> [<background> ...]
# Logs: dice_runner/eval_hw_r2/<tag>_<bg>.{check,dry,cmp,run}.out and eval_hw_r2/chain_<tag>.log (one line per step: rc and time).
set -u
TAG=$1; WT=$2; CK=$3; shift 3
H=${LOGS}/one_arm_elrobot/dice_runner; L=$H/eval_hw_r2; mkdir -p $L; C=$L/chain_$TAG.log
RB=${DATA}/simfoundry_train_20261210/train_main_realwrist_r1
cd $H || exit 1
step() { echo "[$(date +%F_%T)] $*" >> $C; }
step "chain start pid $$ tag $TAG tree $WT ckpt $CK backgrounds $*"
for BG in "$@"; do
  A=("$WT" "$BG" "$CK" $RB/ds_main $RB/e.json v5b_visual
     --knife-material realistic_stainless --robot-material white_painted
     --wrist-mount-json ${LOGS}/one_arm_elrobot/placement/wrist_mount_real_20261208.json
     --wrist-focal-mm 17.07221546875 --wrist-render-16-9-resize)
  LC_ALL=C bash run_eval_r12.sh "${A[@]}" --check-ckpt > $L/${TAG}_$BG.check.out 2>&1; rc=$?; step "$BG check-ckpt rc=$rc"; [ $rc -eq 0 ] || exit 21
  LC_ALL=C bash run_eval_r12.sh "${A[@]}" --dry-run > $L/${TAG}_$BG.dry.out 2>&1; rc=$?; step "$BG dry-run rc=$rc"; [ $rc -eq 0 ] || exit 22
  CUDA_VISIBLE_DEVICES= ${CONDA}/envs/simfoundry/bin/python -I compare_eval_args_r2.py $L/${TAG}_$BG.dry.out eval_compare_setups_r1/$BG.setup.json "$WT" > $L/${TAG}_$BG.cmp.out 2>&1; rc=$?
  step "$BG compare rc=$rc $(head -1 $L/${TAG}_$BG.cmp.out)"; [ $rc -eq 0 ] || exit 23
  step "$BG evaluation start"
  LC_ALL=C bash run_eval_r12.sh "${A[@]}" > $L/${TAG}_$BG.run.out 2>&1; rc=$?
  step "$BG evaluation end rc=$rc"; [ $rc -eq 0 ] || exit 24
done
step "chain done"
