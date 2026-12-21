#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# POLICY_ALT_DP_SMOLVLA_r1 (8b4113aa) evaluation on one server (teammate, 12-11): eval_chain_hw_r2.sh's steps per background (--check-ckpt -> --dry-run ->
# compare_eval_args_r2.py ALL EQUAL -> the evaluation), with the candidate's policy server started by this script first: alt_policy_server_r1.py (teammate
# PASS; policy_server.py unedited) on the CPU, so run_eval_r12.sh (which refuses a busy GPU) runs with --remote-port. The server is started after the GPU is
# empty and stopped (its own pid only) after each background. Any non-zero step stops the chain.
# usage: alt_eval_chain_r1.sh <diffusion|smolvla> <CKPT> <DS root> <port> <background> [<background> ...]
#   env: ALT_CPUS (default 12-19), ALT_THREADS (default 8), ALT_PYTHONPATH (diffusion: ${DATA}/dp_eval_pylib_r1), ALT_HF_HOME (smolvla).
# Logs: dice_runner/eval_alt_r1/<pol>_<bg>.{check,dry,cmp,server,run}.out and eval_alt_r1/chain_<pol>.log.
set -u
POL=$1; CK=$2; DS=$3; PORT=$4; shift 4
H=${LOGS}/one_arm_elrobot/dice_runner; L=$H/eval_alt_r1; mkdir -p $L; C=$L/chain_$POL.log
WT=${REPO}; RB=${DATA}/simfoundry_train_20261210/train_main_realwrist_r1
LPY=${LOGS}/tofu_policy/envs/lerobot/bin/python
DICE_TASK="dice the tofu on the board into a grid of cubes"
CPUS=${ALT_CPUS:-12-19}; TH=${ALT_THREADS:-8}
case $POL in diffusion|smolvla) ;; *) echo "policy $POL: diffusion or smolvla" >&2; exit 1 ;; esac
cd $H || exit 1
step() { echo "[$(date +%F_%T)] $*" >> $C; }
gpu_free() { [ ! -e ${LOGS}/GPU_LOCK ] && [ -z "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ]; }
SRV=""
trap '[ -n "$SRV" ] && kill $SRV 2>/dev/null' EXIT
step "chain start pid $$ policy $POL ckpt $CK ds $DS port $PORT cpus $CPUS threads $TH backgrounds $*"
for BG in "$@"; do
  A=("$WT" "$BG" "$CK" "$DS" $RB/e.json v5b_visual
     --knife-material realistic_stainless --robot-material white_painted
     --wrist-mount-json ${LOGS}/one_arm_elrobot/placement/wrist_mount_real_20261208.json
     --wrist-focal-mm 17.07221546875 --wrist-render-16-9-resize --remote-port $PORT)
  [ $POL = smolvla ] && A+=(--task "$DICE_TASK")
  LC_ALL=C CUDA_VISIBLE_DEVICES= bash run_eval_r12.sh "${A[@]}" --check-ckpt > $L/${POL}_$BG.check.out 2>&1; rc=$?; step "$BG check-ckpt rc=$rc $(grep -o 'ck_md5=[0-9a-f]* dataset_match=[^ ]*' $L/${POL}_$BG.check.out)"; [ $rc -eq 0 ] || exit 21
  LC_ALL=C CUDA_VISIBLE_DEVICES= bash run_eval_r12.sh "${A[@]}" --dry-run > $L/${POL}_$BG.dry.out 2>&1; rc=$?; step "$BG dry-run rc=$rc"; [ $rc -eq 0 ] || exit 22
  (cd /tmp && CUDA_VISIBLE_DEVICES= ${CONDA}/envs/simfoundry/bin/python -I $H/compare_eval_args_r2.py $L/${POL}_$BG.dry.out $H/eval_compare_setups_r1/$BG.setup.json "$WT") > $L/${POL}_$BG.cmp.out 2>&1; rc=$?
  step "$BG compare rc=$rc $(tail -1 $L/${POL}_$BG.cmp.out | cut -c1-120)"; [ $rc -eq 0 ] || exit 23
  until gpu_free; do sleep 30; done
  SA=(--ckpt "$CK" --port $PORT --device cpu); [ $POL = smolvla ] && SA+=(--task "$DICE_TASK")
  ( cd /tmp; export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH HF_HUB_OFFLINE=1
    [ -n "${ALT_PYTHONPATH:-}" ] && export PYTHONPATH=$ALT_PYTHONPATH
    [ -n "${ALT_HF_HOME:-}" ] && export HF_HOME=$ALT_HF_HOME
    exec taskset -c $CPUS $LPY $H/alt_policy_server_r1.py $WT "${SA[@]}" ) > $L/${POL}_$BG.server.out 2>&1 &
  SRV=$!
  for i in $(seq 120); do grep -q '^ready' $L/${POL}_$BG.server.out && break; kill -0 $SRV 2>/dev/null || break; sleep 2; done
  grep -q '^ready' $L/${POL}_$BG.server.out || { step "$BG server not ready: $(tail -2 $L/${POL}_$BG.server.out | tr '\n' ' ' | cut -c1-200)"; exit 25; }
  step "$BG server pid $SRV ready ($(grep -m1 '^type' $L/${POL}_$BG.server.out)); evaluation start"
  LC_ALL=C bash run_eval_r12.sh "${A[@]}" > $L/${POL}_$BG.run.out 2>&1; rc=$?
  kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; SRV=""
  step "$BG evaluation end rc=$rc $(grep -m1 'mean inference' $L/${POL}_$BG.server.out)"; [ $rc -eq 0 ] || exit 24
done
step "chain done"
