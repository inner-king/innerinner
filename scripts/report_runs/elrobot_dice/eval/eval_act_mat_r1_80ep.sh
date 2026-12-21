#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# R-A operational wrapper: sequential 4-background (80-ep) ACT evaluation via run_eval_r8.sh
# (local CPU ACT policy server on cpus 12-13 / 2 threads; NO --remote-port; NO retries).
# Usage:
#   eval_act_mat_r1_80ep.sh --dry-run [--ckpt PATH] [--ds PATH] [--ej PATH]
#   eval_act_mat_r1_80ep.sh --run     [--ckpt PATH] [--ds PATH] [--ej PATH]
set -euo pipefail

MODE=${1:-}
[ "$MODE" = "--dry-run" ] || [ "$MODE" = "--run" ] || { echo "usage: $0 --dry-run | --run [options]" >&2; exit 2; }
shift

WT=${REPO}
R8=${LOGS}/one_arm_elrobot/dice_runner/run_eval_r8.sh
EXPECTED_R8_MD5="427c6e1e822859791394ec230cae2ef3"
CKPT=${LOGS}/onearm_dice_policy/act_mat_r1/out/train/act_dicebase_main/checkpoints/100000/pretrained_model
DS=${LOGS}/onearm_dice_policy/train_mat_r1/ds_main
EJ=${LOGS}/onearm_dice_policy/train_mat_r1/e.json
OUT_LOG_DIR=${LOGS}/onearm_dice_policy/act_mat_r1_eval_r1
LOCK=${LOGS}/GPU_LOCK
BGS=(kitchen_mesh kitchen_p1 mailbox droid2_270)

while [ $# -gt 0 ]; do
  case "$1" in
    --ckpt) CKPT="$2"; shift 2 ;;
    --ds) DS="$2"; shift 2 ;;
    --ej) EJ="$2"; shift 2 ;;
    --out-log-dir) OUT_LOG_DIR="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

GOT_R8_MD5=$(md5sum "$R8" | awk '{print $1}')
[ "$GOT_R8_MD5" = "$EXPECTED_R8_MD5" ] || {
  echo "refused: run_eval_r8.sh md5 $GOT_R8_MD5 != expected $EXPECTED_R8_MD5" >&2; exit 2
}

if [ "$MODE" = "--dry-run" ]; then
  for bg in "${BGS[@]}"; do
    echo "=== DRY-RUN ACT bg=$bg ==="
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 19 taskset -c 12-13 \
      bash "$R8" "$WT" "$bg" "$CKPT" "$DS" "$EJ" v5b_visual \
      --knife-material realistic_stainless --robot-material white_painted --dry-run
  done
  exit 0
fi

[ ! -e "$OUT_LOG_DIR" ] || { echo "refused: $OUT_LOG_DIR already exists" >&2; exit 3; }
mkdir -p "$OUT_LOG_DIR"

for bg in "${BGS[@]}"; do
  if [ -e "$LOCK" ]; then
    echo "FAIL: GPU_LOCK present before $bg: $(cat "$LOCK" 2>/dev/null || true)" >&2
    exit 11
  fi
  elog="$OUT_LOG_DIR/eval_${bg}.log"
  sfile="$OUT_LOG_DIR/bg_${bg}_status.txt"
  t0=$(date +%s)
  rc=0
  bash "$R8" "$WT" "$bg" "$CKPT" "$DS" "$EJ" v5b_visual \
    --knife-material realistic_stainless --robot-material white_painted > "$elog" 2>&1 || rc=$?
  t1=$(date +%s)
  printf 'bg=%s eval_rc=%s eval_wall_s=%s end=%s\n' "$bg" "$rc" "$((t1 - t0))" "$(date '+%F %T %Z')" | tee "$sfile"
  if [ "$rc" -ne 0 ]; then
    echo "FAIL: stopping ACT eval wrapper after bg=$bg (rc=$rc; no retry)" >&2
    exit "$rc"
  fi
done
echo "[$(date '+%F %T %Z')] ALL 4 ACT BACKGROUNDS (80 EPS) COMPLETED rc=0"
