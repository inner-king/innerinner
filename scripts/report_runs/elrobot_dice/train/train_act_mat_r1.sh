#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# R-A operational wrapper: local RTX 3060 ACT 100k training on train_mat_r1/ds_main
# via unchanged scripts/cutting/policy/train_dice.sh (md5 6c68b48c464ec8fc9d21dcf131795c6e).
# Usage:
#   train_act_mat_r1.sh --dry-run
#   train_act_mat_r1.sh --run
set -euo pipefail

MODE=${1:-}
[ "$MODE" = "--dry-run" ] || [ "$MODE" = "--run" ] || { echo "usage: $0 --dry-run | --run" >&2; exit 2; }

WT=${REPO}
TRAIN_SH="$WT/scripts/cutting/policy/train_dice.sh"
EXPECTED_TRAIN_MD5="6c68b48c464ec8fc9d21dcf131795c6e"
LEROBOT_BIN=${LOGS}/tofu_policy/envs/lerobot/bin
DS_ROOT=${LOGS}/onearm_dice_policy/train_mat_r1/ds_main
OUT_BASE=${LOGS}/onearm_dice_policy/act_mat_r1
OUT_ROOT="$OUT_BASE/out"
RUN_DIR="$OUT_ROOT/train/act_dicebase_main"
LOCK=${LOGS}/GPU_LOCK
MIN_DISK_GB=15

# Verify train_dice.sh MD5 matches train_main 100k (ab2b39b == a3012cb)
GOT_MD5=$(md5sum "$TRAIN_SH" | awk '{print $1}')
[ "$GOT_MD5" = "$EXPECTED_TRAIN_MD5" ] || {
  echo "refused: train_dice.sh md5 $GOT_MD5 != expected $EXPECTED_TRAIN_MD5" >&2; exit 2
}
[ -d "$DS_ROOT/dice_base/meta" ] || { echo "refused: dataset missing at $DS_ROOT/dice_base" >&2; exit 2; }
[ ! -e "$OUT_BASE" ] || { echo "refused: output directory already exists: $OUT_BASE" >&2; exit 3; }

LEROBOT_CMD="$LEROBOT_BIN/lerobot-train --dataset.repo_id=local/dice_base --dataset.root=$DS_ROOT/dice_base --policy.type=act --policy.push_to_hub=false --policy.device=cuda --policy.chunk_size=40 --policy.n_action_steps=20 --output_dir=$RUN_DIR --steps=100000 --batch_size=32 --save_freq=10000 --log_freq=200 --wandb.enable=false --seed=0 --num_workers=10 --dataset.image_transforms.enable=true"

if [ "$MODE" = "--dry-run" ]; then
  echo "DRY-RUN train_act_mat_r1.sh"
  echo "  train_dice.sh=$TRAIN_SH md5=$GOT_MD5"
  echo "  out_base=$OUT_BASE (unused) run_dir=$RUN_DIR"
  echo "  env: LEROBOT_BIN=$LEROBOT_BIN OUT_ROOT=$OUT_ROOT POLICY_DEVICE=cuda SAVE_FREQ=10000"
  echo "  wrapper_call: bash $TRAIN_SH base _main $DS_ROOT 100000 32"
  echo "  lerobot_cmd: $LEROBOT_CMD"
  exit 0
fi

# Real execution preflight: disk >= 15 GB, nvidia-smi compute apps empty, GPU_LOCK noclobber + owner trap
AVAIL_GB=$(df -BG --output=avail ${LOGS} | tail -n 1 | tr -dc '0-9')
[ "${AVAIL_GB:-0}" -ge "$MIN_DISK_GB" ] || {
  echo "refused: available disk ${AVAIL_GB} GB < ${MIN_DISK_GB} GB" >&2; exit 4
}
COMPUTE_APPS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]')
[ -z "$COMPUTE_APPS" ] || {
  echo "refused: GPU compute apps active: $COMPUTE_APPS" >&2; exit 5
}

LOCKLINE="teammate | R-A ACT 100k train_mat_r1 (act_dicebase_main) | start $(date +%H:%M) | pid $$"
if ! ( set -o noclobber; echo "$LOCKLINE" > "$LOCK" ) 2>/dev/null; then
  echo "refused: GPU_LOCK held: $(cat "$LOCK" 2>/dev/null || true)" >&2; exit 6
fi
cleanup() {
  [ "$(cat "$LOCK" 2>/dev/null || true)" = "$LOCKLINE" ] && rm -f "$LOCK"
}
trap cleanup EXIT INT TERM

mkdir -p "$OUT_BASE"
PID_FILE="$OUT_BASE/act_mat_r1_train.pid"
EXIT_FILE="$OUT_BASE/act_mat_r1_train.exit"
WRAP_LOG="$OUT_BASE/act_mat_r1_wrapper.log"

set +e
setsid env LEROBOT_BIN="$LEROBOT_BIN" OUT_ROOT="$OUT_ROOT" POLICY_DEVICE=cuda SAVE_FREQ=10000 \
  bash "$TRAIN_SH" base _main "$DS_ROOT" 100000 32 > "$WRAP_LOG" 2>&1 &
CPID=$!
echo "$CPID" > "$PID_FILE"
wait "$CPID"
RC=$?
set -e
printf 'rc=%s pid=%s end=%s\n' "$RC" "$CPID" "$(date '+%F %T %Z')" > "$EXIT_FILE"
exit "$RC"
