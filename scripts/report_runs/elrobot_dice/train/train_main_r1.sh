#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Main ACT training launcher (TRAIN_RUNBOOK r6 §6):
#   - Requires >= 15 GB free on /
#   - Requires idle GPU (nvidia-smi ignoring comfy/ollama)
#   - Acquires GPU_LOCK via noclobber with exact line:
#       "teammate | ACT 본 학습 100k | start HH:MM | max 420 min"
#     and releases it in EXIT trap ONLY when the lock still holds this script's exact line
#   - Runs train_dice.sh base _main $RB/ds_main 100000 32 (no taskset, SAVE_FREQ=10000, POLICY_DEVICE=cuda)
#   - Records training PID ($RB/log/train.pids), exit code, and 100000 model.safetensors md5 ($RB/log/ckpt.md5).
#
# usage: train_main_r1.sh
set -u

RB=${TM_RB:-${LOGS}/onearm_dice_policy/train_main}
WT=${TM_WT:-${REPO}}
LB=${TM_LB:-${LOGS}/tofu_policy/envs/lerobot/bin}
LOCK=${TM_LOCK:-${LOGS}/GPU_LOCK}
MIN_AVAIL_GB=${TM_MIN_AVAIL_GB:-15}
STEPS=${TM_STEPS:-100000}
BATCH=${TM_BATCH:-32}
SAVE_FREQ=${TM_SAVE_FREQ:-10000}
DEVICE=${TM_DEVICE:-cuda}

mkdir -p "$RB/log"
LOG="$RB/log/train_main_r1.log"

# Disk check (>= 15 GB)
AVAIL_GB=${TM_FAKE_AVAIL_GB:-$(df -BG --output=avail / | tail -n 1 | tr -dc 0-9)}
echo "avail ${AVAIL_GB} GB" | tee -a "$LOG"
if [ -z "$AVAIL_GB" ] || [ "$AVAIL_GB" -lt "$MIN_AVAIL_GB" ]; then
  echo "디스크 남은 공간 ${AVAIL_GB:-?} GB < ${MIN_AVAIL_GB} GB: 학습을 시작하지 않아요" | tee -a "$LOG" >&2
  exit 7
fi

# Dataset and run-dir sanity checks
[ -f "$RB/ds_main/dice_base/meta/info.json" ] || { echo "missing dataset $RB/ds_main/dice_base/meta/info.json" | tee -a "$LOG" >&2; exit 6; }
[ ! -e "$RB/ds_main/dice_base/meta/smoke.json" ] || { echo "refused: ds_main has smoke.json" | tee -a "$LOG" >&2; exit 6; }
[ ! -e "$RB/ds_main/dice_base/meta/holdout.json" ] || { echo "refused: ds_main has holdout.json" | tee -a "$LOG" >&2; exit 6; }
[ ! -e "$RB/out/train/act_dicebase_main" ] || { echo "refused: $RB/out/train/act_dicebase_main already exists (use continue_dice.sh)" | tee -a "$LOG" >&2; exit 3; }
[ -f "$WT/scripts/cutting/policy/train_dice.sh" ] || { echo "missing train_dice.sh in $WT" | tee -a "$LOG" >&2; exit 6; }

# GPU idle check
if [ -z "${TM_SKIP_GPU_CHECK:-}" ]; then
  BUSY=$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama' || true)
  if [ -n "$BUSY" ]; then
    echo "GPU is busy: $BUSY" | tee -a "$LOG" >&2
    exit 2
  fi
fi

# Acquire GPU_LOCK (noclobber, owner-checked trap release)
LOCKLINE="teammate | ACT 본 학습 100k | start $(date +%H:%M) | max 420 min"
if ! ( set -o noclobber; echo "$LOCKLINE" > "$LOCK" ) 2>/dev/null; then
  echo "GPU_LOCK held: $(cat "$LOCK" 2>/dev/null)" | tee -a "$LOG" >&2
  exit 2
fi
trap '[ "$(cat "$LOCK" 2>/dev/null)" = "$LOCKLINE" ] && rm -f "$LOCK"' EXIT

echo "train_main_r1 start $(date +%F_%T) WT=$WT RB=$RB steps=$STEPS batch=$BATCH save_freq=$SAVE_FREQ device=$DEVICE" >> "$LOG"
echo "lock: $(cat "$LOCK")" >> "$LOG"

(cd "$WT/scripts/cutting/policy" && \
  LEROBOT_BIN="$LB" OUT_ROOT="$RB/out" POLICY_DEVICE="$DEVICE" SAVE_FREQ="$SAVE_FREQ" \
  bash train_dice.sh base _main "$RB/ds_main" "$STEPS" "$BATCH") >> "$RB/log/train_launch.out" 2>&1 &
TRAIN_PID=$!
echo "train pid $TRAIN_PID $(date +%F_%T)" | tee -a "$RB/log/train.pids" >> "$LOG"
wait "$TRAIN_PID"
TRAIN_RC=$?
echo "train pid $TRAIN_PID exit=$TRAIN_RC $(date +%F_%T)" >> "$LOG"

TRAIN_LOG="$RB/out/train_dicebase_main.log"
DONE_LINE=$(tail -n 1 "$TRAIN_LOG" 2>/dev/null || true)
echo "train_log_tail: $DONE_LINE" >> "$LOG"

STEP_PAD=$(printf '%06d' "$STEPS")
CKPT_MODEL="$RB/out/train/act_dicebase_main/checkpoints/$STEP_PAD/pretrained_model/model.safetensors"
if [ "$TRAIN_RC" -eq 0 ] && printf '%s\n' "$DONE_LINE" | grep -q "TRAIN-dicebase_main-DONE rc=0" && [ -f "$CKPT_MODEL" ]; then
  md5sum "$CKPT_MODEL" | tee "$RB/log/ckpt.md5" >> "$LOG"
  echo "train_main_r1 DONE rc=0 $(date +%F_%T)" >> "$LOG"
  exit 0
else
  echo "train_main_r1 FAILED train_rc=$TRAIN_RC done_line=[$DONE_LINE] ckpt_exists=$([ -f "$CKPT_MODEL" ] && echo 1 || echo 0) $(date +%F_%T)" >> "$LOG"
  exit 1
fi
