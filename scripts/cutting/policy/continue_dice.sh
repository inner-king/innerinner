#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Resumes a dicing ACT run that train_dice.sh started, from its last checkpoint (the optimizer state, the step and the rng come from it):
#   continue_dice.sh <run folder: $OUT_ROOT/train/act_dice<variant><tag>> [total steps]
# Without total steps the run goes on to the steps its train_config.json names (a run cut off by a lost machine); with them, to that many.
# The same folder, so the new checkpoints land next to the old ones, and the same log, appended to: $OUT_ROOT/train_dice<variant><tag>.log,
# a line saying where it resumed from, then lerobot-train's output, then TRAIN-dice<variant><tag>-RESUME-DONE rc=<n>.
# LEROBOT_BIN as train_dice.sh. As research 3's colab/continue_dice.sh, which took the checkpoint by its step.
set -u
D=${1:?usage: continue_dice.sh <run folder> [total steps]}
STEPS=${2:-}
B=${LEROBOT_BIN:-/root/miniforge3/envs/lerobot/bin}
D=$(realpath -m -- "$D")
NAME=$(basename -- "$D")
CFG="$D/checkpoints/last/pretrained_model/train_config.json"
if [[ "$NAME" != act_dice* ]] || [ "$(basename -- "$(dirname -- "$D")")" != train ]; then
  echo "continue_dice.sh: $D is not a train_dice.sh run folder (<root>/train/act_dice<variant><tag>): refused" >&2; exit 2
fi
if [ ! -f "$CFG" ]; then
  echo "continue_dice.sh: $CFG is not there: the run has no checkpoint to resume from (a new run is train_dice.sh): refused" >&2; exit 2
fi
if [ -n "$STEPS" ] && ! [[ "$STEPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "continue_dice.sh: total steps '$STEPS' is not a positive whole number: refused" >&2; exit 2
fi
RUN=${NAME#act_}  # dice<variant><tag>
LOGF="$(dirname -- "$(dirname -- "$D")")/train_$RUN.log"
FROM=$(readlink -- "$D/checkpoints/last" || echo last)
echo "RESUME from checkpoint $FROM of $D, to ${STEPS:-the configured} steps $(date '+%F %T')" >> "$LOGF"
EXTRA=()
[ -n "$STEPS" ] && EXTRA+=(--steps="$STEPS")
"$B/lerobot-train" --config_path="$CFG" --resume=true "${EXTRA[@]}" >> "$LOGF" 2>&1
echo "TRAIN-$RUN-RESUME-DONE rc=$? $(date +%T)" >> "$LOGF"
