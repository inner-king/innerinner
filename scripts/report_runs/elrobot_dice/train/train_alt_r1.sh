#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# The two policy candidates of POLICY_ALT_DP_SMOLVLA_r1 (8b4113aa; teammate, 12-10): train_dice.sh's data side unchanged (the same dataset root layout,
# its smoke / holdout refusals, --seed=0 --num_workers=10 --dataset.image_transforms.enable=true --log_freq=200 --wandb.enable=false), the policy side
# LeRobot's defaults: diffusion = --policy.type=diffusion; smolvla = --policy.path=lerobot/smolvla_base. Nothing ACT-specific (no chunk_size /
# n_action_steps). Steps and batch are given (decided and written down before the run: the 500-step rule, the 12 GB batch rule).
# usage: LEROBOT_BIN=<bin> HF_HOME=<cache> train_alt_r1.sh <diffusion|smolvla> <tag> <dataset dice_base folder> <out root> <steps> <batch> <save_freq>
# Output <out root>/train/<policy>_<tag>, log <out root>/train_<policy>_<tag>.log, last line TRAIN-<policy>_<tag>-DONE rc=<n>.
set -u
POL=$1; TAG=$2; DS=$3; O=$4; STEPS=$5; BATCH=$6; SAVE=$7
B=${LEROBOT_BIN:?LEROBOT_BIN}
case "$POL" in
  diffusion) PA=(--policy.type=diffusion) ;;
  smolvla) PA=(--policy.path=lerobot/smolvla_base --policy.load_vlm_weights=false
               --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}') ;;  # the full weights (the VLM included) come from smolvla_base; true would fetch SmolVLM2-500M (~1 GB, not approved)
  *) echo "policy: diffusion or smolvla" >&2; exit 2 ;;
esac
[[ "$TAG" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "tag: letters, digits, _ . - only" >&2; exit 2; }
for v in "$STEPS" "$BATCH" "$SAVE"; do [[ "$v" =~ ^[1-9][0-9]*$ ]] || { echo "steps/batch/save_freq must be positive integers" >&2; exit 2; }; done
[ -f "$DS/meta/info.json" ] || { echo "no dataset at $DS" >&2; exit 2; }
[ -e "$DS/meta/smoke.json" ] && { echo "$DS is a smoke dataset: refused" >&2; exit 2; }
[ -e "$DS/meta/holdout.json" ] && { echo "$DS is a holdout dataset: refused" >&2; exit 2; }
[ -n "$O" ] && [ "$(realpath -m -- "$O")" != / ] || { echo "out root empty or /" >&2; exit 2; }
SB=$(head -1 "$B/lerobot-train" | sed 's/^#!//' | cut -d' ' -f1); [ -x "$SB" ] || { echo "lerobot-train shebang $SB does not resolve" >&2; exit 2; }
RUN_DIR="$O/train/${POL}_$TAG"; [ -e "$RUN_DIR" ] && { echo "$RUN_DIR exists: refused" >&2; exit 2; }
mkdir -p -- "$O"; LOGF="$O/train_${POL}_$TAG.log"; : > "$LOGF"
echo "train_alt_r1 $POL tag $TAG dataset $DS steps $STEPS batch $BATCH save_freq $SAVE start $(date +%F_%T)" >> "$LOGF"
"$B/lerobot-train" --dataset.repo_id=local/dice_base --dataset.root="$DS" "${PA[@]}" \
  --policy.push_to_hub=false --policy.device=cuda \
  --output_dir="$RUN_DIR" --steps=$STEPS --batch_size=$BATCH --save_freq=$SAVE --log_freq=200 \
  --wandb.enable=false --seed=0 --num_workers=10 --dataset.image_transforms.enable=true >> "$LOGF" 2>&1
echo "TRAIN-${POL}_$TAG-DONE rc=$? $(date +%T)" >> "$LOGF"
