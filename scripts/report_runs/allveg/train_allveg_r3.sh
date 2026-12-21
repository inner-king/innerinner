#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# All-vegetable policy training on the Colab L4 runtime (allveg/PLAN_policy_r1_ko.md §3-§4, 2cdfe3fe; teammate). Runs ON the runtime.
# The lerobot-train arguments are 12-10 train_alt_r1.sh's (69c1c29f, teammate PASS) except: the BF16 wrapper train_bf16_r1.py instead of lerobot-train
# (ACCELERATE_MIXED_PRECISION=bf16, --policy.use_amp left false, first-step precision proof), --policy.device=cuda, and the steps/batch of the plan.
#   diffusion: --policy.type=diffusion                       on the dp224 copy of the merged dataset
#   smolvla:   --policy.path=lerobot/smolvla_base --policy.load_vlm_weights=false --rename_map top->camera1 wrist->camera2   on the merged dataset
# usage: train_allveg_r3.sh <diffusion|smolvla> <measure|main> <DS root holding dice_base> <OUT root> <info.json sha256> <joint meta sha256> [STEPS [SAVE_FREQ]]
#   measure: --steps=600 --save_freq=600 into <OUT>/measure_<policy>; read the tqdm elapsed time at step 500 for STEPS_DECISION (§4 time rule).
#   main:    --steps=STEPS --save_freq=SAVE_FREQ (default STEPS) into <OUT>/train/<policy>_allveg, batch 8, seed 0.
# r3 (teammate, 12-19 15:0x; teammate: intermediate saves for SmolVLA so a reclaimed Colab runtime does not lose the whole run): r2 (9a601ab6)
# plus the optional SAVE_FREQ of main, a positive integer that divides STEPS (so the last save is step STEPS and checkpoints/last points to it,
# which the evaluation requires). Only the save interval changes; every training setting is r2's. measure is unchanged (600 / 600).
# Writes runtime_versions.txt and dataset_fingerprint.json beside checkpoints/, PRECISION_PROOF_<policy>_<mode>.json in <OUT>, and the log
# <OUT>/train_<policy>_<mode>.log whose last line is TRAIN-<policy>_<mode>-DONE rc=<n>.
# r2 (12-18 22:4x, teammate review of r1 62f54a7e): (B) the dataset variant must match the policy, because the evaluation server resizes the top
# image to 224x224 for diffusion only: diffusion takes only meta/allveg_sources.json variant "dp224" with observation.images.top [224, 224, 3],
# smolvla only "orig" with [224, 304, 3] (a SmolVLA trained on the dp224 copy would be evaluated on 224x304 images without any error);
# the log-exists check now comes before mkdir, so a refusal leaves no empty run folder behind.
set -u
POL=$1; MODE=$2; DS=$3; O=$4; INFO_SHA=$5; JOINT_SHA=$6; STEPS=${7:-}; SAVE_FREQ=${8:-}
HERE=$(cd "$(dirname "$0")" && pwd)
case $POL in
  diffusion) PA=(--policy.type=diffusion) ;;
  smolvla) PA=(--policy.path=lerobot/smolvla_base --policy.load_vlm_weights=false
               '--rename_map={"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}') ;;
  *) echo "policy: diffusion or smolvla" >&2; exit 2 ;;
esac
case $MODE in
  measure) [ -z "$SAVE_FREQ" ] || { echo "measure takes no SAVE_FREQ" >&2; exit 2; }; STEPS=600; SAVE_FREQ=600; RUN=$O/measure_$POL ;;
  main) [[ "$STEPS" =~ ^[1-9][0-9]*$ ]] || { echo "main needs STEPS (a positive integer)" >&2; exit 2; }
        SAVE_FREQ=${SAVE_FREQ:-$STEPS}
        [[ "$SAVE_FREQ" =~ ^[1-9][0-9]*$ ]] && [ $((STEPS % SAVE_FREQ)) -eq 0 ] || { echo "SAVE_FREQ must be a positive integer dividing STEPS ($STEPS)" >&2; exit 2; }
        RUN=$O/train/${POL}_allveg ;;
  *) echo "mode: measure or main" >&2; exit 2 ;;
esac
[ -f "$DS/dice_base/meta/info.json" ] || { echo "no dataset at $DS/dice_base" >&2; exit 2; }
for bad in smoke.json holdout.json; do [ -e "$DS/dice_base/meta/$bad" ] && { echo "$DS is marked $bad: refused" >&2; exit 2; }; done
[ "$(sha256sum "$DS/dice_base/meta/info.json" | cut -c1-64)" = "$INFO_SHA" ] || { echo "info.json sha256 != $INFO_SHA: refused" >&2; exit 2; }
[ "$(sha256sum "$DS/dice_base/meta/elrobot_joint_state.json" | cut -c1-64)" = "$JOINT_SHA" ] || { echo "elrobot_joint_state.json sha256 != $JOINT_SHA: refused" >&2; exit 2; }
case $POL in diffusion) WANT_VAR=dp224; WANT_TOP="224 224 3" ;; smolvla) WANT_VAR=orig; WANT_TOP="224 304 3" ;; esac
GOT=$(python -c "
import json, sys
m = sys.argv[1] + '/dice_base/meta/'
print(json.load(open(m + 'allveg_sources.json')).get('variant'), *json.load(open(m + 'info.json'))['features']['observation.images.top']['shape'])" "$DS") \
  || { echo "cannot read the variant / top image shape of $DS" >&2; exit 2; }
[ "$GOT" = "$WANT_VAR $WANT_TOP" ] || { echo "$POL needs variant $WANT_VAR with top image $WANT_TOP; $DS has: $GOT: refused" >&2; exit 2; }
LOGF=$O/train_${POL}_$MODE.log; PROOF=$O/PRECISION_PROOF_${POL}_$MODE.json
[ -e "$LOGF" ] && { echo "$LOGF exists: refused" >&2; exit 2; }
[ -e "$RUN" ] && { echo "$RUN exists: refused" >&2; exit 2; }
mkdir -p "$RUN"
python -c "import torch, lerobot, accelerate; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.get_device_name(0), 'bf16', torch.cuda.is_bf16_supported(), 'lerobot', lerobot.__version__, 'accelerate', accelerate.__version__)" > "$RUN/runtime_versions.txt" 2>&1
python -c "import diffusers; print('diffusers', diffusers.__version__)" >> "$RUN/runtime_versions.txt" 2>&1
echo "nproc $(nproc) num_workers 10" >> "$RUN/runtime_versions.txt"
printf '{"info_json_sha256": "%s", "joint_state_meta_sha256": "%s"}\n' "$INFO_SHA" "$JOINT_SHA" > "$RUN/dataset_fingerprint.json"
echo "train_allveg_r3 $POL $MODE dataset $DS steps $STEPS batch 8 save_freq $SAVE_FREQ start $(date +%F_%T)" >> "$LOGF"
cat "$RUN/runtime_versions.txt" >> "$LOGF"
# lerobot writes its checkpoints under --output_dir, which must not exist yet, so the training output goes one level down (<RUN>/out). The
# evaluation (run_eval_food_r3.sh 252-282 lineage) reads <RUN>/out/checkpoints/<STEPS>/pretrained_model, requires checkpoints/last to be that step,
# and looks for dataset_fingerprint.json two levels above the step folder, i.e. <RUN>/out: it is copied there after the training.
PRECISION_PROOF_JSON=$PROOF ACCELERATE_MIXED_PRECISION=bf16 python "$HERE/train_bf16_r1.py" \
  --dataset.repo_id=local/dice_base --dataset.root="$DS/dice_base" "${PA[@]}" \
  --policy.push_to_hub=false --policy.device=cuda \
  --output_dir="$RUN/out" --steps=$STEPS --batch_size=8 --save_freq=$SAVE_FREQ --log_freq=200 \
  --wandb.enable=false --seed=0 --num_workers=10 --dataset.image_transforms.enable=true >> "$LOGF" 2>&1
rc=$?
[ -d "$RUN/out" ] && cp "$RUN/dataset_fingerprint.json" "$RUN/runtime_versions.txt" "$RUN/out/"
echo "TRAIN-${POL}_$MODE-DONE rc=$rc $(date +%T)" >> "$LOGF"
