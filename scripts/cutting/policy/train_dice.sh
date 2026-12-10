#!/usr/bin/env bash
# Dicing ACT on a training L4: train_dice.sh <variant: A|B> <tag> <dataset root> <steps> <batch> [lerobot-train args...]
# Output $O/train/act_dice<variant><tag>, log $O/train_dice<variant><tag>.log (last line TRAIN-dice<variant><tag>-DONE rc=<n>).
# A run's folder is never removed: one that exists is refused (a new run takes a new tag; continue_dice.sh <folder> resumes one).
# SAVE_FREQ: steps between checkpoints, 10000 by default [hand, coordinator 12-03: the disk had 55 GB left] (591 MB each; 2000 made 50 of them in
# 100k steps, 29.6 GB; 5000 made 20, 11.8 GB; 10000 makes 10, 5.9 GB). It is set
# here and only here: a --save_freq among the extra arguments is refused, since which of two LeRobot keeps was never checked.
# Image datasets: 10 loader workers and LeRobot's image transforms, as the earlier dicing runs had them (colab/launch_dice.sh).
# Chunk 40 ticks predicted and 20 executed (a cut period is about 2.5 s), the rest as train_r3.sh (the single-cut recipe).
# The defaults are the Colab machine's. LEROBOT_BIN (lerobot's bin folder), OUT_ROOT (where train/ and the log go) and
# POLICY_DEVICE set them elsewhere, for example on this workstation:
#   LEROBOT_BIN=/path/to/simfoundry_logs/research3_tofu_policy/envs/lerobot/bin OUT_ROOT=$HOME/dice_runs POLICY_DEVICE=cpu \
#     bash train_dice.sh base try1 <dataset root> 10 2
set -u
variant=$1; tag=$2; root=$3; steps=$4; batch=$5; shift 5
B=${LEROBOT_BIN:-/root/miniforge3/envs/lerobot/bin}
O=${OUT_ROOT-/content}  # unset only: an empty OUT_ROOT is refused below, not replaced
DEVICE=${POLICY_DEVICE:-cuda}
# a root of / or nothing is refused (the run's folder used to be removed first; it is not any more, the check stays)
if [ -z "$O" ] || [ "$(realpath -m -- "$O")" = / ]; then
  echo "train_dice.sh: OUT_ROOT '$O' is empty or /: refused" >&2; exit 2
fi
if ! [[ "$variant$tag" =~ ^[A-Za-z0-9_.-]+$ ]] || [[ "$variant$tag" == *..* ]]; then
  echo "train_dice.sh: variant '$variant' and tag '$tag' take letters, digits, _ . - only (no ..): refused" >&2; exit 2
fi
SAVE_FREQ=${SAVE_FREQ:-10000}
if ! [[ "$SAVE_FREQ" =~ ^[1-9][0-9]*$ ]]; then
  echo "train_dice.sh: SAVE_FREQ '$SAVE_FREQ' is not a positive whole number of steps: refused" >&2; exit 2
fi
for a in "$@"; do
  case "$a" in --save_freq|--save_freq=*) echo "train_dice.sh: '$a': the save period is SAVE_FREQ (an environment variable), not an argument: refused" >&2; exit 2;; esac
done
# a smoke dataset (dice_to_lerobot.py --smoke writes meta/smoke.json into it: provisional selections, any subset) is for the short
# S1 training only: the real one refuses it, and ALLOW_SMOKE=1 (S1's) lets it through and says so on the log's first line. The file is what
# marks the dataset, not the folder's name: only dice_<variant> goes to the training machine.
SMOKE_FILE="$root/dice_$variant/meta/smoke.json"
if [ -e "$SMOKE_FILE" ] && [ "${ALLOW_SMOKE:-}" != 1 ]; then
  echo "train_dice.sh: $SMOKE_FILE: a smoke dataset is not trained on without ALLOW_SMOKE=1 (S1 only): refused" >&2; exit 2
fi
# a holdout dataset (dice_to_lerobot.py --holdout writes meta/holdout.json) is for the open-loop checks C2 / C3: never trained on, no exception
HOLDOUT_FILE="$root/dice_$variant/meta/holdout.json"
if [ -e "$HOLDOUT_FILE" ]; then
  echo "train_dice.sh: $HOLDOUT_FILE: a holdout dataset is never trained on: refused" >&2; exit 2
fi
RUN_DIR="$O/train/act_dice$variant$tag"
if [ -e "$RUN_DIR" ]; then
  echo "train_dice.sh: $RUN_DIR exists: a new run takes a new tag, and continue_dice.sh $RUN_DIR resumes this one (nothing is removed): refused" >&2
  exit 2
fi
# the log below is written next to train/: a root that does not exist yet (a fresh machine, a new OUT_ROOT) must be made first, or the
# redirect fails and nothing trains; after the refusals above, so that a refused root is never made
mkdir -p -- "$O"
LOGF="$O/train_dice$variant$tag.log"
: > "$LOGF"
[ -e "$SMOKE_FILE" ] && echo "ALLOW_SMOKE=1: $SMOKE_FILE exists, this is a smoke dataset (S1), not the real training" >> "$LOGF"
"$B/lerobot-train" --dataset.repo_id=local/dice_$variant --dataset.root="$root/dice_$variant" --policy.type=act \
  --policy.push_to_hub=false --policy.device="$DEVICE" --policy.chunk_size=40 --policy.n_action_steps=20 \
  --output_dir="$RUN_DIR" --steps=$steps --batch_size=$batch --save_freq="$SAVE_FREQ" --log_freq=200 \
  --wandb.enable=false --seed=0 --num_workers=10 --dataset.image_transforms.enable=true "$@" >> "$LOGF" 2>&1
echo "TRAIN-dice$variant$tag-DONE rc=$? $(date +%T)" >> "$LOGF"
