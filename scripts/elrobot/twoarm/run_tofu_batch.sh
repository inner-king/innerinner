#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# coder 1 (2026-11-14): the tofu batch, one episode at a time, each under gpu_run.sh (the GPU lock). The rules are in tofu_batch.py (the
# schedule, each episode's environment, the stop rules, the result); this script asks them in order and runs the episodes. The runner
# refuses a tree with tracked changes (they differ from HEAD), so commit first. The inputs carry a BATCH_ prefix, so a variable exported
# for another run cannot reach the batch by accident:
#   BATCH_DIR=<a new folder>  BATCH_GPU_WHO=<the executor's name, on the GPU lock line>  BATCH_LAYOUT_SHA256=<the sha256 the GO names>
#   [BATCH_PRESS_K_NMM=<N/mm: the GO's frozen stiffness, the kp 20 first episode's press.summary.k_measured_N_mm; all 20 episodes use it>]
#   [BATCH_TOFU_LEFT_KP=<the value the GO names>] [BATCH_MAX_MIN=25] bash run_tofu_batch.sh
# CAMERA_GUARD_ONLY and WRIST_MOUNTS_JSON must not be set in this shell: the wrapper refuses (exit 2) and names the variable.
# A made episode whose outcome.failures holds camera_invalid stops the batch at once: its camera frames were black or flat.
# Exit: 0 when the batch ran its whole plan without a stop; 3 when it stopped (the reason is in batch_result.json, under stop); 2 when the
# inputs are refused before any episode runs. Each episode is one GPU job under gpu_run.sh, which refuses (75) while another job holds the
# lock. bash run_tofu_batch.sh --help prints this block.
set -u
case "${1:-}" in
  -h|--help) awk 'NR > 3 && /^#/ { sub(/^# ?/, ""); print; next } NR > 3 { exit }' "$0"; exit 0 ;;
esac
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
DRIVER="$HERE/tofu_batch.py"
PY=${SIMFOUNDRY_CONDA_ENVS:-$HOME/miniforge3/envs}/simfoundry/bin/python
BATCH="${BATCH_DIR:?set BATCH_DIR to a new batch folder}"
GPU_WHO="${BATCH_GPU_WHO:?set BATCH_GPU_WHO to the executor name (it goes on the GPU lock line)}"
case "$GPU_WHO" in
  *'|'*|*$'\n'*) echo "refused: BATCH_GPU_WHO must be one line without '|' (gpu_run.sh's rule)" >&2; exit 2 ;;
esac
# A guard switch with a value in this shell is refused, not unset: the operator should see that the shell carries one (tofu_batch.py
# unsets both for every episode as well).
for v in CAMERA_GUARD_ONLY WRIST_MOUNTS_JSON; do [ -z "${!v:-}" ] || { echo "refused: $v is set in this shell" >&2; exit 2; }; done
PIN="${BATCH_LAYOUT_SHA256:?set BATCH_LAYOUT_SHA256 to the layout sha256 the GO names}"
MAX_MIN="${BATCH_MAX_MIN:-25}"
USD3=${SIMFOUNDRY_LOGS:-simfoundry_logs}/twoarm/elrobot_usd/final/elrobot_b1_007_v3/objects/robot/elrobot/usd/elrobot.usda
KNIFE=${SIMFOUNDRY_LOGS:-simfoundry_logs}/twoarm/elrobot_usd/final/elrobot_b1_007_v4_knife/objects/robot/elrobot/usd/knife_wrist.usda
LAYOUT=${SIMFOUNDRY_LOGS:-simfoundry_logs}/twoarm/tofu/layout/layout_tofu.json
LOGS="$BATCH/logs"

START_ARGS=(--batch "$BATCH" --layout-sha256 "$PIN")
if [ -n "${BATCH_PRESS_K_NMM:-}" ]; then START_ARGS+=(--press-k-nmm "$BATCH_PRESS_K_NMM"); fi
if [ -n "${BATCH_TOFU_LEFT_KP:-}" ]; then START_ARGS+=(--tofu-left-kp "$BATCH_TOFU_LEFT_KP"); fi
"$PY" "$DRIVER" start "${START_ARGS[@]}" || exit 2
mkdir -p "$LOGS"

while read -r index seed sigma; do
  verdict=$("$PY" "$DRIVER" next --batch "$BATCH")
  if [ "$verdict" != "go" ]; then echo "$verdict"; break; fi
  env_text=$("$PY" "$DRIVER" env --batch "$BATCH" --index "$index" --run-log "$LOGS/s$seed.log") \
    || { echo "stop: episode $index has no environment (the reason is above)"; break; }
  mapfile -t env_args <<< "$env_text"
  t0=$(date +%s)
  bash "$REPO/scripts/elrobot/gpu_run.sh" --who "$GPU_WHO" \
    --what "tofu batch episode $index seed $seed sigma $sigma" --max-min "$MAX_MIN" --log "$LOGS/s$seed.log" -- \
    env "${env_args[@]}" "$PY" "$REPO/scripts/elrobot/twoarm/episode_tofu.py" "$USD3" "$KNIFE" "$LAYOUT" "$BATCH" "s$seed"
  rc=$?
  "$PY" "$DRIVER" note --batch "$BATCH" --index "$index" --rc "$rc" --seconds "$(( $(date +%s) - t0 ))"
done < <("$PY" "$DRIVER" plan --batch "$BATCH")
"$PY" "$DRIVER" finish --batch "$BATCH"
