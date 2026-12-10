#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# coder 2 (2026-11-13): milestone 2 episodes, one GPU job at a time under gpu_run.sh (the GPU lock). Each job is one
# episode_1b.py run with its seed; the runner refuses a dirty tree, so commit before running.
#   SEEDS="0 1 2" SIGMA_MM=0 bash run_milestone2.sh
set -u
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
OUT="${OUT:-${SIMFOUNDRY_LOGS:-simfoundry_logs}/twoarm/episodes/milestone2}"
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"
SIGMA_MM="${SIGMA_MM:-0}"
PY=${SIMFOUNDRY_CONDA_ENVS:-$HOME/miniforge3/envs}/simfoundry/bin/python
USD3=${SIMFOUNDRY_LOGS:-simfoundry_logs}/twoarm/elrobot_usd/final/elrobot_b1_007_v3/objects/robot/elrobot/usd/elrobot.usda
KNIFE=${SIMFOUNDRY_LOGS:-simfoundry_logs}/twoarm/elrobot_usd/final/elrobot_b1_007_v4_knife/objects/robot/elrobot/usd/knife_wrist.usda
LAYOUT=${SIMFOUNDRY_LOGS:-simfoundry_logs}/twoarm/robot/figs/layout_recommend_v4_cuts80.json
mkdir -p "$OUT/logs"
for s in $SEEDS; do
  bash "$REPO/scripts/elrobot/gpu_run.sh" --what "milestone 2 seed $s sigma $SIGMA_MM" --max-min 25 \
    --log "$OUT/logs/s$s.log" -- env SEED="$s" SIGMA_MM="$SIGMA_MM" DIAG=0 LD_LIBRARY_PATH=${SIMFOUNDRY_COMPAT_LIBS:-compat_libs}/lib \
    "$PY" "$REPO/scripts/elrobot/twoarm/episode_1b.py" "$USD3" "$KNIFE" "$LAYOUT" "$OUT" "s$s"
  echo "seed $s rc=$?"
done
