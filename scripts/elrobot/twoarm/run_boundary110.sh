#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# coder 2 (2026-11-13): the failure-path boundary test, one GPU job at a time under gpu_run.sh. The cut is fixed at 110 mm
# and sigma is 0; the threshold is fixed per run (the json records these as overrides). Expected: 0.45 cuts, 0.52 and 0.60
# do not (the 110 mm boundary is 0.48 N/mm, but the 110 mm boundary measured in the simulation is near 0.63 N/mm; 0.645 is the failure-path run).
set -u
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
OUT="${OUT:-${SIMFOUNDRY_LOGS:-simfoundry_logs}/twoarm/episodes/milestone2/boundary110}"
PY=${SIMFOUNDRY_CONDA_ENVS:-$HOME/miniforge3/envs}/simfoundry/bin/python
USD3=${SIMFOUNDRY_LOGS:-simfoundry_logs}/twoarm/elrobot_usd/final/elrobot_b1_007_v3/objects/robot/elrobot/usd/elrobot.usda
KNIFE=${SIMFOUNDRY_LOGS:-simfoundry_logs}/twoarm/elrobot_usd/final/elrobot_b1_007_v4_knife/objects/robot/elrobot/usd/knife_wrist.usda
LAYOUT=${SIMFOUNDRY_LOGS:-simfoundry_logs}/twoarm/robot/figs/layout_recommend_v4_cuts80.json
mkdir -p "$OUT/logs"
for n in 0.45 0.52 0.60 0.645; do
  tag="b$(echo "$n" | tr -d .)"
  bash "$REPO/scripts/elrobot/gpu_run.sh" --what "boundary 110 mm, $n N/mm" --max-min 25 \
    --log "$OUT/logs/$tag.log" -- env SEED=0 SIGMA_MM=0 CUT_MM=110 FORCE_PER_MM_N="$n" DIAG=0 \
    LD_LIBRARY_PATH=${SIMFOUNDRY_COMPAT_LIBS:-compat_libs}/lib \
    "$PY" "$REPO/scripts/elrobot/twoarm/episode_1b.py" "$USD3" "$KNIFE" "$LAYOUT" "$OUT" "$tag"
  echo "$tag rc=$?"
done
