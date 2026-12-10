#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# coder 2 (2026-11-14): the zero-effort probe in four processes, each one GPU job under gpu_run.sh (the GPU lock), in the order the
# code lead gave: p1 (partial, scan), p4 (gains, then the max-force checks), p3 (gravity; it switches gravity off, so it runs last in
# its process), p2 (eonly). A process refused by the GPU lock (exit 75) waits 60 s and is tried again (up to 120 times). Then the tables.
#   OUT=... bash run_probe_zero_effort.sh [p1 p4 p3 p2]   runs only the named groups, in the order given
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PY=${SIMFOUNDRY_CONDA_ENVS:-$HOME/miniforge3/envs}/simfoundry/bin/python
PROBE="$HERE/probe_drive_zero_effort.py"
OUT="${OUT:-${SIMFOUNDRY_LOGS:-simfoundry_logs}/twoarm/probe_drive_zero_effort}"
declare -A ITEMS=([p1]="partial,scan" [p2]="eonly" [p3]="gravity" [p4]="gains")
# RUN_GROUPS, not GROUPS: bash's GROUPS is the user's group IDs, and an assignment to it is silently ignored
RUN_GROUPS=(p1 p4 p3 p2)
if [ "$#" -gt 0 ]; then RUN_GROUPS=("$@"); fi
mkdir -p "$OUT"
rc=0
for g in "${RUN_GROUPS[@]}"; do
  items="${ITEMS[$g]}"
  for try in $(seq 1 120); do
    bash "$REPO/scripts/elrobot/gpu_run.sh" --who "코더 2 (zero-effort probe)" --what "zero-effort probe $g ($items)" --max-min 15 -- \
      env LD_LIBRARY_PATH=${SIMFOUNDRY_COMPAT_LIBS:-compat_libs}/lib "$PY" -I -B "$PROBE" run --items "$items" --out "$OUT/$g.json"
    st=$?
    [ "$st" -eq 75 ] || break   # 75: another job holds the GPU lock; wait and try again
    echo "group $g: GPU lock held, waiting 60 s (try $try)"
    sleep 60
  done
  [ "$st" -eq 0 ] || { echo "group $g: exit $st"; rc=1; }
done
"$PY" -I -B "$PROBE" analyse "$OUT" || rc=1
exit $rc
