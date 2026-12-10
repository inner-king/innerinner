#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# coder 2 (2026-11-13): the drive-semantics probe, eight cases, one GPU job each under gpu_run.sh (the GPU lock), then the
# verdict on the CPU. A case refused by the GPU lock (exit 75) waits 60 s and is tried again (up to 120 times).
#   OUT=... bash run_probe_drive.sh cases A0 A1 ...   runs only the named cases
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PY=${SIMFOUNDRY_CONDA_ENVS:-$HOME/miniforge3/envs}/simfoundry/bin/python
PROBE="$HERE/probe_drive_semantics.py"
OUT="${OUT:-${SIMFOUNDRY_LOGS:-simfoundry_logs}/twoarm/probe_drive}"
CASES=(A0 A1 A2 B1 B2 S0 S1 S2)
if [ "${1:-}" = "cases" ]; then CASES=("${@:2}"); fi
mkdir -p "$OUT"
rc=0
for c in "${CASES[@]}"; do
  for try in $(seq 1 120); do
    bash "$REPO/scripts/elrobot/gpu_run.sh" --who "코더 2 (drive probe)" --what "drive probe $c" --max-min 5 -- \
      env LD_LIBRARY_PATH=${SIMFOUNDRY_COMPAT_LIBS:-compat_libs}/lib "$PY" -I -B "$PROBE" run --case "$c" --out "$OUT/$c.json"
    st=$?
    [ "$st" -eq 75 ] || break   # 75: another job holds the GPU lock; wait and try again
    echo "case $c: GPU lock held, waiting 60 s (try $try)"
    sleep 60
  done
  [ "$st" -eq 0 ] || { echo "case $c: exit $st"; rc=1; }
done
if [ "$(ls "$OUT"/[ABS]*.json 2>/dev/null | wc -l)" -ge 8 ]; then
  "$PY" -I -B "$PROBE" analyse "$OUT" || rc=1
else
  echo "not all eight cases are in $OUT yet; the verdict waits"
fi
exit $rc
