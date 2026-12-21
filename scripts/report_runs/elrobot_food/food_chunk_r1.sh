#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# One queue job (teammate, 12-10; FOOD_MATRIX_PILOT_r2): one chunk of a food's demonstrations by run_food_r1.sh <key> episode, then safety_posthoc.py on it.
# usage: food_chunk_r1.sh <row key> <host> <first seed> <count>     exit = the episode run's rc, or 11 if the safety step failed
set -u
KEY=$1; HOST=$2; S=$3; N=$4
V=${LOGS}/onearm_dice_policy/food_matrix_r1; WT=${REPO}; PY=${CONDA}/envs/simfoundry/bin/python
cd "$V" || exit 1
LOG=$V/chunk_${KEY}_${HOST}_s$(printf %05d "$S").out
./run_food_r1.sh "$KEY" episode --host "$HOST" --seeds "$S" "$N" --tag "demo_s$(printf %05d "$S")" > "$LOG" 2>&1; RC=$?
OUT=$(grep -o "out=[^ ]*" "$LOG" | head -1 | cut -c5-)
echo "episode rc $RC out $OUT"
[ "$RC" -eq 0 ] || exit "$RC"
env -u GIT_DIR CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 19 "$PY" -I "$WT/scripts/cutting/safety_posthoc.py" "$OUT" > "$OUT/safety.out" 2>&1 || { echo "safety failed"; exit 11; }
echo "safety ok $(ls $OUT/safety_ep_*.json | wc -l) records"
