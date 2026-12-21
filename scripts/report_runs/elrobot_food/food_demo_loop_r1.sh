#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# FOOD MATRIX demonstrations (teammate, 12-10; FOOD_MATRIX_PILOT_r2): one food = one row key of food_rows_r1.json; seeds FIRST..LAST on this server in chunks of <= 10,
# each chunk by run_food_r1.sh <key> episode (the same row, argument file and commit as the food's pilot runs: the argument diff is --seeds and --out only), then
# safety_posthoc.py on the chunk (nice 19; the standard selection needs the safety record). A file STOP_<host> in this folder stops before the next chunk.
# usage: food_demo_loop_r1.sh <row key> <host> <first seed> <last seed>
set -u
KEY=$1; HOST=$2; FIRST=$3; LAST=$4
V=${LOGS}/onearm_dice_policy/food_matrix_r1; WT=${REPO}; PY=${CONDA}/envs/simfoundry/bin/python
ST=$V/demo_loop_${KEY}_$HOST.status; echo $$ > $V/demo_loop_${KEY}_$HOST.pid
cd "$V" || exit 1
S=$FIRST
while [ "$S" -le "$LAST" ]; do
  [ -e "$V/STOP_${KEY}_$HOST" ] || [ -e "$V/STOP_$HOST" ] && { echo "[$(date +%F_%T)] STOP file: stopped before seed $S" >> "$ST"; exit 0; }
  N=$((LAST - S + 1)); [ "$N" -gt "${FOOD_CHUNK:-10}" ] && N=${FOOD_CHUNK:-10}  # FOOD_CHUNK (12-10 17:3x): 5 keeps a chunk under ~35 min
  until [ -z "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ] && [ ! -e ${LOGS}/GPU_LOCK ]; do sleep 15; done
  echo "[$(date +%F_%T)] chunk seeds $S:$N start" >> "$ST"
  ./run_food_r1.sh "$KEY" episode --host "$HOST" --seeds "$S" "$N" --tag "demo_s$(printf %05d "$S")" > "$V/demo_loop_last_${KEY}_$HOST.out" 2>&1; RC=$?
  OUT=$(grep -o "out=[^ ]*" "$V/demo_loop_last_${KEY}_$HOST.out" | head -1 | cut -c5-)
  echo "[$(date +%F_%T)] chunk seeds $S:$N exit $RC out $OUT" >> "$ST"
  [ "$RC" -eq 0 ] || { echo "[$(date +%F_%T)] STOP after a failed chunk (rc $RC)" >> "$ST"; exit "$RC"; }
  ( env -u GIT_DIR CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 19 "$PY" -I "$WT/scripts/cutting/safety_posthoc.py" "$OUT" > "$OUT/safety.out" 2>&1; echo "[$(date +%F_%T)] safety $OUT exit $?" >> "$ST" ) &
  S=$((S + N))
done
wait
echo "[$(date +%F_%T)] all done $FIRST..$LAST" >> "$ST"
