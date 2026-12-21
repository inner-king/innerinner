#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Cucumber-material BOX STAND-IN demonstrations (teammate, 12-10; VEG_EVAL_RULE r2): seeds FIRST..LAST on this server in chunks of <= 10, each chunk by
# run_veg_pilot_r1.sh episode (the same launcher, argument file and commit as the pilot runs pv1b / pv2: the argument diff is --seeds and --out only), then
# safety_posthoc.py on the chunk (nice 19; the standard selection needs the safety record). A file STOP_<host> in this folder stops before the next chunk.
# usage: veg_demo_loop_box_standin_r1.sh <host> <first seed> <last seed>
set -u
HOST=$1; FIRST=$2; LAST=$3
V=${LOGS}/onearm_dice_policy/veg_pilot_r1; WT=${REPO}; PY=${CONDA}/envs/simfoundry/bin/python
ST=$V/demo_loop_box_standin_$HOST.status; echo $$ > $V/demo_loop_box_standin_$HOST.pid
cd "$V" || exit 1
S=$FIRST
while [ "$S" -le "$LAST" ]; do
  [ -e "$V/STOP_$HOST" ] && { echo "[$(date +%F_%T)] STOP file: stopped before seed $S" >> "$ST"; exit 0; }
  N=$((LAST - S + 1)); [ "$N" -gt 10 ] && N=10
  until [ -z "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ] && [ ! -e ${LOGS}/GPU_LOCK ]; do sleep 15; done
  echo "[$(date +%F_%T)] chunk seeds $S:$N start" >> "$ST"
  ./run_veg_pilot_r1.sh episode --host "$HOST" --seeds "$S" "$N" --tag "demo_box_standin_s$(printf %05d "$S")" > "$V/demo_loop_last_$HOST.out" 2>&1; RC=$?
  OUT=$(grep -o "out=[^ ]*" "$V/demo_loop_last_$HOST.out" | head -1 | cut -c5-)
  echo "[$(date +%F_%T)] chunk seeds $S:$N exit $RC out $OUT" >> "$ST"
  [ "$RC" -eq 0 ] || { echo "[$(date +%F_%T)] STOP after a failed chunk (rc $RC)" >> "$ST"; exit "$RC"; }
  ( env -u GIT_DIR CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 19 "$PY" -I "$WT/scripts/cutting/safety_posthoc.py" "$OUT" > "$OUT/safety.out" 2>&1; echo "[$(date +%F_%T)] safety $OUT exit $?" >> "$ST" ) &
  S=$((S + N))
done
wait
echo "[$(date +%F_%T)] all done $FIRST..$LAST" >> "$ST"
