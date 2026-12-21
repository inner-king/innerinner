#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# One server's share of the realwrist demonstrations (teammate, 2026-12-10): its chunks of realwrist_chunk_plan_r1.json, the mesh call, then the P1 call.
# usage: run_server_realwrist_r1.sh <${SERVER}|${SERVER}|${SERVER}>   (WAIT_FOR_FILE=<file> waits until it holds "p1 exit", for ${SERVER} after its smoke)
set -u
NAME=$1; D0=${LOGS}/one_arm_elrobot/dice_runner
cd "$D0" || exit 1
STATUS=$D0/server_realwrist_r1_$NAME.status; PIDF=$D0/server_realwrist_r1_$NAME.pid
echo $$ > "$PIDF"
if [ -n "${WAIT_FOR_FILE:-}" ]; then until grep -q "p1 exit" "$WAIT_FOR_FILE" 2>/dev/null; do sleep 10; done; fi
for BG in kitchen_mesh kitchen_p1; do
  IDX=$(${CONDA}/envs/simfoundry/bin/python -I -c "import json,sys; print(','.join(map(str, json.load(open('$D0/realwrist_chunk_plan_r1.json'))['plan']['$NAME']['$BG']['chunk_indices'])))")
  echo "[$(date +%F_%T)] $BG chunks $IDX start" >> "$STATUS"
  ./run_demo_realwrist_r1.sh $BG --host $NAME --chunks "$IDX" > "$D0/server_realwrist_r1_${NAME}_$BG.out" 2>&1
  RC=$?
  echo "[$(date +%F_%T)] $BG exit $RC" >> "$STATUS"
  [ "$RC" -eq 0 ] || { echo "[$(date +%F_%T)] STOP after $BG failure (rc $RC)" >> "$STATUS"; exit $RC; }
done
echo "[$(date +%F_%T)] all done" >> "$STATUS"
