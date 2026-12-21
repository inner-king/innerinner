#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# One server's extra seeds of the realwrist demonstrations (teammate, 12-10): the seeds the previous demonstrations rejected (realwrist_extra_plan_r1.json), once the
# server's main share has finished (its status file says "all done"). mesh call, then P1 call. usage: run_server_extras_realwrist_r1.sh <${SERVER}|${SERVER}|${SERVER}>
set -u
NAME=$1; D0=${LOGS}/one_arm_elrobot/dice_runner
cd "$D0" || exit 1
STATUS=$D0/server_extras_realwrist_r1_$NAME.status; echo $$ > $D0/server_extras_realwrist_r1_$NAME.pid
until grep -q "all done" $D0/server_realwrist_r1_$NAME.status 2>/dev/null; do
  grep -q "STOP after" $D0/server_realwrist_r1_$NAME.status 2>/dev/null && { echo "[$(date +%F_%T)] main share stopped: extras not started" >> "$STATUS"; exit 3; }
  sleep 20
done
for BG in kitchen_mesh kitchen_p1; do
  SEEDS=$(${CONDA}/envs/simfoundry/bin/python -I -c "import json; print(','.join(map(str, json.load(open('$D0/realwrist_extra_plan_r1.json'))['plan']['$NAME']['$BG'])))")
  [ -n "$SEEDS" ] || continue
  echo "[$(date +%F_%T)] $BG extra seeds $SEEDS start" >> "$STATUS"
  ./run_demo_realwrist_r1b.sh $BG --host $NAME --extra-seeds "$SEEDS" > "$D0/server_extras_realwrist_r1_${NAME}_$BG.out" 2>&1; RC=$?
  echo "[$(date +%F_%T)] $BG exit $RC" >> "$STATUS"
  [ "$RC" -eq 0 ] || { echo "[$(date +%F_%T)] STOP after $BG failure (rc $RC)" >> "$STATUS"; exit $RC; }
done
echo "[$(date +%F_%T)] all done" >> "$STATUS"
