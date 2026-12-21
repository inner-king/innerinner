#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Continue the policy evaluation after the first chain with the 15:30 deadline (teammate, 12-20; DECISION_schedule_r3_coord_ko.md 27d4d4a5) [사후].
# The first chain (pid 390917, eval_inputs_r4.json, deadline 12:00) read its deadline once at its start and is not touched. This script waits for it to exit, then:
#   last line of chain.log (since that chain's own start line) is not "chain end"  -> nothing is started, rc 3 (a STOP or a crash is for a person)
#   cells_final.json has no unfinished cell                                        -> nothing to do, rc 0: the first chain's final files stay
#   otherwise  -> cells_final.json, judge_final.json, judge_final.out are renamed *.deadline1200.*, and eval_allveg_r6.sh starts with
#                 eval_inputs_r5.json (only the deadline differs) in this process (exec).
# It never writes to chain.log: the replay (blindv_run_r4.sh) starts when "chain end" is chain.log's last line, both final files are there and no process has
# eval_allveg_r<N>.sh as an argument, three times 60 s apart; here the new chain is up seconds after the first one's exit. This script's own command line has no such argument.
set -u
export PYTHONDONTWRITEBYTECODE=1
AV=${LOGS}/final_veg/policy_design/allveg
EV=$AV/eval
PID=390917; START=81180478  # field 22 of /proc/<pid>/stat: the pid is this very process, not a later one with its number
CHAIN=$AV/eval_allveg_r6.sh; CHAIN_MD5=e9775c1f
IN=$AV/eval_inputs_r5.json; IN_MD5=8e469ea673991aec72581e140469accc
POLL=2
PY=${CONDA}/envs/simfoundry/bin/python
CHAIN_RE='^(.*/)?(run_)?eval_allveg_r[0-9]+\.sh$'  # blindv_run_r4.sh's own test for a chain process
L=$EV/chain_continue_r1.log
say() { echo "[$(date +%F_%T)] $*" | tee -a "$L"; }
stop() { say "NOT STARTED rc=$1: $2"; exit "$1"; }
alive() { [ "$(sed 's/.*) //' "/proc/$PID/stat" 2>/dev/null | awk '$1 != "Z" {print $20}')" = "$START" ]; }
pins() { [ "$(md5sum "$CHAIN" | cut -c1-8)" = "$CHAIN_MD5" ] || stop 2 "$CHAIN md5 is not $CHAIN_MD5"; [ "$(md5sum "$IN" | cut -c1-32)" = "$IN_MD5" ] || stop 2 "$IN md5 is not $IN_MD5"; }

pins
alive || stop 2 "pid $PID (start $START) is not running: look at chain.log by hand"
say "waiting pid $$ for the chain pid $PID; then $CHAIN $CHAIN_MD5 with $IN $IN_MD5"
while alive; do sleep "$POLL"; done
last=$(awk -v s="] chain start pid $PID " 'index($0, s) {on = 1; l = ""} on {l = $0} END {print l}' "$EV/chain.log")
say "the chain pid $PID has exited; its last line: $last"
case "$last" in *'] chain end') ;; *) stop 3 "the first chain did not end with \"chain end\" (STOP or crash)" ;; esac
[ -s "$EV/cells_final.json" ] && [ -s "$EV/judge_final.json" ] || stop 3 "no cells_final.json / judge_final.json after \"chain end\""
left=$("$PY" -I -c "
import json, sys
c = json.load(open(sys.argv[1]))
print(' '.join(f'{p}:{v}' for p in ('diffusion', 'smolvla') for v in c['order'] if not c['cells'][p].get(v)))" "$EV/cells_final.json") || stop 3 "cells_final.json unreadable"
[ -n "$left" ] || { say "ALL CELLS DONE by the first chain: nothing to continue"; exit 0; }
others=$(grep -lzE "$CHAIN_RE" /proc/[0-9]*/cmdline 2>/dev/null | cut -d/ -f3 | tr '\n' ' ')
[ -z "$others" ] || stop 4 "another chain process is running: $others"
pins
for f in cells_final.json judge_final.json judge_final.out; do g=$EV/${f%.*}.deadline1200.${f##*.}; [ ! -e "$g" ] || stop 5 "$g exists"; done
for f in cells_final.json judge_final.json judge_final.out; do
  [ -e "$EV/$f" ] || continue
  mv -n -- "$EV/$f" "$EV/${f%.*}.deadline1200.${f##*.}" && [ ! -e "$EV/$f" ] || stop 5 "$f could not be renamed"
done
say "CONTINUING unfinished: $left; final files renamed *.deadline1200.*; starting the chain with the 15:30 deadline in pid $$"
exec bash "$CHAIN" "$IN" >> "$EV/chain_r6_continue.out" 2>&1
