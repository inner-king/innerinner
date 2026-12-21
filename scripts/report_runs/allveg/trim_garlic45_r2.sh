#!/bin/bash
# r2: r1 read the whole shared log and stopped on phase A's old "STOP file" line; r2 reads only lines after phase B's lock line.
# Cut phase B's "garlic 45 20" job short after 10 finished episodes (DECISION_trim_garlic45_r1_ko.md).
# Kills only the runner whose pid the run log names for that job, after checking its cmdline names that job's out dir
# and that it leads its own process group (setsid). Kills between episodes: waits for the 10th ep_*_track.npz
# (the last file an episode writes) and 20 s more, so the 11th episode is mid-simulation, not mid-write.
# allveg_run_r3.sh then reaps it (rc != 0), runs safety_posthoc on the episodes that exist, and starts its next job.
set -u; X=${LOGS}/onearm_dice_policy/allveg_r1; LOG=$X/allveg_run_r2.log; K=10
S0=$(grep -n 'lock taken: .*step7_phaseB' "$LOG" | tail -1 | cut -d: -f1); [ -n "$S0" ] || { echo "no phase B lock line"; exit 4; }
B() { tail -n +"$S0" "$LOG"; }
say() { echo "[$(date +%F_%T)] $*"; }
while :; do
  L=$(B | grep 'start garlic episode seeds 45+20 pid' | tail -1)
  [ -n "$L" ] && break
  B | grep -q 'ALL DONE step7_phaseB.txt\|STOP file' && { say "phase B ended before the garlic 45 job"; exit 1; }
  sleep 20
done
P=$(sed -n 's/.* pid \([0-9]*\) .*/\1/p' <<< "$L"); D=$(sed -n 's/.* out \(.*\)$/\1/p' <<< "$L")
say "job seen: pid $P out $D"
tr '\0' ' ' < /proc/$P/cmdline | grep -q -- "--out $D" || { say "pid $P cmdline does not name $D: stop"; exit 2; }
[ "$(ps -o pgid= -p "$P" | tr -d ' ')" = "$P" ] || { say "pid $P is not its own group leader: stop"; exit 3; }
while kill -0 "$P" 2>/dev/null; do
  n=$(ls "$D" | grep -c -E '^ep_[0-9]{5}_track\.npz$')
  if [ "$n" -ge "$K" ]; then
    sleep 20
    tr '\0' ' ' < /proc/$P/cmdline 2>/dev/null | grep -q -- "--out $D" || { say "pid $P gone or changed before kill"; exit 0; }
    say "$n episodes finished: SIGTERM to group $P"; kill -TERM -- "-$P"; exit 0
  fi
  sleep 10
done
say "job ended by itself"
