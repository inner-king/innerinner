#!/bin/bash
# teammate's swap rule (07:3x): carrot_gap2 has passed 15 on the official count (selections/carrot_gap2_20261219_102323, final at 15);
# if potato_gap2 is still under 15 when phase B starts "carrot_gap2 55 10", stop that job while it boots so allveg_run_r3.sh goes on to
# the next potato job (same size, next seeds). Potato's count is count_quick_r1.py's (safety-checked episodes only; it matched the
# official count at every check so far). The pid checks are those of trim_garlic45_r2.sh. Potato >= 15 -> nothing is touched.
set -u; X=${LOGS}/onearm_dice_policy/allveg_r1; LOG=${TRIM_LOG:-$X/allveg_run_r2.log}; CNT=${COUNT_CMD:-"python3 $X/count_quick_r1.py potato_gap2"}
S0=$(grep -n 'lock taken: .*step7_phaseB' "$LOG" | tail -1 | cut -d: -f1); [ -n "$S0" ] || { echo "no phase B lock line"; exit 4; }
B() { tail -n +"$S0" "$LOG"; }
say() { echo "[$(date +%F_%T)] $*"; }
say "waiting for carrot_gap2 seeds 55"
while :; do
  L=$(B | grep 'start carrot_gap2 episode seeds 55+[0-9]* pid' | tail -1); [ -n "$L" ] && break
  B | grep -q 'ALL DONE step7_phaseB.txt\|STOP file' && { say "phase B stopped before the job"; exit 1; }
  sleep 5
done
P=$(sed -n 's/.* pid \([0-9]*\) .*/\1/p' <<< "$L"); D=$(sed -n 's/.* out \(.*\)$/\1/p' <<< "$L")
C=$($CNT); N=$(sed -n 's/.*quick accepted \([0-9]*\) of.*/\1/p' <<< "$C")
say "job seen: pid $P out $D; potato: $C"
[[ "$N" =~ ^[0-9]+$ ]] || { say "potato count not read: nothing touched"; exit 5; }
[ "$N" -ge 15 ] && { say "potato $N >= 15: carrot job kept"; exit 0; }
tr '\0' ' ' < /proc/$P/cmdline | grep -q -- "--out $D" || { say "pid $P cmdline does not name $D: stop"; exit 2; }
[ "$(ps -o pgid= -p "$P" | tr -d ' ')" = "$P" ] || { say "pid $P is not its own group leader: stop"; exit 3; }
say "potato $N < 15: SIGTERM to group $P (carrot 55 swapped for the next potato job)"; kill -TERM -- "-$P"
