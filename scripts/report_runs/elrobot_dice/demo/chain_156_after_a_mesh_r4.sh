#!/usr/bin/env bash
# chain r4 (teammate, 12-03 22:1x; teammate: B and C leave the training backgrounds (312 -> 156); the parallel A P1 test is cancelled, run in series):
# after A mesh's script (pid given) ends with "end: accepted N" N >= 78: ceiling -> s1 -> A P1 (run_demo_r4, target 78) -> when A P1 has reached 78,
# the B ceiling (ceiling_b_r1.sh: one B mailbox dice demonstration of seed 2000, fed back to the replay; not training data). The ceilings' and
# s1's results do not stop the chain. No mailbox/droid1_norobot demonstration run. Each script takes and releases its own GPU_LOCK.
# usage: chain_156_after_a_mesh_r4.sh <A mesh script pid>      test: CHAIN_TEST_REACHED=<background> prints reached's result (CHAIN_H = a fake folder)
set -u
H=${CHAIN_H:-${LOGS}/one_arm_elrobot/dice_runner}
WT=${REPO}
D=$H/demos/demo_7b9f741
OUT=$H/chain_156_after_a_mesh.log
reached() {  # 0 only when the background's demo.log HAS an end line and it says accepted >= 78 (no end line is not reached: awk on no input exits 0)
  local L="${D}_$1_v5b_visual/demo.log" line
  [ -f "$L" ] || return 1
  line=$(grep '^end: accepted' "$L" | tail -1)
  [ -n "$line" ] && echo "$line" | awk '{exit !($3 >= 78)}'
}
if [ -n "${CHAIN_TEST_REACHED:-}" ]; then reached "$CHAIN_TEST_REACHED" && echo reached || echo not_reached; exit 0; fi
MESH_PID=${1:?usage: chain_156_after_a_mesh_r4.sh <A mesh script pid>}
alive() { kill -0 "$1" 2>/dev/null && grep -q run_demo_r "/proc/$1/cmdline" 2>/dev/null; }
wait_lock() { while [ -e ${LOGS}/GPU_LOCK ]; do sleep 30; done; }
echo "chain r4 start $(date +%F_%T) pid $$, waiting for A mesh pid $MESH_PID" >> "$OUT"
while alive "$MESH_PID"; do sleep 30; done
echo "A mesh script ended $(date +%F_%T): $(grep '^end:' ${D}_kitchen_mesh_v5b_visual/demo.log 2>/dev/null | tail -1)" >> "$OUT"
reached kitchen_mesh || { echo "A mesh did not reach 78: chain stopped" >> "$OUT"; exit 1; }
for kind in ceiling s1; do
  wait_lock; sleep 5
  echo "$kind start $(date +%F_%T)" >> "$OUT"
  env -u GIT_DIR "$H/run_policy_gpu_r1.sh" "$kind" >> "$OUT" 2>&1
  echo "$kind exit=$? $(date +%F_%T)" >> "$OUT"
done
wait_lock; sleep 5
echo "kitchen_p1 start $(date +%F_%T)" >> "$OUT"
env -u GIT_DIR "$H/run_demo_r4.sh" "$WT" kitchen_p1 78 v5b_visual >> "$OUT" 2>&1
echo "kitchen_p1 exit=$? $(date +%F_%T)" >> "$OUT"
reached kitchen_p1 || { echo "kitchen_p1 did not reach 78: chain stopped" >> "$OUT"; exit 1; }
wait_lock; sleep 5
echo "B ceiling start $(date +%F_%T)" >> "$OUT"
if [ -x "$H/ceiling_b_r1.sh" ]; then env -u GIT_DIR "$H/ceiling_b_r1.sh" >> "$OUT" 2>&1; echo "B ceiling exit=$? $(date +%F_%T)" >> "$OUT"
else echo "B ceiling: $H/ceiling_b_r1.sh is not there yet" >> "$OUT"; fi
echo "chain r4 done $(date +%F_%T)" >> "$OUT"
