#!/bin/bash
# r4 (15:0x, before any repeat ran; teammate's advice): r3 (ae8fe145) + rc 2 of the ceiling script (GPU busy / lock held at start, nothing started)
#   is retried with the same repeat number after 60 s instead of counting as infrastructure. Used for zucchini too (replaces chain_zucchini_rep_r2.sh).
# r3 = chain_zucchini_rep_r2.sh (f066363f) made general (teammate 12-19 15:0x; the rule RULE_zucchini_ceiling_rep_r1_ko.md 7e6da8a6 applies to any
# vegetable whose ceiling FAILs): usage chain_rep_r3.sh <key> <rep script> <its md5 8> <selection json> <wait-for file> <wait-for line>
# Waits until <wait-for file> holds <wait-for line> (the previous GPU queue's end), then repeats 1..7 until 5 count; a repeat counts only when its
# verdict's first word is exactly PASS or FAIL; anything else is infrastructure: verdict moved to ceilings_rep_infra/ (not deleted), not counted.
# After 5 counted: ceiling_rep_result_r1.py <key> 436e58b kitchen_mesh <rule file> writes the result json once.
set -u; cd ${LOGS}/onearm_dice_policy/allveg_r1
KEY=$1; SCR=$2; SMD5=$3; SEL=$4; WF=$5; WL=$6
export CT_META=${LOGS}/final_veg/policy_design/allveg/ds_merged_final_r1/orig/dice_base/meta/elrobot_joint_state.json
[ "$(md5sum < "$CT_META" | cut -c1-32)" = 95da4d2b7eaee96841310180e26977bb ] || { echo "CT_META md5 changed"; exit 1; }
[ "$(md5sum < "$SCR" | cut -c1-8)" = "$SMD5" ] || { echo "$SCR md5 is not $SMD5"; exit 1; }
[ "$(md5sum < ceiling_rep_result_r1.py | cut -c1-8)" = 0d71da1d ] || { echo "result tool md5 changed"; exit 1; }
[ "$(md5sum < RULE_zucchini_ceiling_rep_r1_ko.md | cut -c1-8)" = 7e6da8a6 ] || { echo "rule md5 changed"; exit 1; }
[ -f "$SEL" ] || { echo "no $SEL"; exit 1; }
echo "[$(date +%T)] $KEY waiting for '$WL' in $WF"
until grep -q "$WL" "$WF" 2>/dev/null; do sleep 30; done
n=0
for r in 1 2 3 4 5 6 7; do
  [ "$n" -ge 5 ] && break
  for t in $(seq 1 60); do [ -e ${LOGS}/GPU_LOCK ] || break; echo "[$(date +%T)] lock held, waiting"; sleep 60; done
  echo "[$(date +%T)] start $KEY rep $r"
  while :; do  # r4: rc 2 = GPU busy or locked at start, nothing started (no folder): wait and retry the same repeat number
    CT_REP=$r CT_SEL=$SEL bash "$SCR" "$KEY" kitchen_mesh >> ceiling_runs_r1/rep_${KEY}_$r.out 2>&1; rc=$?
    [ $rc -ne 2 ] && break; echo "[$(date +%T)] GPU busy (rc 2), retry $KEY rep $r"; sleep 60
  done
  V=$(ls ceilings_rep/ceiling_allveg_${KEY}_436e58b_kitchen_mesh_seed*_rep$r.verdict.txt 2>/dev/null | head -1)
  w=$( [ -n "$V" ] && head -n1 "$V" | awk '{print $1}')
  if [ "$w" = PASS ] || [ "$w" = FAIL ]; then n=$((n + 1)); echo "[$(date +%T)] end $KEY rep $r rc $rc counted $n: $(cut -c1-80 "$V")"
  else
    mkdir -p ceilings_rep_infra; [ -n "$V" ] && mv "$V" ceilings_rep_infra/
    echo "[$(date +%T)] end $KEY rep $r rc $rc INFRA (first word '${w}', not counted; verdict moved to ceilings_rep_infra/ if any)"
  fi
done
echo "[$(date +%T)] REP DONE $KEY counted $n"
[ "$n" -eq 5 ] && python3 -I ceiling_rep_result_r1.py "$KEY" 436e58b kitchen_mesh "$PWD/RULE_zucchini_ceiling_rep_r1_ko.md"
