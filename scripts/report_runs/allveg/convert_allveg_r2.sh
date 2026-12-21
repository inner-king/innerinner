#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# One vegetable's training rows -> two LeRobot datasets (allveg/PLAN_policy_r1_ko.md §2; teammate, 12-19):
#   <OUT>/orig/<veg>/dice_base                   dice_to_lerobot.py (436e58b tree) --variant base --knife v5b_visual --e-file E_<veg>.json  (SmolVLA)
#   <OUT>/dp224/<veg>_ds_main_dp224/dice_base   the same arguments through dp224_convert_r1.py (top 224x224; it requires 'ds_main_dp224' in --root) (DP)
# r2 [사후, 도구 수정] (teammate approved option A, 12-19 00:4x): r1 (convert_allveg_r1.sh) was refused by the converter, whose --e-file accepts only
#   schema eval_episode_s/v1 while teammate's E_<veg>.json is allveg_episode_s/v1. Both conversions now run through d2l_allveg_e_r1.py, which sets the
#   converter module's E_SCHEMA to allveg_episode_s/v1 in this process only (the converter is not edited; tests_r1/test_d2l_allveg_e_r1.sh).
# Pins: worktree HEAD 436e58b, converter md5 0fbc7939, dp224_convert_r1.py md5 1afb7043, d2l_allveg_e_r1.py md5 3dc5ba83.
# CPU only: CPUs 12-13, nice 19, no GPU. Both roots must not exist.
# usage: convert_allveg_r2.sh <veg> <selection json> <accepted txt> <E json> <OUT>
set -euo pipefail
VEG=$1; SEL=$2; ACC=$3; EJ=$4; OUT=$5
A=${LOGS}/final_veg/policy_design/allveg
WT=${REPO}
PY=${LOGS}/tofu_policy/envs/lerobot/bin/python
DP224=${LOGS}/one_arm_elrobot/dice_runner/dp224_convert_r1.py
SHIM=$A/d2l_allveg_e_r1.py
die(){ echo "CONVERT-REFUSED: $*" >&2; exit 2; }
[ "$(git -C $WT rev-parse --short=7 HEAD)" = 436e58b ] || die "worktree HEAD"
[ "$(md5sum < $WT/scripts/cutting/policy/dice_to_lerobot.py | cut -c1-8)" = 0fbc7939 ] || die "converter md5"
[ "$(md5sum < $DP224 | cut -c1-8)" = 1afb7043 ] || die "dp224 md5"
[ "$(md5sum < $SHIM | cut -c1-8)" = 3dc5ba83 ] || die "shim md5"
[ -z "$(git -C $WT status --porcelain -- scripts/cutting)" ] || die "worktree scripts/cutting has local changes"
RO=$OUT/orig/$VEG; RD=$OUT/dp224/${VEG}_ds_main_dp224
for r in "$RO" "$RD"; do [ ! -e "$r" ] || die "$r exists"; done
mkdir -p "$OUT/orig" "$OUT/dp224"
ARGS=(--list "$ACC" --selection "$SEL" --variant base --knife v5b_visual --e-file "$EJ")
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONHASHSEED=0
cd $WT/scripts/cutting/policy
echo "convert_allveg_r2 $VEG start $(date '+%F %T')"
taskset -c 12,13 nice -n 19 $PY $SHIM $WT orig "${ARGS[@]}" --root "$RO"
echo "convert_allveg_r2 $VEG orig rc=0 $(date '+%F %T')"
taskset -c 12,13 nice -n 19 $PY $SHIM $WT dp224 $DP224 "${ARGS[@]}" --root "$RD"
echo "convert_allveg_r2 $VEG dp224 rc=0 $(date '+%F %T')"
for r in "$RO" "$RD"; do
  $PY -I -c "import json,sys; e=json.load(open(sys.argv[1])); assert e['source']=='--e-file' and e['e_file']['path']==sys.argv[2], e; print('end_pad ok', e['E_s'], e['e_file']['sha256'][:12])" "$r/dice_base/meta/end_pad.json" "$(readlink -f "$EJ")"
done
echo "CONVERT-OK $VEG"
