#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# run_demo_r5 (teammate, 12-03 22:xx): run_demo_r4 (15c69fd0…) with SHARE_GPU=1: a second run beside the first (teammate: A P1 beside A mesh as a
# test). It skips the 'a GPU job is running' stop, joins GPU_LOCK through shared_lock.sh (a line of its own; the file is written again when the first
# run removes it) and its chunk timeout is 120 min (a hang guard only; a slower chunk is not cut at 75). Without SHARE_GPU it is run_demo_r4.
# run_demo_r4 (teammate, 12-03): run_demo_r3 (7cfe4bb7…) with --floor-plane-visible 0 --skybox og and DEMO_SHA 7b9f741.
# run_demo_r1 (teammate, 12-03): run_demo.sh (e71aa10f…) with the knife key required (--knife, the registry elrobot_knife.py), the
# worktree pinned to the demonstrations' one SHA (DEMO_SHA: the 312 are made with one code), and safety_posthoc held to 2 BLAS threads.
# Demonstrations of one background (teammate, 12-02; EVAL_RULE r11 4e880cde…): the final base v9e, the knife target -1.0 mm, the unit gate
# 'stop' and the 300 s plan budget (the runner's defaults), seeds in order from 1000 b in chunks of CHUNK (one process each: one boot per
# chunk), until the demo selection (policy/dice_select.py --background-index b, EVAL_RULE r10 section 3) counts TARGET accepted episodes or
# the seed range ends. The safety records (safety_posthoc.py) follow each chunk on CPU 12-23, nice 19, so they do not slow the GPU run;
# the stop is checked on the chunks whose safety records are done (one chunk behind), so a run can pass TARGET by up to two chunks.
# One GPU_LOCK per call, released at the end so other sessions can take the card between backgrounds (teammate 12-02).
# usage: run_demo_r1.sh WORKTREE BACKGROUND TARGET KNIFE [--dry-run]
#   BACKGROUND: kitchen_mesh | kitchen_p1 | mailbox | droid1_norobot (b 0-3);  TARGET: 50 for the first stop on A mesh, 78 for a background
#   --dry-run: print each chunk's runner arguments and the record files it must close, and stop (no lock, no GPU); test_run_demo.sh uses it
set -u
WT=$1; BG=$2; TARGET=$3; KNIFE=${4:-}; DRY=${5:-}
DEMO_SHA="7b9f74194f91405e92108a47e3c25195a1a21c7e"  # the 312 demonstrations' SHA (teammate 12-03): 5e44879 + the floor plane flag (teammate, 6a28a2b) + --skybox
SKY=og            # --skybox og: the neutral sky did not widen the board's colour-temperature spread (check 12-03, ratio 0.86 < 1.5); stated, not defaulted
FLOOR=0           # --floor-plane-visible 0: the floor plane at z 0 painted over the mesh below the counter (12-03); its collision stays
[ -n "$KNIFE" ] && [ "$KNIFE" != "--dry-run" ] || { echo "KNIFE is required (no default): e.g. v5_visual"; exit 1; }
CHUNK=10
MAXMIN=720        # the lock's max for one background (78 accepted at p ~0.88 and ~270 s: ~6.6 h, kept with room)
PER_CHUNK_MIN=${PER_CHUNK_MIN:-75}  # timeout of one chunk's process (10 episodes at up to ~300 s plus a boot)
GAP_MM=-1.0       # EVAL_RULE r11: the demonstrations' knife target
R=${LOGS}/tofu_policy
P=${LOGS}/one_arm_elrobot/placement
PL=${LOGS}/onearm_dice_policy/bg_placement_v9e
O=${LOGS}/one_arm_elrobot/dice_runner/demos
BASE=$P/v9e_robot_base_20261202_142143.json
RULE=${LOGS}/one_arm_elrobot/dice_runner/runs/v9c/PEDESTAL_CRITERIA_v9e_ko.md
YAW=$P/v9e_tofu_nominal_yaw_20261202_142143.json
YAW_RULE=$P/RULE_v9b_addendum3_ko.md
CAM=$P/topdown_camera_20261128_214129.json
SCENE=${LOGS}/onearm_dice_policy/scenes/lidar_kitchen_full_lidar_boardfit
VBROOT=${LOGS}/background_video/bgswap/renders/default_root
LOCK=${LOGS}/GPU_LOCK
PY=${CONDA}/envs/simfoundry/bin/python
case "$BG" in
  kitchen_mesh) B=0; EXTRA=() ;;
  kitchen_p1) B=1; EXTRA=(--visual-background-root "$VBROOT") ;;
  mailbox) B=2; EXTRA=(--background-placement "$PL/bg_placement_B_mailbox_v9e.json") ;;
  droid1_norobot) B=3; EXTRA=(--background-placement "$PL/bg_placement_C_droid1_norobot_v9e.json") ;;
  *) echo "unknown background $BG (kitchen_mesh, kitchen_p1, mailbox, droid1_norobot)"; exit 1 ;;
esac
[[ "$TARGET" =~ ^[0-9]+$ ]] && [ "$TARGET" -ge 1 ] && [ "$TARGET" -le 78 ] || { echo "TARGET must be 1-78, not $TARGET"; exit 1; }
FIRST=$((1000 * B)); LAST=$((1000 * B + 499))  # EVAL_RULE r10 section 3: the background's demonstration seeds
cd "$WT" || exit 1
SHA=$(git -C "$WT" rev-parse HEAD); S7=${SHA:0:7}
D=$O/demo_${S7}_${BG}_${KNIFE}

chunk_args() {  # START COUNT: the runner's --seeds is (first seed, COUNT) (tofu_policy_episodes.py --seeds "first seed and count")
  echo "--seeds $1 $2"
}
chunk_files() {  # START COUNT: one record per seed, named by the seed: ep_<seed:05d>.json, or skipped_<seed:05d>.json
  local s; for ((s = $1; s < $1 + $2; s++)); do printf 'ep_%05d.json|skipped_%05d.json\n' "$s" "$s"; done
}

if [ "$DRY" = "--dry-run" ]; then
  start=$FIRST
  while [ "$start" -le "$LAST" ]; do
    n=$CHUNK; [ $((start + n - 1)) -gt "$LAST" ] && n=$((LAST - start + 1))
    echo "chunk $D/chunk_$(printf %05d "$start") $(chunk_args "$start" "$n") files $(chunk_files "$start" "$n" | head -1) .. $(chunk_files "$start" "$n" | tail -1)"
    start=$((start + n))
  done
  exit 0
fi

[ -n "$(git -C "$WT" status --porcelain)" ] && { echo "the worktree is not clean"; exit 4; }
[ -n "$DEMO_SHA" ] && [ "$SHA" = "$DEMO_SHA" ] || { echo "the worktree is at $SHA, not the demonstrations' DEMO_SHA [${DEMO_SHA:-unset}]"; exit 4; }
check() { [ "$(sha256sum "$1" | cut -c1-8)" = "$2" ] || { echo "$1: sha256 is not $2…"; exit 5; }; }
check "$BASE" 62ba25e0
[ "$(md5sum "$RULE" | cut -c1-8)" = 07214b84 ] || { echo "not the v9e rule"; exit 5; }
[ "$(md5sum "$YAW" | cut -c1-8)" = b7ecfe53 ] || { echo "not the v9e yaw file"; exit 5; }
case "$BG" in
  kitchen_p1) [ "$(md5sum "$VBROOT/PD_slab4_bg.usdz" | cut -c1-8)" = f33327ca ] || { echo "not the P1 usdz"; exit 5; } ;;
  mailbox) check "$PL/bg_placement_B_mailbox_v9e.json" 44b98a48 ;;
  droid1_norobot) check "$PL/bg_placement_C_droid1_norobot_v9e.json" e5db361b ;;
esac
mkdir -p "$D"
SHARE=${SHARE_GPU:-0}
if [ "$SHARE" = 1 ]; then
  grep -q 'ElRobot dice 시연' "$LOCK" 2>/dev/null || { echo "SHARE_GPU=1 but GPU_LOCK is not a demo's: not started"; exit 2; }
  PER_CHUNK_MIN=120
elif [ -n "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ]; then
  echo "a GPU job is running:"; nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv; exit 2
fi
AVAIL_MB=$(free -m | awk '/^Mem:/ {print $7}')
[ "$AVAIL_MB" -lt $([ "${SHARE_GPU:-0}" = 1 ] && echo 10240 || echo 12288) ] && { echo "available memory ${AVAIL_MB} MB < 12 GB: not started"; exit 7; }
MYLINE="teammate | ElRobot dice 시연 $BG ($KNIFE) → 받아들임 $TARGET $S7 | start $(date +%H:%M) | max $MAXMIN min$([ "$SHARE" = 1 ] && echo " | 동시 실행 SHARE_GPU=1")"
SAMPLER=; SAFETY_PIDS=()
if [ "$SHARE" = 1 ]; then
  . ${LOGS}/one_arm_elrobot/dice_runner/shared_lock.sh  # absolute: the script has cd-ed to the worktree
  shared_take || { echo "could not join GPU_LOCK"; exit 2; }
  trap 'shared_release; [ -n "$SAMPLER" ] && kill "$SAMPLER" 2>/dev/null' EXIT
else
  if ! ( set -o noclobber; echo "$MYLINE" > "$LOCK" ) 2>/dev/null; then
    echo "GPU_LOCK held:"; cat "$LOCK"; exit 2
  fi
  trap 'rm -f "$LOCK"; [ -n "$SAMPLER" ] && kill "$SAMPLER" 2>/dev/null' EXIT
fi
SUMMARY=$D/demo.log
echo "commit $SHA bg $BG b $B target $TARGET knife $KNIFE gap_mm $GAP_MM chunk $CHUNK script_pid $$ avail_mb $AVAIL_MB start $(date +%F_%T)" >> "$SUMMARY"
echo "lock: $MYLINE" >> "$SUMMARY"

accepted_now() {  # the selection over the chunks whose safety records are done: the accepted count (0 when none can be read)
  local dirs=("$@"); [ ${#dirs[@]} -eq 0 ] && { echo 0; return; }
  local out; out=$(env -u GIT_DIR CUDA_VISIBLE_DEVICES= taskset -c 12-23 nice -n 19 $PY scripts/cutting/policy/dice_select.py \
      --board-gap-mm "$GAP_MM" --knife "$KNIFE" --background-index "$B" "$D/selection" "${dirs[@]}" 2>>"$SUMMARY" | tail -1)
  [ -f "$out" ] && $PY -I -c "import json,sys; print(json.load(open(sys.argv[1]))['counts']['accepted'])" "$out" || echo 0
}

# resume after the last chunk on disk (a chunk is a folder chunk_<start>; never overwritten)
start=$FIRST
while [ -d "$D/chunk_$(printf %05d "$start")" ]; do start=$((start + CHUNK)); done
DONE_DIRS=()
for d in "$D"/chunk_*; do [ -d "$d" ] && DONE_DIRS+=("$d"); done
ACC=0
while [ "$start" -le "$LAST" ]; do
  n=$CHUNK; [ $((start + n - 1)) -gt "$LAST" ] && n=$((LAST - start + 1))
  C=$D/chunk_$(printf %05d "$start")
  echo "chunk $start count $n start $(date +%F_%T)" >> "$SUMMARY"
  ( while true; do PIDS=$(pgrep -d, -f -- "--out $C" || true)
      echo "$(date +%T) gpu_mib $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) rss_kb $( [ -n "$PIDS" ] && ps -o rss= -p "$PIDS" | awk '{s+=$1} END {print s}' || echo 0) avail_mb $(free -m | awk '/^Mem:/ {print $7}')"
      sleep 10; done ) >> "$D/resources.log" 2>&1 &
  SAMPLER=$!
  CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=${HOME}/work/compat_libs/lib OMNIGIBSON_DATA_PATH=$R/datasets_lidar OMNIGIBSON_HEADLESS=1 \
  OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH="$WT" timeout "$((PER_CHUNK_MIN * 60))" \
    systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 \
    $PY scripts/cutting/tofu_policy_episodes.py --mode dice $(chunk_args "$start" "$n") \
    --dx 4.0e-3 --robot-standoff 0.6 --robot-side stage14 --food-on-board --level-board --food-height 0.023 --fit-support tray \
    --clear --approach-ang-speed 0.4 --dice 3 3 --dice-descend 0.04 --dice-board-gap-mm "$GAP_MM" --knife "$KNIFE" --floor-plane-visible "$FLOOR" --skybox "$SKY" \
    --scene "$SCENE" --photo $R/scenes/kitchen_full_f20293.png --background "$BG" "${EXTRA[@]}" \
    --robot elrobot --robot-base-json "$BASE" --robot-base-rule "$RULE" --tofu-yaw-file "$YAW" --tofu-yaw-rule "$YAW_RULE" \
    --top-camera "$CAM" --top-size 304 224 --cameras top,wrist --out "$C" >> "$C.log" 2>&1 &
  CHILD=$!
  echo "chunk $start child_pid $CHILD" >> "$SUMMARY"
  wait "$CHILD"; RC=$?
  kill "$SAMPLER" 2>/dev/null; SAMPLER=
  echo "chunk $start exit $RC end $(date +%F_%T)" >> "$SUMMARY"
  # every seed of the chunk closed one record, named by its seed; else the run stops (a crash or a timeout is not skipped over)
  missing=0
  while IFS='|' read -r ep sk; do [ -e "$C/$ep" ] || [ -e "$C/$sk" ] || { echo "chunk $start: no record $ep" >> "$SUMMARY"; missing=1; }; done \
    < <(chunk_files "$start" "$n")
  [ "$RC" -ne 0 ] || [ "$missing" -ne 0 ] && { echo "chunk $start did not close every seed (exit $RC): stopped" >> "$SUMMARY"; break; }
  # this chunk's safety records, behind the GPU on CPU 12-23 (teammate 12-02)
  env -u GIT_DIR CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 taskset -c 12-23 nice -n 19 $PY scripts/cutting/safety_posthoc.py "$C" >> "$C.safety.log" 2>&1 &
  SAFETY_PIDS+=("$!"); echo "chunk $start safety_pid $!" >> "$SUMMARY"
  # the chunks before this one have their safety records (wait for them), so the selection over them is complete
  for p in "${SAFETY_PIDS[@]:0:${#SAFETY_PIDS[@]}-1}"; do wait "$p" 2>/dev/null; done
  ACC=$(accepted_now "${DONE_DIRS[@]}")
  echo "chunk $start: accepted $ACC over $((${#DONE_DIRS[@]})) chunk(s) with safety records $(date +%F_%T)" >> "$SUMMARY"
  DONE_DIRS+=("$C")
  [ "$ACC" -ge "$TARGET" ] && break
  start=$((start + n))
done
for p in "${SAFETY_PIDS[@]}"; do wait "$p" 2>/dev/null; done
ACC=$(accepted_now "${DONE_DIRS[@]}")
echo "end: accepted $ACC (target $TARGET) $(date +%F_%T)" >> "$SUMMARY"
