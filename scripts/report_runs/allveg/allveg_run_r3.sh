#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# r3 (teammate 12-19 02:0x, teammate review of r2): r2 plus a refusal of an unknown row key before the lock (r1/r2 passed it: empty fields compared equal).
# r2 rows (teammate 12-19 01:4x, PLAN §4 fixes): the only change from the previous version is the rows file allveg_rows_r1.json -> allveg_rows_r2.json (r1 rows unchanged + "<veg>_gap2" rows).
# All-vegetable demonstrations (teammate, 2026-12-18; PLAN_demo_r1_ko.md 2d7b891e, DECISIONS_coord_r1_ko.md 8f22a89d). ${SERVER} only.
# r1 review fixes (teammate, 12-18 22:xx, before any GPU run): runner time limit and lock max scale with P; the exit trap keeps the lock until the runners' groups are gone.
# usage: allveg_run_r1.sh <jobs file> <P = 1 or 2> [--dry-run]
#   jobs file: one job per line "<veg> <plan-only|episode|warmup> <first seed> <count>" (# comments); <veg> is a row of allveg_rows_r2.json.
#   Takes GPU_LOCK once (noclobber, waits for a free card: no lock, no GPU app), runs the jobs in order with at most P runners at a time,
#   each runner the food pilot's command (run_food_r1.sh's environment and timeout 300 s + 420 s per seed) with the row's argument file,
#   output allveg_r1/runs/<veg>_<mode>_s<first seed>_<stamp>/ (on /, never /data). After an episode job: safety_posthoc.py on the CPU (nice 19).
#   The lock goes when the last runner ends (owner-checked trap); the safety steps are waited for after that. A STOP file stops new jobs.
#   Log: allveg_r1/allveg_run_r1.log, one line per job start and end (rc, wall seconds, GPU memory used at the start of the next job).
set -u
X=$(cd "$(dirname "$0")" && pwd); ROWS=$X/allveg_rows_r2.json; LOG=$X/allveg_run_r2.log
JOBS=${1:?jobs file}; P=${2:?P}; DRY=0; [ "${3:-}" = --dry-run ] && DRY=1
case "$P" in 1|2) ;; *) echo "P must be 1 or 2" >&2; exit 1 ;; esac
PY=${CONDA}/envs/simfoundry/bin/python
R=${LOGS}/tofu_policy
LOCK=${LOGS}/GPU_LOCK
say() { echo "[$(date +%F_%T)] $*" | tee -a "$LOG"; }
[ -f "$ROWS" ] || { echo "no $ROWS" >&2; exit 1; }
[ "$(md5sum < ${LOGS}/one_arm_elrobot/placement/wrist_mount_real_20261208.json | cut -c1-8)" = e65a0f4e ] || { echo "wrist mount md5" >&2; exit 5; }
row() {  # veg -> "args args_md5 base base_md5 yaw yaw_md5 tree commit"
  "$PY" -I -c "import json,sys; r=json.load(open(sys.argv[1]))['rows'][sys.argv[2]]; print(r['args'], r['args_md5'], r['base'], r['base_md5'], r['yaw'], r['yaw_md5'], r['tree'], r['commit'])" "$ROWS" "$1"
}
mapfile -t L < <(grep -v -E '^\s*(#|$)' "$JOBS")
[ "${#L[@]}" -gt 0 ] || { echo "no jobs" >&2; exit 1; }
TOTAL=0
for j in "${L[@]}"; do  # check every job before the lock
  read -r VEG MODE S N <<< "$j"
  case "$MODE" in plan-only|episode|warmup) ;; *) echo "bad mode in: $j" >&2; exit 1 ;; esac
  [[ "$S" =~ ^[0-9]+$ && "$N" =~ ^[1-9][0-9]*$ ]] || { echo "bad seeds in: $j" >&2; exit 1; }
  read -r A AM B BM Y YM WT C <<< "$(row "$VEG")" || { echo "no row $VEG" >&2; exit 1; }
  [ -n "$A" ] && [ -n "$C" ] || { echo "no row $VEG" >&2; exit 1; }  # r3 (teammate review 12-19): an unknown key gave empty fields, and empty = empty passed every check
  [ "$(md5sum < "$A" | cut -c1-32)" = "$AM" ] && [ "$(md5sum < "$B" | cut -c1-32)" = "$BM" ] && [ "$(md5sum < "$Y" | cut -c1-32)" = "$YM" ] || { echo "$VEG md5 mismatch" >&2; exit 5; }
  [ "$(env -u GIT_DIR git -C "$WT" rev-parse HEAD)" = "$C" ] && [ -z "$(env -u GIT_DIR git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "$WT not clean at $C" >&2; exit 4; }
  TOTAL=$((TOTAL + 300 + N * 420 * P))  # teammate review: side by side an episode can take up to twice as long
done
MAXMIN=$(( TOTAL / 60 / P + 30 ))
if [ "$DRY" = 1 ]; then echo "DRY ${#L[@]} jobs P=$P lock max ${MAXMIN} min"; for j in "${L[@]}"; do echo "  $j"; done; exit 0; fi
LINE=; RUNPIDS=(); SAFEPIDS=()
release() { [ -n "$LINE" ] && [ "$(cat "$LOCK" 2>/dev/null)" = "$LINE" ] && rm -f "$LOCK"; LINE=; }
stop_all() {  # TERM the runners' groups and keep the lock until they are gone (at most 70 s; teammate review)
  local p i; for p in "${RUNPIDS[@]}"; do kill -TERM -- -"$p" 2>/dev/null; done
  for i in $(seq 70); do for p in "${RUNPIDS[@]}"; do kill -0 -- -"$p" 2>/dev/null && break; p=; done; [ -z "${p:-}" ] && break; sleep 1; done
  for p in "${RUNPIDS[@]}"; do kill -KILL -- -"$p" 2>/dev/null; done
}
trap 'stop_all; release' EXIT
trap 'say "signal"; exit 143' TERM INT HUP
gpu_apps() { nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama'; }
w=0
while :; do  # wait for a free card, then take the lock
  [ -e "$X/STOP" ] && { say "STOP file before the lock"; exit 1; }
  if [ ! -e "$LOCK" ] && [ -z "$(gpu_apps)" ]; then
    LINE="teammate | 모든 야채 시연 $(basename "$JOBS") P=$P | start $(date +%F_%H:%M) | max $MAXMIN min"
    ( set -o noclobber; echo "$LINE" > "$LOCK" ) 2>/dev/null && break; LINE=
  fi
  [ $w = 0 ] && say "waiting for the GPU: lock [$(cat "$LOCK" 2>/dev/null)] apps [$(gpu_apps | tr '\n' ';')]"; w=1; sleep 20
done
say "lock taken: $LINE; jobs $(basename "$JOBS") ($(md5sum < "$JOBS" | cut -c1-8)) P=$P"
declare -A JOUT JT0
launch() {  # one job in its own process group; its pid in RUNPIDS
  local VEG=$1 MODE=$2 S=$3 N=$4 A AM B BM Y YM WT C OUT FL=()
  read -r A AM B BM Y YM WT C <<< "$(row "$VEG")"
  OUT=$X/runs/${VEG}_${MODE}_s$(printf %05d "$S")_$(date +%Y%m%d_%H%M%S); mkdir -p "$OUT"
  [ "$MODE" = plan-only ] && FL=(--dice-plan-only)
  mapfile -t AR < "$A"
  setsid env -C "$WT" CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=${HOME}/work/compat_libs/lib OMNIGIBSON_DATA_PATH=$R/datasets_lidar OMNIGIBSON_HEADLESS=1 \
    OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH="$WT" timeout -k 60 $((300 + N * 420 * P)) "$PY" "$WT/scripts/cutting/tofu_policy_episodes.py" \
    "${AR[@]}" "${FL[@]}" --seeds "$S" "$N" --out "$OUT" > "$OUT/run.out" 2>&1 &
  local pid=$!; RUNPIDS+=("$pid"); JOUT[$pid]="$VEG $MODE $S $N $OUT $WT"; JT0[$pid]=$(date +%s)
  say "start $VEG $MODE seeds $S+$N pid $pid gpu_mem_used $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB out $OUT"
}
reap() {  # wait for one runner (wait -n -p: its pid and its own exit code); log it; start its safety step
  local p rc keep=() VEG MODE S N OUT WT q
  wait -n -p p "${RUNPIDS[@]}"; rc=$?
  [ -n "${p:-}" ] || { say "wait -n returned without a pid (rc $rc)"; sleep 5; return; }
  for q in "${RUNPIDS[@]}"; do [ "$q" = "$p" ] || keep+=("$q"); done; RUNPIDS=("${keep[@]}")
  read -r VEG MODE S N OUT WT <<< "${JOUT[$p]}"
  say "exit $VEG $MODE seeds $S+$N rc $rc wall $(( $(date +%s) - JT0[$p] )) s episodes $(ls "$OUT" | grep -c -E '^ep_[0-9]{5}\.json$') out $OUT"
  if [ "$MODE" != plan-only ] && ls "$OUT"/ep_*.npz > /dev/null 2>&1; then
    ( cd "$WT" && env -u GIT_DIR CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 taskset -c 20-23 nice -n 19 "$PY" -I scripts/cutting/safety_posthoc.py "$OUT" > "$OUT/safety.out" 2>&1; \
      echo "safety rc $? $(ls "$OUT" | grep -c '^safety_ep_') records" >> "$OUT/safety.out" ) &
    SAFEPIDS+=("$!")
  fi
}
for j in "${L[@]}"; do
  read -r VEG MODE S N <<< "$j"
  while [ "${#RUNPIDS[@]}" -ge "$P" ]; do reap; done
  [ -e "$X/STOP" ] && { say "STOP file: no new jobs"; break; }
  AV=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$AV" -lt 12288 ] || [ "$FREE" -lt 4096 ]; then
    say "memory short (RAM ${AV} MB, GPU free ${FREE} MiB): waiting for the running job"; while [ "${#RUNPIDS[@]}" -gt 0 ]; do reap; done
  fi
  launch "$VEG" "$MODE" "$S" "$N"
  sleep 60  # stagger the boots
done
while [ "${#RUNPIDS[@]}" -gt 0 ]; do reap; done
release; say "lock released"
for p in "${SAFEPIDS[@]}"; do wait "$p"; done
say "ALL DONE $(basename "$JOBS")"
