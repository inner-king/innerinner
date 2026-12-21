#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# 'Previous way + the new wrist camera' ElRobot dice demonstrations (teammate, 2026-12-10; teammate's decision 10:2x, user: "이전 방식으로 일단 하고").
# The previous way = run_demo_mat_r1b.sh's: the same 78 target seeds per background in the same <=10-seed chunks, the same runner arguments
# (gen_args_realwrist_r1.py checks the list against the argv the mat_r1 demo really ran), knife v5b_visual, v9e robot base, 4 x 4 pieces (--dice 3 3),
# --floor-plane-visible 0 --skybox og, depth -1 mm. Only change: the wrist camera = --wrist-mount-json wrist_mount_real_20261208.json (md5 e65a0f4e),
# --wrist-focal-mm 17.07221546875, --wrist-render-16-9-resize (the wrist alone: 448x252 render, PIL BILINEAR to 224x224; the top camera stays 304x224 direct). Runner = 9bcf90f (teammate/real-wrist-resize, on f98e1d9) with every real-align option (P2, saw, --dice-home-saw) off.
# A lab server: copy this file, realwrist_args_*_r1.txt and mat_r1_seeds.json to the same absolute paths; --host names the server in demo.log and host_<name>.json.
#
# r1b (12-10): + --extra-seeds S1,S2,...: single-seed chunks chunk_<seed> in the SAME demo folder (the seeds the previous demonstrations rejected: the standard selection needs a
#   record for every seed before the 78th accepted one to be `final`); the memory check reads /proc/meminfo (a Korean `free` broke the r1 check on ${SERVER}).
# Usage: run_demo_realwrist_r1b.sh <kitchen_mesh|kitchen_p1> --host NAME [--chunks I,J,...] [--seeds START COUNT] [--extra-seeds S1,S2,...] [--dry-run]
#   --chunks   indices into the background's chunk list in mat_r1_seeds.json (one 10-seed chunk is ~30 min)
#   --seeds    an explicit run (smoke): out dir gets the suffix _smoke_<START>
set -u

WT=${RW_WT:-${REPO}}
DEMO_SHA="9bcf90f3eeca081b3598c704a51020029b23ec1b"
D0=${LOGS}/one_arm_elrobot/dice_runner
SEEDS_JSON=$D0/mat_r1_seeds.json
SEEDS_SHA256="33038d81e4313de1ac28be8b618b92e52deddedb271093c151f43bd5e8dcbb0c"
DEMOS_ROOT=${RW_DEMOS_ROOT:-$D0/demos}
LOCK=${RW_LOCK:-${LOGS}/GPU_LOCK}
PY=${RW_PY:-${CONDA}/envs/simfoundry/bin/python}
R=${LOGS}/tofu_policy
MIN_AVAIL_GB=${RW_MIN_AVAIL_GB:-20}
MIN_MEM_MB=${RW_MIN_MEM_MB:-12288}
PER_CHUNK_MIN=${RW_PER_CHUNK_MIN:-90}
SAFETY_CPUS=${RW_SAFETY_CPUS:-}   # e.g. 12-13 on ${SERVER}; empty = no taskset
LOCK_WAIT_S=15
declare -A ARGS_MD5=([kitchen_mesh]=0c84a5478702f3ba27c2a5eda842d85c [kitchen_p1]=0f22adfee68e6b5f4863da30e13f0e9c)

BG=""; HOST=""; CHUNKS=""; SEEDS_START=""; SEEDS_COUNT=""; EXTRA_SEEDS=""; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --host) HOST="${2:-}"; shift 2 ;;
    --chunks) CHUNKS="${2:-}"; shift 2 ;;
    --seeds) SEEDS_START="${2:-}"; SEEDS_COUNT="${3:-}"; shift 3 ;;
    --extra-seeds) EXTRA_SEEDS="${2:-}"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n 1,20p "$0"; exit 0 ;;
    -*) echo "error: unknown option $1" >&2; exit 1 ;;
    *) [ -z "$BG" ] && BG="$1" || { echo "error: extra argument $1" >&2; exit 1; }; shift ;;
  esac
done
case "$BG" in kitchen_mesh|kitchen_p1) ;; *) echo "error: background must be kitchen_mesh or kitchen_p1" >&2; exit 1 ;; esac
[ -n "$HOST" ] || { echo "error: --host NAME is required" >&2; exit 1; }
N_MODES=0; [ -n "$SEEDS_START" ] && N_MODES=$((N_MODES+1)); [ -n "$CHUNKS" ] && N_MODES=$((N_MODES+1)); [ -n "$EXTRA_SEEDS" ] && N_MODES=$((N_MODES+1))
[ "$N_MODES" -eq 1 ] || { echo "error: give exactly one of --chunks, --seeds, --extra-seeds" >&2; exit 1; }

# Pins: the seed list, the argument list, the worktree commit (tracked files clean), the inputs
[ "$(sha256sum "$SEEDS_JSON" | cut -c1-64)" = "$SEEDS_SHA256" ] || { echo "seed list sha256 mismatch" >&2; exit 5; }
ARGS_FILE=$D0/realwrist_args_${BG}_r1.txt
[ "$(md5sum "$ARGS_FILE" | cut -c1-32)" = "${ARGS_MD5[$BG]}" ] || { echo "argument list md5 mismatch: $ARGS_FILE" >&2; exit 5; }
SHA=$(env -u GIT_DIR git -C "$WT" rev-parse HEAD 2>/dev/null || true)
[ "$SHA" = "$DEMO_SHA" ] || { echo "worktree $WT HEAD $SHA != $DEMO_SHA" >&2; exit 4; }
[ -z "$(env -u GIT_DIR git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "worktree $WT has modified tracked files" >&2; exit 4; }
S7=${SHA:0:7}
P=${LOGS}/one_arm_elrobot/placement
RULE=$D0/runs/v9c/PEDESTAL_CRITERIA_v9e_ko.md
[ "$(sha256sum "$P/v9e_robot_base_20261202_142143.json" | cut -c1-8)" = "62ba25e0" ] || { echo "base sha256 mismatch" >&2; exit 5; }
[ "$(md5sum "$RULE" | cut -c1-8)" = "07214b84" ] || { echo "rule md5 mismatch" >&2; exit 5; }
[ "$(md5sum "$P/v9e_tofu_nominal_yaw_20261202_142143.json" | cut -c1-8)" = "b7ecfe53" ] || { echo "yaw md5 mismatch" >&2; exit 5; }
[ "$(md5sum "$P/wrist_mount_real_20261208.json" | cut -c1-8)" = "e65a0f4e" ] || { echo "wrist mount md5 mismatch" >&2; exit 5; }
if [ "$BG" = "kitchen_p1" ]; then
  [ "$(md5sum ${LOGS}/background_video/bgswap/renders/default_root/PD_slab4_bg.usdz | cut -c1-8)" = "f33327ca" ] || { echo "P1 usdz md5 mismatch" >&2; exit 5; }
fi

D="$DEMOS_ROOT/demo_${S7}_${BG}_v5b_visual_mat_realwrist_r1"
[ -n "$SEEDS_START" ] && D="${D}_smoke_${SEEDS_START}"  # --chunks and --extra-seeds write into the production folder
mapfile -t BASE_ARGS < "$ARGS_FILE"

# Tasks: "<tag> <start> <count>" per line
TASKS=$("$PY" -I - "$SEEDS_JSON" "$BG" "$CHUNKS" "$SEEDS_START" "$SEEDS_COUNT" "$D" "$EXTRA_SEEDS" <<'PYEOF'
import json, sys
from pathlib import Path
doc = json.loads(Path(sys.argv[1]).read_text())
chunks = doc["backgrounds"][sys.argv[2]]["chunks"]
if sys.argv[4]:
    print(f"chunk_{int(sys.argv[4]):05d} {int(sys.argv[4])} {int(sys.argv[5])}")
    raise SystemExit(0)
out = Path(sys.argv[6])
if sys.argv[7]:
    for s in (int(x) for x in sys.argv[7].split(",")):
        c = out / f"chunk_{s:05d}"
        if c.exists() and ((c / f"ep_{s:05d}.npz").is_file() or (c / f"skipped_{s:05d}.json").is_file()):
            continue  # done
        print(f"chunk_{s:05d} {s} 1")
    raise SystemExit(0)
for i in (int(x) for x in sys.argv[3].split(",")):
    start, count = chunks[i]
    if (out / f"chunk_{start:05d}").exists() and all((out / f"chunk_{start:05d}" / f"ep_{s:05d}.npz").is_file() or (out / f"chunk_{start:05d}" / f"skipped_{s:05d}.json").is_file() for s in range(start, start + count)):
        continue  # done
    print(f"chunk_{start:05d} {start} {count}")
PYEOF
) || exit 1

if [ "$DRY" -eq 1 ]; then
  echo "DRY-RUN host=$HOST bg=$BG sha=$SHA out=$D"; echo "args: ${BASE_ARGS[*]}"
  while read -r tag start count; do [ -n "${tag:-}" ] && echo "  $tag: --seeds $start $count --out $D/$tag"; done <<< "$TASKS"
  exit 0
fi

check_disk() { local g; g=$(df -BG --output=avail / | tail -n 1 | tr -dc 0-9); [ -n "$g" ] && [ "$g" -ge "$MIN_AVAIL_GB" ] || { echo "STOP: / free ${g:-?} GB < $MIN_AVAIL_GB GB" >&2; return 7; }; echo "disk_avail_gb=$g"; }
check_disk || exit 7
AV=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo); [ "$AV" -ge "$MIN_MEM_MB" ] || { echo "available memory ${AV} MB < ${MIN_MEM_MB} MB: not started" >&2; exit 7; }

LOCKLINE="teammate | realwrist dice 시연 ($BG ${CHUNKS:+chunks $CHUNKS}${SEEDS_START:+seeds $SEEDS_START:$SEEDS_COUNT}${EXTRA_SEEDS:+extra seeds ${EXTRA_SEEDS:0:40}}) $HOST $S7 | start $(date +%H:%M) | max 600 min"
while ! ( set -o noclobber; echo "$LOCKLINE" > "$LOCK" ) 2>/dev/null; do
  echo "[$(date +%F_%T)] waiting for GPU_LOCK: $(cat "$LOCK" 2>/dev/null || true)"; sleep "$LOCK_WAIT_S"
done
trap '[ "$(cat "$LOCK" 2>/dev/null)" = "$LOCKLINE" ] && rm -f "$LOCK"' EXIT
while [ -n "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama' || true)" ]; do
  echo "[$(date +%F_%T)] waiting for GPU compute apps to finish"; sleep "$LOCK_WAIT_S"
done

cd "$WT" || exit 4
mkdir -p "$D"
SUMMARY="$D/demo.log"; PIDLOG="$D/pids.log"
{ echo "{\"host\": \"$HOST\", \"ip_hint\": \"$(hostname -I | awk '{print $1}')\", \"os_hostname\": \"$(hostname)\", \"gpu\": \"$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)\", \"commit\": \"$SHA\", \"seeds_sha256\": \"$SEEDS_SHA256\", \"args_md5\": \"${ARGS_MD5[$BG]}\", \"started\": \"$(date +%F_%T)\"}"; } >> "$D/host_${HOST}.jsonl"
echo "[$(date +%F_%T)] start bg=$BG host=$HOST sha=$SHA args_md5=${ARGS_MD5[$BG]} script_pid=$$ lock=$LOCKLINE" | tee -a "$SUMMARY"

SAFETY_PIDS=()
while read -r tag start count; do
  [ -n "${tag:-}" ] || continue
  check_disk >> "$SUMMARY" 2>&1 || { echo "[$(date +%F_%T)] STOP low disk before $tag" | tee -a "$SUMMARY" >&2; exit 7; }
  C="$D/$tag"
  echo "[$(date +%F_%T)] host=$HOST chunk=$tag start=$start count=$count begin" | tee -a "$SUMMARY"
  setsid nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=${HOME}/work/compat_libs/lib OMNIGIBSON_DATA_PATH="$R/datasets_lidar" \
    OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH="$WT" timeout "$((PER_CHUNK_MIN * 60))" \
    "$PY" "$WT/scripts/cutting/tofu_policy_episodes.py" "${BASE_ARGS[@]}" --seeds "$start" "$count" --out "$C" >> "$C.log" 2>&1 < /dev/null &
  CHILD=$!
  echo "$(date +%F_%T) host=$HOST chunk=$tag kind=gpu pid=$CHILD seeds=$start:$count" | tee -a "$PIDLOG" >> "$SUMMARY"
  wait "$CHILD"; RC=$?
  echo "[$(date +%F_%T)] host=$HOST chunk=$tag kind=gpu pid=$CHILD exit=$RC" | tee -a "$PIDLOG" | tee -a "$SUMMARY"
  missing=0
  for ((s = start; s < start + count; s++)); do
    if [ ! -e "$C/$(printf 'ep_%05d.json' "$s")" ] && [ ! -e "$C/$(printf 'skipped_%05d.json' "$s")" ]; then
      echo "[$(date +%F_%T)] chunk=$tag missing record for seed $s" | tee -a "$SUMMARY"; missing=1
    fi
  done
  if [ "$RC" -ne 0 ] || [ "$missing" -ne 0 ]; then
    echo "[$(date +%F_%T)] STOP chunk=$tag failed (rc=$RC missing=$missing)" | tee -a "$SUMMARY" >&2
    for sp in "${SAFETY_PIDS[@]}"; do wait "$sp" 2>/dev/null || true; done
    exit 9
  fi
  PIN=(nice -n 19); [ -n "$SAFETY_CPUS" ] && PIN+=(taskset -c "$SAFETY_CPUS")
  env -u GIT_DIR CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "${PIN[@]}" \
    "$PY" "$WT/scripts/cutting/safety_posthoc.py" "$C" >> "$C.safety.log" 2>&1 < /dev/null &
  SPID=$!; SAFETY_PIDS+=("$SPID")
  echo "$(date +%F_%T) host=$HOST chunk=$tag kind=safety pid=$SPID" | tee -a "$PIDLOG" >> "$SUMMARY"
done <<< "$TASKS"

SAFETY_FAIL=0
for sp in "${SAFETY_PIDS[@]}"; do
  wait "$sp"; SRC=$?
  echo "[$(date +%F_%T)] safety pid=$sp exit=$SRC" | tee -a "$PIDLOG" | tee -a "$SUMMARY"
  [ "$SRC" -ne 0 ] && SAFETY_FAIL=$((SAFETY_FAIL + 1))
done
echo "[$(date +%F_%T)] done bg=$BG host=$HOST safety_fail=$SAFETY_FAIL" | tee -a "$SUMMARY"
[ "$SAFETY_FAIL" -eq 0 ] || exit 10
