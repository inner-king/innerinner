#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Vegetable pilot run (teammate, 2026-12-10; VEG_PILOT_PLAN_r1_ko.md): P-V0g (--dice-plan-only) or one cucumber episode, with the veg argument list (veg_args_<bg>_r1.txt = the tofu
# demonstrations' arguments with the veg base + yaw, --dice 2 0, --food-height 0.015, --material cucumber --food-footprint-mm 30 60, and the new wrist camera).
# usage: run_veg_pilot_r1.sh <plan-only|episode> --host NAME --seeds START COUNT [--tag TAG] [--extra "ARGS ..."] [--cotenant] [--dry-run]
#   GPU_LOCK (noclobber, owner-checked trap) as the demonstrations' launcher; --cotenant (${SERVER} while the training runs): no GPU_LOCK, but GPU_COTENANT (noclobber, own line)
#   and at most ONE GPU compute app present (the training), and >= 4 GB GPU memory free. Output: veg_pilot_r1/runs/<tag>_<host>_<stamp>/.
set -u
V=${LOGS}/onearm_dice_policy/veg_pilot_r1
WT=${VEG_WT:-${REPO}}
PY=${CONDA}/envs/simfoundry/bin/python
R=${LOGS}/tofu_policy
LOCK=${LOGS}/GPU_LOCK; COT=${LOGS}/GPU_COTENANT
MODE=${1:-}; shift || true
HOST=""; S0=""; SN=""; TAG=""; EXTRA=""; COTENANT=0; DRY=0; BG=kitchen_mesh
while [ $# -gt 0 ]; do case "$1" in
  --host) HOST=$2; shift 2 ;; --seeds) S0=$2; SN=$3; shift 3 ;; --tag) TAG=$2; shift 2 ;; --extra) EXTRA=$2; shift 2 ;;
  --cotenant) COTENANT=1; shift ;; --dry-run) DRY=1; shift ;; *) echo "error: unknown $1" >&2; exit 1 ;; esac; done
case "$MODE" in plan-only|episode) ;; *) echo "usage: $0 <plan-only|episode> --host NAME --seeds S N" >&2; exit 1 ;; esac
[ -n "$HOST" ] && [ -n "$S0" ] || { echo "error: --host and --seeds required" >&2; exit 1; }
ARGS=$V/veg_args_${BG}_r1.txt
[ "$(md5sum "$ARGS" | cut -c1-32)" = "4b2b664c85e7692975f8b53fe0e555fd" ] || { echo "argument list md5 mismatch" >&2; exit 5; }
P=${LOGS}/one_arm_elrobot/placement
[ "$(md5sum $P/v9e_veg_base_20261210_125400.json | cut -c1-32)" = "4d4e472c6abab61bf372f57a12357da5" ] || { echo "veg base md5 mismatch" >&2; exit 5; }
[ "$(md5sum $P/v9e_veg_tofu_nominal_yaw_20261210_125400.json | cut -c1-32)" = "7d0a1a14f6e942894e50d93deee6bcdd" ] || { echo "veg yaw md5 mismatch" >&2; exit 5; }
[ "$(md5sum $P/wrist_mount_real_20261208.json | cut -c1-8)" = "e65a0f4e" ] || { echo "wrist mount md5 mismatch" >&2; exit 5; }
SHA=$(env -u GIT_DIR git -C "$WT" rev-parse HEAD); [ -z "$(env -u GIT_DIR git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "worktree has modified tracked files" >&2; exit 4; }
mapfile -t A < "$ARGS"
STAMP=$(date +%Y%m%d_%H%M%S); TAG=${TAG:-$MODE}; OUT=$V/runs/${TAG}_${HOST}_$STAMP
FLAGS=(); [ "$MODE" = plan-only ] && FLAGS+=(--dice-plan-only)
CMD=("${A[@]}" "${FLAGS[@]}" --seeds "$S0" "$SN" --out "$OUT")
[ -n "$EXTRA" ] && read -r -a XA <<< "$EXTRA" && CMD+=("${XA[@]}")
if [ "$DRY" = 1 ]; then echo "DRY host=$HOST mode=$MODE sha=$SHA out=$OUT cotenant=$COTENANT"; echo "${CMD[*]}" | cut -c1-400; exit 0; fi
AV=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo); [ "$AV" -ge 12288 ] || { echo "available memory ${AV} MB < 12 GB" >&2; exit 7; }
LINE="teammate | 야채 파일럿 $MODE seeds $S0:$SN $HOST $SHA | start $(date +%H:%M) | max 30 min"
if [ "$COTENANT" = 1 ]; then
  N=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l); [ "$N" -le 1 ] || { echo "co-tenant: $N GPU apps present (more than the training)" >&2; exit 2; }
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 4096 ] || { echo "co-tenant: only ${FREE} MiB GPU memory free" >&2; exit 2; }
  ( set -o noclobber; echo "$LINE" > "$COT" ) 2>/dev/null || { echo "GPU_COTENANT held: $(cat $COT)" >&2; exit 2; }
  trap '[ "$(cat "$COT" 2>/dev/null)" = "$LINE" ] && rm -f "$COT"' EXIT
else
  [ -z "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ] || { echo "a GPU job is running" >&2; exit 2; }
  ( set -o noclobber; echo "$LINE" > "$LOCK" ) 2>/dev/null || { echo "GPU_LOCK held: $(cat $LOCK)" >&2; exit 2; }
  trap '[ "$(cat "$LOCK" 2>/dev/null)" = "$LINE" ] && rm -f "$LOCK"' EXIT
fi
mkdir -p "$OUT"; echo "[$(date +%F_%T)] start $MODE host=$HOST sha=$SHA seeds=$S0:$SN cotenant=$COTENANT out=$OUT" | tee -a "$OUT/run.log"
cd "$WT" || exit 4
env CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=${HOME}/work/compat_libs/lib OMNIGIBSON_DATA_PATH=$R/datasets_lidar OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH="$WT" \
  timeout 1800 "$PY" "$WT/scripts/cutting/tofu_policy_episodes.py" "${CMD[@]}" >> "$OUT/run.out" 2>&1
RC=$?; echo "[$(date +%F_%T)] exit $RC" | tee -a "$OUT/run.log"; exit $RC
