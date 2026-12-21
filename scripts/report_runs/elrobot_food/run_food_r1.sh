#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# FOOD MATRIX pilot run (teammate, 2026-12-10; FOOD_MATRIX_PILOT_r1_ko.md 0c27decb): one generic launcher, the food is a row of food_matrix_r1/food_rows_r1.json
#   {"rows": {"<key>": {"args", "args_md5", "base", "base_md5", "yaw", "yaw_md5", "name"}}} (written by the row generator, never edited by hand).
# (derived from the cucumber mesh pilot run, VEG_CUCUMBER_MESH_PILOT_r1_ko.md 820e922f): R = SimFoundry-reconstructed kitchen cucumber end 60 mm, J = Jiwoo's cucumber D30 x L70 (flat 3 mm).
# Derived from run_veg_pilot_r1.sh: the target picks its argument file (veg_cucumber_mesh_r1/vegmesh_args_<R|J>_*_r1.txt, md5 pinned) and its base + yaw (md5 pinned).
# (was: Vegetable pilot run (teammate, 2026-12-10; VEG_PILOT_PLAN_r1_ko.md): P-V0g (--dice-plan-only) or one cucumber episode, with the veg argument list (veg_args_<bg>_r1.txt = the tofu
# demonstrations' arguments with the veg base + yaw, --dice 2 0, --food-height 0.015, --material cucumber --food-footprint-mm 30 60, and the new wrist camera).
# usage: run_food_r1.sh <row key> <plan-only|episode> --host NAME --seeds START COUNT [--tag TAG] [--dry-run]
#   GPU_LOCK (noclobber, owner-checked trap) as the demonstrations' launcher; --cotenant (${SERVER} while the training runs): no GPU_LOCK, but GPU_COTENANT (noclobber, own line)
#   and at most ONE GPU compute app present (the training), and >= 4 GB GPU memory free. Output: veg_pilot_r1/runs/<tag>_<host>_<stamp>/.
# 12-10 17:3x: the runner timeout was a flat 1800 s, which cut 10-seed chunks at ~7 episodes (rc 124, ~257 s/episode with the boot); now 300 s + 420 s per seed.
set -u
V=${LOGS}/onearm_dice_policy/food_matrix_r1
WT=${VEG_WT:-${REPO}}
PY=${CONDA}/envs/simfoundry/bin/python
R=${LOGS}/tofu_policy
LOCK=${LOGS}/GPU_LOCK; COT=${LOGS}/GPU_COTENANT
TARGET=${1:-}; shift || true; MODE=${1:-}; shift || true
HOST=""; S0=""; SN=""; TAG=""; EXTRA=""; COTENANT=0; DRY=0; BG=kitchen_mesh
while [ $# -gt 0 ]; do case "$1" in
  --host) HOST=$2; shift 2 ;; --seeds) S0=$2; SN=$3; shift 3 ;; --tag) TAG=$2; shift 2 ;; --extra) EXTRA=$2; shift 2 ;;
  --dry-run) DRY=1; shift ;; *) echo "error: unknown $1" >&2; exit 1 ;; esac; done
case "$MODE" in plan-only|episode) ;; *) echo "usage: $0 <row key> <plan-only|episode> --host NAME --seeds S N" >&2; exit 1 ;; esac
[ -n "$HOST" ] && [ -n "$S0" ] || { echo "error: --host and --seeds required" >&2; exit 1; }
ROW=$("$PY" -I - "$V/food_rows_r1.json" "$TARGET" <<'PYEOF'
import json, sys
rows = json.load(open(sys.argv[1]))["rows"]
r = rows.get(sys.argv[2])
if r is None:
    sys.exit(f"no row {sys.argv[2]!r} in food_rows_r1.json (rows: {sorted(rows)})")
print(r["args"], r["args_md5"], r["base"], r["base_md5"], r["yaw"], r["yaw_md5"], r["name"])
PYEOF
) || exit 1
read -r ARGS AMD5 BASEF BMD5 YAWF YMD5 NAMEPART <<< "$ROW"
[ "$(md5sum "$ARGS" | cut -c1-32)" = "$AMD5" ] || { echo "argument list md5 mismatch ($ARGS)" >&2; exit 5; }
[ "$(md5sum "$BASEF" | cut -c1-32)" = "$BMD5" ] || { echo "base md5 mismatch" >&2; exit 5; }
[ "$(md5sum "$YAWF" | cut -c1-32)" = "$YMD5" ] || { echo "yaw md5 mismatch" >&2; exit 5; }
grep -qx -- "$BASEF" "$ARGS" && grep -qx -- "$YAWF" "$ARGS" || { echo "the argument file does not name the row's base and yaw" >&2; exit 5; }
P=${LOGS}/one_arm_elrobot/placement
[ "$(md5sum $P/wrist_mount_real_20261208.json | cut -c1-8)" = "e65a0f4e" ] || { echo "wrist mount md5 mismatch" >&2; exit 5; }
SHA=$(env -u GIT_DIR git -C "$WT" rev-parse HEAD); [ -z "$(env -u GIT_DIR git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "worktree has modified tracked files" >&2; exit 4; }
mapfile -t A < "$ARGS"
STAMP=$(date +%Y%m%d_%H%M%S); TAG=${TAG:-$MODE}; OUT=$V/runs/${NAMEPART}_${TAG}_${HOST}_$STAMP
FLAGS=(); [ "$MODE" = plan-only ] && FLAGS+=(--dice-plan-only)
CMD=("${A[@]}" "${FLAGS[@]}" --seeds "$S0" "$SN" --out "$OUT")
[ -n "$EXTRA" ] && read -r -a XA <<< "$EXTRA" && CMD+=("${XA[@]}")
if [ "$DRY" = 1 ]; then echo "DRY host=$HOST mode=$MODE sha=$SHA out=$OUT cotenant=$COTENANT"; echo "${CMD[*]}" | cut -c1-400; exit 0; fi
AV=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo); [ "$AV" -ge 12288 ] || { echo "available memory ${AV} MB < 12 GB" >&2; exit 7; }
LINE="teammate | 음식 파일럿 $TARGET $MODE seeds $S0:$SN $HOST $SHA | start $(date +%H:%M) | max $(( (300 + SN * 420) / 60 )) min"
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
  timeout $((300 + SN * 420)) "$PY" "$WT/scripts/cutting/tofu_policy_episodes.py" "${CMD[@]}" >> "$OUT/run.out" 2>&1
RC=$?; echo "[$(date +%F_%T)] exit $RC" | tee -a "$OUT/run.log"; exit $RC
