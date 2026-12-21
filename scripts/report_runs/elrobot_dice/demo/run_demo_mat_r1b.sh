#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Regenerate the 156 training+holdout ElRobot dice demonstrations (78 kitchen_mesh + 78 kitchen_p1)
# with realistic_stainless knife (black handle) + white_painted arm at commit 4d071e9 (r1b).
#
# Fixes from r1 (b593f481) review:
#   1) Strict while-loop argument parsing: supports combined flags (--smoke --dry-run) and rejects
#      any unknown or extra positional argument with exit 1.
#   2) Propagates safety_posthoc.py failures: waits for all safety jobs and exits 10 if any failed.
#   3) Retry-once guard checks existence of chunk_retry_<seed:05d> directory itself (even if skipped/empty).
#
# Usage:
#   run_demo_mat_r1b.sh <kitchen_mesh|kitchen_p1|all> [--dry-run] [--smoke] [--retry-seeds S1,S2,...]
set -u

WT=${MAT_WT:-${REPO}}
DEMO_SHA="4d071e910ab17ce590aab5da188ce34126aaecfd"
SEEDS_JSON=${MAT_SEEDS_JSON:-${LOGS}/one_arm_elrobot/dice_runner/mat_r1_seeds.json}
SEEDS_SHA256="33038d81e4313de1ac28be8b618b92e52deddedb271093c151f43bd5e8dcbb0c"
DEMOS_ROOT=${MAT_DEMOS_ROOT:-${LOGS}/one_arm_elrobot/dice_runner/demos}
LOCK=${MAT_LOCK:-${LOGS}/GPU_LOCK}
PY=${MAT_PY:-${CONDA}/envs/simfoundry/bin/python}
R=${LOGS}/tofu_policy
MIN_AVAIL_GB=${MAT_MIN_AVAIL_GB:-20}
PER_CHUNK_MIN=${MAT_PER_CHUNK_MIN:-90}
MAXMIN=720
LOCK_WAIT_S=${MAT_LOCK_WAIT_S:-15}

BG_ARG=""
DRY_RUN=0
SMOKE=0
RETRY_SEEDS=""
POSITIONAL=()

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --smoke)
      SMOKE=1
      shift
      ;;
    --retry-seeds)
      if [ $# -lt 2 ] || [ -z "$2" ] || [[ "$2" == -* ]]; then
        echo "error: --retry-seeds requires a comma-separated seed list" >&2
        exit 1
      fi
      RETRY_SEEDS="$2"
      shift 2
      ;;
    -h|--help)
      echo "usage: $0 <kitchen_mesh|kitchen_p1|all> [--dry-run] [--smoke] [--retry-seeds S1,S2,...]"
      exit 0
      ;;
    -*)
      echo "error: unknown option: $1" >&2
      exit 1
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

if [ "${#POSITIONAL[@]}" -ne 1 ]; then
  echo "error: expected exactly 1 positional background argument, got ${#POSITIONAL[@]} (${POSITIONAL[*]:-})" >&2
  echo "usage: $0 <kitchen_mesh|kitchen_p1|all> [--dry-run] [--smoke] [--retry-seeds S1,S2,...]" >&2
  exit 1
fi
BG_ARG="${POSITIONAL[0]}"

case "$BG_ARG" in
  kitchen_mesh) BGS=(kitchen_mesh) ;;
  kitchen_p1) BGS=(kitchen_p1) ;;
  all) BGS=(kitchen_mesh kitchen_p1) ;;
  *) echo "error: unknown background: $BG_ARG (expected kitchen_mesh, kitchen_p1, or all)" >&2; exit 1 ;;
esac

if [ "$SMOKE" -eq 1 ] && [ "$BG_ARG" != "kitchen_mesh" ]; then
  echo "error: --smoke runs seed 0 on kitchen_mesh only (got $BG_ARG)" >&2
  exit 1
fi
if [ "$SMOKE" -eq 1 ] && [ -n "$RETRY_SEEDS" ]; then
  echo "error: --smoke cannot be combined with --retry-seeds" >&2
  exit 1
fi
if [ -n "$RETRY_SEEDS" ] && [ "$BG_ARG" = "all" ]; then
  echo "error: --retry-seeds requires a single background (kitchen_mesh or kitchen_p1)" >&2
  exit 1
fi

# Verify pinned seed list sha256 and clean worktree at DEMO_SHA
[ -f "$SEEDS_JSON" ] || { echo "missing seed list: $SEEDS_JSON" >&2; exit 5; }
GOT_SEEDS_SHA=$(sha256sum "$SEEDS_JSON" | cut -c1-64)
[ "$GOT_SEEDS_SHA" = "$SEEDS_SHA256" ] || { echo "seed list sha256 mismatch: $GOT_SEEDS_SHA != $SEEDS_SHA256" >&2; exit 5; }

SHA=$(git -C "$WT" rev-parse HEAD 2>/dev/null || true)
[ "$SHA" = "$DEMO_SHA" ] || { echo "worktree $WT HEAD $SHA != $DEMO_SHA" >&2; exit 4; }
[ -z "$(git -C "$WT" status --porcelain)" ] || { echo "worktree $WT is not clean" >&2; exit 4; }
S7=${SHA:0:7}

# Build exact runner CLI args from original chunk setup.json + ONLY the two material flags (+ --seeds / --out)
reconstruct_args() {
  local bg="$1"
  CUDA_VISIBLE_DEVICES= "$PY" -I - "$SEEDS_JSON" "$bg" <<'PYEOF'
import json
import sys
from pathlib import Path

doc = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
bg = sys.argv[2]
setup_p = Path(doc["backgrounds"][bg]["orig_setup_json"])
a = json.loads(setup_p.read_text(encoding="utf-8"))["args"]

flags = [
    "--mode", str(a["mode"]),
    "--dx", str(a["dx"]),
    "--physics-hz", str(a["physics_hz"]),
    "--policy-hz", str(a["policy_hz"]),
    "--img", str(a["img"]),
    "--warmup-renders", str(a["warmup_renders"]),
    "--robot-standoff", str(a["robot_standoff"]),
    "--robot-side", str(a["robot_side"]),
    "--fit-support", str(a["fit_support"]),
    "--food-shape", str(a["food_shape"]),
    "--food-height", str(a["food_height"]),
    "--approach-ang-speed", str(a["approach_ang_speed"]),
    "--dice", str(a["dice"][0]), str(a["dice"][1]),
    "--dice-descend", str(a["dice_descend"]),
    "--dice-board-gap-mm", str(a["dice_board_gap_mm"]),
    "--knife", str(a["knife"]),
    "--floor-plane-visible", str(a["floor_plane_visible"]),
    "--skybox", str(a["skybox"]),
    "--scene", str(a["scene"]),
    "--photo", str(a["photo"]),
    "--background", str(a["background"]),
    "--robot", str(a["robot"]),
    "--robot-base-json", str(a["robot_base_json"]),
    "--robot-base-rule", str(a["robot_base_rule"]),
    "--tofu-yaw-file", str(a["tofu_yaw_file"]),
    "--tofu-yaw-rule", str(a["tofu_yaw_rule"]),
    "--top-camera", str(a["top_camera"]),
    "--top-size", str(a["top_size"][0]), str(a["top_size"][1]),
    "--cameras", str(a["cameras"]),
]
if a.get("food_on_board"):
    flags.append("--food-on-board")
if a.get("level_board"):
    flags.append("--level-board")
if a.get("visual_background_root"):
    flags.extend(["--visual-background-root", str(a["visual_background_root"])])
if a.get("clear") == []:
    flags.append("--clear")
elif a.get("clear"):
    flags.append("--clear")
    flags.extend(str(x) for x in a["clear"])

# ONLY added flags relative to original setup.json:
flags.extend([
    "--knife-material", doc["knife_material"],
    "--robot-material", doc["robot_material"],
])

for tok in flags:
    print(tok)
PYEOF
}

# List planned (label, start, count) tasks for a background, skipping already-completed seeds when resuming
plan_tasks() {
  local bg="$1" out_root="$2"
  CUDA_VISIBLE_DEVICES= "$PY" -I - "$SEEDS_JSON" "$bg" "$out_root" "$SMOKE" "$RETRY_SEEDS" <<'PYEOF'
import json
import sys
from pathlib import Path

doc = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
bg = sys.argv[2]
out_root = Path(sys.argv[3])
smoke = int(sys.argv[4]) == 1
retry_csv = sys.argv[5].strip()
info = doc["backgrounds"][bg]
target_set = set(info["target_seeds"])

if smoke:
    print("chunk_00000 0 1")
    raise SystemExit(0)

if retry_csv:
    try:
        retry = sorted({int(x.strip()) for x in retry_csv.split(",") if x.strip()})
    except ValueError as err:
        sys.exit(f"invalid --retry-seeds value: {retry_csv!r} ({err})")
    if not retry:
        sys.exit("empty --retry-seeds list")
    bad = [s for s in retry if s not in target_set]
    if bad:
        sys.exit(f"retry seeds not in {bg} target list: {bad}")
    for s in retry:
        d = out_root / f"chunk_retry_{s:05d}"
        if d.exists():
            sys.exit(f"refused: retry directory already exists for seed {s} ({d}): per rule, retry at most once")
        print(f"chunk_retry_{s:05d} {s} 1")
    raise SystemExit(0)

done = set()
if out_root.is_dir():
    for cd in sorted(out_root.glob("chunk_*")):
        if not cd.is_dir():
            continue
        for ej in cd.glob("ep_*.json"):
            stem = ej.stem
            if stem.startswith("ep_") and stem[3:].isdigit():
                s = int(stem[3:])
                if (cd / f"ep_{s:05d}.npz").is_file():
                    done.add(s)

for start, count in info["chunks"]:
    want = list(range(start, start + count))
    missing = [s for s in want if s not in done]
    if not missing:
        continue
    if len(missing) == count and not (out_root / f"chunk_{start:05d}").exists():
        print(f"chunk_{start:05d} {start} {count}")
    else:
        runs = []
        for s in missing:
            if runs and s == runs[-1][0] + runs[-1][1]:
                runs[-1][1] += 1
            else:
                runs.append([s, 1])
        for rs, rc in runs:
            tag = f"chunk_{rs:05d}_resume"
            k = 1
            while (out_root / tag).exists():
                k += 1
                tag = f"chunk_{rs:05d}_resume{k}"
            print(f"{tag} {rs} {rc}")
PYEOF
}

if [ "$DRY_RUN" -eq 1 ]; then
  echo "DRY-RUN: WT=$WT SHA=$SHA SEEDS_JSON=$SEEDS_JSON sha256=$GOT_SEEDS_SHA smoke=$SMOKE retry=$RETRY_SEEDS"
  for bg in "${BGS[@]}"; do
    D="$DEMOS_ROOT/demo_${S7}_${bg}_v5b_visual_mat_r1"
    [ "$SMOKE" -eq 1 ] && D="${D}_smoke"
    mapfile -t BASE_ARGS < <(reconstruct_args "$bg")
    TASKS=$(plan_tasks "$bg" "$D") || exit 1
    echo "=== $bg -> $D ==="
    echo "reconstructed_args: ${BASE_ARGS[*]}"
    echo "--- tasks ---"
    while read -r tag start count; do
      [ -n "${tag:-}" ] || continue
      echo "  $tag: --seeds $start $count --out $D/$tag"
    done <<< "$TASKS"
  done
  exit 0
fi

check_disk() {
  local avail_gb
  avail_gb=$(df -BG --output=avail / | tail -n 1 | tr -dc 0-9)
  if [ -z "$avail_gb" ] || [ "$avail_gb" -lt "$MIN_AVAIL_GB" ]; then
    echo "STOP: / free space ${avail_gb:-?} GB < ${MIN_AVAIL_GB} GB" >&2
    return 7
  fi
  echo "disk_avail_gb=$avail_gb"
}

check_disk || exit 7

# Check pinned asset hashes (same as run_demo_r5.sh)
P=${LOGS}/one_arm_elrobot/placement
BASE=$P/v9e_robot_base_20261202_142143.json
RULE=${LOGS}/one_arm_elrobot/dice_runner/runs/v9c/PEDESTAL_CRITERIA_v9e_ko.md
YAW=$P/v9e_tofu_nominal_yaw_20261202_142143.json
VBROOT=${LOGS}/background_video/bgswap/renders/default_root
[ "$(sha256sum "$BASE" | cut -c1-8)" = "62ba25e0" ] || { echo "base sha256 mismatch" >&2; exit 5; }
[ "$(md5sum "$RULE" | cut -c1-8)" = "07214b84" ] || { echo "rule md5 mismatch" >&2; exit 5; }
[ "$(md5sum "$YAW" | cut -c1-8)" = "b7ecfe53" ] || { echo "yaw md5 mismatch" >&2; exit 5; }
for bg in "${BGS[@]}"; do
  if [ "$bg" = "kitchen_p1" ]; then
    [ "$(md5sum "$VBROOT/PD_slab4_bg.usdz" | cut -c1-8)" = "f33327ca" ] || { echo "P1 usdz md5 mismatch" >&2; exit 5; }
  fi
done

# Acquire GPU_LOCK via noclobber (wait if currently held; never run concurrently)
LOCKLINE="teammate | ElRobot mat_r1 dice 재생성 ($BG_ARG${SMOKE:+ smoke}${RETRY_SEEDS:+ retry}) $S7 | start $(date +%H:%M) | max $MAXMIN min"
while ! ( set -o noclobber; echo "$LOCKLINE" > "$LOCK" ) 2>/dev/null; do
  echo "[$(date +%F_%T)] waiting for GPU_LOCK: $(cat "$LOCK" 2>/dev/null || true)"
  sleep "$LOCK_WAIT_S"
done
trap '[ "$(cat "$LOCK" 2>/dev/null)" = "$LOCKLINE" ] && rm -f "$LOCK"' EXIT

# Wait until no non-ollama/comfy GPU compute process is active
while [ -n "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama' || true)" ]; do
  echo "[$(date +%F_%T)] waiting for GPU compute apps to finish"
  sleep "$LOCK_WAIT_S"
done

cd "$WT" || exit 4

SAFETY_FAIL_TOTAL=0
for bg in "${BGS[@]}"; do
  D="$DEMOS_ROOT/demo_${S7}_${bg}_v5b_visual_mat_r1"
  [ "$SMOKE" -eq 1 ] && D="${D}_smoke"
  TASKS=$(plan_tasks "$bg" "$D") || exit 1
  mkdir -p "$D"
  SUMMARY="$D/demo.log"
  PIDLOG="$D/pids.log"
  mapfile -t BASE_ARGS < <(reconstruct_args "$bg")
  echo "[$(date +%F_%T)] start bg=$bg sha=$SHA seeds_sha=$GOT_SEEDS_SHA script_pid=$$ lock=$LOCKLINE" | tee -a "$SUMMARY"

  SAFETY_PIDS=()
  while read -r tag start count; do
    [ -n "${tag:-}" ] || continue
    check_disk >> "$SUMMARY" 2>&1 || { echo "[$(date +%F_%T)] STOP low disk before $tag" | tee -a "$SUMMARY" >&2; exit 7; }
    C="$D/$tag"
    echo "[$(date +%F_%T)] chunk=$tag start=$start count=$count begin" | tee -a "$SUMMARY"

    setsid nohup env \
      CUDA_DEVICE_ORDER=PCI_BUS_ID \
      LD_LIBRARY_PATH=${HOME}/work/compat_libs/lib \
      OMNIGIBSON_DATA_PATH="$R/datasets_lidar" \
      OMNIGIBSON_HEADLESS=1 \
      OMNI_KIT_ACCEPT_EULA=YES \
      PYTHONUNBUFFERED=1 \
      PYTHONPATH="$WT" \
      timeout "$((PER_CHUNK_MIN * 60))" \
      "$PY" "$WT/scripts/cutting/tofu_policy_episodes.py" \
        "${BASE_ARGS[@]}" \
        --seeds "$start" "$count" \
        --out "$C" \
      >> "$C.log" 2>&1 < /dev/null &
    CHILD=$!
    echo "$(date +%F_%T) chunk=$tag kind=gpu pid=$CHILD seeds=$start:$count" | tee -a "$PIDLOG" >> "$SUMMARY"
    wait "$CHILD"
    RC=$?
    echo "[$(date +%F_%T)] chunk=$tag kind=gpu pid=$CHILD exit=$RC" | tee -a "$PIDLOG" | tee -a "$SUMMARY"

    missing=0
    for ((s = start; s < start + count; s++)); do
      ep=$(printf 'ep_%05d.json' "$s")
      sk=$(printf 'skipped_%05d.json' "$s")
      if [ ! -e "$C/$ep" ] && [ ! -e "$C/$sk" ]; then
        echo "[$(date +%F_%T)] chunk=$tag missing record for seed $s" | tee -a "$SUMMARY"
        missing=1
      fi
    done
    if [ "$RC" -ne 0 ] || [ "$missing" -ne 0 ]; then
      echo "[$(date +%F_%T)] STOP chunk=$tag failed (rc=$RC missing=$missing)" | tee -a "$SUMMARY" >&2
      for sp in "${SAFETY_PIDS[@]}"; do wait "$sp" 2>/dev/null || true; done
      exit 9
    fi

    env -u GIT_DIR CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
      nice -n 19 taskset -c 12-13 \
      "$PY" "$WT/scripts/cutting/safety_posthoc.py" "$C" >> "$C.safety.log" 2>&1 < /dev/null &
    SPID=$!
    SAFETY_PIDS+=("$SPID")
    echo "$(date +%F_%T) chunk=$tag kind=safety pid=$SPID" | tee -a "$PIDLOG" >> "$SUMMARY"
  done <<< "$TASKS"

  SAFETY_FAIL=0
  for sp in "${SAFETY_PIDS[@]}"; do
    wait "$sp"
    SRC=$?
    echo "[$(date +%F_%T)] safety pid=$sp exit=$SRC" | tee -a "$PIDLOG" | tee -a "$SUMMARY"
    if [ "$SRC" -ne 0 ]; then
      SAFETY_FAIL=$((SAFETY_FAIL + 1))
    fi
  done
  if [ "$SAFETY_FAIL" -ne 0 ]; then
    echo "[$(date +%F_%T)] FAIL bg=$bg safety_posthoc failed count=$SAFETY_FAIL" | tee -a "$SUMMARY" >&2
    SAFETY_FAIL_TOTAL=$((SAFETY_FAIL_TOTAL + SAFETY_FAIL))
  fi
  echo "[$(date +%F_%T)] done bg=$bg safety_fail=$SAFETY_FAIL" | tee -a "$SUMMARY"
done

if [ "$SAFETY_FAIL_TOTAL" -ne 0 ]; then
  echo "STOP: safety_posthoc failed ($SAFETY_FAIL_TOTAL job(s))" >&2
  exit 10
fi
