#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Sequential 4-background (80-ep) evaluation wrapper for final π0.5 016500 (STATE=MIN_MAX) on a3012cb.
# Calls ONLY the reviewed launch_pi05_eval_tunnel.sh (--serve) + run_eval_r8.sh.
# Usage:
#   eval_final_016500_a3012cb_r2.sh --dry-run
#   eval_final_016500_a3012cb_r2.sh --run
set -euo pipefail

MODE=${1:-}
[ "$MODE" = "--dry-run" ] || [ "$MODE" = "--run" ] || {
  echo "usage: $0 --dry-run | --run" >&2
  exit 2
}

WT=${REPO}
LAUNCHER="$WT/scripts/cutting/policy/colab/launch_pi05_eval_tunnel.sh"
R8=${LOGS}/one_arm_elrobot/dice_runner/run_eval_r8.sh
CKPT=${LOGS}/onearm_dice_policy/pi05_minmax_16500_r1/p8/checkpoints/016500/pretrained_model
DS=${LOGS}/onearm_dice_policy/train_mat_r1/ds_main
EJ=${LOGS}/onearm_dice_policy/train_mat_r1/e.json
OUT_ROOT=${LOGS}/onearm_dice_policy/pi05_eval_016500_a3012cb_r2
EVALS_ROOT=${LOGS}/one_arm_elrobot/dice_runner/evals
ADAPTER_SHA="f41ac58325e9bb0f001f56293ac7d076693eb88f7eea7260e950f96700452275"
BASE_REV="22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
DECISION_TS="2026-12-08 21:58:32"
PORT=16000
BGS=(kitchen_mesh kitchen_p1 mailbox droid2_270)

ACTIVE_TUNNEL_PID=""
ACTIVE_STOP_FILE=""
cleanup_wrapper() {
  if [ -n "$ACTIVE_STOP_FILE" ] && [ -n "$ACTIVE_TUNNEL_PID" ]; then
    mkdir -p "$(dirname "$ACTIVE_STOP_FILE")" 2>/dev/null || true
    touch "$ACTIVE_STOP_FILE" 2>/dev/null || true
    wait "$ACTIVE_TUNNEL_PID" 2>/dev/null || true
  fi
}
trap cleanup_wrapper EXIT INT TERM

if [ "$MODE" = "--dry-run" ]; then
  for bg in "${BGS[@]}"; do
    slug="${bg//_/-}"
    rt="pi05-eval-final16500-${slug}-r2"
    echo "=== DRY-RUN bg=$bg runtime=$rt ==="
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 19 taskset -c 12-13 \
      bash "$LAUNCHER" "$rt" --run-tag r2 --ckpt "$CKPT" --local-port "$PORT" --remote-port 6000 \
      --expect-adapter-sha256 "$ADAPTER_SHA" --expect-base-rev "$BASE_REV" \
      --cap-cu 30.0 --wall-cap-s 14400 --ready-timeout-s 2400 \
      --out-dir "$OUT_ROOT/tunnel_${bg}" --serve --dry-run
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 19 taskset -c 12-13 \
      bash "$R8" "$WT" "$bg" "$CKPT" "$DS" "$EJ" v5b_visual \
      --knife-material realistic_stainless --robot-material white_painted --remote-port "$PORT" --dry-run
  done
  exit 0
fi

# Real sequential run
[ ! -e "$OUT_ROOT" ] || { echo "refused: $OUT_ROOT already exists" >&2; exit 3; }
mkdir -p "$OUT_ROOT"

python3 - "$OUT_ROOT/manifest.json" "$WT" "$R8" "$CKPT" "$DS" "$EJ" "$EVALS_ROOT" "$ADAPTER_SHA" "$BASE_REV" "$DECISION_TS" <<'PY'
import json, sys
from pathlib import Path
out, wt, r8, ckpt, ds, ej, evals_root, sha, rev, dts = sys.argv[1:]
bgs = [
    ("kitchen_mesh", "pi05-eval-final16500-kitchen-mesh-r2", "900-919"),
    ("kitchen_p1", "pi05-eval-final16500-kitchen-p1-r2", "1900-1919"),
    ("mailbox", "pi05-eval-final16500-mailbox-r2", "2900-2919"),
    ("droid2_270", "pi05-eval-final16500-droid2-270-r2", "4900-4919"),
]
doc = {
    "schema": "elrobot_pi05_eval_80ep_manifest/v1",
    "decision_ts": dts,
    "worktree": wt,
    "commit": "a3012cb0542ea3696866f65237e58f766b8278bb",
    "runner": r8,
    "ckpt": ckpt,
    "adapter_sha256": sha,
    "base_rev": rev,
    "dataset_root": ds,
    "e_json": ej,
    "backgrounds": {
        bg: {
            "runtime": rt,
            "seeds": seeds,
            "tunnel_dir": f"{Path(out).parent}/tunnel_{bg}",
            "eval_dir": f"{evals_root}/eval_a3012cb_{bg}_v5b_visual_realistic_stainless_white_painted_c518daea",
            "eval_log": f"{Path(out).parent}/eval_{bg}.log",
        }
        for bg, rt, seeds in bgs
    },
}
Path(out).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
PY

for bg in "${BGS[@]}"; do
  slug="${bg//_/-}"
  rt="pi05-eval-final16500-${slug}-r2"
  tdir="$OUT_ROOT/tunnel_${bg}"
  tlog="$OUT_ROOT/tunnel_${bg}_launch.log"
  elog="$OUT_ROOT/eval_${bg}.log"
  sfile="$OUT_ROOT/bg_${bg}_status.txt"

  echo "[$(date '+%F %T %Z')] === START bg=$bg runtime=$rt ==="
  if ss -ltn | grep -qE ":${PORT}\b"; then
    echo "FAIL: port $PORT already in use before $bg" >&2
    exit 10
  fi
  if [ -e ${LOGS}/GPU_LOCK ]; then
    echo "FAIL: GPU_LOCK present before $bg: $(cat ${LOGS}/GPU_LOCK 2>/dev/null || true)" >&2
    exit 11
  fi

  t0_bg=$(date +%s)
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    nice -n 19 taskset -c 12-13 \
    bash "$LAUNCHER" "$rt" --run-tag r2 --ckpt "$CKPT" --local-port "$PORT" --remote-port 6000 \
    --expect-adapter-sha256 "$ADAPTER_SHA" --expect-base-rev "$BASE_REV" \
    --cap-cu 30.0 --wall-cap-s 14400 --ready-timeout-s 2400 \
    --out-dir "$tdir" --serve --go --decision-ts "$DECISION_TS" \
    > "$tlog" 2>&1 &
  tpid=$!
  echo "$tpid" > "$OUT_ROOT/tunnel_${bg}.pid"
  ACTIVE_TUNNEL_PID="$tpid"
  ACTIVE_STOP_FILE="$tdir/STOP"
  echo "[$(date '+%F %T %Z')] tunnel launched bg=$bg pid=$tpid runtime=$rt"

  # Wait for ready.json (or tunnel early exit)
  while [ ! -f "$tdir/ready.json" ]; do
    if ! kill -0 "$tpid" 2>/dev/null; then
      trc=0
      wait "$tpid" || trc=$?
      ACTIVE_TUNNEL_PID=""
      ACTIVE_STOP_FILE=""
      echo "bg=$bg runtime=$rt status=TUNNEL_FAILED_BEFORE_READY tunnel_rc=$trc end=$(date '+%F %T %Z')" | tee "$sfile"
      exit "${trc:-12}"
    fi
    sleep 5
  done
  t_ready=$(date +%s)
  echo "[$(date '+%F %T %Z')] tunnel READY bg=$bg wait_s=$((t_ready - t0_bg))"

  # Run local 20-ep evaluation via reviewed run_eval_r8.sh (GPU_LOCK managed inside r8)
  t0_eval=$(date +%s)
  eval_rc=0
  bash "$R8" "$WT" "$bg" "$CKPT" "$DS" "$EJ" v5b_visual \
    --knife-material realistic_stainless --robot-material white_painted \
    --remote-port "$PORT" > "$elog" 2>&1 || eval_rc=$?
  t1_eval=$(date +%s)
  eval_wall_s=$((t1_eval - t0_eval))
  echo "[$(date '+%F %T %Z')] eval finished bg=$bg eval_rc=$eval_rc eval_wall_s=$eval_wall_s"

  # Always stop ONLY this background's runtime and wait for 5-condition verification
  touch "$tdir/STOP"
  trc=0
  wait "$tpid" || trc=$?
  ACTIVE_TUNNEL_PID=""
  ACTIVE_STOP_FILE=""
  t1_bg=$(date +%s)
  echo "[$(date '+%F %T %Z')] tunnel stopped bg=$bg tunnel_rc=$trc total_bg_wall_s=$((t1_bg - t0_bg))"

  printf 'bg=%s runtime=%s ready_wait_s=%s eval_rc=%s eval_wall_s=%s tunnel_rc=%s total_bg_wall_s=%s end=%s\n' \
    "$bg" "$rt" "$((t_ready - t0_bg))" "$eval_rc" "$eval_wall_s" "$trc" "$((t1_bg - t0_bg))" "$(date '+%F %T %Z')" \
    | tee "$sfile"

  if [ "$eval_rc" -ne 0 ] || [ "$trc" -ne 0 ]; then
    echo "FAIL: stopping sequential wrapper after bg=$bg (eval_rc=$eval_rc tunnel_rc=$trc; no retry/fallback)" >&2
    exit $(( eval_rc != 0 ? eval_rc : trc ))
  fi
  if ss -ltn | grep -qE ":${PORT}\b"; then
    echo "FAIL: port $PORT still listening after $bg stop" >&2
    exit 13
  fi
done

echo "[$(date '+%F %T %Z')] === ALL 4 BACKGROUNDS (80 EPS) COMPLETED rc=0 ==="
