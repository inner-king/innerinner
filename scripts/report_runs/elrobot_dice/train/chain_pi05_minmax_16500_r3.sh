#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# R-B operational wrapper (r3): <=3h (cap-cu 8.0) chained Colab L4 training for π0.5 STATE=MIN_MAX
# to 16,500 steps, wrapping unmodified launch_pi05_colab.sh at f1f8309 (md5 b70a32c43b616312cb486d19644403f9).
# Adds strict post-chunk runtime-stop verification (RUNTIME_LEAK_ALERT + "[stop] verified <rt> absent"
# check BEFORE verify_salvaged_chunk, exiting 99 on any unverified teardown) while keeping r1/r2 untouched.
# Usage:
#   chain_pi05_minmax_16500_r3.sh --dry-run --decision-ts "YYYY-MM-DD HH:MM:SS"
#   chain_pi05_minmax_16500_r3.sh --run     --decision-ts "YYYY-MM-DD HH:MM:SS" [--max-chunks 8]
set -euo pipefail

MODE=${1:-}
[ "$MODE" = "--dry-run" ] || [ "$MODE" = "--run" ] || { echo "usage: $0 --dry-run | --run --decision-ts TS" >&2; exit 2; }
shift

WT=${REPO}
EXPECTED_WT_SHA="f1f8309f3a22cf9ff020b1371f2a0f4e2b5fe73d"
LAUNCHER="$WT/scripts/cutting/policy/colab/launch_pi05_colab.sh"
EXPECTED_LAUNCHER_MD5="b70a32c43b616312cb486d19644403f9"
PY=${CONDA}/envs/simfoundry/bin/python
OUT_ROOT=${LOGS}/onearm_dice_policy/pi05_minmax_16500_r1
RT_PREFIX="pi05-elrobot-mm165"
TARGET_STEPS=16500
SAVE_FREQ=1000
CAP_CU="8.0"
DECISION_TS=""
MAX_CHUNKS=8
START_CHUNK=1
RESUME_FROM=""

while [ $# -gt 0 ]; do
  case "$1" in
    --decision-ts) DECISION_TS="$2"; shift 2 ;;
    --max-chunks) MAX_CHUNKS="$2"; shift 2 ;;
    --start-chunk) START_CHUNK="$2"; shift 2 ;;
    --resume-from) RESUME_FROM="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

[ -n "$DECISION_TS" ] || { echo "refused: --decision-ts is required" >&2; exit 2; }

if [ -n "${CHAIN_TEST_LAUNCHER:-}" ]; then
  # Test-only stub override (requires explicit CHAIN_TEST_OUT_ROOT under /tmp; never touches production OUT_ROOT)
  case "${CHAIN_TEST_OUT_ROOT:-}" in
    /tmp/*) OUT_ROOT="$CHAIN_TEST_OUT_ROOT" ;;
    *) echo "refused: CHAIN_TEST_LAUNCHER requires CHAIN_TEST_OUT_ROOT under /tmp" >&2; exit 2 ;;
  esac
  LAUNCHER="$CHAIN_TEST_LAUNCHER"
else
  GOT_SHA=$(git -C "$WT" rev-parse HEAD)
  [ "$GOT_SHA" = "$EXPECTED_WT_SHA" ] || { echo "refused: WT HEAD $GOT_SHA != $EXPECTED_WT_SHA" >&2; exit 2; }
  [ -z "$(git -C "$WT" status -s)" ] || { echo "refused: WT $WT is dirty" >&2; exit 2; }
  GOT_MD5=$(md5sum "$LAUNCHER" | awk '{print $1}')
  [ "$GOT_MD5" = "$EXPECTED_LAUNCHER_MD5" ] || { echo "refused: launcher md5 $GOT_MD5 != $EXPECTED_LAUNCHER_MD5" >&2; exit 2; }
fi

if [ "$MODE" = "--dry-run" ]; then
  echo "=== DRY-RUN R-B chunk 1 (fresh from base) ==="
  echo "CMD_P1: CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PI05_LOCAL_PULL=$OUT_ROOT/p1 nice -n 19 taskset -c 12-13 bash $LAUNCHER main ${RT_PREFIX}-p1 --run-tag r1 --main-steps $TARGET_STEPS --save-freq $SAVE_FREQ --cap-cu $CAP_CU --go --decision-ts \"$DECISION_TS\""
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    PI05_LOCAL_PULL="$OUT_ROOT/p1" nice -n 19 taskset -c 12-13 \
    bash "$LAUNCHER" main "${RT_PREFIX}-p1" --run-tag r1 --main-steps "$TARGET_STEPS" --save-freq "$SAVE_FREQ" --cap-cu "$CAP_CU" --dry-run

  echo "=== DRY-RUN R-B chunk 2 (chained --resume-from salvaged step) ==="
  echo "CMD_P2: CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PI05_LOCAL_PULL=$OUT_ROOT/p2 nice -n 19 taskset -c 12-13 bash $LAUNCHER main ${RT_PREFIX}-p2 --run-tag r2 --main-steps $TARGET_STEPS --save-freq $SAVE_FREQ --cap-cu $CAP_CU --resume-from $OUT_ROOT/p1/partial_checkpoints/<STEP> --go --decision-ts \"$DECISION_TS\""
  exit 0
fi

[ ! -e "$OUT_ROOT" ] || [ "$START_CHUNK" -gt 1 ] || { echo "refused: $OUT_ROOT already exists" >&2; exit 3; }
mkdir -p "$OUT_ROOT"

verify_salvaged_chunk() {
  local pull_dir="$1" log_file="$2" prev_step="$3"
  "$PY" -I - "$pull_dir" "$log_file" "$prev_step" "$TARGET_STEPS" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path

pull, log_p, prev_step, target = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
exp_norm = {"VISUAL": "IDENTITY", "STATE": "MIN_MAX", "ACTION": "MEAN_STD"}

final_ck = pull / "checkpoints" / f"{target:06d}"
if (final_ck / "pretrained_model" / "adapter_model.safetensors").is_file():
    tc = json.loads((final_ck / "pretrained_model" / "train_config.json").read_text(encoding="utf-8"))
    cfg = json.loads((final_ck / "pretrained_model" / "config.json").read_text(encoding="utf-8"))
    if (tc.get("policy") or {}).get("normalization_mapping") != exp_norm or cfg.get("normalization_mapping") != exp_norm:
        raise SystemExit("FAIL: final checkpoint normalization_mapping mismatch")
    print(f"FINAL {target} {final_ck}")
    sys.exit(0)

pdir = pull / "partial_checkpoints"
cands = sorted([p for p in pdir.glob("[0-9][0-9][0-9][0-9][0-9][0-9]") if p.is_dir()])
if not cands:
    raise SystemExit(f"FAIL: no salvaged checkpoint found under {pdir}")
best = cands[-1]
step_num = int(best.name)
if step_num <= prev_step:
    raise SystemExit(f"FAIL: salvaged step {step_num} did not advance beyond prev_step {prev_step}")

for rel in (
    "pretrained_model/adapter_model.safetensors",
    "pretrained_model/train_config.json",
    "pretrained_model/config.json",
    "training_state/training_step.json",
    "training_state/optimizer_state.safetensors",
    "training_state/scheduler_state.json",
    "dataset_fingerprint.json",
):
    if not (best / rel).is_file():
        raise SystemExit(f"FAIL: missing {best / rel}")

ts_step = int(json.loads((best / "training_state" / "training_step.json").read_text(encoding="utf-8"))["step"])
if ts_step != step_num:
    raise SystemExit(f"FAIL: training_step.json {ts_step} != dir {step_num}")

tc = json.loads((best / "pretrained_model" / "train_config.json").read_text(encoding="utf-8"))
cfg = json.loads((best / "pretrained_model" / "config.json").read_text(encoding="utf-8"))
if (tc.get("policy") or {}).get("normalization_mapping") != exp_norm or cfg.get("normalization_mapping") != exp_norm:
    raise SystemExit("FAIL: salvaged checkpoint normalization_mapping != STATE:MIN_MAX")

tar_p = pdir / f"{best.name}.tar"
if tar_p.is_file():
    got_sha = hashlib.sha256(tar_p.read_bytes()).hexdigest()
    log_txt = log_p.read_text(encoding="utf-8", errors="replace")
    if got_sha not in log_txt:
        raise SystemExit(f"FAIL: tar sha256 {got_sha} not confirmed in launcher log {log_p}")

print(f"SALVAGED {step_num} {best}")
PYEOF
}

prev_step=0
if [ -n "$RESUME_FROM" ]; then
  prev_step=$("$PY" -I -c "import json,sys; print(int(json.loads(open(sys.argv[1]).read())['step']))" "$RESUME_FROM/training_state/training_step.json")
fi

for ((k=START_CHUNK; k<START_CHUNK+MAX_CHUNKS; k++)); do
  rt="${RT_PREFIX}-p${k}"
  pdir="$OUT_ROOT/p${k}"
  [ ! -e "$pdir" ] || { echo "refused: chunk pull dir already exists: $pdir" >&2; exit 3; }
  plog="$OUT_ROOT/p${k}_launch.log"
  pexit="$OUT_ROOT/p${k}_launch.exit"
  extra=()
  [ -n "$RESUME_FROM" ] && extra=(--resume-from "$RESUME_FROM")

  echo "[$(date '+%F %T %Z')] === R-B chunk p${k} runtime=$rt prev_step=$prev_step ==="
  rc=0
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    PI05_LOCAL_PULL="$pdir" nice -n 19 taskset -c 12-13 \
    bash "$LAUNCHER" main "$rt" --run-tag "r${k}" --main-steps "$TARGET_STEPS" --save-freq "$SAVE_FREQ" \
    --cap-cu "$CAP_CU" "${extra[@]}" --go --decision-ts "$DECISION_TS" > "$plog" 2>&1 || rc=$?
  printf 'rc=%s end=%s\n' "$rc" "$(date '+%F %T %Z')" > "$pexit"

  # Strict runtime teardown check BEFORE verify_salvaged_chunk (prevents allocating p{k+1} while p{k} leaked)
  if [ -f "$pdir/RUNTIME_LEAK_ALERT" ]; then
    echo "FAIL: RUNTIME_LEAK_ALERT present in $pdir after chunk p${k} (rc=$rc); refusing to allocate next chunk" >&2
    exit 99
  fi
  if grep -Fq "[launch] allocated ${rt}" "$plog" 2>/dev/null; then
    if ! grep -Fq "[stop] verified ${rt} absent" "$plog" 2>/dev/null; then
      echo "FAIL: chunk p${k} allocated ${rt} but missing '[stop] verified ${rt} absent' in $plog (rc=$rc); refusing to allocate next chunk" >&2
      exit 99
    fi
  fi

  ver=$(verify_salvaged_chunk "$pdir" "$plog" "$prev_step") || {
    echo "FAIL: chunk p${k} verification failed (rc=$rc)" >&2
    exit 91
  }
  read -r kind new_step new_path <<< "$ver"
  echo "[$(date '+%F %T %Z')] chunk p${k} rc=$rc verified: $kind step=$new_step path=$new_path"

  if [ "$rc" -eq 0 ] && [ "$kind" = "FINAL" ] && [ "$new_step" -eq "$TARGET_STEPS" ]; then
    echo "[$(date '+%F %T %Z')] R-B 16500 COMPLETED rc=0 final=$new_path"
    exit 0
  fi
  if [ "$rc" -ne 124 ] && [ "$rc" -ne 0 ]; then
    echo "FAIL: stopping R-B chain on unexpected rc=$rc (no auto-retry)" >&2
    exit "$rc"
  fi
  prev_step="$new_step"
  RESUME_FROM="$new_path"
done

echo "FAIL: reached MAX_CHUNKS=$MAX_CHUNKS before step $TARGET_STEPS (last_step=$prev_step)" >&2
exit 92
