#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Local launcher + CU/wall-clock watchdog for Colab L4 π0.5 LoRA training (matches real colab CLI 0.8.0).
#
# Real colab 0.8.0 commands used (NEVER calls rm, run, or exec; EVERY session command passes -s "$RUNTIME"):
#   - colab usage
#   - colab sessions
#   - colab new -s "$RUNTIME" --gpu L4
#   - colab upload -s "$RUNTIME" <small_file<16MiB> <remote_file>
#   - colab ssh -s "$RUNTIME" -- <cmd...>   (also streams >=16 MiB / tar files over stdin/stdout + sha256 verify)
#   - colab stop -s "$RUNTIME"
#
# Usage:
#   launch_pi05_colab.sh <smoke|main> <pi05-elrobot-NAME> --run-tag rN [--dry-run | --watch-test | --go --decision-ts "YYYY-MM-DD HH:MM[:SS]"]
set -euo pipefail

[ $# -ge 2 ] || { echo "usage: $0 <smoke|main> <pi05-elrobot-NAME> --run-tag rN [--dry-run | --watch-test | --go --decision-ts TS]" >&2; exit 1; }
MODE=$1
RUNTIME=$2
shift 2

if [ "$MODE" != "smoke" ] && [ "$MODE" != "main" ]; then
  echo "error: mode must be smoke or main (got $MODE)" >&2
  exit 1
fi

# Strictly enforce our runtime prefix; refuse any other runtime name (e.g. gpu-g4-*)
if [[ "$RUNTIME" != pi05-elrobot-* ]] || [[ ! "$RUNTIME" =~ ^pi05-elrobot-[A-Za-z0-9._-]+$ ]]; then
  echo "refused: runtime name must start with 'pi05-elrobot-' (got $RUNTIME)" >&2
  exit 1
fi

DRY_RUN=0
WATCH_TEST=0
GO_FLAG=0
DECISION_TS=""
RUN_TAG=""
MAIN_STEPS_ARG=""
SAVE_FREQ_ARG=""
CAP_CU_ARG=""
RESUME_FROM=""
RESUME_STEP=0
DECISIONS_FILE=${PI05_DECISIONS_FILE:-${LOGS}/twoarm/DECISIONS_ko.md}
COLAB_BIN=${PI05_COLAB_BIN:-${LOCAL}/bin/colab}
PY=${PI05_PY:-${CONDA}/envs/simfoundry/bin/python}
COLAB_TIMEOUT_S=${PI05_COLAB_TIMEOUT_S:-300}
NEW_TIMEOUT_S=${PI05_NEW_TIMEOUT_S:-900}
UPLOAD_TIMEOUT_S=${PI05_UPLOAD_TIMEOUT_S:-1800}
DOWNLOAD_TIMEOUT_S=${PI05_DOWNLOAD_TIMEOUT_S:-900}
POLL_S=${WATCH_POLL_S:-120}
STEP_S=${WATCH_STEP_S:-0}  # non-zero only in CPU unit tests to simulate elapsed seconds

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --watch-test) WATCH_TEST=1; shift ;;
    --go) GO_FLAG=1; shift ;;
    --run-tag)
      [ $# -ge 2 ] || { echo "error: --run-tag requires a value (e.g. r2)" >&2; exit 1; }
      RUN_TAG="$2"; shift 2 ;;
    --decision-ts)
      [ $# -ge 2 ] || { echo "error: --decision-ts requires a value" >&2; exit 1; }
      DECISION_TS="$2"; shift 2 ;;
    --main-steps)
      [ $# -ge 2 ] || { echo "error: --main-steps requires a value" >&2; exit 1; }
      MAIN_STEPS_ARG="$2"; shift 2 ;;
    --save-freq)
      [ $# -ge 2 ] || { echo "error: --save-freq requires a value" >&2; exit 1; }
      SAVE_FREQ_ARG="$2"; shift 2 ;;
    --cap-cu)
      [ $# -ge 2 ] || { echo "error: --cap-cu requires a value" >&2; exit 1; }
      CAP_CU_ARG="$2"; shift 2 ;;
    --resume-from)
      [ $# -ge 2 ] || { echo "error: --resume-from requires a local checkpoint directory" >&2; exit 1; }
      RESUME_FROM="$2"; shift 2 ;;
    *) echo "error: unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ ! "$RUN_TAG" =~ ^r[0-9]+$ ]]; then
  echo "refused: --run-tag is required and must match ^r[0-9]+$ (got ${RUN_TAG:-<empty>})" >&2
  exit 1
fi

if [ "$MODE" != "main" ] && { [ -n "$MAIN_STEPS_ARG" ] || [ -n "$SAVE_FREQ_ARG" ] || [ -n "$RESUME_FROM" ]; }; then
  echo "refused: --main-steps, --save-freq, and --resume-from are only allowed in main mode" >&2
  exit 2
fi
if [ -n "$MAIN_STEPS_ARG" ]; then
  if [[ ! "$MAIN_STEPS_ARG" =~ ^[0-9]+$ ]] || [ "$MAIN_STEPS_ARG" -lt 1 ] || [ "$MAIN_STEPS_ARG" -gt 20000 ]; then
    echo "refused: --main-steps must be an integer in 1..20000 (got $MAIN_STEPS_ARG)" >&2
    exit 2
  fi
fi
if [ -n "$SAVE_FREQ_ARG" ]; then
  if [[ ! "$SAVE_FREQ_ARG" =~ ^[0-9]+$ ]] || [ "$SAVE_FREQ_ARG" -lt 1 ] || [ "$SAVE_FREQ_ARG" -gt 10000 ]; then
    echo "refused: --save-freq must be an integer in 1..10000 (got $SAVE_FREQ_ARG)" >&2
    exit 2
  fi
fi

HERE=$(cd "$(dirname "$0")" && pwd)
SCRIPT="$HERE/pi05_lora_elrobot.sh"
PAIRED_EVAL_SCRIPT="$HERE/paired_eval_pi05.py"
SHIM_DIR=${PI05_SHIM_DIR:-$HERE/colab_ssh_noorigin}
LOCAL_R6_ADAPTER=${PI05_R6_ADAPTER_DIR:-${LOGS}/onearm_dice_policy/pi05_smoke_r6/checkpoints/000150/pretrained_model}
if [ "$MODE" = "smoke" ]; then
  LOCAL_DS=${PI05_LOCAL_DS:-${LOGS}/onearm_dice_policy/train_main/ds_main/dice_base}
  REMOTE_DS=/content/ds_main/dice_base
  REMOTE_OUT="/content/train/pi05_smoke_${RUN_TAG}"
  LOCAL_PULL=${PI05_LOCAL_PULL:-${LOGS}/onearm_dice_policy/pi05_smoke_${RUN_TAG}}
  EFF_STEPS=150
  EFF_SAVE_FREQ=150
  CAP_CU="1.5"
  STOP_CU="1.4"
  WALL_CAP_S=3480   # 58 min
  SALVAGE_RESERVE_S=${PI05_SALVAGE_RESERVE_S:-0}
  TRAIN_EXTRA_ARGS=" --steps 150 --decay-steps 150 --warmup-steps 15 --cap-cu $CAP_CU"
else
  LOCAL_DS=${PI05_LOCAL_DS:-${LOGS}/onearm_dice_policy/train_mat_r1/ds_main/dice_base}
  REMOTE_DS=/content/train_mat_r1/ds_main/dice_base
  REMOTE_OUT="/content/train/pi05_mat_${RUN_TAG}"
  LOCAL_PULL=${PI05_LOCAL_PULL:-${LOGS}/onearm_dice_policy/pi05_mat_${RUN_TAG}}
  EFF_STEPS=${MAIN_STEPS_ARG:-10000}
  EFF_SAVE_FREQ=${SAVE_FREQ_ARG:-2000}
  CAP_CU="15.0"
  STOP_CU="14.9"
  WALL_CAP_S=34920  # 9.7 h
  SALVAGE_RESERVE_S=${PI05_SALVAGE_RESERVE_S:-300}  # [hand] DECISIONS_ko.md 2026-12-07 00:14
  TRAIN_EXTRA_ARGS=" --steps $EFF_STEPS --decay-steps $EFF_STEPS --save-freq $EFF_SAVE_FREQ --cap-cu $CAP_CU"
fi

CAP_REQUIRE_HEADING=0
if [ -n "$CAP_CU_ARG" ]; then
  cap_check=$("$PY" -I - "$CAP_CU_ARG" <<'PYEOF'
import math, sys
try:
    x = float(sys.argv[1])
except ValueError:
    print("INVALID")
    sys.exit(0)
if not math.isfinite(x) or x <= 0.1 or x > 30.0:
    print("RANGE")
else:
    req = 1 if x > 15.0 else 0
    print(f"OK {x:.4f} {x - 0.1:.4f} {req}")
PYEOF
)
  case "$cap_check" in
    OK\ *)
      read -r _ _cap_norm _stop_norm CAP_REQUIRE_HEADING <<< "$cap_check"
      CAP_CU="$CAP_CU_ARG"
      STOP_CU=$("$PY" -I -c "print(f'{float(\"$CAP_CU_ARG\") - 0.1:.4g}')")
      if [ "$MODE" = "smoke" ]; then
        TRAIN_EXTRA_ARGS=" --steps 150 --decay-steps 150 --warmup-steps 15 --cap-cu $CAP_CU"
      else
        TRAIN_EXTRA_ARGS=" --steps $EFF_STEPS --decay-steps $EFF_STEPS --save-freq $EFF_SAVE_FREQ --cap-cu $CAP_CU"
      fi
      ;;
    *)
      echo "refused: --cap-cu must be a finite number in (0.1, 30.0] (got $CAP_CU_ARG)" >&2
      exit 2
      ;;
  esac
fi
if [ -n "$RESUME_FROM" ]; then
  RESUME_STEP=$("$PY" -I - "$RESUME_FROM" "$LOCAL_DS" "$EFF_STEPS" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path

rdir, ds_dir, eff_steps = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
req_files = [
    rdir / "pretrained_model" / "train_config.json",
    rdir / "pretrained_model" / "adapter_model.safetensors",
    rdir / "pretrained_model" / "adapter_config.json",
    rdir / "training_state" / "training_step.json",
    rdir / "training_state" / "optimizer_state.safetensors",
    rdir / "training_state" / "scheduler_state.json",
    rdir / "dataset_fingerprint.json",
]
for p in req_files:
    if not p.is_file():
        print(f"refused: --resume-from missing required file: {p}", file=sys.stderr)
        sys.exit(2)

# Verify dataset fingerprint matches current LOCAL_DS
fp = json.loads((rdir / "dataset_fingerprint.json").read_text(encoding="utf-8"))
info_p = ds_dir / "meta" / "info.json"
js_p = ds_dir / "meta" / "elrobot_joint_state.json"
for k, p in (("info_json_sha256", info_p), ("joint_state_meta_sha256", js_p)):
    if not p.is_file():
        print(f"refused: current dataset missing meta file: {p}", file=sys.stderr)
        sys.exit(2)
    cur_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if fp.get(k) != cur_sha:
        print(f"refused: --resume-from fingerprint mismatch on {k}: ckpt={fp.get(k)} != current={cur_sha}", file=sys.stderr)
        sys.exit(2)

# Verify training hyperparameters match original train_config.json + adapter_config.json
tc = json.loads((rdir / "pretrained_model" / "train_config.json").read_text(encoding="utf-8"))
ac = json.loads((rdir / "pretrained_model" / "adapter_config.json").read_text(encoding="utf-8"))
pol = tc.get("policy") or {}
peft = tc.get("peft") or {}
mismatches = []
if tc.get("steps") != eff_steps:
    mismatches.append(f"steps(ckpt={tc.get('steps')} != req={eff_steps})")
if pol.get("scheduler_decay_steps") != eff_steps:
    mismatches.append(f"decay_steps(ckpt={pol.get('scheduler_decay_steps')} != req={eff_steps})")
if pol.get("scheduler_warmup_steps") != 500:
    mismatches.append(f"warmup_steps(ckpt={pol.get('scheduler_warmup_steps')} != 500)")
lr = pol.get("optimizer_lr")
if lr is None or abs(float(lr) - 2.5e-5) > 1e-12:
    mismatches.append(f"lr(ckpt={lr} != 2.5e-5)")
if tc.get("batch_size") != 8:
    mismatches.append(f"batch_size(ckpt={tc.get('batch_size')} != 8)")
if peft.get("r") != 16 or ac.get("r") != 16:
    mismatches.append(f"r(tc={peft.get('r')}, ac={ac.get('r')} != 16)")
if peft.get("lora_alpha") != 16 or ac.get("lora_alpha") != 16:
    mismatches.append(f"lora_alpha(tc={peft.get('lora_alpha')}, ac={ac.get('lora_alpha')} != 16)")
if tc.get("seed") != 0:
    mismatches.append(f"seed(ckpt={tc.get('seed')} != 0)")
exp_norm = {"VISUAL": "IDENTITY", "STATE": "MIN_MAX", "ACTION": "MEAN_STD"}
if pol.get("normalization_mapping") != exp_norm:
    mismatches.append(f"normalization_mapping(tc={pol.get('normalization_mapping')} != {exp_norm})")
cfg_p = rdir / "pretrained_model" / "config.json"
if cfg_p.is_file():
    cfg_norm = json.loads(cfg_p.read_text(encoding="utf-8")).get("normalization_mapping")
    if cfg_norm != exp_norm:
        mismatches.append(f"normalization_mapping(config={cfg_norm} != {exp_norm})")

step = int(json.loads((rdir / "training_state" / "training_step.json").read_text(encoding="utf-8"))["step"])
if step <= 0 or step >= eff_steps:
    mismatches.append(f"resume_step({step}) must be in 1..{eff_steps - 1}")

if mismatches:
    print("refused: --resume-from hyperparameter mismatch: " + ", ".join(mismatches), file=sys.stderr)
    sys.exit(2)
print(step)
PYEOF
  ) || exit 2
  TRAIN_EXTRA_ARGS="${TRAIN_EXTRA_ARGS} --resume-from /content/resume_ckpt"
fi

LOCAL_TOK=${PI05_LOCAL_TOK:-${LOGS}/tofu_policy/hf_cache/models--google--paligemma-3b-pt-224}
REMOTE_TOK=/content/hf_cache/models--google--paligemma-3b-pt-224
FALLBACK_RATE_CU_H="2.73"  # [measured once, smoke r1 2026-12-05] L4 CU/h fallback when colab usage delta is unmeasurable

colab_call() {
  local tmo="$1"; shift
  timeout "$tmo" "$COLAB_BIN" "$@" < /dev/null
}

colab_ssh_call() {
  local tmo="$1"; shift
  env PYTHONPATH="${SHIM_DIR}${PYTHONPATH:+:$PYTHONPATH}" timeout "$tmo" "$COLAB_BIN" ssh "$@" < /dev/null
}

SMALL_FILE_MAX_BYTES=16777216  # 16 MiB: colab upload/download use base64 Jupyter PUT/GET (512 MiB limit)

upload_small_file() {
  local tmo="$1" local_f="$2" remote_f="$3"
  local sz
  sz=$(stat -c%s "$local_f")
  if [ "$sz" -ge "$SMALL_FILE_MAX_BYTES" ]; then
    echo "refused: $local_f is ${sz} B >= 16 MiB; must use ssh_upload_stream" >&2
    return 1
  fi
  colab_call "$tmo" upload -s "$RUNTIME" "$local_f" "$remote_f"
}

UPLOAD_CHUNK_BYTES=${PI05_UPLOAD_CHUNK_BYTES:-67108864}  # [hand] 64 MiB chunks (DECISIONS_ko.md 2026-12-07 00:46)
UPLOAD_RETRY_WAITS=${PI05_UPLOAD_RETRY_WAITS:-"15 30 60 60"}  # [hand] 4 waits -> max 5 attempts/chunk on rc=255 or HTTP 429

remaining_run_budget_s() {
  local now_ts
  now_ts=$(date +%s)
  "$PY" -I - "$now_ts" "${T0_ALLOC:-$now_ts}" "${our_rate:-$FALLBACK_RATE_CU_H}" "$STOP_CU" "$WALL_CAP_S" "$SALVAGE_RESERVE_S" <<'PYEOF'
import math, sys
now_ts, t0, rate, stop_cu, wall_cap, res_s = (
    int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
)
elapsed = max(0, now_ts - t0) + res_s
wall_rem = wall_cap - elapsed
cu_rem = int(math.floor((stop_cu * 3600.0 / rate) - elapsed)) if rate > 0 else wall_rem
print(max(0, min(wall_rem, cu_rem)))
PYEOF
}

remaining_hard_budget_s() {
  local now_ts
  now_ts=$(date +%s)
  "$PY" -I - "$now_ts" "${T0_ALLOC:-$now_ts}" "${our_rate:-$FALLBACK_RATE_CU_H}" "$CAP_CU" "$WALL_CAP_S" <<'PYEOF'
import math, sys
now_ts, t0, rate, cap_cu, wall_cap = (
    int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
)
elapsed = max(0, now_ts - t0)
wall_rem = wall_cap - elapsed
cu_rem = int(math.floor((cap_cu * 3600.0 / rate) - elapsed)) if rate > 0 else wall_rem
print(max(0, min(wall_rem, cu_rem)))
PYEOF
}

ssh_upload_stream() {
  local upload_budget_s="$1" local_f="$2" remote_f="$3"
  local base sz local_sha file_start_ts chunk_dir n_chunks ci c_file c_sz c_sha c_idx c_target c_partial_prefix
  local attempt max_attempts now_ts file_rem run_rem eff_tmo remote_partial remote_cmd
  local t_start_ts t_start_iso t_end_ts t_end_iso att_elapsed rc is_429 file_rem_after run_rem_after rem_after wait_s att_err
  local existing_chunks="" assemble_cmd
  local -a waits_arr chunks
  base=$(basename "$local_f")
  sz=$(stat -c%s "$local_f")
  local_sha=$(sha256sum "$local_f" | awk '{print $1}')
  file_start_ts=$(date +%s)
  read -r -a waits_arr <<< "$UPLOAD_RETRY_WAITS"
  max_attempts=$(( ${#waits_arr[@]} + 1 ))

  if [ "$sz" -le "$UPLOAD_CHUNK_BYTES" ]; then
    chunks=("$local_f")
  else
    chunk_dir="$TMP_STAGE/chunks_${base}"
    mkdir -p "$chunk_dir"
    split -b "$UPLOAD_CHUNK_BYTES" -d -a 3 "$local_f" "$chunk_dir/part_"
    chunks=("$chunk_dir"/part_*)
  fi
  n_chunks=${#chunks[@]}

  # For multi-chunk uploads, check once for already-verified remote chunks so they can be skipped
  if [ "$n_chunks" -gt 1 ]; then
    run_rem=$(remaining_run_budget_s)
    file_rem=$(( upload_budget_s - ($(date +%s) - file_start_ts) ))
    [ "$file_rem" -lt 0 ] && file_rem=0
    eff_tmo=$(( file_rem < run_rem ? file_rem : run_rem ))
    if [ "$eff_tmo" -le 0 ]; then
      echo "[upload] file=$base chunk=0/$n_chunks bytes=$sz budget_exhausted file_rem_s=$file_rem run_rem_s=$run_rem -> stop (rc=124)" >&2
      return 124
    fi
    local chk_tmo=$(( eff_tmo < COLAB_TIMEOUT_S ? eff_tmo : COLAB_TIMEOUT_S ))
    existing_chunks=$(colab_ssh_call "$chk_tmo" -s "$RUNTIME" -- bash -lc \
      "for f in '${remote_f}'.chunk.[0-9][0-9][0-9]; do [ -f \"\$f\" ] && sha256sum \"\$f\"; done" 2>/dev/null || true)
  fi

  att_err=$(mktemp /tmp/pi05_upload_err_XXXXXX)
  for (( ci=1; ci<=n_chunks; ci++ )); do
    c_file="${chunks[$((ci - 1))]}"
    c_sz=$(stat -c%s "$c_file")
    c_sha=$(sha256sum "$c_file" | awk '{print $1}')
    if [ "$n_chunks" -eq 1 ]; then
      c_target="$remote_f"
      c_partial_prefix="${remote_f}.partial"
    else
      c_idx=$(printf '%03d' "$ci")
      c_target="${remote_f}.chunk.${c_idx}"
      c_partial_prefix="${c_target}.partial"
      if [ -n "$existing_chunks" ] && printf '%s\n' "$existing_chunks" | awk -v h="$c_sha" -v p="$c_target" '$1 == h && $2 == p { f=1; exit 0 } END { exit (f ? 0 : 1) }'; then
        file_rem=$(( upload_budget_s - ($(date +%s) - file_start_ts) ))
        [ "$file_rem" -lt 0 ] && file_rem=0
        run_rem=$(remaining_run_budget_s)
        echo "[upload] file=$base chunk=$ci/$n_chunks bytes=$c_sz skipped_verified sha256=$c_sha file_rem_s=$file_rem run_rem_s=$run_rem" >&2
        continue
      fi
    fi

    attempt=1
    while [ "$attempt" -le "$max_attempts" ]; do
      now_ts=$(date +%s)
      file_rem=$(( upload_budget_s - (now_ts - file_start_ts) ))
      [ "$file_rem" -lt 0 ] && file_rem=0
      run_rem=$(remaining_run_budget_s)
      eff_tmo=$(( file_rem < run_rem ? file_rem : run_rem ))
      if [ "$eff_tmo" -le 0 ]; then
        echo "[upload] file=$base chunk=$ci/$n_chunks bytes=$c_sz attempt=$attempt/$max_attempts budget_exhausted file_rem_s=$file_rem run_rem_s=$run_rem -> stop (rc=124)" >&2
        rm -f "$att_err"
        return 124
      fi

      # Distinct per-attempt remote partial prevents a stalled prior cat from racing with retry or promoting corrupt bytes
      remote_partial="${c_partial_prefix}.a${attempt}.${$}"
      remote_cmd="cat > '${remote_partial}' && [ \"\$(sha256sum '${remote_partial}' | awk '{print \$1}')\" = '${c_sha}' ] && mv -f '${remote_partial}' '${c_target}' || { s=\$?; rm -f '${remote_partial}'; exit \$s; }"
      t_start_ts=$(date +%s)
      t_start_iso=$(date '+%H:%M:%S')
      echo "[upload] file=$base chunk=$ci/$n_chunks bytes=$c_sz attempt=$attempt/$max_attempts start=$t_start_iso eff_timeout_s=$eff_tmo file_rem_s=$file_rem run_rem_s=$run_rem" >&2
      : > "$att_err"
      rc=0
      env PYTHONPATH="${SHIM_DIR}${PYTHONPATH:+:$PYTHONPATH}" timeout "$eff_tmo" "$COLAB_BIN" ssh -s "$RUNTIME" -- "$remote_cmd" < "$c_file" 2> "$att_err" || rc=$?
      [ -s "$att_err" ] && cat "$att_err" >&2
      is_429=0
      grep -q 'HTTP 429' "$att_err" 2>/dev/null && is_429=1
      t_end_ts=$(date +%s)
      t_end_iso=$(date '+%H:%M:%S')
      att_elapsed=$(( t_end_ts - t_start_ts ))
      file_rem_after=$(( upload_budget_s - (t_end_ts - file_start_ts) ))
      [ "$file_rem_after" -lt 0 ] && file_rem_after=0
      run_rem_after=$(remaining_run_budget_s)
      echo "[upload] file=$base chunk=$ci/$n_chunks bytes=$c_sz attempt=$attempt/$max_attempts end=$t_end_iso rc=$rc http_429=$is_429 elapsed_s=$att_elapsed file_rem_s=$file_rem_after run_rem_s=$run_rem_after" >&2

      if [ "$rc" -eq 0 ]; then
        break
      fi
      if [ "$attempt" -lt "$max_attempts" ] && { [ "$rc" -eq 255 ] || [ "$is_429" -eq 1 ]; }; then
        wait_s="${waits_arr[$((attempt - 1))]}"
        rem_after=$(( file_rem_after < run_rem_after ? file_rem_after : run_rem_after ))
        if [ "$rem_after" -le "$wait_s" ]; then
          echo "[upload] file=$base chunk=$ci/$n_chunks bytes=$c_sz attempt=$attempt/$max_attempts retry_skipped budget_exhausted rem_s=$rem_after wait_s=$wait_s -> stop (rc=124)" >&2
          rm -f "$att_err"
          return 124
        fi
        [ "$wait_s" -gt 0 ] && sleep "$wait_s"
        attempt=$((attempt + 1))
        continue
      fi
      rm -f "$att_err"
      return "$rc"
    done
  done

  # Assemble multi-chunk file on remote and verify full-file sha256 before atomic promote
  # (a) Use per-attempt temp name (.assembled.a<k>.<pid>) and accept already-verified final file
  if [ "$n_chunks" -gt 1 ]; then
    attempt=1
    while [ "$attempt" -le "$max_attempts" ]; do
      now_ts=$(date +%s)
      file_rem=$(( upload_budget_s - (now_ts - file_start_ts) ))
      [ "$file_rem" -lt 0 ] && file_rem=0
      run_rem=$(remaining_run_budget_s)
      eff_tmo=$(( file_rem < run_rem ? file_rem : run_rem ))
      if [ "$eff_tmo" -le 0 ]; then
        echo "[upload] file=$base assemble attempt=$attempt/$max_attempts budget_exhausted file_rem_s=$file_rem run_rem_s=$run_rem -> stop (rc=124)" >&2
        rm -f "$att_err"
        return 124
      fi
      local assembled_tmp="${remote_f}.assembled.a${attempt}.${$}"
      assemble_cmd="if [ -f '${remote_f}' ] && [ \"\$(sha256sum '${remote_f}' | awk '{print \$1}')\" = '${local_sha}' ]; then rm -f '${remote_f}'.chunk.[0-9][0-9][0-9]; exit 0; fi; cat '${remote_f}'.chunk.[0-9][0-9][0-9] > '${assembled_tmp}' && [ \"\$(sha256sum '${assembled_tmp}' | awk '{print \$1}')\" = '${local_sha}' ] && mv -f '${assembled_tmp}' '${remote_f}' && rm -f '${remote_f}'.chunk.[0-9][0-9][0-9] || { s=\$?; rm -f '${assembled_tmp}'; exit \$s; }"
      : > "$att_err"
      rc=0
      colab_ssh_call "$eff_tmo" -s "$RUNTIME" -- bash -lc "$assemble_cmd" 2> "$att_err" || rc=$?
      [ -s "$att_err" ] && cat "$att_err" >&2
      is_429=0
      grep -q 'HTTP 429' "$att_err" 2>/dev/null && is_429=1
      echo "[upload] file=$base assemble chunks=$n_chunks bytes=$sz attempt=$attempt/$max_attempts rc=$rc http_429=$is_429" >&2
      if [ "$rc" -eq 0 ]; then
        break
      fi
      if [ "$attempt" -lt "$max_attempts" ] && { [ "$rc" -eq 255 ] || [ "$is_429" -eq 1 ]; }; then
        wait_s="${waits_arr[$((attempt - 1))]}"
        file_rem_after=$(( upload_budget_s - ($(date +%s) - file_start_ts) ))
        [ "$file_rem_after" -lt 0 ] && file_rem_after=0
        run_rem_after=$(remaining_run_budget_s)
        rem_after=$(( file_rem_after < run_rem_after ? file_rem_after : run_rem_after ))
        if [ "$rem_after" -le "$wait_s" ]; then
          rm -f "$att_err"
          return 124
        fi
        [ "$wait_s" -gt 0 ] && sleep "$wait_s"
        attempt=$((attempt + 1))
        continue
      fi
      rm -f "$att_err"
      return "$rc"
    done
  fi
  rm -f "$att_err"
  return 0
}

redact_secrets() {
  sed -E \
    -e 's/(Bearer[[:space:]]+)[A-Za-z0-9._-]+/\1[REDACTED]/g' \
    -e 's/([?&](token|auth|key|access_token|id_token|colab-runtime-proxy-token)=)[^&[:space:]"'"'"']+/\1[REDACTED]/Ig' \
    -e 's/ya29\.[A-Za-z0-9._-]+/[REDACTED]/g'
}

# (b) Budget-clamped SSH retry helper:
#   mode=any_255_429 : retry on rc=255 or HTTP 429 (idempotent manifest/unpack)
#   mode=only_429    : retry ONLY on explicit HTTP 429 (rejected before sshd; safe for LAUNCH_CMD)
ssh_cmd_retry_budget() {
  local mode="$1" label="$2" remote_cmd="$3"
  local attempt max_attempts run_rem eff_tmo rc is_429 wait_s err_f
  local -a waits_arr
  read -r -a waits_arr <<< "$UPLOAD_RETRY_WAITS"
  max_attempts=$(( ${#waits_arr[@]} + 1 ))
  err_f=$(mktemp /tmp/pi05_ssh_err_XXXXXX)
  attempt=1
  while [ "$attempt" -le "$max_attempts" ]; do
    run_rem=$(remaining_run_budget_s)
    eff_tmo=$(( run_rem < COLAB_TIMEOUT_S ? run_rem : COLAB_TIMEOUT_S ))
    if [ "$eff_tmo" -le 0 ]; then
      echo "[$label] attempt=$attempt/$max_attempts budget_exhausted run_rem_s=$run_rem -> stop (rc=124)" >&2
      rm -f "$err_f"
      return 124
    fi
    : > "$err_f"
    rc=0
    colab_ssh_call "$eff_tmo" -s "$RUNTIME" -- bash -lc "$remote_cmd" 2> "$err_f" || rc=$?
    [ -s "$err_f" ] && redact_secrets < "$err_f" >&2
    is_429=0
    grep -q 'HTTP 429' "$err_f" 2>/dev/null && is_429=1
    if [ "$rc" -eq 0 ]; then
      rm -f "$err_f"
      return 0
    fi
    echo "[$label] attempt=$attempt/$max_attempts rc=$rc http_429=$is_429 run_rem_s=$run_rem" >&2
    local should_retry=0
    if [ "$attempt" -lt "$max_attempts" ]; then
      if [ "$mode" = "any_255_429" ] && { [ "$rc" -eq 255 ] || [ "$is_429" -eq 1 ]; }; then
        should_retry=1
      elif [ "$mode" = "only_429" ] && [ "$is_429" -eq 1 ]; then
        should_retry=1
      fi
    fi
    if [ "$should_retry" -eq 1 ]; then
      wait_s="${waits_arr[$((attempt - 1))]}"
      run_rem=$(remaining_run_budget_s)
      if [ "$run_rem" -le "$wait_s" ]; then
        echo "[$label] attempt=$attempt/$max_attempts retry_skipped budget_exhausted run_rem_s=$run_rem wait_s=$wait_s -> stop (rc=124)" >&2
        rm -f "$err_f"
        return 124
      fi
      [ "$wait_s" -gt 0 ] && sleep "$wait_s"
      attempt=$((attempt + 1))
      continue
    fi
    rm -f "$err_f"
    return "$rc"
  done
  rm -f "$err_f"
  return 255
}

ssh_download_stream_verified() {
  local tmo="$1" remote_f="$2" local_f="$3"
  local sha_tmo sha_out remote_sha local_sha
  sha_tmo=$(( tmo < COLAB_TIMEOUT_S ? tmo : COLAB_TIMEOUT_S ))
  sha_out=$(colab_ssh_call "$sha_tmo" -s "$RUNTIME" -- bash -lc "sha256sum '$remote_f' | awk '{print \"SHA256=\" \$1}'" 2>/dev/null || true)
  remote_sha=$(printf '%s\n' "$sha_out" | awk -F= '/^SHA256=[0-9a-f]{64}$/{print $2; exit}')
  if [ -z "$remote_sha" ]; then
    echo "[download] failed to obtain remote sha256 for $remote_f" >&2
    return 1
  fi
  rm -f "${local_f}.partial"
  if ! env PYTHONPATH="${SHIM_DIR}${PYTHONPATH:+:$PYTHONPATH}" timeout "$tmo" "$COLAB_BIN" ssh -s "$RUNTIME" -- cat "$remote_f" > "${local_f}.partial" < /dev/null; then
    rm -f "${local_f}.partial"
    return 1
  fi
  local_sha=$(sha256sum "${local_f}.partial" | awk '{print $1}')
  if [ "$local_sha" != "$remote_sha" ]; then
    echo "[download] sha256 mismatch for $remote_f: local=$local_sha != remote=$remote_sha" >&2
    rm -f "${local_f}.partial"
    return 1
  fi
  mv "${local_f}.partial" "$local_f"
  return 0
}

preflight_ssh_shim() {
  local py_bin="${PI05_SHIM_CHECK_PY:-}"
  if [ -z "$py_bin" ]; then
    local resolved shebang
    resolved=$(readlink -f "$COLAB_BIN" 2>/dev/null || echo "$COLAB_BIN")
    if [ -f "$resolved" ]; then
      shebang=$(head -n 1 "$resolved" 2>/dev/null | sed 's/^#![[:space:]]*//')
      case "$shebang" in
        *python*) py_bin="${shebang%% *}" ;;
      esac
    fi
  fi
  # When running against a bash stub in unit tests without PI05_SHIM_CHECK_PY, check shim file presence only
  if [ -z "$py_bin" ]; then
    if [ ! -f "$SHIM_DIR/sitecustomize.py" ]; then
      echo "refused: ssh shim missing at $SHIM_DIR/sitecustomize.py" >&2
      return 2
    fi
    return 0
  fi
  if ! env PYTHONPATH="$SHIM_DIR" /bin/sh -c 'exec "$1" -c "import websocket; assert getattr(websocket.WebSocket.connect, \"_colab_ssh_noorigin_patched\", False) is True"' _ "$py_bin" >/dev/null 2>&1; then
    echo "refused: colab_ssh_noorigin shim did not activate in /bin/sh child of $py_bin (SHIM_DIR=$SHIM_DIR)" >&2
    return 2
  fi
  return 0
}

list_strict_endpoints() {
  local sess_out="$1"
  printf '%s\n' "$sess_out" | awk '/^\[[^]]+\] [^ |]+ \| Hardware: / { sub(/^\[[^]]+\][[:space:]]+/, ""); split($0, a, /[[:space:]|]+/); if (length(a[1]) > 0) print a[1] }' | sort -u
}

parse_cu_rate() {
  local raw="$1"
  "$PY" -I - "$raw" <<'PYEOF'
import re, sys
txt = sys.argv[1]
m = re.search(r"Usage\s+rate\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", txt, re.I)
if not m:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:CU\s*/\s*h|/\s*hr)", txt, re.I)
print(m.group(1) if m else "")
PYEOF
}

compute_our_rate() {
  local before="$1" after="$2"
  "$PY" -I - "$before" "$after" "$FALLBACK_RATE_CU_H" <<'PYEOF'
import sys
# floor at one L4 (--gpu L4 fixed); larger measured deltas are kept so caps trigger earlier
b, a, fb = sys.argv[1].strip(), sys.argv[2].strip(), float(sys.argv[3])
try:
    diff = float(a) - float(b)
    print(f"{max(diff, fb):.4f}")
except ValueError:
    print(f"{fb:.4f}")
PYEOF
}

extract_runtime_endpoint() {
  local sess_out="$1"
  printf '%s\n' "$sess_out" | awk -v p="[${RUNTIME}] " '
    index($0, p) == 1 {
      rest = substr($0, length(p) + 1)
      n = split(rest, a, /[[:space:]|]+/)
      if (n >= 1 && length(a[1]) > 0) { print a[1]; exit }
    }
  '
}

parse_active_assignments() {
  local usage_out="$1"
  printf '%s\n' "$usage_out" | awk '
    /Active assignments:[[:space:]]*[0-9]+/ {
      sub(/.*Active assignments:[[:space:]]*/, "")
      sub(/[^0-9].*/, "")
      if (length($0) > 0) { print $0; exit }
    }
  '
}

verify_runtime_stopped() {
  local sess_rc="$1" sess_out="$2" usage_rc="$3" usage_out="$4"
  [ "$sess_rc" -eq 0 ] || return 1
  [ "$usage_rc" -eq 0 ] || return 1
  local active_n bracket_n name_n ep_n=0
  active_n=$(parse_active_assignments "$usage_out")
  [ -n "$active_n" ] || return 1
  bracket_n=$(printf '%s\n' "$sess_out" | awk '/^\[[^]]+\] [^ |]+ \| Hardware: / { c++ } END { print c + 0 }')
  [ "$active_n" -eq "$bracket_n" ] || return 1
  name_n=$(printf '%s\n' "$sess_out" | awk -v p="[${RUNTIME}] " 'index($0, p) == 1 { c++ } END { print c + 0 }')
  [ "$name_n" -eq 0 ] || return 1
  if [ -n "${RUNTIME_ENDPOINT:-}" ]; then
    ep_n=$(printf '%s\n' "$sess_out" | awk -v e="$RUNTIME_ENDPOINT" 'index($0, e) > 0 { c++ } END { print c + 0 }')
    [ "$ep_n" -eq 0 ] || return 1
  fi
  return 0
}

RUNTIME_ALLOC_ATTEMPTED=0
TRAIN_LAUNCH_ATTEMPTED=0
RUNTIME_STOPPED=0
RUNTIME_ENDPOINT=""
LEAK_ALERT=0
TMP_STAGE=""

record_allocated_endpoint() {
  local sess_rc=0 sess_out="" ep=""
  sess_out=$(colab_call "$COLAB_TIMEOUT_S" sessions 2>/dev/null) || sess_rc=$?
  if [ "$sess_rc" -ne 0 ]; then
    echo "FAIL: colab sessions failed (rc=$sess_rc) right after new -s $RUNTIME" >&2
    return 96
  fi
  ep=$(extract_runtime_endpoint "$sess_out")
  if [ -z "$ep" ]; then
    echo "FAIL: literal '[$RUNTIME] <endpoint>' line not found in colab sessions after new" >&2
    return 96
  fi
  RUNTIME_ENDPOINT="$ep"
  mkdir -p "$LOCAL_PULL"
  printf '%s\n' "$RUNTIME_ENDPOINT" > "$LOCAL_PULL/runtime_endpoint.txt"
  echo "[launch] recorded endpoint for [$RUNTIME]: $RUNTIME_ENDPOINT" >&2
  return 0
}

stop_our_runtime() {
  local reason="$1"
  [ "$RUNTIME_STOPPED" -eq 1 ] && return 0
  # Re-verify prefix before stopping; never touch any other runtime
  [[ "$RUNTIME" == pi05-elrobot-* ]] || { echo "refused: unsafe runtime name $RUNTIME" >&2; return 1; }
  echo "[stop] stopping ONLY $RUNTIME ($reason)" >&2
  local attempt sess_out="" sess_rc=1 usage_out="" usage_rc=1
  for attempt in 1 2 3; do
    colab_call "$COLAB_TIMEOUT_S" stop -s "$RUNTIME" >/dev/null 2>&1 || true
    sess_rc=0
    sess_out=$(colab_call "$COLAB_TIMEOUT_S" sessions 2>/dev/null) || sess_rc=$?
    usage_rc=0
    usage_out=$(colab_call "$COLAB_TIMEOUT_S" usage 2>/dev/null) || usage_rc=$?
    if verify_runtime_stopped "$sess_rc" "$sess_out" "$usage_rc" "$usage_out"; then
      RUNTIME_STOPPED=1
      echo "[stop] verified $RUNTIME absent (sessions+endpoint+usage N match, attempt $attempt)" >&2
      return 0
    fi
    echo "[stop] stop unconfirmed on attempt $attempt (sessions_rc=$sess_rc usage_rc=$usage_rc); retrying" >&2
  done
  LEAK_ALERT=1
  mkdir -p "$LOCAL_PULL" 2>/dev/null || true
  {
    echo "RUNTIME_LEAK_ALERT $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "runtime=$RUNTIME"
    echo "endpoint=${RUNTIME_ENDPOINT:-unknown}"
    echo "reason=$reason"
    echo "last_sessions_rc=$sess_rc"
    echo "last_usage_rc=$usage_rc"
    echo "--- colab sessions ---"
    echo "$sess_out"
    echo "--- colab usage ---"
    echo "$usage_out"
  } > "$LOCAL_PULL/RUNTIME_LEAK_ALERT"
  echo "[stop] CRITICAL: $RUNTIME stop unconfirmed after 3 attempts -> wrote $LOCAL_PULL/RUNTIME_LEAK_ALERT" >&2
  return 99
}

pull_small_artifacts() {
  mkdir -p "$LOCAL_PULL/logs" 2>/dev/null || true
  local pack_cmd="tar -cf /content/small_artifacts.tar --ignore-failed-read -C /content run.rc run.pid run_launch.out -C $REMOTE_OUT train_summary.json train_pi05.log pi05_setup_and_run.out inference_bench.json paired_eval.json 2>/dev/null || true"
  colab_ssh_call "$COLAB_TIMEOUT_S" -s "$RUNTIME" -- bash -lc "$pack_cmd" >/dev/null 2>&1 || true
  if ssh_download_stream_verified "$DOWNLOAD_TIMEOUT_S" /content/small_artifacts.tar "$LOCAL_PULL/small_artifacts.tar" >/dev/null 2>&1; then
    tar -xf "$LOCAL_PULL/small_artifacts.tar" -C "$LOCAL_PULL/logs" 2>/dev/null || true
  fi
}

cleanup_on_exit() {
  local rc=$?
  if [ -n "${TMP_STAGE:-}" ] && [ -d "$TMP_STAGE" ]; then
    rm -rf "$TMP_STAGE"
  fi
  if [ "$RUNTIME_ALLOC_ATTEMPTED" -eq 1 ]; then
    if [ "$TRAIN_LAUNCH_ATTEMPTED" -eq 1 ]; then
      pull_small_artifacts
    fi
    if ! stop_our_runtime "trap exit rc=$rc"; then
      [ "$rc" -eq 0 ] && rc=99
    fi
  fi
  [ "$LEAK_ALERT" -eq 1 ] && [ "$rc" -eq 0 ] && rc=99
  exit "$rc"
}

LAST_SALVAGED_STEP=""
LAST_SALVAGED_SHA=""

get_remote_last_step() {
  local tmo="$1" out=""
  [ "$tmo" -gt 0 ] || return 1
  out=$(colab_ssh_call "$tmo" -s "$RUNTIME" -- bash -lc \
    "if [ -L '$REMOTE_OUT/run/checkpoints/last' ]; then basename \"\$(readlink '$REMOTE_OUT/run/checkpoints/last')\"; fi" 2>/dev/null || true)
  printf '%s\n' "$out" | awk '/^[0-9]+$/ { print; exit }'
}

salvage_step_checkpoint() {
  local step="$1" tmo="$2" use_hard="${3:-0}" remote_tar local_dir local_tar ssh_tmo cur_tmo
  [[ "$step" =~ ^[0-9]+$ ]] || return 1
  [ "$tmo" -gt 0 ] || return 1
  cur_tmo="$tmo"
  if [ "$use_hard" -eq 1 ]; then
    local hr=$(remaining_hard_budget_s)
    cur_tmo=$(( hr < cur_tmo ? hr : cur_tmo ))
    [ "$cur_tmo" -gt 0 ] || return 1
  fi
  ssh_tmo=$(( cur_tmo < COLAB_TIMEOUT_S ? cur_tmo : COLAB_TIMEOUT_S ))
  remote_tar="/content/partial_${step}.tar"
  local_dir="$LOCAL_PULL/partial_checkpoints/$step"
  local_tar="$LOCAL_PULL/partial_checkpoints/${step}.tar"
  mkdir -p "$local_dir"
  if ! colab_ssh_call "$ssh_tmo" -s "$RUNTIME" -- bash -lc \
    "tar -cf '$remote_tar' -C '$REMOTE_OUT/run/checkpoints/$step' pretrained_model training_state -C '$REMOTE_OUT' dataset_fingerprint.json" >/dev/null 2>&1; then
    return 1
  fi
  if [ "$use_hard" -eq 1 ]; then
    local hr=$(remaining_hard_budget_s)
    cur_tmo=$(( hr < tmo ? hr : tmo ))
    [ "$cur_tmo" -gt 0 ] || return 1
  fi
  if ! ssh_download_stream_verified "$cur_tmo" "$remote_tar" "$local_tar" >/dev/null 2>&1; then
    return 1
  fi
  if ! tar -xf "$local_tar" -C "$local_dir" >/dev/null 2>&1; then
    return 1
  fi
  LAST_SALVAGED_STEP="$step"
  LAST_SALVAGED_SHA=$(sha256sum "$local_tar" | awk '{print $1}')
  echo "[salvage] saved partial checkpoint (pretrained_model+training_state) step=$step sha256=$LAST_SALVAGED_SHA -> $local_dir" >&2
  # (e) Best-effort pull of step: lines + tail of train_pi05.log (secrets redacted)
  local log_tmo=30
  if [ "$use_hard" -eq 1 ]; then
    local hr2=$(remaining_hard_budget_s)
    log_tmo=$(( hr2 < 30 ? hr2 : 30 ))
  else
    local rr2=$(remaining_run_budget_s)
    log_tmo=$(( rr2 < 30 ? rr2 : 30 ))
  fi
  if [ "$log_tmo" -gt 0 ]; then
    colab_ssh_call "$log_tmo" -s "$RUNTIME" -- bash -lc \
      "if [ -f '$REMOTE_OUT/train_pi05.log' ]; then grep -E 'step:' '$REMOTE_OUT/train_pi05.log' || true; echo '--- TAIL ---'; tail -n 20 '$REMOTE_OUT/train_pi05.log' || true; fi" 2>/dev/null \
      | redact_secrets > "$local_dir/train_log_steps.txt" || true
  fi
  return 0
}

salvage_on_abnormal_exit() {
  local reason="$1" orig_rc="$2"
  local hard_rem stop_tmo salvage_tmo ssh_tmo remote_step status="none"
  mkdir -p "$LOCAL_PULL" 2>/dev/null || true
  hard_rem=$(remaining_hard_budget_s)
  # Stop remote training process first if VM is reachable
  if [ "$hard_rem" -gt 0 ]; then
    stop_tmo=$(( hard_rem < 30 ? hard_rem : 30 ))
    colab_ssh_call "$stop_tmo" -s "$RUNTIME" -- bash -lc \
      "if [ -f /content/run.pid ]; then p=\$(cat /content/run.pid); kill -TERM -\$p \$p 2>/dev/null || true; sleep 1; kill -KILL -\$p \$p 2>/dev/null || true; fi" >/dev/null 2>&1 || true
  fi
  hard_rem=$(remaining_hard_budget_s)
  if [ "$hard_rem" -gt 0 ]; then
    salvage_tmo=$(( hard_rem < DOWNLOAD_TIMEOUT_S ? hard_rem : DOWNLOAD_TIMEOUT_S ))
    ssh_tmo=$(( salvage_tmo < COLAB_TIMEOUT_S ? salvage_tmo : COLAB_TIMEOUT_S ))
    remote_step=$(get_remote_last_step "$ssh_tmo" || true)
    if [[ "$remote_step" =~ ^[0-9]+$ ]]; then
      if [ "$remote_step" = "$LAST_SALVAGED_STEP" ] && [ -n "$LAST_SALVAGED_SHA" ]; then
        status="already_salvaged"
      elif salvage_step_checkpoint "$remote_step" "$salvage_tmo" 1; then
        status="salvaged"
      else
        status="salvage_failed"
      fi
    elif [ -n "$LAST_SALVAGED_STEP" ]; then
      status="prior_partial_kept"
    fi
  else
    status="budget_exhausted"
  fi
  {
    echo "reason=$reason"
    echo "rc=$orig_rc"
    echo "step=${LAST_SALVAGED_STEP:-none}"
    echo "sha256=${LAST_SALVAGED_SHA:-none}"
    echo "status=$status"
  } > "$LOCAL_PULL/PARTIAL_rc${orig_rc}.txt"
  echo "[salvage] wrote $LOCAL_PULL/PARTIAL_rc${orig_rc}.txt (status=$status step=${LAST_SALVAGED_STEP:-none} rc=$orig_rc)" >&2
  return 0
}

check_cost_cap() {
  local elapsed="$1" rate_cu_h="$2"
  "$PY" -I - "$elapsed" "$rate_cu_h" "$STOP_CU" "$WALL_CAP_S" "$SALVAGE_RESERVE_S" <<'PYEOF'
import sys
elapsed, rate, stop_cu, wall_cap, res_s = (
    float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
)
eff_elapsed = elapsed + res_s
our_cu = (eff_elapsed / 3600.0) * rate
if our_cu >= stop_cu:
    print(f"STOP_CU our_cu={our_cu:.3f} >= {stop_cu:.3f} (elapsed={int(elapsed)}s reserve={int(res_s)}s)")
elif eff_elapsed >= wall_cap:
    print(f"STOP_WALL elapsed={int(elapsed)}s reserve={int(res_s)}s >= {int(wall_cap)}s")
else:
    print(f"OK our_cu={our_cu:.3f} elapsed={int(elapsed)}s reserve={int(res_s)}s")
PYEOF
}

LAUNCH_CMD="rm -f /content/run.rc /content/run.pid; setsid nohup bash -c 'echo \$\$ > /content/run.pid; HF_HUB_CACHE=/content/hf_cache bash /content/pi05_lora_elrobot.sh --mode $MODE --dataset-root $REMOTE_DS --output-dir $REMOTE_OUT${TRAIN_EXTRA_ARGS}; echo \$? > /content/run.rc' > /content/run_launch.out 2>&1 < /dev/null &"
POLL_CMD="if [ -f /content/run.rc ]; then echo RUNRC=\$(cat /content/run.rc); elif [ -f /content/run.pid ] && kill -0 \$(cat /content/run.pid) 2>/dev/null; then echo ALIVE; else echo DEAD; fi"

if [ "$DRY_RUN" -eq 1 ]; then
  cat <<EOF
DRY-RUN launch_pi05_colab.sh (mode=$MODE run_tag=$RUN_TAG runtime=$RUNTIME steps=$EFF_STEPS save_freq=$EFF_SAVE_FREQ lora_alpha=16 norm_map=VISUAL:IDENTITY,STATE:MIN_MAX,ACTION:MEAN_STD paired_eval=$([ "$MODE" = "smoke" ] && echo enabled || echo skipped) cap_cu=$CAP_CU stop_cu=$STOP_CU wall_cap_s=$WALL_CAP_S salvage_reserve_s=$SALVAGE_RESERVE_S resume_from=${RESUME_FROM:-none} resume_step=$RESUME_STEP)
  preflight: env PYTHONPATH=$SHIM_DIR /bin/sh -c '<colab_py> assert _colab_ssh_noorigin_patched'
  timeout $COLAB_TIMEOUT_S $COLAB_BIN sessions   # pre-new endpoint snapshot (orphan check)
  timeout $COLAB_TIMEOUT_S $COLAB_BIN usage
  timeout $NEW_TIMEOUT_S $COLAB_BIN new -s $RUNTIME --gpu L4
  timeout $COLAB_TIMEOUT_S $COLAB_BIN sessions   # record literal "[$RUNTIME] <endpoint>" -> $LOCAL_PULL/runtime_endpoint.txt
  timeout $COLAB_TIMEOUT_S $COLAB_BIN usage
  tar -chf <TMP_STAGE>/dataset.tar -C $LOCAL_DS .
  tar -chf <TMP_STAGE>/tokenizer.tar -C $LOCAL_TOK .
  sha256sum pi05_lora_elrobot.sh paired_eval_pi05.py dataset.tar tokenizer.tar > <TMP_STAGE>/manifest.sha256
  timeout $COLAB_TIMEOUT_S $COLAB_BIN upload -s $RUNTIME $SCRIPT /content/pi05_lora_elrobot.sh   # <16 MiB
  timeout $COLAB_TIMEOUT_S $COLAB_BIN upload -s $RUNTIME $PAIRED_EVAL_SCRIPT /content/paired_eval_pi05.py   # <16 MiB
  timeout $COLAB_TIMEOUT_S $COLAB_BIN upload -s $RUNTIME <TMP_STAGE>/manifest.sha256 /content/manifest.sha256   # <16 MiB
  [optional smoke record-only] timeout $COLAB_TIMEOUT_S $COLAB_BIN upload -s $RUNTIME $LOCAL_R6_ADAPTER/adapter_model.safetensors /content/r6_adapter_model.safetensors && adapter_config.json   # <16 MiB if present
  env PYTHONPATH=$SHIM_DIR timeout min(file_rem<=$UPLOAD_TIMEOUT_S, run_rem) $COLAB_BIN ssh -s $RUNTIME -- "chunked($UPLOAD_CHUNK_BYTES B) cat > '/content/dataset.tar[.chunk.NNN].partial.a<k>.<pid>' && sha256 && mv -f -> concat+sha256 -> '/content/dataset.tar'" < <TMP_STAGE>/dataset.tar   # <=5 attempts/chunk (waits: $UPLOAD_RETRY_WAITS s on rc=255 / HTTP 429)
  env PYTHONPATH=$SHIM_DIR timeout min(file_rem<=$UPLOAD_TIMEOUT_S, run_rem) $COLAB_BIN ssh -s $RUNTIME -- "chunked($UPLOAD_CHUNK_BYTES B) cat > '/content/tokenizer.tar[.chunk.NNN].partial.a<k>.<pid>' && sha256 && mv -f -> concat+sha256 -> '/content/tokenizer.tar'" < <TMP_STAGE>/tokenizer.tar   # <=5 attempts/chunk (waits: $UPLOAD_RETRY_WAITS s on rc=255 / HTTP 429)
  env PYTHONPATH=$SHIM_DIR timeout $COLAB_TIMEOUT_S $COLAB_BIN ssh -s $RUNTIME -- bash -lc "cd /content && sha256sum -c manifest.sha256 && mkdir -p $REMOTE_DS $REMOTE_TOK && tar -xf dataset.tar -C $REMOTE_DS && tar -xf tokenizer.tar -C $REMOTE_TOK"
  LAUNCH_CMD: env PYTHONPATH=$SHIM_DIR timeout $COLAB_TIMEOUT_S $COLAB_BIN ssh -s $RUNTIME -- bash -lc "$LAUNCH_CMD"
  POLL_CMD: env PYTHONPATH=$SHIM_DIR timeout $COLAB_TIMEOUT_S $COLAB_BIN ssh -s $RUNTIME -- bash -lc "$POLL_CMD" (RUNRC/ALIVE/DEADx2 + CU cap $STOP_CU / wall cap ${WALL_CAP_S}s)
  small artifacts (incl. paired_eval.json, inference_bench.json, train_summary.json): env PYTHONPATH=$SHIM_DIR ssh tar -> ssh sha256sum -> env PYTHONPATH=$SHIM_DIR timeout $DOWNLOAD_TIMEOUT_S $COLAB_BIN ssh -s $RUNTIME -- cat /content/small_artifacts.tar > $LOCAL_PULL/small_artifacts.tar.partial -> verify sha256 -> mv & untar
  checkpoint (rc==0 only): env PYTHONPATH=$SHIM_DIR ssh tar -> ssh sha256sum -> env PYTHONPATH=$SHIM_DIR timeout $DOWNLOAD_TIMEOUT_S $COLAB_BIN ssh -s $RUNTIME -- cat /content/checkpoints.tar > $LOCAL_PULL/checkpoints.tar.partial -> verify sha256 -> mv & untar
  stop + verify (<=3x, sessions rc==0 + no [$RUNTIME]/endpoint + usage rc==0 + Active assignments==formatted session lines): timeout $COLAB_TIMEOUT_S $COLAB_BIN stop -s $RUNTIME && timeout $COLAB_TIMEOUT_S $COLAB_BIN sessions && timeout $COLAB_TIMEOUT_S $COLAB_BIN usage
EOF
  exit 0
fi

if [ "$WATCH_TEST" -eq 1 ]; then
  if [ -z "${PI05_COLAB_BIN:-}" ]; then
    echo "refused: --watch-test requires PI05_COLAB_BIN set to a stub (never real colab)" >&2
    exit 2
  fi
  REAL_COLAB=$(command -v colab 2>/dev/null || echo "${LOCAL}/bin/colab")
  if [ "$(realpath -m -- "$PI05_COLAB_BIN")" = "$(realpath -m -- "$REAL_COLAB")" ] || \
     [ "$(realpath -m -- "$PI05_COLAB_BIN")" = "${LOCAL}/bin/colab" ]; then
    echo "refused: --watch-test cannot run against the real colab binary ($PI05_COLAB_BIN)" >&2
    exit 2
  fi
  trap cleanup_on_exit EXIT INT TERM
  before_raw=$(colab_call "$COLAB_TIMEOUT_S" usage 2>/dev/null || true)
  RUNTIME_ALLOC_ATTEMPTED=1
  colab_call "$COLAB_TIMEOUT_S" new -s "$RUNTIME" --gpu L4 >/dev/null
  record_allocated_endpoint
  after_raw=$(colab_call "$COLAB_TIMEOUT_S" usage 2>/dev/null || true)
  r_before=$(parse_cu_rate "$before_raw")
  r_after=$(parse_cu_rate "$after_raw")
  our_rate=$(compute_our_rate "$r_before" "$r_after")
  echo "WATCH_TEST rate_before=${r_before:-none} rate_after=${r_after:-none} our_rate=$our_rate stop_cu=$STOP_CU wall_cap_s=$WALL_CAP_S"
  elapsed=0
  while true; do
    elapsed=$((elapsed + (STEP_S > 0 ? STEP_S : 600)))
    decision=$(check_cost_cap "$elapsed" "$our_rate")
    if [[ "$decision" == STOP_* ]]; then
      stop_our_runtime "$decision" || exit 99
      exit 124
    fi
    sleep "$POLL_S"
  done
fi

# Require BOTH --go AND exact --decision-ts matching a "## <ts>" GO heading in DECISIONS_ko.md
if [ "$GO_FLAG" -ne 1 ] || [ -z "$DECISION_TS" ]; then
  echo "refused: real Colab execution requires BOTH --go and --decision-ts \"YYYY-MM-DD HH:MM[:SS]\"" >&2
  exit 2
fi
if [[ ! "$DECISION_TS" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}\ [0-9]{2}:[0-9]{2}(:[0-9]{2})?$ ]]; then
  echo "refused: --decision-ts must match 'YYYY-MM-DD HH:MM[:SS]' (got $DECISION_TS)" >&2
  exit 2
fi
if [ ! -f "$DECISIONS_FILE" ] || ! awk -v p="## $DECISION_TS" -v req_cap="$CAP_REQUIRE_HEADING" -v cap_lit="cap=$CAP_CU_ARG" '
  substr($0, 1, length(p)) == p && (length($0) == length(p) || substr($0, length(p) + 1, 1) == " ") && index($0, "GO") > 0 {
    if (req_cap == 0 || index($0, cap_lit) > 0) { found=1; exit 0 }
  }
  END { exit (found ? 0 : 1) }
' "$DECISIONS_FILE"; then
  if [ "$CAP_REQUIRE_HEADING" -eq 1 ]; then
    echo "refused: exact GO heading '## $DECISION_TS ... GO ... cap=$CAP_CU_ARG' not found in $DECISIONS_FILE" >&2
  else
    echo "refused: exact GO heading '## $DECISION_TS ... GO ...' not found in $DECISIONS_FILE" >&2
  fi
  exit 2
fi

# Refuse if LOCAL_PULL already exists and is non-empty (protect prior run evidence such as r1)
if [ -d "$LOCAL_PULL" ] && [ -n "$(ls -A "$LOCAL_PULL" 2>/dev/null)" ]; then
  echo "refused: $LOCAL_PULL already exists and is non-empty (choose a fresh --run-tag)" >&2
  exit 3
fi

# Preflight shim check BEFORE `colab new` (0 CU)
preflight_ssh_shim || exit 2

# Register cleanup trap BEFORE `colab new` so no runtime or temp staging dir ever leaks
trap cleanup_on_exit EXIT INT TERM

# Stage tar -h bundles (dereferencing symlinks such as tokenizer.json/tokenizer.model) + sha256 manifest
TMP_STAGE=$(mktemp -d /tmp/pi05_stage_XXXXXX)
cp "$SCRIPT" "$TMP_STAGE/pi05_lora_elrobot.sh"
cp "$PAIRED_EVAL_SCRIPT" "$TMP_STAGE/paired_eval_pi05.py"
tar -chf "$TMP_STAGE/dataset.tar" -C "$LOCAL_DS" .
tar -chf "$TMP_STAGE/tokenizer.tar" -C "$LOCAL_TOK" .
MANIFEST_FILES=(pi05_lora_elrobot.sh paired_eval_pi05.py dataset.tar tokenizer.tar)
if [ -n "$RESUME_FROM" ]; then
  tar -chf "$TMP_STAGE/resume_ckpt.tar" -C "$RESUME_FROM" pretrained_model training_state dataset_fingerprint.json
  MANIFEST_FILES+=(resume_ckpt.tar)
fi
(cd "$TMP_STAGE" && sha256sum "${MANIFEST_FILES[@]}" > manifest.sha256)
R6_STAGED=0
if [ "$MODE" = "smoke" ] && [ -f "$LOCAL_R6_ADAPTER/adapter_model.safetensors" ] && [ -f "$LOCAL_R6_ADAPTER/adapter_config.json" ]; then
  R6_STAGED=1
fi

pre_sess_raw=$(colab_call "$COLAB_TIMEOUT_S" sessions 2>/dev/null || true)
PRE_ENDPOINTS=$(list_strict_endpoints "$pre_sess_raw")
before_raw=$(colab_call "$COLAB_TIMEOUT_S" usage 2>/dev/null || true)
T0_ALLOC=$(date +%s)
new_rc=0
colab_call "$NEW_TIMEOUT_S" new -s "$RUNTIME" --gpu L4 || new_rc=$?
if [ "$new_rc" -ne 0 ]; then
  post_sess_raw=$(colab_call "$COLAB_TIMEOUT_S" sessions 2>/dev/null || true)
  named_ep=$(extract_runtime_endpoint "$post_sess_raw")
  if [ -n "$named_ep" ]; then
    RUNTIME_ENDPOINT="$named_ep"
    RUNTIME_ALLOC_ATTEMPTED=1
    mkdir -p "$LOCAL_PULL" 2>/dev/null || true
    printf '%s\n' "$RUNTIME_ENDPOINT" > "$LOCAL_PULL/runtime_endpoint.txt"
    exit "$new_rc"
  fi
  POST_ENDPOINTS=$(list_strict_endpoints "$post_sess_raw")
  NEW_EP=$(comm -13 <(printf '%s\n' "$PRE_ENDPOINTS" | sed '/^$/d') <(printf '%s\n' "$POST_ENDPOINTS" | sed '/^$/d') || true)
  if [ -n "$NEW_EP" ]; then
    echo "RUNTIME_ORPHAN_SUSPECT $NEW_EP" >&2
    mkdir -p "$LOCAL_PULL" 2>/dev/null || true
    printf 'RUNTIME_ORPHAN_SUSPECT %s\n' "$NEW_EP" > "$LOCAL_PULL/RUNTIME_ORPHAN_SUSPECT"
    exit 94
  fi
  exit "$new_rc"
fi
RUNTIME_ALLOC_ATTEMPTED=1
record_allocated_endpoint
after_raw=$(colab_call "$COLAB_TIMEOUT_S" usage 2>/dev/null || true)
our_rate=$(compute_our_rate "$(parse_cu_rate "$before_raw")" "$(parse_cu_rate "$after_raw")")
echo "[launch] allocated $RUNTIME; our_rate=${our_rate} CU/h stop_cu=$STOP_CU wall_cap_s=$WALL_CAP_S"

# Upload small (<16 MiB) files via `colab upload -s`; stream tarballs via `colab ssh -s` stdin (with shim)
upload_small_file "$COLAB_TIMEOUT_S" "$TMP_STAGE/pi05_lora_elrobot.sh" /content/pi05_lora_elrobot.sh
upload_small_file "$COLAB_TIMEOUT_S" "$TMP_STAGE/paired_eval_pi05.py" /content/paired_eval_pi05.py
upload_small_file "$COLAB_TIMEOUT_S" "$TMP_STAGE/manifest.sha256" /content/manifest.sha256
if [ "$R6_STAGED" -eq 1 ]; then
  upload_small_file "$COLAB_TIMEOUT_S" "$LOCAL_R6_ADAPTER/adapter_model.safetensors" /content/r6_adapter_model.safetensors || true
  upload_small_file "$COLAB_TIMEOUT_S" "$LOCAL_R6_ADAPTER/adapter_config.json" /content/r6_adapter_config.json || true
fi
ssh_upload_stream "$UPLOAD_TIMEOUT_S" "$TMP_STAGE/dataset.tar" /content/dataset.tar
ssh_upload_stream "$UPLOAD_TIMEOUT_S" "$TMP_STAGE/tokenizer.tar" /content/tokenizer.tar
if [ -n "$RESUME_FROM" ]; then
  ssh_upload_stream "$UPLOAD_TIMEOUT_S" "$TMP_STAGE/resume_ckpt.tar" /content/resume_ckpt.tar
fi

# (b) Verify sha256 manifest and unpack on VM (idempotent: retry on 255/429 under budget clamp)
UNPACK_CMD="cd /content && sha256sum -c manifest.sha256 && mkdir -p '$REMOTE_DS' '$REMOTE_TOK' && tar -xf dataset.tar -C '$REMOTE_DS' && tar -xf tokenizer.tar -C '$REMOTE_TOK'"
if [ -n "$RESUME_FROM" ]; then
  UNPACK_CMD="${UNPACK_CMD} && mkdir -p /content/resume_ckpt && tar -xf resume_ckpt.tar -C /content/resume_ckpt"
fi
UNPACK_CMD="${UNPACK_CMD} && { if [ -f /content/r6_adapter_model.safetensors ] && [ -f /content/r6_adapter_config.json ]; then mkdir -p /content/r6_adapter && mv /content/r6_adapter_model.safetensors /content/r6_adapter/adapter_model.safetensors && mv /content/r6_adapter_config.json /content/r6_adapter/adapter_config.json || true; fi; }"
ssh_cmd_retry_budget any_255_429 unpack "$UNPACK_CMD"

# (b) Launch detached training on VM via `colab ssh -s` (retry ONLY on explicit HTTP 429 rejected before sshd)
if [ "$(remaining_run_budget_s)" -le 0 ]; then
  echo "[launch] budget exhausted before training launch -> stop (rc=124)" >&2
  exit 124
fi
TRAIN_LAUNCH_ATTEMPTED=1
ssh_cmd_retry_budget only_429 launch_cmd "$LAUNCH_CMD"

# Poll RUNRC=<n> / ALIVE / DEAD while enforcing CU cap, backup wall-clock cap, and reclaimed-VM detection
RUN_RC=""
elapsed=0
dead_streak=0
ssh_fail_streak=0
POLL_ERR_F=$(mktemp /tmp/pi05_poll_err_XXXXXX)
while true; do
  if [ "$STEP_S" -gt 0 ]; then
    elapsed=$((elapsed + STEP_S))
  else
    elapsed=$(( $(date +%s) - T0_ALLOC ))
  fi
  decision=$(check_cost_cap "$elapsed" "$our_rate")
  if [[ "$decision" == STOP_* ]]; then
    echo "[launch] $decision" >&2
    rm -f "$POLL_ERR_F"
    salvage_on_abnormal_exit "$decision" 124 || true
    exit 124
  fi
  : > "$POLL_ERR_F"
  poll_rc=0
  poll_out=$(colab_ssh_call "$COLAB_TIMEOUT_S" -s "$RUNTIME" -- bash -lc "$POLL_CMD" 2> "$POLL_ERR_F") || poll_rc=$?
  if [ "$poll_rc" -ne 0 ]; then
    ssh_fail_streak=$((ssh_fail_streak + 1))
    # (f) Record timestamp, rc, and first 2 redacted lines of stderr on poll SSH failure
    poll_err_snip=$(head -n 2 "$POLL_ERR_F" 2>/dev/null | redact_secrets | tr '\n' ' ')
    echo "[poll] $(date '+%Y-%m-%d %H:%M:%S %Z') ssh_fail streak=$ssh_fail_streak rc=$poll_rc stderr=${poll_err_snip:-<empty>}" >&2
    if [ "$ssh_fail_streak" -ge 5 ] && [ -n "${RUNTIME_ENDPOINT:-}" ]; then
      s_rc=0
      s_out=$(colab_call "$COLAB_TIMEOUT_S" sessions 2>/dev/null) || s_rc=$?
      ep_left=$(printf '%s\n' "$s_out" | awk -v e="$RUNTIME_ENDPOINT" 'index($0, e) > 0 { c++ } END { print c + 0 }')
      if [ "$s_rc" -eq 0 ] && [ "$ep_left" -eq 0 ]; then
        echo "[launch] FAIL: ssh failed $ssh_fail_streak times and endpoint $RUNTIME_ENDPOINT is gone (VM reclaimed)" >&2
        rm -f "$POLL_ERR_F"
        exit 95
      fi
    fi
    sleep "$POLL_S"
    continue
  fi
  ssh_fail_streak=0
  rc_line=$(printf '%s\n' "$poll_out" | awk -F= '/^RUNRC=[0-9]{1,3}$/{print $2; exit}')
  if [ -n "$rc_line" ]; then
    RUN_RC="$rc_line"
    rm -f "$POLL_ERR_F"
    break
  fi
  if printf '%s\n' "$poll_out" | grep -qx "ALIVE"; then
    dead_streak=0
    if [ "$MODE" = "main" ]; then
      rem_s=$(remaining_run_budget_s)
      if [ "$rem_s" -gt 0 ]; then
        salvage_tmo=$(( rem_s < DOWNLOAD_TIMEOUT_S ? rem_s : DOWNLOAD_TIMEOUT_S ))
        ssh_tmo=$(( salvage_tmo < COLAB_TIMEOUT_S ? salvage_tmo : COLAB_TIMEOUT_S ))
        remote_step=$(get_remote_last_step "$ssh_tmo" || true)
        if [[ "$remote_step" =~ ^[0-9]+$ ]] && [ "$remote_step" != "$LAST_SALVAGED_STEP" ]; then
          salvage_step_checkpoint "$remote_step" "$salvage_tmo" || \
            echo "[salvage] WARN: in-flight pull failed for step=$remote_step (will retry on next poll)" >&2
        fi
      fi
    fi
  elif printf '%s\n' "$poll_out" | grep -qx "DEAD"; then
    dead_streak=$((dead_streak + 1))
    echo "[launch] remote training DEAD (streak=$dead_streak/2)" >&2
    if [ "$dead_streak" -ge 2 ]; then
      echo "[launch] FAIL: remote training died without writing /content/run.rc" >&2
      rm -f "$POLL_ERR_F"
      salvage_on_abnormal_exit "DEAD_x2" 98 || true
      exit 98
    fi
  fi
  sleep "$POLL_S"
done

# Pull small logs/summaries first, then full checkpoints on RUN_RC == 0 or partial salvage on RUN_RC != 0
pull_small_artifacts
if [ "$RUN_RC" -eq 0 ]; then
  mkdir -p "$LOCAL_PULL"
  colab_ssh_call "$COLAB_TIMEOUT_S" -s "$RUNTIME" -- bash -lc \
    "tar -cf /content/checkpoints.tar -C '$REMOTE_OUT/run' checkpoints -C '$REMOTE_OUT' dataset_fingerprint.json"
  if ! ssh_download_stream_verified "$DOWNLOAD_TIMEOUT_S" /content/checkpoints.tar "$LOCAL_PULL/checkpoints.tar"; then
    echo "[launch] FAIL: checkpoints.tar download or sha256 verification failed" >&2
    exit 97
  fi
  tar -xf "$LOCAL_PULL/checkpoints.tar" -C "$LOCAL_PULL"
else
  salvage_on_abnormal_exit "RUN_RC_${RUN_RC}" "$RUN_RC" || true
fi
exit "$RUN_RC"
