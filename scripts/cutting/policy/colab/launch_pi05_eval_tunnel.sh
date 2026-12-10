#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Colab L4 π0.5 policy_server.py + single persistent loopback SSH tunnel launcher for run_eval_r5.sh --remote-port.
#
# Uses ONE persistent OpenSSH connection via `ProxyCommand="colab ssh --proxy-mode -s <RUNTIME>"`
# (avoiding Colab's 1-session HTTP 429 limit) with loopback-only forwarding:
#   -L 127.0.0.1:<LOCAL_PORT>:127.0.0.1:<REMOTE_PORT>
# Reuses existing policy_server.py, policy_wire.py, and colab_ssh_noorigin/sitecustomize.py without modifying
# model dtype, training scripts, or any training runtime (enforces distinct `pi05-eval-*` runtime prefix).
#
# Usage:
#   launch_pi05_eval_tunnel.sh <pi05-eval-NAME> --run-tag rN --ckpt DIR --local-port PORT
#     [--dry-run | --smoke-only | --serve] [--go --decision-ts "YYYY-MM-DD HH:MM[:SS]"]
#     [--expect-adapter-sha256 SHA] [--expect-base-rev REV] [--cap-cu X] [--wall-cap-s S]
#     [--ready-timeout-s S] [--remote-port PORT] [--out-dir DIR]
set -euo pipefail

[ $# -ge 1 ] || { echo "usage: $0 <pi05-eval-NAME> --run-tag rN --ckpt DIR --local-port PORT [--dry-run|--smoke-only|--serve] [--go --decision-ts TS]" >&2; exit 1; }
RUNTIME=$1
shift

# Strictly enforce dedicated inference runtime prefix so training runtimes (pi05-elrobot-*) are never touched
if [[ "$RUNTIME" != pi05-eval-* ]] || [[ ! "$RUNTIME" =~ ^pi05-eval-[A-Za-z0-9._-]+$ ]]; then
  echo "refused: inference runtime name must start with 'pi05-eval-' (got $RUNTIME)" >&2
  exit 2
fi

RUN_TAG=""
CKPT=""
LOCAL_PORT=""
REMOTE_PORT="6000"
ACTION_MODE=""
GO_FLAG=0
DECISION_TS=""
EXPECT_ADAPTER_SHA=""
EXPECT_BASE_REV="22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
CAP_CU="15.0"
WALL_CAP_S="21600"  # [hand] 6 h default cap for 80-ep eval tunnel
READY_TIMEOUT_S="900"
OUT_DIR=""

DECISIONS_FILE=${PI05_DECISIONS_FILE:-${SIMFOUNDRY_LOGS:-simfoundry_logs}/twoarm/DECISIONS_ko.md}
COLAB_BIN=${PI05_COLAB_BIN:-$HOME/.local/bin/colab}
SSH_BIN=${PI05_SSH_BIN:-ssh}
PY=${PI05_PY:-${SIMFOUNDRY_CONDA_ENVS:-$HOME/miniforge3/envs}/simfoundry/bin/python}
COLAB_TIMEOUT_S=${PI05_COLAB_TIMEOUT_S:-300}
NEW_TIMEOUT_S=${PI05_NEW_TIMEOUT_S:-900}
UPLOAD_TIMEOUT_S=${PI05_UPLOAD_TIMEOUT_S:-1800}
UPLOAD_CHUNK_BYTES=${PI05_UPLOAD_CHUNK_BYTES:-67108864}  # [hand] 64 MiB chunks (matches launch_pi05_colab.sh)
UPLOAD_RETRY_WAITS=${PI05_UPLOAD_RETRY_WAITS:-"15 30 60 60"}  # [hand] max 5 attempts/chunk on rc=255 or HTTP 429
SERVE_POLL_S=${PI05_EVAL_SERVE_POLL_S:-10}
FALLBACK_RATE_CU_H="2.73"  # [measured once, smoke r1 2026-12-05] L4 CU/h fallback

SMOKE_REQUESTED=0
while [ $# -gt 0 ]; do
  case "$1" in
    --run-tag) RUN_TAG=${2:?missing --run-tag}; shift 2 ;;
    --ckpt) CKPT=${2:?missing --ckpt}; shift 2 ;;
    --local-port) LOCAL_PORT=${2:?missing --local-port}; shift 2 ;;
    --remote-port) REMOTE_PORT=${2:?missing --remote-port}; shift 2 ;;
    --dry-run) ACTION_MODE="dry-run"; shift ;;
    --smoke-only) ACTION_MODE="smoke-only"; SMOKE_REQUESTED=1; shift ;;
    --serve) ACTION_MODE="serve"; shift ;;
    --go) GO_FLAG=1; shift ;;
    --decision-ts) DECISION_TS=${2:?missing --decision-ts}; shift 2 ;;
    --expect-adapter-sha256) EXPECT_ADAPTER_SHA=${2:?missing --expect-adapter-sha256}; shift 2 ;;
    --expect-base-rev) EXPECT_BASE_REV=${2:?missing --expect-base-rev}; shift 2 ;;
    --cap-cu) CAP_CU=${2:?missing --cap-cu}; shift 2 ;;
    --wall-cap-s) WALL_CAP_S=${2:?missing --wall-cap-s}; shift 2 ;;
    --ready-timeout-s) READY_TIMEOUT_S=${2:?missing --ready-timeout-s}; shift 2 ;;
    --out-dir) OUT_DIR=${2:?missing --out-dir}; shift 2 ;;
    *) echo "error: unknown option: $1" >&2; exit 1 ;;
  esac
done

[[ "$RUN_TAG" =~ ^r[0-9]+$ ]] || { echo "refused: --run-tag must match ^r[0-9]+$ (got ${RUN_TAG:-<empty>})" >&2; exit 2; }
[ -n "$CKPT" ] && [ -d "$CKPT" ] || { echo "refused: --ckpt directory not found: ${CKPT:-<empty>}" >&2; exit 2; }
[[ "$LOCAL_PORT" =~ ^[1-9][0-9]{2,4}$ ]] && [ "$LOCAL_PORT" -ge 1024 ] && [ "$LOCAL_PORT" -le 65535 ] || { echo "refused: --local-port must be 1024..65535 (got ${LOCAL_PORT:-<empty>})" >&2; exit 2; }
[[ "$REMOTE_PORT" =~ ^[1-9][0-9]{2,4}$ ]] && [ "$REMOTE_PORT" -ge 1024 ] && [ "$REMOTE_PORT" -le 65535 ] || { echo "refused: --remote-port must be 1024..65535 (got ${REMOTE_PORT:-<empty>})" >&2; exit 2; }
[ -n "$ACTION_MODE" ] || { echo "refused: specify one of --dry-run, --smoke-only, or --serve" >&2; exit 2; }
[[ "$WALL_CAP_S" =~ ^[1-9][0-9]*$ ]] || { echo "refused: --wall-cap-s must be positive int" >&2; exit 2; }
[[ "$READY_TIMEOUT_S" =~ ^[1-9][0-9]*$ ]] || { echo "refused: --ready-timeout-s must be positive int" >&2; exit 2; }

HERE=$(cd "$(dirname "$0")" && pwd)
POLICY_DIR=$(cd "$HERE/.." && pwd)
POLICY_SERVER_PY="$POLICY_DIR/policy_server.py"
POLICY_WIRE_PY="$POLICY_DIR/policy_wire.py"
SMOKE_CLIENT_PY="$HERE/eval_tunnel_smoke.py"
SHIM_DIR=${PI05_SHIM_DIR:-$HERE/colab_ssh_noorigin}
LOCAL_TOK=${PI05_LOCAL_TOK:-${SIMFOUNDRY_LOGS:-simfoundry_logs}/research3_tofu_policy/hf_cache/models--google--paligemma-3b-pt-224}
REMOTE_TOK=/content/hf_cache/models--google--paligemma-3b-pt-224
TOKENIZER_REPO="google/paligemma-3b-pt-224"
: "${OUT_DIR:=${SIMFOUNDRY_LOGS:-simfoundry_logs}/onearm_dice_policy/pi05_eval_tunnel_${RUN_TAG}}"
STOP_FILE="$OUT_DIR/STOP"
TASK_STR="dice the tofu on the board into a grid of cubes"
N_ACTION_STEPS=20
MF_URL="https://github.com/conda-forge/miniforge/releases/download/26.9.4-2/Miniforge3-26.9.4-2-Linux-x86_64.sh"
MF_SHA="bbaf16b3897da24c4be50315934ba74848f617b4495982841d6a0a60e0edbbdf"

# Validate local tokenizer cache BEFORE any Colab call (0 CU)
[ -d "$LOCAL_TOK" ] && [ -f "$LOCAL_TOK/refs/main" ] && [ -d "$LOCAL_TOK/snapshots" ] || {
  echo "refused: local tokenizer cache missing or incomplete at $LOCAL_TOK (need refs/main and snapshots/)" >&2
  exit 2
}

# Validate real-frames NPZ for --smoke-only BEFORE any Colab call (0 CU; no synthetic-zero fallback)
SMOKE_NPZ=${PI05_SMOKE_REAL_FRAMES_NPZ:-${SIMFOUNDRY_LOGS:-simfoundry_logs}/one_arm_elrobot/dice_runner/demos/demo_4d071e9_kitchen_mesh_v5b_visual_mat_r1/chunk_00000/ep_00000.npz}
if [ "$ACTION_MODE" = "smoke-only" ] || [ "$SMOKE_REQUESTED" -eq 1 ]; then
  [ -f "$SMOKE_NPZ" ] || {
    echo "refused: --smoke-only requires existing real-frames NPZ (not found: $SMOKE_NPZ)" >&2
    exit 2
  }
fi

# Validate local checkpoint metadata & adapter sha256 BEFORE any Colab call (0 CU)
CKPT_META=$("$PY" -I - "$CKPT" "$EXPECT_BASE_REV" "$EXPECT_ADAPTER_SHA" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path

ckpt, exp_rev, exp_sha = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
req = [
    "adapter_model.safetensors",
    "adapter_config.json",
    "config.json",
    "train_config.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
]
for name in req:
    if not (ckpt / name).is_file():
        print(f"refused: checkpoint missing required file: {ckpt / name}", file=sys.stderr)
        sys.exit(2)

cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
ac = json.loads((ckpt / "adapter_config.json").read_text(encoding="utf-8"))
if cfg.get("type") != "pi05" or not cfg.get("use_peft"):
    print(f"refused: expected pi05 PEFT checkpoint (type={cfg.get('type')}, use_peft={cfg.get('use_peft')})", file=sys.stderr)
    sys.exit(2)
if cfg.get("dtype") != "bfloat16":
    print(f"refused: checkpoint dtype must be bfloat16 (got {cfg.get('dtype')})", file=sys.stderr)
    sys.exit(2)
if int(cfg.get("num_inference_steps", -1)) != 10:
    print(f"refused: checkpoint num_inference_steps must be 10 (got {cfg.get('num_inference_steps')})", file=sys.stderr)
    sys.exit(2)
cams = sorted(k.split("observation.images.", 1)[1] for k in (cfg.get("input_features") or {}) if k.startswith("observation.images."))
if cams != ["top", "wrist"]:
    print(f"refused: expected cameras ['top', 'wrist'], got {cams}", file=sys.stderr)
    sys.exit(2)
rev = cfg.get("pretrained_revision") or ""
if exp_rev and rev != exp_rev:
    print(f"refused: checkpoint base_rev {rev} != expected {exp_rev}", file=sys.stderr)
    sys.exit(2)
ad_sha = hashlib.sha256((ckpt / "adapter_model.safetensors").read_bytes()).hexdigest()
if exp_sha and ad_sha != exp_sha:
    print(f"refused: adapter_model.safetensors sha256 {ad_sha} != expected {exp_sha}", file=sys.stderr)
    sys.exit(2)
print(f"{ad_sha} {rev} {cfg.get('dtype')} {cfg.get('num_inference_steps')} {ac.get('r')} {ac.get('lora_alpha')}")
PYEOF
) || exit 2
read -r LOCAL_ADAPTER_SHA BASE_REV CKPT_DTYPE FLOW_STEPS LORA_R LORA_ALPHA <<< "$CKPT_META"

STOP_CU=$("$PY" -I - "$CAP_CU" <<'PYEOF'
import math, sys
x = float(sys.argv[1])
if not math.isfinite(x) or x <= 0.1 or x > 30.0:
    sys.exit(2)
print(f"{x - 0.1:.4g}")
PYEOF
) || { echo "refused: --cap-cu must be in (0.1, 30.0] (got $CAP_CU)" >&2; exit 2; }

redact_secrets() {
  sed -E \
    -e 's/(Bearer[[:space:]]+)[A-Za-z0-9._-]+/\1[REDACTED]/g' \
    -e 's/([?&](token|auth|key|access_token|id_token|colab-runtime-proxy-token)=)[^&[:space:]"'"'"']+/\1[REDACTED]/Ig' \
    -e 's/ya29\.[A-Za-z0-9._-]+/[REDACTED]/g'
}

colab_call() {
  local tmo="$1"; shift
  timeout "$tmo" "$COLAB_BIN" "$@" < /dev/null
}

colab_ssh_call() {
  local tmo="$1"; shift
  env PYTHONPATH="${SHIM_DIR}${PYTHONPATH:+:$PYTHONPATH}" timeout "$tmo" "$COLAB_BIN" ssh "$@" < /dev/null
}

remaining_run_budget_s() {
  local now_ts
  now_ts=$(date +%s)
  "$PY" -I - "$now_ts" "${T0_ALLOC:-$now_ts}" "${our_rate:-$FALLBACK_RATE_CU_H}" "$STOP_CU" "$WALL_CAP_S" <<'PYEOF'
import math, sys
now_ts, t0, rate, stop_cu, wall_cap = (
    int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
)
elapsed = max(0, now_ts - t0)
wall_rem = wall_cap - elapsed
cu_rem = int(math.floor((stop_cu * 3600.0 / rate) - elapsed)) if rate > 0 else wall_rem
print(max(0, min(wall_rem, cu_rem)))
PYEOF
}

SMALL_FILE_MAX_BYTES=16777216
upload_small_file() {
  local tmo="$1" local_f="$2" remote_f="$3"
  local sz
  sz=$(stat -c%s "$local_f")
  if [ "$sz" -ge "$SMALL_FILE_MAX_BYTES" ]; then
    echo "refused: $local_f is ${sz} B >= 16 MiB" >&2
    return 1
  fi
  colab_call "$tmo" upload -s "$RUNTIME" "$local_f" "$remote_f"
}

# Reused verified chunked SSH upload (64 MiB chunks, per-chunk + full-file sha256, 255/429 backoff, budget clamp)
ssh_upload_stream() {
  local upload_budget_s="$1" local_f="$2" remote_f="$3"
  local base sz local_sha file_start_ts chunk_dir n_chunks ci c_file c_sz c_sha c_idx c_target c_partial_prefix
  local attempt max_attempts now_ts file_rem run_rem eff_tmo remote_partial remote_cmd
  local t_start_ts t_start_iso t_end_ts t_end_iso att_elapsed rc is_429 file_rem_after run_rem_after rem_after wait_s att_err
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
  att_err=$(mktemp /tmp/pi05_eval_up_err_XXXXXX)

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
    fi
    attempt=1
    while [ "$attempt" -le "$max_attempts" ]; do
      now_ts=$(date +%s)
      file_rem=$(( upload_budget_s - (now_ts - file_start_ts) ))
      [ "$file_rem" -lt 0 ] && file_rem=0
      run_rem=$(remaining_run_budget_s)
      eff_tmo=$(( file_rem < run_rem ? file_rem : run_rem ))
      if [ "$eff_tmo" -le 0 ]; then
        rm -f "$att_err"
        return 124
      fi
      remote_partial="${c_partial_prefix}.a${attempt}.${$}"
      remote_cmd="cat > '${remote_partial}' && [ \"\$(sha256sum '${remote_partial}' | awk '{print \$1}')\" = '${c_sha}' ] && mv -f '${remote_partial}' '${c_target}' || { s=\$?; rm -f '${remote_partial}'; exit \$s; }"
      t_start_ts=$(date +%s)
      t_start_iso=$(date '+%H:%M:%S')
      echo "[eval_upload] file=$base chunk=$ci/$n_chunks bytes=$c_sz attempt=$attempt/$max_attempts start=$t_start_iso eff_timeout_s=$eff_tmo" >&2
      : > "$att_err"
      rc=0
      env PYTHONPATH="${SHIM_DIR}${PYTHONPATH:+:$PYTHONPATH}" timeout "$eff_tmo" "$COLAB_BIN" ssh -s "$RUNTIME" -- "$remote_cmd" < "$c_file" 2> "$att_err" || rc=$?
      [ -s "$att_err" ] && redact_secrets < "$att_err" >&2
      is_429=0
      grep -q 'HTTP 429' "$att_err" 2>/dev/null && is_429=1
      t_end_ts=$(date +%s)
      att_elapsed=$(( t_end_ts - t_start_ts ))
      echo "[eval_upload] file=$base chunk=$ci/$n_chunks bytes=$c_sz attempt=$attempt/$max_attempts rc=$rc http_429=$is_429 elapsed_s=$att_elapsed" >&2
      if [ "$rc" -eq 0 ]; then
        break
      fi
      if [ "$attempt" -lt "$max_attempts" ] && { [ "$rc" -eq 255 ] || [ "$is_429" -eq 1 ]; }; then
        wait_s="${waits_arr[$((attempt - 1))]}"
        file_rem_after=$(( upload_budget_s - (t_end_ts - file_start_ts) ))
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
  done

  if [ "$n_chunks" -gt 1 ]; then
    attempt=1
    while [ "$attempt" -le "$max_attempts" ]; do
      now_ts=$(date +%s)
      file_rem=$(( upload_budget_s - (now_ts - file_start_ts) ))
      [ "$file_rem" -lt 0 ] && file_rem=0
      run_rem=$(remaining_run_budget_s)
      eff_tmo=$(( file_rem < run_rem ? file_rem : run_rem ))
      if [ "$eff_tmo" -le 0 ]; then rm -f "$att_err"; return 124; fi
      local assembled_tmp="${remote_f}.assembled.a${attempt}.${$}"
      local assemble_cmd="if [ -f '${remote_f}' ] && [ \"\$(sha256sum '${remote_f}' | awk '{print \$1}')\" = '${local_sha}' ]; then rm -f '${remote_f}'.chunk.[0-9][0-9][0-9]; exit 0; fi; cat '${remote_f}'.chunk.[0-9][0-9][0-9] > '${assembled_tmp}' && [ \"\$(sha256sum '${assembled_tmp}' | awk '{print \$1}')\" = '${local_sha}' ] && mv -f '${assembled_tmp}' '${remote_f}' && rm -f '${remote_f}'.chunk.[0-9][0-9][0-9] || { s=\$?; rm -f '${assembled_tmp}'; exit \$s; }"
      : > "$att_err"
      rc=0
      colab_ssh_call "$eff_tmo" -s "$RUNTIME" -- bash -lc "$assemble_cmd" 2> "$att_err" || rc=$?
      [ -s "$att_err" ] && redact_secrets < "$att_err" >&2
      is_429=0
      grep -q 'HTTP 429' "$att_err" 2>/dev/null && is_429=1
      if [ "$rc" -eq 0 ]; then break; fi
      if [ "$attempt" -lt "$max_attempts" ] && { [ "$rc" -eq 255 ] || [ "$is_429" -eq 1 ]; }; then
        wait_s="${waits_arr[$((attempt - 1))]}"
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
  if [ -z "$py_bin" ]; then
    [ -f "$SHIM_DIR/sitecustomize.py" ] || { echo "refused: ssh shim missing at $SHIM_DIR/sitecustomize.py" >&2; return 2; }
    return 0
  fi
  if ! env PYTHONPATH="$SHIM_DIR" /bin/sh -c 'exec "$1" -c "import websocket; assert getattr(websocket.WebSocket.connect, \"_colab_ssh_noorigin_patched\", False) is True"' _ "$py_bin" >/dev/null 2>&1; then
    echo "refused: colab_ssh_noorigin shim did not activate in /bin/sh child of $py_bin" >&2
    return 2
  fi
  return 0
}

list_strict_endpoints() {
  printf '%s\n' "$1" | awk '/^\[[^]]+\] [^ |]+ \| Hardware: / { sub(/^\[[^]]+\][[:space:]]+/, ""); split($0, a, /[[:space:]|]+/); if (length(a[1]) > 0) print a[1] }' | sort -u
}

extract_runtime_endpoint() {
  printf '%s\n' "$1" | awk -v p="[${RUNTIME}] " '
    index($0, p) == 1 {
      rest = substr($0, length(p) + 1)
      n = split(rest, a, /[[:space:]|]+/)
      if (n >= 1 && length(a[1]) > 0) { print a[1]; exit }
    }
  '
}

parse_cu_rate() {
  "$PY" -I - "$1" <<'PYEOF'
import re, sys
m = re.search(r"Usage\s+rate\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", sys.argv[1], re.I)
print(m.group(1) if m else "")
PYEOF
}

parse_cu_balance() {
  "$PY" -I - "$1" <<'PYEOF'
import re, sys
m = re.search(r"Current\s+balance\s*:\s*([0-9]+(?:\.[0-9]+)?)", sys.argv[1], re.I)
print(m.group(1) if m else "")
PYEOF
}

compute_our_rate() {
  "$PY" -I - "$1" "$2" "$FALLBACK_RATE_CU_H" <<'PYEOF'
import sys
b, a, fb = sys.argv[1].strip(), sys.argv[2].strip(), float(sys.argv[3])
try:
    print(f"{max(float(a) - float(b), fb):.4f}")
except ValueError:
    print(f"{fb:.4f}")
PYEOF
}

parse_active_assignments() {
  printf '%s\n' "$1" | awk '/Active assignments:[[:space:]]*[0-9]+/ { sub(/.*Active assignments:[[:space:]]*/, ""); sub(/[^0-9].*/, ""); if (length($0) > 0) { print $0; exit } }'
}

verify_runtime_stopped() {
  local sess_rc="$1" sess_out="$2" usage_rc="$3" usage_out="$4"
  [ "$sess_rc" -eq 0 ] && [ "$usage_rc" -eq 0 ] || return 1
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

# Build remote single-session bootstrap + server command (runs inside the ONE persistent SSH tunnel)
# Writes persistent stage timestamps, VM RAM/GPU info, 2s CPU/GPU memory samples, and policy_server exit code
# under /content/eval_diag/ so failure diagnostics can be pulled before stopping the runtime.
REMOTE_SERVER_CMD="set -euo pipefail; DIAG=/content/eval_diag; mkdir -p \"\$DIAG\"; SAMP_PID=''; cleanup_rem(){ [ -n \"\$SAMP_PID\" ] && kill \"\$SAMP_PID\" 2>/dev/null || true; }; trap cleanup_rem EXIT; stage(){ local msg=\"STAGE=\$(date -u +%FT%TZ) \$1\"; echo \"\$msg\" | tee -a \"\$DIAG/stages.log\"; }; { uname -a; nproc; free -m; nvidia-smi -L 2>/dev/null || true; df -h /content; } > \"\$DIAG/vm_info.txt\" 2>&1; stage start; cd /content; sha256sum -c manifest.sha256; mkdir -p /content/eval_ckpt /content/srv '$REMOTE_TOK'; tar -xf ckpt.tar -C /content/eval_ckpt; tar -xf tokenizer.tar -C '$REMOTE_TOK'; cp /content/policy_server.py /content/policy_wire.py /content/srv/; GOT_SHA=\$(sha256sum /content/eval_ckpt/adapter_model.safetensors | awk '{print \$1}'); echo \"EVAL_ADAPTER_SHA256=\$GOT_SHA\"; [ \"\$GOT_SHA\" = \"$LOCAL_ADAPTER_SHA\" ]; stage manifest_ok; M=/root/miniforge3; if [ ! -x \"\$M/bin/mamba\" ]; then curl -fsSL -o /content/mf.sh \"$MF_URL\" && echo \"$MF_SHA  /content/mf.sh\" | sha256sum -c - && bash /content/mf.sh -b -p \"\$M\"; fi; if [ ! -x \"\$M/envs/lerobot/bin/python\" ]; then \"\$M/bin/mamba\" create -y -q -n lerobot -c conda-forge --override-channels python=3.12 \"ffmpeg=7.1\" >/dev/null; fi; PY=\"\$M/envs/lerobot/bin/python\"; \"\$PY\" -m pip install -q \"torch==2.11.0\" \"torchvision==0.26.0\" --index-url https://download.pytorch.org/whl/cu128; \"\$PY\" -m pip install -q \"lerobot[pi,peft,dataset,training]==0.6.1\"; stage env_ready; export HF_HUB_CACHE=/content/hf_cache TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1; \"\$PY\" -c \"from huggingface_hub import snapshot_download; snapshot_download('lerobot/pi05_base', revision='$BASE_REV')\" >/dev/null; mkdir -p \"\$HF_HUB_CACHE/models--lerobot--pi05_base/refs\"; printf '%s' '$BASE_REV' > \"\$HF_HUB_CACHE/models--lerobot--pi05_base/refs/main\"; echo \"EVAL_BASE_REV=\$(cat \"\$HF_HUB_CACHE/models--lerobot--pi05_base/refs/main\")\"; echo \"EVAL_META dtype=$CKPT_DTYPE num_inference_steps=$FLOW_STEPS n_action_steps=$N_ACTION_STEPS\"; stage base_downloaded; export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1; \"\$PY\" -c \"from transformers import AutoTokenizer; tok = AutoTokenizer.from_pretrained('$TOKENIZER_REPO', local_files_only=True); assert tok.vocab_size > 0; print('EVAL_TOKENIZER_OK=$TOKENIZER_REPO', type(tok).__name__, tok.vocab_size, flush=True)\"; stage tokenizer_ok; echo 'utc,mem_used_mb,mem_avail_mb,gpu_used_mib,srv_rss_kb' > \"\$DIAG/mem_samples.csv\"; ( while true; do mu=\$(free -m | awk '/^Mem:/{print \$3}'); ma=\$(free -m | awk '/^Mem:/{print \$7}'); gu=\$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 || echo -1); sr=\$(ps -eo rss,args | awk '/policy_server\\.py/ && !/awk/{print \$1; exit}'); echo \"\$(date -u +%FT%TZ),\${mu:-0},\${ma:-0},\${gu:--1},\${sr:-0}\" >> \"\$DIAG/mem_samples.csv\"; sleep 2; done ) & SAMP_PID=\$!; stage server_start; set +e; \"\$PY\" -u /content/srv/policy_server.py --ckpt /content/eval_ckpt --port $REMOTE_PORT --device cuda --n-action-steps $N_ACTION_STEPS --task \"$TASK_STR\" 2>&1 | tee -a \"\$DIAG/server_stdout.log\"; SRV_RC=\${PIPESTATUS[0]}; set -e; echo \"\$SRV_RC\" > \"\$DIAG/server.rc\"; stage \"server_exit rc=\$SRV_RC\"; dmesg 2>/dev/null | tail -n 30 > \"\$DIAG/dmesg_tail.txt\" || true; exit \"\$SRV_RC\""

PROXY_CMD="$COLAB_BIN ssh --proxy-mode -s $RUNTIME"

if [ "$ACTION_MODE" = "dry-run" ]; then
  cat <<EOF
DRY-RUN launch_pi05_eval_tunnel.sh (runtime=$RUNTIME run_tag=$RUN_TAG local_port=127.0.0.1:$LOCAL_PORT remote_port=127.0.0.1:$REMOTE_PORT cap_cu=$CAP_CU stop_cu=$STOP_CU wall_cap_s=$WALL_CAP_S ready_timeout_s=$READY_TIMEOUT_S)
  ckpt=$CKPT adapter_sha256=$LOCAL_ADAPTER_SHA base_rev=$BASE_REV dtype=$CKPT_DTYPE num_inference_steps=$FLOW_STEPS n_action_steps=$N_ACTION_STEPS lora_r=$LORA_R lora_alpha=$LORA_ALPHA
  tokenizer_cache=$LOCAL_TOK -> $REMOTE_TOK (repo=$TOKENIZER_REPO, tar -chf + sha256 manifest + chunked SSH stream)
  preflight: env PYTHONPATH=$SHIM_DIR /bin/sh -c '<colab_py> assert _colab_ssh_noorigin_patched'
  timeout $NEW_TIMEOUT_S $COLAB_BIN new -s $RUNTIME --gpu L4   # separate inference runtime; HTTP 412 exits without touching training runtime
  upload (<16 MiB): policy_server.py, policy_wire.py, ckpt.tar, manifest.sha256 -> /content/
  upload (chunked $UPLOAD_CHUNK_BYTES B SSH stream + sha256): tokenizer.tar -> /content/tokenizer.tar
  single persistent SSH tunnel: env PYTHONPATH=$SHIM_DIR $SSH_BIN -C -o "ProxyCommand=$PROXY_CMD" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -L 127.0.0.1:$LOCAL_PORT:127.0.0.1:$REMOTE_PORT -T root@colab-runtime "bash -lc <remote_bootstrap_and_policy_server>"
  readiness checks: EVAL_ADAPTER_SHA256=$LOCAL_ADAPTER_SHA, EVAL_BASE_REV=$BASE_REV, EVAL_META dtype=$CKPT_DTYPE num_inference_steps=$FLOW_STEPS n_action_steps=$N_ACTION_STEPS, EVAL_TOKENIZER_OK=$TOKENIZER_REPO, Loaded state dict from model.safetensors, type pi05, n_action_steps $N_ACTION_STEPS, cameras: ['top', 'wrist'], task: '$TASK_STR', ready
  smoke_real_frames_npz=$SMOKE_NPZ
  compatible eval command: run_eval_r8.sh <WT> <BG> $CKPT <DS> <E_JSON> v5b_visual --knife-material realistic_stainless --robot-material white_painted --remote-port $LOCAL_PORT
  teardown: terminate tunnel SSH pid -> stop -s $RUNTIME + 5-condition verify (<=3x) + record CU
EOF
  exit 0
fi

# Real execution requires --go AND exact --decision-ts matching a "## <ts> ... GO ..." heading in DECISIONS_ko.md
if [ "$GO_FLAG" -ne 1 ] || [ -z "$DECISION_TS" ]; then
  echo "refused: real Colab execution requires BOTH --go and --decision-ts \"YYYY-MM-DD HH:MM[:SS]\"" >&2
  exit 2
fi
if [[ ! "$DECISION_TS" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}\ [0-9]{2}:[0-9]{2}(:[0-9]{2})?$ ]]; then
  echo "refused: --decision-ts must match 'YYYY-MM-DD HH:MM[:SS]' (got $DECISION_TS)" >&2
  exit 2
fi
if [ ! -f "$DECISIONS_FILE" ] || ! awk -v p="## $DECISION_TS" '
  substr($0, 1, length(p)) == p && (length($0) == length(p) || substr($0, length(p) + 1, 1) == " ") && index($0, "GO") > 0 { found=1; exit 0 }
  END { exit (found ? 0 : 1) }
' "$DECISIONS_FILE"; then
  echo "refused: exact GO heading '## $DECISION_TS ... GO ...' not found in $DECISIONS_FILE" >&2
  exit 2
fi

if [ -d "$OUT_DIR" ] && [ -n "$(ls -A "$OUT_DIR" 2>/dev/null)" ]; then
  echo "refused: $OUT_DIR already exists and is non-empty (choose a fresh --run-tag)" >&2
  exit 3
fi

preflight_ssh_shim || exit 2

RUNTIME_ALLOC_ATTEMPTED=0
TUNNEL_STARTED=0
TUNNEL_SSH_RC=""
RUNTIME_STOPPED=0
RUNTIME_ENDPOINT=""
TUNNEL_PID=""
TMP_STAGE=""
RAW_LOG=""
SERVER_LOG=""
LEAK_ALERT=0
BEFORE_BAL=""
AFTER_BAL=""
DIAG_RETRY_WAIT_S=${PI05_DIAG_RETRY_WAIT_S:-15}

sync_redacted_log() {
  if [ -n "${RAW_LOG:-}" ] && [ -f "$RAW_LOG" ] && [ -n "${SERVER_LOG:-}" ]; then
    redact_secrets < "$RAW_LOG" > "${SERVER_LOG}.tmp" 2>/dev/null && mv -f "${SERVER_LOG}.tmp" "$SERVER_LOG" || true
  fi
}

# Best-effort bounded diagnostic pull from /content/eval_diag/ before stopping runtime on failure.
# Never masks the original exit code.
pull_remote_diag() {
  local diag_dir="$OUT_DIR/remote_diag"
  local diag_tar="$OUT_DIR/eval_diag.tar"
  local err_f attempt rc
  mkdir -p "$diag_dir" 2>/dev/null || return 0
  err_f=$(mktemp /tmp/pi05_eval_diag_err_XXXXXX)
  for attempt in 1 2; do
    : > "$err_f"
    rc=0
    colab_ssh_call 30 -s "$RUNTIME" -- bash -lc \
      "if [ -d /content/eval_diag ]; then tar -cf /content/eval_diag.tar -C /content/eval_diag . && cat /content/eval_diag.tar; else exit 3; fi" \
      > "${diag_tar}.partial" 2> "$err_f" || rc=$?
    if [ "$rc" -eq 0 ] && [ -s "${diag_tar}.partial" ]; then
      mv -f "${diag_tar}.partial" "$diag_tar"
      tar -xf "$diag_tar" -C "$diag_dir" 2>/dev/null || true
      # Redact any secrets in pulled text logs
      for f in "$diag_dir"/*.log "$diag_dir"/*.txt "$diag_dir"/*.csv; do
        [ -f "$f" ] || continue
        redact_secrets < "$f" > "${f}.red" 2>/dev/null && mv -f "${f}.red" "$f" || true
      done
      echo "[eval_diag] pulled remote diagnostics -> $diag_dir (attempt=$attempt)" >&2
      rm -f "$err_f"
      return 0
    fi
    rm -f "${diag_tar}.partial"
    if [ "$attempt" -eq 1 ] && grep -q 'HTTP 429' "$err_f" 2>/dev/null; then
      [ "$DIAG_RETRY_WAIT_S" -gt 0 ] && sleep "$DIAG_RETRY_WAIT_S"
      continue
    fi
    break
  done
  echo "[eval_diag] WARN: could not pull remote diagnostics (rc=${rc:-1})" >&2
  rm -f "$err_f"
  return 0
}

stop_our_runtime() {
  local reason="$1"
  [ "$RUNTIME_STOPPED" -eq 1 ] && return 0
  echo "[stop] stopping ONLY $RUNTIME ($reason)" >&2
  local attempt sess_rc sess_out usage_rc usage_out
  for attempt in 1 2 3; do
    colab_call "$COLAB_TIMEOUT_S" stop -s "$RUNTIME" >/dev/null 2>&1 || true
    sess_rc=0; sess_out=""
    sess_out=$(colab_call "$COLAB_TIMEOUT_S" sessions 2>/dev/null) || sess_rc=$?
    usage_rc=0; usage_out=""
    usage_out=$(colab_call "$COLAB_TIMEOUT_S" usage 2>/dev/null) || usage_rc=$?
    AFTER_BAL=$(parse_cu_balance "$usage_out")
    if verify_runtime_stopped "$sess_rc" "$sess_out" "$usage_rc" "$usage_out"; then
      RUNTIME_STOPPED=1
      echo "[stop] verified $RUNTIME absent (sessions+endpoint+usage N match, attempt $attempt)" >&2
      return 0
    fi
  done
  LEAK_ALERT=1
  mkdir -p "$OUT_DIR" 2>/dev/null || true
  printf 'RUNTIME_LEAK_ALERT runtime=%s endpoint=%s reason=%s\n' "$RUNTIME" "${RUNTIME_ENDPOINT:-unknown}" "$reason" > "$OUT_DIR/RUNTIME_LEAK_ALERT"
  return 99
}

cleanup_on_exit() {
  local rc=$?
  if [ -n "${TUNNEL_PID:-}" ]; then
    if kill -0 "$TUNNEL_PID" 2>/dev/null; then
      kill -TERM "$TUNNEL_PID" 2>/dev/null || true
      for _ in 1 2 3 4 5; do
        kill -0 "$TUNNEL_PID" 2>/dev/null || break
        sleep 0.2
      done
      kill -0 "$TUNNEL_PID" 2>/dev/null && kill -KILL "$TUNNEL_PID" 2>/dev/null || true
    fi
    if [ -z "$TUNNEL_SSH_RC" ]; then
      TUNNEL_SSH_RC=0
      wait "$TUNNEL_PID" 2>/dev/null || TUNNEL_SSH_RC=$?
    fi
    mkdir -p "$OUT_DIR" 2>/dev/null || true
    printf 'tunnel_ssh_rc=%s\n' "$TUNNEL_SSH_RC" > "$OUT_DIR/tunnel_exit_rc.txt"
  fi
  sync_redacted_log
  [ -n "${RAW_LOG:-}" ] && rm -f "$RAW_LOG" 2>/dev/null || true
  if [ -n "${TMP_STAGE:-}" ] && [ -d "$TMP_STAGE" ]; then
    rm -rf "$TMP_STAGE"
  fi
  if [ "$RUNTIME_ALLOC_ATTEMPTED" -eq 1 ]; then
    if [ "$TUNNEL_STARTED" -eq 1 ] && [ "$rc" -ne 0 ]; then
      pull_remote_diag || true
    fi
    if ! stop_our_runtime "trap exit rc=$rc"; then
      [ "$rc" -eq 0 ] && rc=99
    fi
    mkdir -p "$OUT_DIR" 2>/dev/null || true
    printf 'before_cu=%s\nafter_cu=%s\nexit_rc=%s\n' "${BEFORE_BAL:-unknown}" "${AFTER_BAL:-unknown}" "$rc" > "$OUT_DIR/cu_summary.txt"
  fi
  [ "$LEAK_ALERT" -eq 1 ] && [ "$rc" -eq 0 ] && rc=99
  exit "$rc"
}
trap cleanup_on_exit EXIT INT TERM

# Stage files + dereferenced tokenizer.tar + sha256 manifest
TMP_STAGE=$(mktemp -d /tmp/pi05_eval_stage_XXXXXX)
cp "$POLICY_SERVER_PY" "$TMP_STAGE/policy_server.py"
cp "$POLICY_WIRE_PY" "$TMP_STAGE/policy_wire.py"
tar -chf "$TMP_STAGE/ckpt.tar" -C "$CKPT" .
tar -chf "$TMP_STAGE/tokenizer.tar" -C "$LOCAL_TOK" .
(cd "$TMP_STAGE" && sha256sum policy_server.py policy_wire.py ckpt.tar tokenizer.tar > manifest.sha256)

pre_sess_raw=$(colab_call "$COLAB_TIMEOUT_S" sessions 2>/dev/null || true)
PRE_ENDPOINTS=$(list_strict_endpoints "$pre_sess_raw")
before_raw=$(colab_call "$COLAB_TIMEOUT_S" usage 2>/dev/null || true)
BEFORE_BAL=$(parse_cu_balance "$before_raw")
T0_ALLOC=$(date +%s)

new_rc=0
colab_call "$NEW_TIMEOUT_S" new -s "$RUNTIME" --gpu L4 || new_rc=$?
if [ "$new_rc" -ne 0 ]; then
  post_sess_raw=$(colab_call "$COLAB_TIMEOUT_S" sessions 2>/dev/null || true)
  named_ep=$(extract_runtime_endpoint "$post_sess_raw")
  if [ -n "$named_ep" ]; then
    RUNTIME_ENDPOINT="$named_ep"
    RUNTIME_ALLOC_ATTEMPTED=1
    exit "$new_rc"
  fi
  POST_ENDPOINTS=$(list_strict_endpoints "$post_sess_raw")
  NEW_EP=$(comm -13 <(printf '%s\n' "$PRE_ENDPOINTS" | sed '/^$/d') <(printf '%s\n' "$POST_ENDPOINTS" | sed '/^$/d') || true)
  if [ -n "$NEW_EP" ]; then
    echo "RUNTIME_ORPHAN_SUSPECT $NEW_EP" >&2
    mkdir -p "$OUT_DIR" 2>/dev/null || true
    printf 'RUNTIME_ORPHAN_SUSPECT %s\n' "$NEW_EP" > "$OUT_DIR/RUNTIME_ORPHAN_SUSPECT"
    exit 94
  fi
  # Explicit refusal (e.g. HTTP 412 when training runtime is active) — exit cleanly without touching other runtimes
  exit "$new_rc"
fi
RUNTIME_ALLOC_ATTEMPTED=1

sess_after=$(colab_call "$COLAB_TIMEOUT_S" sessions 2>/dev/null || true)
RUNTIME_ENDPOINT=$(extract_runtime_endpoint "$sess_after")
[ -n "$RUNTIME_ENDPOINT" ] || { echo "FAIL: literal '[$RUNTIME] <endpoint>' not found in sessions" >&2; exit 96; }
mkdir -p "$OUT_DIR"
printf '%s\n' "$RUNTIME_ENDPOINT" > "$OUT_DIR/runtime_endpoint.txt"
after_raw=$(colab_call "$COLAB_TIMEOUT_S" usage 2>/dev/null || true)
our_rate=$(compute_our_rate "$(parse_cu_rate "$before_raw")" "$(parse_cu_rate "$after_raw")")
echo "[eval_tunnel] allocated $RUNTIME endpoint=$RUNTIME_ENDPOINT our_rate=${our_rate} CU/h cap_cu=$CAP_CU stop_cu=$STOP_CU" >&2

# Upload small files (<16 MiB) via colab upload -s, then stream tokenizer.tar via verified SSH stream
upload_small_file "$COLAB_TIMEOUT_S" "$TMP_STAGE/policy_server.py" /content/policy_server.py
upload_small_file "$COLAB_TIMEOUT_S" "$TMP_STAGE/policy_wire.py" /content/policy_wire.py
upload_small_file "$COLAB_TIMEOUT_S" "$TMP_STAGE/ckpt.tar" /content/ckpt.tar
upload_small_file "$COLAB_TIMEOUT_S" "$TMP_STAGE/manifest.sha256" /content/manifest.sha256
ssh_upload_stream "$UPLOAD_TIMEOUT_S" "$TMP_STAGE/tokenizer.tar" /content/tokenizer.tar

# Start ONE persistent loopback SSH tunnel + remote policy_server.py (direct PID, no pipeline subshell)
SERVER_LOG="$OUT_DIR/tunnel_server.log"
RAW_LOG="$TMP_STAGE/tunnel_server.raw"
: > "$SERVER_LOG"
: > "$RAW_LOG"
T_SRV0=$(date +%s)
env PYTHONPATH="${SHIM_DIR}${PYTHONPATH:+:$PYTHONPATH}" "$SSH_BIN" \
  -C \
  -o "ProxyCommand=$PROXY_CMD" \
  -o StrictHostKeyChecking=no \
  -o UserKnownHostsFile=/dev/null \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" \
  -T root@colab-runtime \
  "bash -lc $(printf '%q' "$REMOTE_SERVER_CMD")" > "$RAW_LOG" 2>&1 < /dev/null &
TUNNEL_PID=$!
TUNNEL_STARTED=1
printf '%s\n' "$TUNNEL_PID" > "$OUT_DIR/tunnel.pid"

# Wait for readiness + verify provenance markers
READY_OK=0
for _ in $(seq $((READY_TIMEOUT_S * 2))); do
  sync_redacted_log
  if grep -qx 'ready' "$SERVER_LOG" 2>/dev/null; then
    READY_OK=1
    break
  fi
  if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
    TUNNEL_SSH_RC=0
    wait "$TUNNEL_PID" 2>/dev/null || TUNNEL_SSH_RC=$?
    sync_redacted_log
    echo "[eval_tunnel] FAIL: tunnel exited before ready (ssh_rc=$TUNNEL_SSH_RC, see $SERVER_LOG)" >&2
    printf 'tunnel_exited_before_ready ssh_rc=%s\n' "$TUNNEL_SSH_RC" > "$OUT_DIR/TUNNEL_FAILED"
    exit 10
  fi
  sleep 0.5
done
if [ "$READY_OK" -ne 1 ]; then
  echo "[eval_tunnel] FAIL: server not ready within ${READY_TIMEOUT_S}s" >&2
  printf 'ready_timeout_%ss\n' "$READY_TIMEOUT_S" > "$OUT_DIR/TUNNEL_FAILED"
  exit 11
fi
READY_S=$(( $(date +%s) - T_SRV0 ))

# Verify all provenance & configuration markers in tunnel_server.log
for marker in \
  "EVAL_ADAPTER_SHA256=$LOCAL_ADAPTER_SHA" \
  "EVAL_BASE_REV=$BASE_REV" \
  "EVAL_META dtype=$CKPT_DTYPE num_inference_steps=$FLOW_STEPS n_action_steps=$N_ACTION_STEPS" \
  "EVAL_TOKENIZER_OK=$TOKENIZER_REPO" \
  "Loaded state dict from model.safetensors" \
  "type pi05" \
  "n_action_steps $N_ACTION_STEPS" \
  "cameras: ['top', 'wrist']" \
  "task: '$TASK_STR'"; do
  if ! grep -Fq "$marker" "$SERVER_LOG"; then
    echo "[eval_tunnel] FAIL: readiness log missing required marker: $marker" >&2
    printf 'missing_marker: %s\n' "$marker" > "$OUT_DIR/TUNNEL_FAILED"
    exit 12
  fi
done

"$PY" -I - "$OUT_DIR/ready.json" "$RUNTIME" "$RUNTIME_ENDPOINT" "$LOCAL_PORT" "$REMOTE_PORT" \
  "$READY_S" "$LOCAL_ADAPTER_SHA" "$BASE_REV" "$CKPT_DTYPE" "$FLOW_STEPS" "$N_ACTION_STEPS" "$LORA_R" "$LORA_ALPHA" "$TASK_STR" <<'PYEOF'
import json, sys
from pathlib import Path
out = {
    "schema": "elrobot_pi05_eval_tunnel_ready/v1",
    "runtime": sys.argv[2],
    "endpoint": sys.argv[3],
    "local_port": int(sys.argv[4]),
    "remote_port": int(sys.argv[5]),
    "ready_s": int(sys.argv[6]),
    "adapter_sha256": sys.argv[7],
    "base_rev": sys.argv[8],
    "dtype": sys.argv[9],
    "num_inference_steps": int(sys.argv[10]),
    "n_action_steps": int(sys.argv[11]),
    "lora_r": int(sys.argv[12]),
    "lora_alpha": int(sys.argv[13]),
    "cameras": ["top", "wrist"],
    "task": sys.argv[14],
}
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
PYEOF
echo "[eval_tunnel] READY on 127.0.0.1:$LOCAL_PORT (ready_s=$READY_S)" >&2

if [ "$ACTION_MODE" = "smoke-only" ]; then
  "$PY" "$SMOKE_CLIENT_PY" --port "$LOCAL_PORT" --out-json "$OUT_DIR/tunnel_smoke.json" --real-frames-npz "$SMOKE_NPZ"
  exit $?
fi

# --serve mode: keep the single tunnel alive until STOP_FILE, tunnel failure, or CU/wall cap
while true; do
  if [ -f "$STOP_FILE" ]; then
    echo "[eval_tunnel] STOP file detected -> shutting down cleanly" >&2
    exit 0
  fi
  if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
    echo "[eval_tunnel] FAIL: SSH tunnel died unexpectedly during serve" >&2
    printf 'tunnel_died_during_serve\n' > "$OUT_DIR/TUNNEL_FAILED"
    exit 13
  fi
  elapsed=$(( $(date +%s) - T0_ALLOC ))
  cap_hit=$("$PY" -I - "$elapsed" "$our_rate" "$STOP_CU" "$WALL_CAP_S" <<'PYEOF'
import sys
el, rate, stop_cu, wall = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
if (el / 3600.0) * rate >= stop_cu:
    print("STOP_CU")
elif el >= wall:
    print("STOP_WALL")
else:
    print("OK")
PYEOF
)
  if [ "$cap_hit" != "OK" ]; then
    echo "[eval_tunnel] $cap_hit reached (elapsed=${elapsed}s) -> stopping runtime" >&2
    exit 124
  fi
  sleep "$SERVE_POLL_S"
done
