#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# π0.5 LoRA (r=16) fine-tuning on Colab L4 for ElRobot one-arm dicing (PI05_PLAN_r1_ko.md §6-1).
# Leaves scripts/cutting/policy/pi05_lora_train.sh untouched.
#
# Key safeguards over pi05_lora_train.sh:
#   - Pinned Miniforge3-26.9.4-2 + sha256 check (same pin as colab/lerobot_only.sh), torch 2.11.0+cu128,
#     lerobot[pi,peft,dataset,training]==0.6.1.
#   - Blocker A guard: writes 22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0 into
#     $HF_HUB_CACHE/models--lerobot--pi05_base/refs/main and fails (exit 1) if the training log does not
#     confirm pretrained weight loading or prints "Returning model without loading pretrained weights".
#   - Parameterized for smoke (300 steps) vs main (10000 steps).
#   - Records dataset_fingerprint.json (meta/info.json + meta/elrobot_joint_state.json sha256) in output_dir
#     and inside each checkpoint's pretrained_model/.
#   - Logs peak VRAM (nvidia-smi -lms 500), NaN count, first/last 50-step mean loss, learnable parameter count,
#     and LoRA target_modules (without changing r=16 config).
#   - In --mode smoke, runs a 1-chunk L4 inference benchmark (peak VRAM + latency) for RTX 3060 coexistence check.
#
# Usage:
#   pi05_lora_elrobot.sh [--mode smoke|main] [--dataset-root DIR] [--repo-id ID] [--output-dir DIR]
#                        [--steps N] [--decay-steps N] [--warmup-steps N] [--save-freq N] [--log-freq N]
#                        [--batch-size N] [--dry-run]
set -u

MODE="smoke"
DATASET_ROOT=""
REPO_ID=""
OUTPUT_DIR=""
STEPS=""
DECAY_STEPS=""
WARMUP_STEPS=""
SAVE_FREQ=""
LOG_FREQ=""
BATCH_SIZE=8
LORA_ALPHA=16  # [hand] DECISIONS_ko.md 2026-12-06 23:28 (alpha=r=16, scale 1.0)
CAP_CU=""
TRAIN_TIMEOUT_S=""
R6_ADAPTER_DIR="/content/r6_adapter"
RESUME_FROM=""
DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE=${2:?missing --mode}; shift 2 ;;
    --dataset-root) DATASET_ROOT=${2:?missing --dataset-root}; shift 2 ;;
    --repo-id) REPO_ID=${2:?missing --repo-id}; shift 2 ;;
    --output-dir) OUTPUT_DIR=${2:?missing --output-dir}; shift 2 ;;
    --steps) STEPS=${2:?missing --steps}; shift 2 ;;
    --decay-steps) DECAY_STEPS=${2:?missing --decay-steps}; shift 2 ;;
    --warmup-steps) WARMUP_STEPS=${2:?missing --warmup-steps}; shift 2 ;;
    --save-freq) SAVE_FREQ=${2:?missing --save-freq}; shift 2 ;;
    --log-freq) LOG_FREQ=${2:?missing --log-freq}; shift 2 ;;
    --batch-size) BATCH_SIZE=${2:?missing --batch-size}; shift 2 ;;
    --cap-cu) CAP_CU=${2:?missing --cap-cu}; shift 2 ;;
    --timeout-s) TRAIN_TIMEOUT_S=${2:?missing --timeout-s}; shift 2 ;;
    --r6-adapter-dir) R6_ADAPTER_DIR=${2:?missing --r6-adapter-dir}; shift 2 ;;
    --resume-from) RESUME_FROM=${2:?missing --resume-from}; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; exit 1 ;;
  esac
done

case "$MODE" in
  smoke)
    : "${DATASET_ROOT:=/content/ds_main/dice_base}"
    : "${REPO_ID:=local/elrobot_dice_base_ds_main}"
    : "${OUTPUT_DIR:=/content/train/pi05_smoke_r1}"
    : "${STEPS:=300}"
    : "${DECAY_STEPS:=300}"
    : "${WARMUP_STEPS:=15}"
    : "${SAVE_FREQ:=300}"
    : "${LOG_FREQ:=10}"
    : "${CAP_CU:=1.5}"
    : "${TRAIN_TIMEOUT_S:=2700}"  # [hand] 45 min smoke wall-clock cap inside VM
    ;;
  main)
    : "${DATASET_ROOT:=/content/train_mat_r1/ds_main/dice_base}"
    : "${REPO_ID:=local/elrobot_dice_base_mat_r1}"
    : "${OUTPUT_DIR:=/content/train/pi05_mat_r1}"
    : "${STEPS:=10000}"
    : "${DECAY_STEPS:=10000}"
    : "${WARMUP_STEPS:=500}"
    : "${SAVE_FREQ:=2000}"
    : "${LOG_FREQ:=50}"
    : "${CAP_CU:=15.0}"
    : "${TRAIN_TIMEOUT_S:=32400}"  # [hand] 9.0 h main wall-clock cap inside VM
    ;;
  *) echo "error: --mode must be smoke or main (got $MODE)" >&2; exit 1 ;;
esac

BASE_REPO="lerobot/pi05_base"
BASE_REV="22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
MF_URL="https://github.com/conda-forge/miniforge/releases/download/26.9.4-2/Miniforge3-26.9.4-2-Linux-x86_64.sh"
MF_SHA="bbaf16b3897da24c4be50315934ba74848f617b4495982841d6a0a60e0edbbdf"
M=${PI05_MINIFORGE_DIR:-/root/miniforge3}
HF_CACHE=${HF_HUB_CACHE:-/content/hf_cache}
LEROBOT_OUT_DIR="$OUTPUT_DIR/run"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "DRY-RUN pi05_lora_elrobot.sh"
  echo "  mode=$MODE steps=$STEPS decay=$DECAY_STEPS warmup=$WARMUP_STEPS save_freq=$SAVE_FREQ log_freq=$LOG_FREQ batch=$BATCH_SIZE lora_r=16 lora_alpha=$LORA_ALPHA cap_cu=$CAP_CU timeout_s=$TRAIN_TIMEOUT_S"
  echo "  dataset_root=$DATASET_ROOT repo_id=$REPO_ID output_dir=$OUTPUT_DIR lerobot_output_dir=$LEROBOT_OUT_DIR resume_from=${RESUME_FROM:-none}"
  echo "  base=$BASE_REPO rev=$BASE_REV refs_main=$HF_CACHE/models--lerobot--pi05_base/refs/main"
  echo "  installer=$MF_URL sha256=$MF_SHA lerobot=lerobot[pi,peft,dataset,training]==0.6.1"
  echo "  paired_eval=$([ "$MODE" = "smoke" ] && echo enabled || echo skipped) smoke_inference_bench=$([ "$MODE" = "smoke" ] && echo enabled || echo skipped)"
  exit 0
fi

mkdir -p "$OUTPUT_DIR"
exec > "$OUTPUT_DIR/pi05_setup_and_run.out" 2>&1

# 1. Pinned Miniforge + LeRobot 0.6.1 [pi,peft,dataset,training]
if [ ! -x "$M/bin/mamba" ]; then
  curl -fsSL -o /content/mf.sh "$MF_URL" && \
    echo "$MF_SHA  /content/mf.sh" | sha256sum -c - && \
    bash /content/mf.sh -b -p "$M" || { echo "PI05-DONE rc=97 miniforge"; exit 97; }
fi
if [ ! -x "$M/envs/lerobot/bin/python" ]; then
  "$M/bin/mamba" create -y -q -n lerobot -c conda-forge --override-channels python=3.12 "ffmpeg=7.1" > /dev/null
fi
PY="$M/envs/lerobot/bin/python"
"$PY" -m pip install -q "torch==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install -q "lerobot[pi,peft,dataset,training]==0.6.1"
echo "[pi05] $(date +%T) env ready"

# 2. Record dataset_fingerprint.json before training
"$PY" - "$DATASET_ROOT" "$REPO_ID" "$MODE" "$OUTPUT_DIR/dataset_fingerprint.json" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path

ds_root, repo_id, mode, out_p = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
info_p = ds_root / "meta" / "info.json"
js_p = ds_root / "meta" / "elrobot_joint_state.json"
for p in (info_p, js_p):
    if not p.is_file():
        raise SystemExit(f"missing required dataset meta file: {p}")
fp = {
    "schema": "elrobot_dataset_fingerprint/v1",
    "mode": mode,
    "repo_id": repo_id,
    "dataset_root": str(ds_root),
    "info_json_sha256": hashlib.sha256(info_p.read_bytes()).hexdigest(),
    "joint_state_meta_sha256": hashlib.sha256(js_p.read_bytes()).hexdigest(),
}
out_p.write_text(json.dumps(fp, indent=2) + "\n", encoding="utf-8")
print("[pi05] fingerprint:", json.dumps(fp))
PYEOF
[ $? -eq 0 ] || { echo "PI05-DONE rc=96 fingerprint"; exit 96; }

# 3. Download base model and pin refs/main (Blocker A guard for LeRobot 0.6.1 modeling_pi05.py:758,798,806)
export HF_HUB_CACHE="$HF_CACHE" TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$BASE_REPO', revision='$BASE_REV')" > /dev/null
REFS_DIR="$HF_HUB_CACHE/models--lerobot--pi05_base/refs"
mkdir -p "$REFS_DIR"
printf '%s' "$BASE_REV" > "$REFS_DIR/main"
echo "[pi05] $(date +%T) base downloaded and refs/main pinned to $(cat "$REFS_DIR/main")"

# 4. Train offline while sampling GPU memory at 500 ms
# LeRobot 0.6.1 configs/train.py:259 raises FileExistsError if --output_dir already exists when resume=False.
if [ -e "$LEROBOT_OUT_DIR" ]; then
  echo "[pi05] FAIL: lerobot output_dir already exists: $LEROBOT_OUT_DIR"
  echo "PI05-DONE rc=95 output_dir_exists"
  exit 95
fi
export HF_HUB_OFFLINE=1
MEM_CSV="$OUTPUT_DIR/pi05_mem.csv"
TRAIN_LOG="$OUTPUT_DIR/train_pi05.log"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$MEM_CSV" 2>/dev/null &
MEM_PID=$!
trap 'kill "$MEM_PID" 2>/dev/null || true' EXIT

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")
RESUME_STEP=0
if [ -n "$RESUME_FROM" ]; then
  RESUME_STEP=$("$PY" - "$RESUME_FROM" "$OUTPUT_DIR/dataset_fingerprint.json" <<'PYEOF'
import json, sys
from pathlib import Path

rdir, cur_fp_p = Path(sys.argv[1]), Path(sys.argv[2])
tc_p = rdir / "pretrained_model" / "train_config.json"
st_p = rdir / "training_state" / "training_step.json"
rfp_p = rdir / "dataset_fingerprint.json"
for p in (tc_p, st_p, rfp_p):
    if not p.is_file():
        raise SystemExit(f"missing required resume file: {p}")
cur_fp = json.loads(cur_fp_p.read_text(encoding="utf-8"))
res_fp = json.loads(rfp_p.read_text(encoding="utf-8"))
for k in ("info_json_sha256", "joint_state_meta_sha256"):
    if cur_fp.get(k) != res_fp.get(k):
        raise SystemExit(f"resume fingerprint mismatch on {k}: {res_fp.get(k)} != {cur_fp.get(k)}")
exp_norm = {"VISUAL": "IDENTITY", "STATE": "MIN_MAX", "ACTION": "MEAN_STD"}
tc = json.loads(tc_p.read_text(encoding="utf-8"))
pol_norm = (tc.get("policy") or {}).get("normalization_mapping")
if pol_norm != exp_norm:
    raise SystemExit(f"resume normalization_mapping mismatch in train_config.json: {pol_norm} != {exp_norm}")
cfg_p = rdir / "pretrained_model" / "config.json"
if cfg_p.is_file():
    cfg_norm = json.loads(cfg_p.read_text(encoding="utf-8")).get("normalization_mapping")
    if cfg_norm != exp_norm:
        raise SystemExit(f"resume normalization_mapping mismatch in config.json: {cfg_norm} != {exp_norm}")
step = int(json.loads(st_p.read_text(encoding="utf-8"))["step"])
print(step)
PYEOF
  ) || { echo "PI05-DONE rc=96 resume_check_failed"; exit 96; }
  echo "[pi05] resuming from $RESUME_FROM (step=$RESUME_STEP) -> $LEROBOT_OUT_DIR"
  timeout "$TRAIN_TIMEOUT_S" "$M/envs/lerobot/bin/lerobot-train" \
    --config_path="$RESUME_FROM/pretrained_model/train_config.json" \
    --resume=true \
    --output_dir="$LEROBOT_OUT_DIR" \
    --dataset.repo_id="$REPO_ID" \
    --dataset.root="$DATASET_ROOT" \
    --save_freq="$SAVE_FREQ" > "$TRAIN_LOG" 2>&1
  TRAIN_RC=$?
else
  timeout "$TRAIN_TIMEOUT_S" "$M/envs/lerobot/bin/lerobot-train" \
    --policy.type=pi05 \
    --policy.pretrained_path="$BASE_REPO" \
    --policy.pretrained_revision="$BASE_REV" \
    --policy.dtype=bfloat16 \
    --policy.gradient_checkpointing=true \
    --policy.tokenizer_max_length=80 \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    '--policy.normalization_mapping={"VISUAL": "IDENTITY", "STATE": "MIN_MAX", "ACTION": "MEAN_STD"}' \
    --policy.scheduler_decay_steps="$DECAY_STEPS" \
    --policy.scheduler_warmup_steps="$WARMUP_STEPS" \
    --dataset.repo_id="$REPO_ID" \
    --dataset.root="$DATASET_ROOT" \
    --dataset.image_transforms.enable=true \
    --batch_size="$BATCH_SIZE" \
    --steps="$STEPS" \
    --log_freq="$LOG_FREQ" \
    --save_freq="$SAVE_FREQ" \
    --num_workers=8 \
    --seed=0 \
    --output_dir="$LEROBOT_OUT_DIR" \
    --wandb.enable=false \
    --peft.method_type=LORA \
    --peft.r=16 \
    --peft.lora_alpha="$LORA_ALPHA" > "$TRAIN_LOG" 2>&1
  TRAIN_RC=$?
fi
kill "$MEM_PID" 2>/dev/null || true
wait "$MEM_PID" 2>/dev/null || true

# 5. Check training exit status first, then Blocker A pretrained weight load confirmation
if [ "$TRAIN_RC" -ne 0 ]; then
  echo "[pi05] FAIL: lerobot-train exited rc=$TRAIN_RC; last 20 lines of $TRAIN_LOG:"
  tail -n 20 "$TRAIN_LOG" 2>/dev/null || true
  echo "PI05-DONE rc=$TRAIN_RC train_failed"
  exit "$TRAIN_RC"
fi
if grep -qE "Returning model without loading pretrained weights|Could not load state dict" "$TRAIN_LOG"; then
  echo "[pi05] FAIL(Blocker A): log indicates pretrained weights failed to load"
  echo "PI05-DONE rc=1 unloaded_weights"
  exit 1
fi
if ! grep -q "Loaded state dict from model.safetensors" "$TRAIN_LOG"; then
  echo "[pi05] FAIL(Blocker A): log missing 'Loaded state dict from model.safetensors'"
  echo "PI05-DONE rc=1 missing_load_confirm"
  exit 1
fi

# 6. Copy dataset_fingerprint.json into every saved checkpoint pretrained_model/ and summarize metrics + LoRA params
"$PY" - "$OUTPUT_DIR" "$LEROBOT_OUT_DIR" "$TRAIN_LOG" "$MEM_CSV" "$TRAIN_RC" "$GPU_NAME" "$LORA_ALPHA" "$STEPS" "$SAVE_FREQ" "$CAP_CU" "$LOG_FREQ" "$RESUME_STEP" <<'PYEOF'
import json, math, re, shutil, sys
from pathlib import Path

out_dir, lr_out_dir, log_p, mem_p, train_rc, gpu_name, cfg_alpha, cfg_steps, cfg_save_freq, cfg_cap_cu, log_freq, resume_step = (
    Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]),
    int(sys.argv[5]), sys.argv[6], int(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9]),
    float(sys.argv[10]), int(sys.argv[11]), int(sys.argv[12]),
)
fp_src = out_dir / "dataset_fingerprint.json"
ckpts = sorted(lr_out_dir.glob("checkpoints/*/pretrained_model"))
for ck in ckpts:
    if ck.is_dir():
        shutil.copy2(fp_src, ck / "dataset_fingerprint.json")


def _format_big_number(num: int) -> str:
    """Exact mirror of lerobot.utils.utils.format_big_number(num, precision=0)."""
    val = float(num)
    for suffix in ("", "K", "M", "B", "T", "Q"):
        if abs(val) < 1000.0:
            return f"{val:.0f}{suffix}"
        val /= 1000.0
    return str(val)


text = log_p.read_text(encoding="utf-8", errors="replace")
step_losses = []
mem_gbs = []
nan_count = 0
step_format_mismatches = 0
logged_idx = 0
for line in text.splitlines():
    m_loss = re.search(r"step:([0-9]+(?:\.[0-9]+)?[KMBTQ]?).*?loss:([^\s]+)", line)
    if m_loss:
        logged_idx += 1
        step_tok = m_loss.group(1)
        expected_step = resume_step + logged_idx * log_freq
        if _format_big_number(expected_step) == step_tok:
            step = expected_step
        elif step_tok.isdigit():
            step = int(step_tok)
            if step != expected_step:
                step_format_mismatches += 1
        else:
            step = expected_step
            step_format_mismatches += 1
        raw = m_loss.group(2).rstrip(",")
        try:
            val = float(raw)
        except ValueError:
            val = float("nan")
        if not math.isfinite(val):
            nan_count += 1
        else:
            step_losses.append((step, val))
    m_mem = re.search(r"mem_gb:([0-9.]+)", line)
    if m_mem:
        mem_gbs.append(float(m_mem.group(1)))

m_total = re.search(r"num_total_params[\s:=]+([0-9,]+)", text)
m_learn = re.search(r"num_learnable_params[\s:=]+([0-9,]+)", text)

peak_mib = None
if mem_p.is_file():
    vals = [int(x.strip()) for x in mem_p.read_text().splitlines() if x.strip().isdigit()]
    if vals:
        peak_mib = max(vals)

first_logged_step = step_losses[0][0] if step_losses else None
last_logged_step = step_losses[-1][0] if step_losses else None
first_50 = [v for s, v in step_losses if s <= (resume_step + 50)]
last_cut = (step_losses[-1][0] - 50) if step_losses else 0
last_50 = [v for s, v in step_losses if s >= last_cut]

adapter_targets = None
adapter_alpha = cfg_alpha
if ckpts:
    ac = ckpts[-1] / "adapter_config.json"
    if ac.is_file():
        ac_doc = json.loads(ac.read_text())
        adapter_targets = ac_doc.get("target_modules")
        if ac_doc.get("lora_alpha") is not None:
            adapter_alpha = ac_doc.get("lora_alpha")

summary = {
    "train_rc": train_rc,
    "gpu_name": gpu_name,
    "steps": cfg_steps,
    "save_freq": cfg_save_freq,
    "log_freq": log_freq,
    "cap_cu": cfg_cap_cu,
    "resumed_from_step": resume_step,
    "first_logged_step": first_logged_step,
    "last_logged_step": last_logged_step,
    "step_format_mismatches": step_format_mismatches,
    "n_logged_steps": len(step_losses),
    "nan_count": nan_count,
    "first_50_mean_loss": round(sum(first_50) / len(first_50), 5) if first_50 else None,
    "last_50_mean_loss": round(sum(last_50) / len(last_50), 5) if last_50 else None,
    "peak_vram_mib": peak_mib,
    "max_mem_gb": max(mem_gbs) if mem_gbs else None,
    "num_total_params": int(m_total.group(1).replace(",", "")) if m_total else None,
    "num_learnable_params": int(m_learn.group(1).replace(",", "")) if m_learn else None,
    "lora_alpha": adapter_alpha,
    "lora_target_modules": adapter_targets,
    "normalization_mapping": {"VISUAL": "IDENTITY", "STATE": "MIN_MAX", "ACTION": "MEAN_STD"},
    "checkpoints": [str(c) for c in ckpts],
}
(out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print("[pi05] summary:", json.dumps(summary, indent=2))
if resume_step > 0 and (first_logged_step is None or first_logged_step <= resume_step):
    print(f"[pi05] FAIL: resumed from step={resume_step} but first_logged_step={first_logged_step}")
    sys.exit(93)
PYEOF
SUM_RC=$?
if [ "$SUM_RC" -ne 0 ]; then
  echo "PI05-DONE rc=$SUM_RC resume_step_not_advanced"
  exit "$SUM_RC"
fi

# 7. Smoke-only paired evaluation + 1-chunk L4 inference benchmark in ONE process (single pi05_base load)
if [ "$MODE" = "smoke" ] && [ "$TRAIN_RC" -eq 0 ]; then
  LAST_CKPT="$LEROBOT_OUT_DIR/checkpoints/last/pretrained_model"
  [ -d "$LAST_CKPT" ] || LAST_CKPT=$(ls -d "$LEROBOT_OUT_DIR"/checkpoints/*/pretrained_model 2>/dev/null | sort | tail -n 1)
  PAIRED_EVAL_PY=${PI05_PAIRED_EVAL_PY:-$(cd "$(dirname "$0")" && pwd)/paired_eval_pi05.py}
  if [ -d "${LAST_CKPT:-}" ] && [ -f "$PAIRED_EVAL_PY" ]; then
    R6_ARGS=()
    [ -d "$R6_ADAPTER_DIR" ] && R6_ARGS=(--r6-adapter-dir "$R6_ADAPTER_DIR")
    "$PY" "$PAIRED_EVAL_PY" \
      --ckpt "$LAST_CKPT" \
      --hf-cache "$HF_HUB_CACHE" \
      --base-rev "$BASE_REV" \
      --dataset-root "$DATASET_ROOT" \
      --repo-id "$REPO_ID" \
      --out-json "$OUTPUT_DIR/paired_eval.json" \
      --bench-json "$OUTPUT_DIR/inference_bench.json" \
      "${R6_ARGS[@]}"
    EVAL_RC=$?
    if [ "$EVAL_RC" -ne 0 ]; then
      echo "[pi05] FAIL: paired_eval_pi05.py exited rc=$EVAL_RC"
      echo "PI05-DONE rc=$EVAL_RC paired_eval_failed"
      exit "$EVAL_RC"
    fi
  else
    echo "[pi05] FAIL: smoke paired_eval skipped (LAST_CKPT=${LAST_CKPT:-<none>} PAIRED_EVAL_PY=$PAIRED_EVAL_PY)"
    echo "PI05-DONE rc=94 paired_eval_missing"
    exit 94
  fi
fi

echo "PI05-DONE rc=$TRAIN_RC $(date +%T)"
exit "$TRAIN_RC"
