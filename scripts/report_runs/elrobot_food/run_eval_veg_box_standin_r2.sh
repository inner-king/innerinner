#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# ElRobot dicing policy evaluation on one background, r6 (preserves EVERY guard of run_eval_r5.sh,
# restores hardcoded EVAL_SHA without env override, and requires >=24 GiB available RAM for local
# CPU PEFT servers; leaves r2/r3/r4/r5 untouched).
#
# Usage:
#   run_eval_veg_box_standin_r1.sh WORKTREE BACKGROUND CKPT DATASET_ROOT E_JSON KNIFE [OPTIONS]
# Options:
#   --dry-run | --check-ceiling | --check-ckpt
#   --wrist-render-16-9-resize   (12-10: the demonstrations' wrist camera: 448x252 render, PIL BILINEAR to 224x224; the top camera stays 304x224)
#   --wrist-mount-json FILE / --wrist-focal-mm MM / --top-camera FILE   (as the demonstrations)
#   --knife-material NAME        (e.g. realistic_stainless)
#   --robot-material NAME        (e.g. white_painted)
#   --n-action-steps N           (default: 20 for PEFT checkpoints, omitted for ACT)
#   --task TEXT                  (default: DICE_TASK for PEFT checkpoints, omitted for ACT)
#   --device DEV                 (default: cuda for PEFT, cpu for ACT)
#   --hf-hub-cache DIR           (default: ${LOGS}/tofu_policy/hf_cache)
#   --base-model-path DIR        (optional local base model snapshot dir for offline PEFT)
#   --remote-port PORT           (use already-running policy server on localhost:PORT, e.g. SSH tunnel)
#   --server-cpus LIST           (CPU affinity for --device cpu server; default: 12-13 for ACT repro)
#   --server-threads N           (OMP/MKL/OPENBLAS threads for --device cpu server; default: 2 for ACT repro)
#   --ready-timeout-s N          (seconds to wait for policy_server ready; default: 120)
#   --posthoc-cpus LIST          (CPU affinity for safety_posthoc.py; default: 22-23 E-cores, avoids P-cores)
# VEG box stand-in r1 (teammate, 12-10, teammate 14:3x): run_eval_r12.sh for the cucumber-material 30 x 60 x 15 mm BOX STAND-IN pilot on kitchen_mesh only:
#   the veg base + yaw (v9e_veg_*_20261210_125400), --material cucumber, --dice 2 0, --food-height 0.015, --food-footprint-mm 30 60 by default, E from the
#   veg_episode_s_box_standin/v1 file (veg_episode_s_box_standin_r1.py) in place of e.json, the policy server python from VEG_LPY (${SERVER}: r3_lerobot),
#   the memory check from /proc/meminfo (a Korean `free` prints no "Mem:" line), output under veg_pilot_r1/evals_box_standin. Everything else is r12.
set -u

[ $# -ge 6 ] || { echo "usage: $0 WORKTREE BACKGROUND CKPT DATASET_ROOT E_JSON KNIFE [OPTIONS]" >&2; exit 1; }
WT=$1; BG=$2; CKPT=$3; DS=$4; EJ=$5; KNIFE=$6
shift 6

DRY=""
KNIFE_MAT=""
ROBOT_MAT=""
N_ACTION_STEPS=""
TASK_STR=""
SERVER_DEVICE=""
HF_CACHE=${RUN_EVAL_HF_CACHE:-${LOGS}/tofu_policy/hf_cache}
BASE_MODEL_PATH=""
REMOTE_PORT=""
DICE_K1="2"
DICE_K2="0"
FOOD_HEIGHT="0.015"
FOOD_FP_L="30"
FOOD_FP_W="60"
WRIST_MOUNT_JSON=""
WRIST_FOCAL_MM=""
WRIST_R16=0
TOP_CAM_OVERRIDE=""
SERVER_CPUS="12-13"
SERVER_THREADS="2"
READY_TIMEOUT_S="120"
POSTHOC_CPUS="22-23"  # E-cores on i9-12900K so safety_posthoc never collides with P-cores (0,2,...,14)

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run|--check-ceiling|--check-ckpt) DRY="$1"; shift ;;
    --knife-material) KNIFE_MAT=${2:?missing --knife-material}; shift 2 ;;
    --robot-material) ROBOT_MAT=${2:?missing --robot-material}; shift 2 ;;
    --n-action-steps) N_ACTION_STEPS=${2:?missing --n-action-steps}; shift 2 ;;
    --task) TASK_STR=${2:?missing --task}; shift 2 ;;
    --device) SERVER_DEVICE=${2:?missing --device}; shift 2 ;;
    --hf-hub-cache) HF_CACHE=${2:?missing --hf-hub-cache}; shift 2 ;;
    --base-model-path) BASE_MODEL_PATH=${2:?missing --base-model-path}; shift 2 ;;
    --remote-port) REMOTE_PORT=${2:?missing --remote-port}; shift 2 ;;
    --dice) DICE_K1=${2:?missing --dice K1}; DICE_K2=${3:?missing --dice K2}; shift 3 ;;
    --food-height) FOOD_HEIGHT=${2:?missing --food-height}; shift 2 ;;
    --food-footprint-mm) FOOD_FP_L=${2:?missing --food-footprint-mm L}; FOOD_FP_W=${3:?missing --food-footprint-mm W}; shift 3 ;;
    --wrist-mount-json) WRIST_MOUNT_JSON=${2:?missing --wrist-mount-json}; shift 2 ;;
    --wrist-focal-mm) WRIST_FOCAL_MM=${2:?missing --wrist-focal-mm}; shift 2 ;;
    --wrist-render-16-9-resize) WRIST_R16=1; shift ;;
    --top-camera) TOP_CAM_OVERRIDE=${2:?missing --top-camera}; shift 2 ;;
    --server-cpus) SERVER_CPUS=${2:?missing --server-cpus}; shift 2 ;;
    --server-threads) SERVER_THREADS=${2:?missing --server-threads}; shift 2 ;;
    --ready-timeout-s) READY_TIMEOUT_S=${2:?missing --ready-timeout-s}; shift 2 ;;
    --posthoc-cpus) POSTHOC_CPUS=${2:?missing --posthoc-cpus}; shift 2 ;;
    *) echo "error: unknown option: $1" >&2; exit 1 ;;
  esac
done

[[ "$SERVER_CPUS" =~ ^[0-9,-]+$ ]] || { echo "error: invalid --server-cpus: $SERVER_CPUS" >&2; exit 1; }
[[ "$POSTHOC_CPUS" =~ ^[0-9,-]+$ ]] || { echo "error: invalid --posthoc-cpus: $POSTHOC_CPUS" >&2; exit 1; }
[[ "$SERVER_THREADS" =~ ^[1-9][0-9]*$ ]] || { echo "error: --server-threads must be positive int (got $SERVER_THREADS)" >&2; exit 1; }
[[ "$READY_TIMEOUT_S" =~ ^[1-9][0-9]*$ ]] || { echo "error: --ready-timeout-s must be positive int (got $READY_TIMEOUT_S)" >&2; exit 1; }

CEIL_DIR=${RUN_EVAL_CEIL_DIR:-${LOGS}/one_arm_elrobot/dice_runner/policy_runs}
EVAL_SHA="9bcf90f3eeca081b3598c704a51020029b23ec1b"  # hardcoded pinned: the commit the realwrist demonstrations were run from (runner + eval tools, one commit)
[ -n "$KNIFE" ] && [ "$KNIFE" != "--dry-run" ] && [ "$KNIFE" != "--check-ceiling" ] || { echo "KNIFE is required" >&2; exit 1; }
DICE_TASK="dice the tofu on the board into a grid of cubes"
N=20
CHUNK=10
MAXMIN=150
PER_CHUNK_MIN=75
R=${LOGS}/tofu_policy
P=${LOGS}/one_arm_elrobot/placement
PL=${LOGS}/onearm_dice_policy/bg_placement_v9e
O=${LOGS}/onearm_dice_policy/veg_pilot_r1/evals_box_standin
BASE=$P/v9e_veg_base_20261210_125400.json
RULE=${LOGS}/one_arm_elrobot/dice_runner/runs/v9c/PEDESTAL_CRITERIA_v9e_ko.md
YAW=$P/v9e_veg_tofu_nominal_yaw_20261210_125400.json
YAW_RULE=$P/RULE_v9b_addendum3_ko.md
CAM=${TOP_CAM_OVERRIDE:-$P/topdown_camera_20261128_214129.json}
SCENE=${LOGS}/onearm_dice_policy/scenes/lidar_kitchen_full_lidar_boardfit
VBROOT=${LOGS}/background_video/bgswap/renders/default_root
LOCK=${LOGS}/GPU_LOCK
PY=${CONDA}/envs/simfoundry/bin/python
LPY=${VEG_LPY:-$R/envs/lerobot/bin/python}

PLACE=; PLACE_SHA=; CEIL_TAG=
# FOOD UNSEEN BACKGROUNDS r2 (teammate, 12-11; FOOD_UNSEEN_BG_r1_ko.md 3a4a41c6): r1 on mailbox (B, 2900-2919) and droid2_270 (D', 4900-4919) as well. The placement
#   is the box stand-in's own (food_bg_placements_r1.json row veg_box_standin, md5 pinned: rule v1.4, the tofu files' writer, from the veg base; the runner checks
#   the base's sha256), and the ceiling is the box stand-in's own replay on that background (ceiling_veg_box_standin_r2.sh, ceilings_box_standin/), never the
#   tofu ceilingB / ceilingDp. kitchen_mesh is r1 exactly (no ceiling check here, as before).
PLACE_TABLE=${LOGS}/onearm_dice_policy/food_matrix_r1/food_bg_placements_r1.json
PLACE_TABLE_MD5=804b4dbff87ef5fb6346b81c9d696226
CEIL_DIR_BOX=${LOGS}/onearm_dice_policy/veg_pilot_r1/ceilings_box_standin
box_place() {
  [ "$(md5sum "$PLACE_TABLE" | cut -c1-32)" = "$PLACE_TABLE_MD5" ] || { echo "refused: $PLACE_TABLE md5 != pinned $PLACE_TABLE_MD5" >&2; return 1; }
  "$PY" -I -c "import json,sys; e=json.load(open(sys.argv[1]))['rows']['veg_box_standin'][sys.argv[2]]; print(e['path'], e['sha256'])" "$PLACE_TABLE" "$BG" \
    || { echo "refused: no $BG placement for veg_box_standin" >&2; return 1; }
}
case "$BG" in kitchen_mesh|mailbox|droid2_270) ;; *) echo "refused: the box stand-in is evaluated on kitchen_mesh, mailbox or droid2_270 (got $BG)" >&2; exit 1 ;; esac
case "$BG" in
  kitchen_mesh) B=0; EXTRA=() ;;
  kitchen_p1) B=1; EXTRA=(--visual-background-root "$VBROOT") ;;
  mailbox)
    B=2; CEIL_TAG=box
    read -r PLACE PLACE_SHA < <(box_place) || exit 5
    EXTRA=(--background-placement "$PLACE")
    ;;
  droid1_norobot)
    B=3; CEIL_TAG=ceilingC
    PLACE=${RUN_EVAL_PLACE_OVERRIDE:-$PL/bg_placement_C_droid1_norobot_v9e.json}
    PLACE_SHA=e5db361bc49f9c478f1bdff8d66650d90c7d1434911d67bde00be8cee4ee0f38
    EXTRA=(--background-placement "$PLACE")
    ;;
  droid2_270)
    B=4; CEIL_TAG=box
    read -r PLACE PLACE_SHA < <(box_place) || exit 5
    EXTRA=(--background-placement "$PLACE")
    ;;
  *) echo "unknown background $BG (kitchen_mesh, kitchen_p1, mailbox, droid1_norobot, droid2_270)" >&2; exit 1 ;;
esac

if [ -n "$PLACE" ]; then
  [ -f "$PLACE" ] || { echo "$BG: missing placement file $PLACE" >&2; exit 5; }
  GOT_PLACE_SHA=$(sha256sum "$PLACE" | cut -c1-64)
  [ "$GOT_PLACE_SHA" = "$PLACE_SHA" ] || { echo "$BG: placement sha256 $GOT_PLACE_SHA != pinned $PLACE_SHA ($PLACE)" >&2; exit 5; }
fi

ceiling_ok() {  # exact run_eval_r2.sh guard: eval-only backgrounds require 1 passing ceiling verdict of e.json common.commit
  [ -n "$CEIL_TAG" ] || return 0
  [ -n "${E_COMMIT:-}" ] && [ "$E_COMMIT" != None ] || { echo "$BG: the e.json has no common.commit to name the ceiling by" >&2; return 10; }
  local c=${E_COMMIT:0:7} fs first_line
  if [ "$CEIL_TAG" = box ]; then  # r2: the box stand-in's own ceiling of this background
    mapfile -t fs < <(ls "$CEIL_DIR_BOX"/"ceiling_veg_box_standin_${c}_${BG}_seed"*.verdict.txt 2>/dev/null)
  else
    mapfile -t fs < <(ls "$CEIL_DIR"/"${CEIL_TAG}_${c}_${BG}_seed"*.verdict.txt 2>/dev/null)
  fi
  [ "${#fs[@]}" -ge 1 ] || { echo "$BG: no ceiling verdict of commit $c ($CEIL_DIR/${CEIL_TAG}_${c}_${BG}_seed*.verdict.txt)" >&2; return 10; }
  [ "${#fs[@]}" -eq 1 ] || { echo "$BG: ${#fs[@]} ceiling verdicts of commit $c (${fs[*]}): expected 1" >&2; return 10; }
  first_line=$(head -n 1 "${fs[0]}" 2>/dev/null)
  case "$first_line" in
    PASS*) return 0 ;;
    *) echo "$BG: the ceiling did not pass (${fs[0]}): $first_line" >&2; return 10 ;;
  esac
}

# Checkpoint file check: ACT (model.safetensors) OR LoRA/PEFT (adapter_model.safetensors + adapter_config.json)
IS_PEFT=0
WEIGHT_FILE=""
if [ -f "$CKPT/model.safetensors" ]; then
  WEIGHT_FILE="$CKPT/model.safetensors"
elif [ -f "$CKPT/adapter_model.safetensors" ] && [ -f "$CKPT/adapter_config.json" ]; then
  IS_PEFT=1
  WEIGHT_FILE="$CKPT/adapter_model.safetensors"
else
  echo "refused: $CKPT must contain model.safetensors OR (adapter_model.safetensors + adapter_config.json)" >&2
  exit 1
fi
[ -f "$CKPT/config.json" ] && [ -f "$CKPT/train_config.json" ] || { echo "refused: $CKPT missing config.json or train_config.json" >&2; exit 1; }
POLICY_TYPE=$("$PY" -I -c "import json,sys; print(json.load(open(sys.argv[1])).get('type', 'unknown'))" "$CKPT/config.json" 2>/dev/null || echo "unknown")

if [ "$IS_PEFT" -eq 1 ]; then
  : "${N_ACTION_STEPS:=20}"
  : "${TASK_STR:=$DICE_TASK}"
  : "${SERVER_DEVICE:=cuda}"
else
  : "${SERVER_DEVICE:=cpu}"
fi

META=$DS/dice_base/meta/elrobot_joint_state.json
INFO_JSON=$DS/dice_base/meta/info.json
[ -f "$META" ] && [ -f "$INFO_JSON" ] || { echo "refused: missing $META or $INFO_JSON" >&2; exit 1; }
[ -f "$DS/dice_base/meta/smoke.json" ] && { echo "refused: $DS is a smoke dataset: not the evaluation's" >&2; exit 1; }
[ -f "$DS/dice_base/meta/holdout.json" ] && { echo "refused: $DS is a holdout dataset: not the one a checkpoint is trained on" >&2; exit 1; }

CK_STEP_DIR=$(realpath -- "$CKPT/..")
LAST_DIR=$(realpath -- "$CK_STEP_DIR/../last" 2>/dev/null || true)
read -r TC_ROOT TC_STEPS < <("$PY" -I -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['dataset']['root'], d['steps'])" "$CKPT/train_config.json" 2>/dev/null)
[ -n "${TC_STEPS:-}" ] || { echo "refused: $CKPT/train_config.json has no dataset.root / steps" >&2; exit 1; }
[ "$(basename -- "$CK_STEP_DIR")" = "$(printf %06d "$TC_STEPS" 2>/dev/null)" ] || { echo "refused: $CKPT is step $(basename -- "$CK_STEP_DIR"), not last step $TC_STEPS" >&2; exit 1; }
[ "$CK_STEP_DIR" = "$LAST_DIR" ] || { echo "refused: $CKPT is not checkpoints/last ($LAST_DIR)" >&2; exit 1; }

# Dataset identity check: exact path match OR /content/... Colab fingerprint sha256 match
DATASET_MATCH_MODE="path"
if [ "$(realpath -m -- "$TC_ROOT")" != "$(realpath -m -- "$DS/dice_base")" ]; then
  FP_FILE=""
  for cand in "$CKPT/dataset_fingerprint.json" "$CK_STEP_DIR/../../dataset_fingerprint.json"; do
    [ -f "$cand" ] && { FP_FILE="$cand"; break; }
  done
  if [ -z "$FP_FILE" ]; then
    echo "refused: checkpoint trained on $TC_ROOT != $DS/dice_base and no dataset_fingerprint.json found" >&2
    exit 1
  fi
  "$PY" -I - "$FP_FILE" "$INFO_JSON" "$META" <<'PYEOF' || exit 1
import hashlib, json, sys
from pathlib import Path

fp = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
info_sha = hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
meta_sha = hashlib.sha256(Path(sys.argv[3]).read_bytes()).hexdigest()
if fp.get("info_json_sha256") != info_sha:
    sys.exit(f"refused: dataset_fingerprint info.json sha256 mismatch ({fp.get('info_json_sha256')} != {info_sha})")
if fp.get("joint_state_meta_sha256") != meta_sha:
    sys.exit(f"refused: dataset_fingerprint elrobot_joint_state.json sha256 mismatch ({fp.get('joint_state_meta_sha256')} != {meta_sha})")
PYEOF
  DATASET_MATCH_MODE="fingerprint:$FP_FILE"
fi

read -r E_S E_KNIFE E_SCHEMA E_BASE E_COMMIT < <("$PY" -I -c "import json,sys; d=json.load(open(sys.argv[1])); c=d.get('common') or {}; print(d.get('E_s'), c.get('knife'), d.get('schema'), c.get('base_sha256'), c.get('commit'))" "$EJ" 2>/dev/null)
[ "${E_SCHEMA:-}" = veg_episode_s_box_standin/v1 ] || { echo "refused: $EJ is not veg_episode_s_box_standin/v1" >&2; exit 1; }
[ "$E_KNIFE" = "$KNIFE" ] || { echo "refused: e.json knife $E_KNIFE != $KNIFE" >&2; exit 1; }

META_SHA=$(sha256sum "$META" | cut -c1-64)
TC_SHA=$(sha256sum "$CKPT/train_config.json" | cut -c1-64)
E_SHA=$(sha256sum "$EJ" | cut -c1-64)
CK_MD5=$(md5sum "$WEIGHT_FILE" | cut -c1-32)
SHA=$(git -C "$WT" rev-parse HEAD)
S7=${SHA:0:7}
FIRST=$((1000 * B + 900))
MAT_TAG=""
[ -n "$KNIFE_MAT" ] && MAT_TAG="${MAT_TAG}_${KNIFE_MAT}"
[ -n "$ROBOT_MAT" ] && MAT_TAG="${MAT_TAG}_${ROBOT_MAT}"
D=$O/eval_${S7}_${BG}_${KNIFE}${MAT_TAG}_${CK_MD5:0:8}

chunk_files() {
  local s; for ((s = $1; s < $1 + $2; s++)); do printf 'ep_%05d.json\n' "$s"; done
}

runner_args() {
  local extra_mat=()
  extra_mat+=(--material cucumber)  # the stand-in's material (the demonstrations')
  [ -n "$KNIFE_MAT" ] && extra_mat+=(--knife-material "$KNIFE_MAT")
  [ -n "$ROBOT_MAT" ] && extra_mat+=(--robot-material "$ROBOT_MAT")
  [ -n "$FOOD_FP_L" ] && extra_mat+=(--food-footprint-mm "$FOOD_FP_L" "$FOOD_FP_W")
  [ -n "$WRIST_MOUNT_JSON" ] && extra_mat+=(--wrist-mount-json "$WRIST_MOUNT_JSON")
  [ -n "$WRIST_FOCAL_MM" ] && extra_mat+=(--wrist-focal-mm "$WRIST_FOCAL_MM")
  [ "$WRIST_R16" = 1 ] && extra_mat+=(--wrist-render-16-9-resize)
  echo --mode policy --dice-eval --action-mode joint --joint-state-meta "$META" --episode-s "$E_S" --policy-port "$3" --seeds "$1" "$2" \
    --dx 4.0e-3 --robot-standoff 0.6 --robot-side stage14 --food-on-board --level-board --food-height "$FOOD_HEIGHT" --fit-support tray \
    --clear --approach-ang-speed 0.4 --dice "$DICE_K1" "$DICE_K2" --dice-descend 0.04 --knife "$KNIFE" "${extra_mat[@]}" --floor-plane-visible 0 --skybox og \
    --scene "$SCENE" --photo "$R/scenes/kitchen_full_f20293.png" --background "$BG" "${EXTRA[@]}" \
    --robot elrobot --robot-base-json "$BASE" --robot-base-rule "$RULE" --tofu-yaw-file "$YAW" --tofu-yaw-rule "$YAW_RULE" \
    --top-camera "$CAM" --top-size 304 224 --cameras top,wrist
}

server_args() {
  local sa=(--ckpt "$CKPT" --port "$1" --device "$SERVER_DEVICE")
  [ -n "$N_ACTION_STEPS" ] && sa+=(--n-action-steps "$N_ACTION_STEPS")
  [ -n "$TASK_STR" ] && sa+=(--task "$TASK_STR")
  [ -n "$BASE_MODEL_PATH" ] && sa+=(--base-model-path "$BASE_MODEL_PATH")
  printf '%q ' "${sa[@]}"
}

if [ "$DRY" = "--check-ceiling" ]; then ceiling_ok; exit $?; fi
if [ "$DRY" = "--check-ckpt" ] || [ "$DRY" = "--dry-run" ]; then
  echo "CHECK_OK policy_type=$POLICY_TYPE is_peft=$IS_PEFT weight_file=$WEIGHT_FILE ck_md5=$CK_MD5 dataset_match=$DATASET_MATCH_MODE out=$D"
  echo "SERVER_ARGS: $(server_args "${REMOTE_PORT:-PORT}") HF_HUB_CACHE=$HF_CACHE"
  echo "SERVER_CPU_CFG: cpus=$SERVER_CPUS threads=$SERVER_THREADS ready_timeout_s=$READY_TIMEOUT_S posthoc_cpus=$POSTHOC_CPUS"
  echo "RUNNER_ARGS_SAMPLE: $(runner_args "$FIRST" "$CHUNK" "${REMOTE_PORT:-PORT}")"
  exit 0
fi

ceiling_ok || exit 10
[ -n "$(git -C "$WT" status --porcelain)" ] && { echo "refused: worktree $WT is not clean" >&2; exit 4; }
[ -n "$EVAL_SHA" ] && [ "$SHA" = "$EVAL_SHA" ] || { echo "refused: worktree HEAD $SHA != pinned EVAL_SHA [${EVAL_SHA:-unset}]" >&2; exit 4; }
[ "$(sha256sum "$BASE" | cut -c1-64)" = "$E_BASE" ] || { echo "refused: $BASE sha256 != e.json $E_BASE" >&2; exit 5; }
[ -e "$D" ] && { echo "refused: $D exists: an evaluation is run once" >&2; exit 3; }
if [ -n "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ]; then
  echo "a GPU job is running" >&2; exit 2
fi
AVAIL_MB=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
MIN_AVAIL_MB=12288
if [ "$IS_PEFT" -eq 1 ] && [ "$SERVER_DEVICE" = "cpu" ] && [ -z "$REMOTE_PORT" ]; then
  MIN_AVAIL_MB=24576  # local CPU PEFT server load HWM ~24.5 GiB
fi
[ "$AVAIL_MB" -lt "$MIN_AVAIL_MB" ] && { echo "available memory ${AVAIL_MB} MB < $((MIN_AVAIL_MB / 1024)) GB: not started" >&2; exit 7; }

mkdir -p "$D"
LOCKLINE="teammate | ElRobot eval_r11 $BG ($KNIFE${MAT_TAG}, ckpt ${CK_MD5:0:8}) $N개 $S7 | start $(date +%H:%M) | max $MAXMIN min"
if ! ( set -o noclobber; echo "$LOCKLINE" > "$LOCK" ) 2>/dev/null; then
  echo "GPU_LOCK held: $(cat "$LOCK")" >&2; exit 2
fi
SERVER=; SAFETY_PIDS=()
trap '[ "$(cat "$LOCK" 2>/dev/null)" = "$LOCKLINE" ] && rm -f "$LOCK"; [ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null' EXIT

SUMMARY=$D/eval.log
echo "commit $SHA bg $BG b $B knife $KNIFE knife_mat=${KNIFE_MAT:-none} robot_mat=${ROBOT_MAT:-none} policy_type=$POLICY_TYPE is_peft=$IS_PEFT ckpt $CKPT md5 $CK_MD5 dataset_match=$DATASET_MATCH_MODE script_pid $$ start $(date +%F_%T)" >> "$SUMMARY"
echo "lock: $(cat "$LOCK")" >> "$SUMMARY"

if [ -n "$REMOTE_PORT" ]; then
  PORT="$REMOTE_PORT"
  echo "using remote policy server port $PORT" >> "$SUMMARY"
else
  PORT=$("$PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  SRV_CMD=("$LPY" "$WT/scripts/cutting/policy/policy_server.py" --ckpt "$CKPT" --port "$PORT" --device "$SERVER_DEVICE")
  [ -n "$N_ACTION_STEPS" ] && SRV_CMD+=(--n-action-steps "$N_ACTION_STEPS")
  [ -n "$TASK_STR" ] && SRV_CMD+=(--task "$TASK_STR")
  [ -n "$BASE_MODEL_PATH" ] && SRV_CMD+=(--base-model-path "$BASE_MODEL_PATH")
  if [ "$SERVER_DEVICE" = "cpu" ]; then
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS="$SERVER_THREADS" MKL_NUM_THREADS="$SERVER_THREADS" OPENBLAS_NUM_THREADS="$SERVER_THREADS" \
      HF_HUB_OFFLINE=1 HF_HUB_CACHE="$HF_CACHE" \
      taskset -c "$SERVER_CPUS" "${SRV_CMD[@]}" > "$D/server.log" 2>&1 &
  else
    HF_HUB_OFFLINE=1 HF_HUB_CACHE="$HF_CACHE" "${SRV_CMD[@]}" > "$D/server.log" 2>&1 &
  fi
  SERVER=$!
  echo "server_pid $SERVER port $PORT device $SERVER_DEVICE cpus $SERVER_CPUS threads $SERVER_THREADS ready_timeout_s $READY_TIMEOUT_S" >> "$SUMMARY"
  for _ in $(seq $((READY_TIMEOUT_S * 2))); do grep -q '^ready' "$D/server.log" && break; kill -0 "$SERVER" 2>/dev/null || break; sleep 0.5; done
  grep -q '^ready' "$D/server.log" || { echo "the server did not become ready within ${READY_TIMEOUT_S}s" >> "$SUMMARY"; exit 8; }
fi

cd "$WT" || exit 1
for ((start = FIRST; start < FIRST + N; start += CHUNK)); do
  n=$CHUNK; [ $((start + n)) -gt $((FIRST + N)) ] && n=$((FIRST + N - start))
  C=$D/chunk_$(printf %05d "$start")
  mkdir -p "$C"
  "$PY" -I -c "import json,sys
from pathlib import Path
ad_p = Path(sys.argv[3]) / 'adapter_config.json'
ad = json.loads(ad_p.read_text()) if ad_p.is_file() else None
json.dump({
  'schema': 'elrobot_eval_run/v1', 'background': sys.argv[1], 'background_index': int(sys.argv[2]),
  'checkpoint': sys.argv[3], 'checkpoint_md5': sys.argv[4],
  'policy_type': sys.argv[18], 'is_peft': sys.argv[19] == '1', 'adapter': ad,
  'e_file': {'path': sys.argv[5], 'sha256': sys.argv[6], 'E_s': float(sys.argv[7])},
  'seeds': [int(sys.argv[8]), int(sys.argv[9])], 'commit': sys.argv[10], 'knife': sys.argv[11],
  'knife_material': sys.argv[20] or None, 'robot_material': sys.argv[21] or None,
  'n_action_steps': int(sys.argv[22]) if sys.argv[22] else None, 'task': sys.argv[23] or None,
  'checkpoint_step': int(sys.argv[13]), 'train_config_sha256': sys.argv[14], 'dataset': sys.argv[15],
  'joint_state_meta': {'path': sys.argv[16], 'sha256': sys.argv[17]},
  'dataset_match_mode': sys.argv[24]
}, open(sys.argv[12], 'w'), indent=1)" \
    "$BG" "$B" "$CKPT" "$CK_MD5" "$EJ" "$E_SHA" "$E_S" "$start" "$n" "$SHA" "$KNIFE" "$C/eval_run.json" \
    "$TC_STEPS" "$TC_SHA" "$DS/dice_base" "$META" "$META_SHA" "$POLICY_TYPE" "$IS_PEFT" "$KNIFE_MAT" "$ROBOT_MAT" \
    "$N_ACTION_STEPS" "$TASK_STR" "$DATASET_MATCH_MODE"
  echo "chunk $start count $n start $(date +%F_%T)" >> "$SUMMARY"
  CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=${HOME}/work/compat_libs/lib OMNIGIBSON_DATA_PATH=$R/datasets_lidar OMNIGIBSON_HEADLESS=1 \
  OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH="$WT" timeout "$((PER_CHUNK_MIN * 60))" \
    systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 \
    "$PY" scripts/cutting/tofu_policy_episodes.py $(runner_args "$start" "$n" "$PORT") --out "$C" >> "$C.log" 2>&1 &
  CHILD=$!
  echo "chunk $start child_pid $CHILD" >> "$SUMMARY"
  wait "$CHILD"; RC=$?
  echo "chunk $start exit $RC end $(date +%F_%T)" >> "$SUMMARY"
  missing=0
  while read -r ep; do [ -e "$C/$ep" ] || { echo "chunk $start: no record $ep" >> "$SUMMARY"; missing=1; }; done < <(chunk_files "$start" "$n")
  [ "$RC" -ne 0 ] || [ "$missing" -ne 0 ] && { echo "chunk $start did not close every seed (exit $RC): stopped" >> "$SUMMARY"; exit 9; }
  env -u GIT_DIR CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    taskset -c "$POSTHOC_CPUS" nice -n 19 "$PY" scripts/cutting/safety_posthoc.py "$C" >> "$C.safety.log" 2>&1 &
  SAFETY_PIDS+=("$!"); echo "chunk $start safety_pid $!" >> "$SUMMARY"
done

[ -n "$SERVER" ] && { kill "$SERVER" 2>/dev/null; SERVER=; }
[ "$(cat "$LOCK" 2>/dev/null)" = "$LOCKLINE" ] && rm -f "$LOCK"
SAFETY_FAIL=0
for p in "${SAFETY_PIDS[@]}"; do
  wait "$p"; SRC=$?
  echo "safety pid $p exit $SRC" >> "$SUMMARY"
  [ "$SRC" -ne 0 ] && SAFETY_FAIL=$((SAFETY_FAIL + 1))
done
[ "$SAFETY_FAIL" -eq 0 ] || exit 10
echo "end: $N episodes of $BG $(date +%F_%T)" >> "$SUMMARY"
