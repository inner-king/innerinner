#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# ElRobot dicing policy evaluation on one background, r2 (EVAL_RULE r14: adds D' droid2_270 b=4 seeds 4900..4919,
# pins placement file sha256, and enforces ceiling_ok uniformly across all evaluation-only backgrounds).
# Leaves run_eval.sh (359ad18058e5215a6e859048f0208f69) untouched.
# usage: run_eval_r2.sh WORKTREE BACKGROUND CKPT DATASET_ROOT E_JSON KNIFE [--dry-run | --check-ceiling]
#   Evaluation-only backgrounds require exactly one passing ceiling verdict of e.json's common.commit (first 7 chars):
#     mailbox        -> $CEIL_DIR/ceilingB_<commit7>_mailbox_seed*.verdict.txt
#     droid2_270     -> $CEIL_DIR/ceilingDp_<commit7>_droid2_270_seed*.verdict.txt
#     droid1_norobot -> $CEIL_DIR/ceilingC_<commit7>_droid1_norobot_seed*.verdict.txt
#   Missing, >=2, another commit, empty, FAIL, or missing common.commit -> exit 10.
set -u
WT=$1; BG=$2; CKPT=$3; DS=$4; EJ=$5; KNIFE=${6:-}; DRY=${7:-}
CEIL_DIR=${RUN_EVAL_CEIL_DIR:-${LOGS}/one_arm_elrobot/dice_runner/policy_runs}  # test override only

EVAL_SHA="ab2b39b5a0da3c05fea4fa8e89f6efa92c641552"  # teammate/dprime-eval (full pytest: failset <= baseline 10, 0 new failures)
[ -n "$KNIFE" ] && [ "$KNIFE" != "--dry-run" ] && [ "$KNIFE" != "--check-ceiling" ] || { echo "KNIFE is required (no default): e.g. v5b_visual"; exit 1; }
N=20              # [hand] EVAL_RULE r14 section 4: episodes per background
CHUNK=10
MAXMIN=150
PER_CHUNK_MIN=75
R=${LOGS}/tofu_policy
P=${LOGS}/one_arm_elrobot/placement
PL=${LOGS}/onearm_dice_policy/bg_placement_v9e
O=${LOGS}/one_arm_elrobot/dice_runner/evals
BASE=$P/v9e_robot_base_20261202_142143.json
RULE=${LOGS}/one_arm_elrobot/dice_runner/runs/v9c/PEDESTAL_CRITERIA_v9e_ko.md
YAW=$P/v9e_tofu_nominal_yaw_20261202_142143.json
YAW_RULE=$P/RULE_v9b_addendum3_ko.md
CAM=$P/topdown_camera_20261128_214129.json
SCENE=${LOGS}/onearm_dice_policy/scenes/lidar_kitchen_full_lidar_boardfit
VBROOT=${LOGS}/background_video/bgswap/renders/default_root
LOCK=${LOGS}/GPU_LOCK
PY=${CONDA}/envs/simfoundry/bin/python
LPY=$R/envs/lerobot/bin/python

PLACE=; PLACE_SHA=; CEIL_TAG=
case "$BG" in
  kitchen_mesh)
    B=0; EXTRA=()
    ;;
  kitchen_p1)
    B=1; EXTRA=(--visual-background-root "$VBROOT")
    ;;
  mailbox)
    B=2; CEIL_TAG=ceilingB
    PLACE=${RUN_EVAL_PLACE_OVERRIDE:-$PL/bg_placement_B_mailbox_v9e.json}
    PLACE_SHA=44b98a4885d827e66f93ceff69813b75dc71b9ffceab3afd6099a04a488d5c8f
    EXTRA=(--background-placement "$PLACE")
    ;;
  droid1_norobot)
    B=3; CEIL_TAG=ceilingC
    PLACE=${RUN_EVAL_PLACE_OVERRIDE:-$PL/bg_placement_C_droid1_norobot_v9e.json}
    PLACE_SHA=e5db361bc49f9c478f1bdff8d66650d90c7d1434911d67bde00be8cee4ee0f38
    EXTRA=(--background-placement "$PLACE")
    ;;
  droid2_270)
    B=4; CEIL_TAG=ceilingDp
    PLACE=${RUN_EVAL_PLACE_OVERRIDE:-$PL/bg_placement_Dp_droid2_270_v9e.json}
    PLACE_SHA=fbb447bdd331a2a331be3a48958cbff43e29f500f154f7791ca04988643e1d8b
    EXTRA=(--background-placement "$PLACE")
    ;;
  *)
    echo "unknown background $BG (kitchen_mesh, kitchen_p1, mailbox, droid1_norobot, droid2_270)"
    exit 1
    ;;
esac

if [ -n "$PLACE" ]; then
  [ -f "$PLACE" ] || { echo "$BG: missing placement file $PLACE"; exit 5; }
  GOT_PLACE_SHA=$(sha256sum "$PLACE" | cut -c1-64)
  [ "$GOT_PLACE_SHA" = "$PLACE_SHA" ] || { echo "$BG: placement sha256 $GOT_PLACE_SHA != pinned $PLACE_SHA ($PLACE)"; exit 5; }
fi

ceiling_ok() {  # evaluation-only backgrounds: exactly one verdict of e.json common.commit (7 chars), first line PASS; else exit 10
  [ -n "$CEIL_TAG" ] || return 0
  [ -n "${E_COMMIT:-}" ] && [ "$E_COMMIT" != None ] || { echo "$BG: the e.json has no common.commit to name the ceiling by"; return 10; }
  local c=${E_COMMIT:0:7} fs first_line
  mapfile -t fs < <(ls "$CEIL_DIR"/"${CEIL_TAG}_${c}_${BG}_seed"*.verdict.txt 2>/dev/null)
  [ "${#fs[@]}" -ge 1 ] || { echo "$BG: no ceiling verdict of commit $c ($CEIL_DIR/${CEIL_TAG}_${c}_${BG}_seed*.verdict.txt): run ceiling_eval_bg_r1.sh $BG first"; return 10; }
  [ "${#fs[@]}" -eq 1 ] || { echo "$BG: ${#fs[@]} ceiling verdicts of commit $c (${fs[*]}): exactly one is expected, the choice between them is not made here"; return 10; }
  first_line=$(head -n 1 "${fs[0]}" 2>/dev/null)
  case "$first_line" in
    PASS*) return 0 ;;
    *) echo "$BG: the ceiling did not pass (${fs[0]}): $first_line"; return 10 ;;
  esac
}

META=$DS/dice_base/meta/elrobot_joint_state.json
[ -f "$CKPT/model.safetensors" ] && [ -f "$CKPT/config.json" ] && [ -f "$CKPT/train_config.json" ] || { echo "$CKPT is not a pretrained_model folder"; exit 1; }
[ -f "$META" ] || { echo "no $META (the dataset the checkpoint was trained on)"; exit 1; }
[ -f "$DS/dice_base/meta/smoke.json" ] && { echo "$DS is a smoke dataset: not the evaluation's"; exit 1; }
[ -f "$DS/dice_base/meta/holdout.json" ] && { echo "$DS is a holdout dataset: not the one a checkpoint is trained on"; exit 1; }
CK_STEP_DIR=$(realpath -- "$CKPT/..")
LAST_DIR=$(realpath -- "$CK_STEP_DIR/../last" 2>/dev/null || true)
read -r TC_ROOT TC_STEPS < <($PY -I -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['dataset']['root'], d['steps'])" "$CKPT/train_config.json" 2>/dev/null)
[ -n "${TC_STEPS:-}" ] || { echo "$CKPT/train_config.json has no dataset.root / steps"; exit 1; }
[ "$(basename -- "$CK_STEP_DIR")" = "$(printf %06d "$TC_STEPS" 2>/dev/null)" ] || { echo "$CKPT is step $(basename -- "$CK_STEP_DIR"), not the training's last step $TC_STEPS: only the end of training is evaluated"; exit 1; }
[ "$CK_STEP_DIR" = "$LAST_DIR" ] || { echo "$CKPT is not checkpoints/last ($LAST_DIR)"; exit 1; }
[ "$(realpath -m -- "$TC_ROOT")" = "$(realpath -m -- "$DS/dice_base")" ] || { echo "the checkpoint was trained on $TC_ROOT, not $DS/dice_base"; exit 1; }
read -r E_S E_KNIFE E_SCHEMA E_BASE E_COMMIT < <($PY -I -c "import json,sys; d=json.load(open(sys.argv[1])); c=d.get('common') or {}; print(d.get('E_s'), c.get('knife'), d.get('schema'), c.get('base_sha256'), c.get('commit'))" "$EJ" 2>/dev/null)
[ "${E_SCHEMA:-}" = eval_episode_s/v1 ] || { echo "$EJ is not eval_episode_s.py's e.json"; exit 1; }
[ "$E_KNIFE" = "$KNIFE" ] || { echo "the e.json is of the knife $E_KNIFE, not $KNIFE"; exit 1; }
META_SHA=$(sha256sum "$META" | cut -c1-64); TC_SHA=$(sha256sum "$CKPT/train_config.json" | cut -c1-64)
E_SHA=$(sha256sum "$EJ" | cut -c1-64)
FIRST=$((1000 * B + 900))
cd "$WT" || exit 1
SHA=$(git -C "$WT" rev-parse HEAD); S7=${SHA:0:7}
CK_MD5=$(md5sum "$CKPT/model.safetensors" | cut -c1-32)
D=$O/eval_${S7}_${BG}_${KNIFE}_${CK_MD5:0:8}

chunk_files() {  # START COUNT: one record per seed: ep_<seed:05d>.json (an evaluation episode is never skipped)
  local s; for ((s = $1; s < $1 + $2; s++)); do printf 'ep_%05d.json\n' "$s"; done
}
runner_args() {  # START COUNT PORT
  echo --mode policy --dice-eval --action-mode joint --joint-state-meta "$META" --episode-s "$E_S" --policy-port "$3" --seeds "$1" "$2" \
    --dx 4.0e-3 --robot-standoff 0.6 --robot-side stage14 --food-on-board --level-board --food-height 0.023 --fit-support tray \
    --clear --approach-ang-speed 0.4 --dice 3 3 --dice-descend 0.04 --knife "$KNIFE" --floor-plane-visible 0 --skybox og \
    --scene "$SCENE" --photo "$R/scenes/kitchen_full_f20293.png" --background "$BG" "${EXTRA[@]}" \
    --robot elrobot --robot-base-json "$BASE" --robot-base-rule "$RULE" --tofu-yaw-file "$YAW" --tofu-yaw-rule "$YAW_RULE" \
    --top-camera "$CAM" --top-size 304 224 --cameras top,wrist
}

if [ "$DRY" = "--check-ceiling" ]; then ceiling_ok; exit $?; fi
if [ "$DRY" = "--dry-run" ]; then
  for ((start = FIRST; start < FIRST + N; start += CHUNK)); do
    n=$CHUNK; [ $((start + n)) -gt $((FIRST + N)) ] && n=$((FIRST + N - start))
    echo "chunk $D/chunk_$(printf %05d "$start") $(runner_args "$start" "$n" PORT | grep -o -- '--seeds [0-9]* [0-9]*') episode_s $E_S files $(chunk_files "$start" "$n" | head -n 1) .. $(chunk_files "$start" "$n" | tail -n 1)"
  done
  exit 0
fi

ceiling_ok || exit 10
[ -n "$(git -C "$WT" status --porcelain)" ] && { echo "the worktree is not clean"; exit 4; }
[ -n "$EVAL_SHA" ] && [ "$SHA" = "$EVAL_SHA" ] || { echo "the worktree is at $SHA, not the evaluation's EVAL_SHA [${EVAL_SHA:-unset}]"; exit 4; }
[ "$(sha256sum "$BASE" | cut -c1-64)" = "$E_BASE" ] || { echo "$BASE is not the base of the demonstrations (the e.json's $E_BASE)"; exit 5; }
[ -e "$D" ] && { echo "$D exists: an evaluation is run once"; exit 3; }
mkdir -p "$D"
if [ -n "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ]; then echo "a GPU job is running"; exit 2; fi
AVAIL_MB=$(free -m | awk '/^Mem:/ {print $7}')
[ "$AVAIL_MB" -lt 12288 ] && { echo "available memory ${AVAIL_MB} MB < 12 GB: not started"; exit 7; }
LOCKLINE="teammate | ElRobot 평가 $BG ($KNIFE, ckpt ${CK_MD5:0:8}) $N개 $S7 | start $(date +%H:%M) | max $MAXMIN min"
if ! ( set -o noclobber; echo "$LOCKLINE" > "$LOCK" ) 2>/dev/null; then
  echo "GPU_LOCK held: $(cat "$LOCK")"; exit 2
fi
SERVER=; SAFETY_PIDS=()
trap '[ "$(cat "$LOCK" 2>/dev/null)" = "$LOCKLINE" ] && rm -f "$LOCK"; [ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null' EXIT
SUMMARY=$D/eval.log
echo "commit $SHA bg $BG b $B knife $KNIFE ckpt $CKPT md5 $CK_MD5 step $TC_STEPS e $EJ sha256 $E_SHA E_s $E_S dataset $DS meta_sha256 $META_SHA script_pid $$ start $(date +%F_%T)" >> "$SUMMARY"
echo "lock: $(cat "$LOCK")" >> "$SUMMARY"
PORT=$($PY -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 taskset -c 12-13 "$LPY" "$WT/scripts/cutting/policy/policy_server.py" \
  --ckpt "$CKPT" --port "$PORT" --device cpu > "$D/server.log" 2>&1 &
SERVER=$!
echo "server_pid $SERVER port $PORT" >> "$SUMMARY"
for _ in $(seq 240); do grep -q '^ready' "$D/server.log" && break; kill -0 "$SERVER" 2>/dev/null || break; sleep 0.5; done
grep -q '^ready' "$D/server.log" || { echo "the server did not become ready" >> "$SUMMARY"; exit 8; }
for ((start = FIRST; start < FIRST + N; start += CHUNK)); do
  n=$CHUNK; [ $((start + n)) -gt $((FIRST + N)) ] && n=$((FIRST + N - start))
  C=$D/chunk_$(printf %05d "$start")
  mkdir -p "$C"
  "$PY" -I -c "import json,sys; json.dump({'schema': 'elrobot_eval_run/v1', 'background': sys.argv[1], 'background_index': int(sys.argv[2]),
  'checkpoint': sys.argv[3], 'checkpoint_md5': sys.argv[4], 'e_file': {'path': sys.argv[5], 'sha256': sys.argv[6], 'E_s': float(sys.argv[7])},
  'seeds': [int(sys.argv[8]), int(sys.argv[9])], 'commit': sys.argv[10], 'knife': sys.argv[11],
  'checkpoint_step': int(sys.argv[13]), 'train_config_sha256': sys.argv[14], 'dataset': sys.argv[15],
  'joint_state_meta': {'path': sys.argv[16], 'sha256': sys.argv[17]}}, open(sys.argv[12], 'w'), indent=1)" \
    "$BG" "$B" "$CKPT" "$CK_MD5" "$EJ" "$E_SHA" "$E_S" "$start" "$n" "$SHA" "$KNIFE" "$C/eval_run.json" "$TC_STEPS" "$TC_SHA" "$DS/dice_base" "$META" "$META_SHA"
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
  env -u GIT_DIR CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 taskset -c 12-23 nice -n 19 "$PY" scripts/cutting/safety_posthoc.py "$C" >> "$C.safety.log" 2>&1 &
  SAFETY_PIDS+=("$!"); echo "chunk $start safety_pid $!" >> "$SUMMARY"
done
kill "$SERVER" 2>/dev/null; SERVER=
[ "$(cat "$LOCK" 2>/dev/null)" = "$LOCKLINE" ] && rm -f "$LOCK"
for p in "${SAFETY_PIDS[@]}"; do wait "$p"; echo "safety pid $p exit $?" >> "$SUMMARY"; done
echo "end: $N episodes of $BG $(date +%F_%T)" >> "$SUMMARY"
