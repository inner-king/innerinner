#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Generalized evaluation-only background ceiling script for mat_r1 (4d071e9 + realistic_stainless + white_painted;
# EVAL_RULE r14: mailbox b=2 seeds 2000..2004, droid2_270 b=4 seeds 4000..4004).
# Leaves ceiling_eval_bg_r1.sh, ceiling_b_r1.sh, ceiling_eval_bg_judge.py, and all 7b9f741 verdicts untouched.
# One GPU_LOCK (noclobber, owner-checked trap release, max 45 min), runner pinned to 4d071e9:
#  (1) find the first accepted demonstration among 1000*b .. 1000*b + 4 (max 5) judged by ceiling_eval_bg_judge.py demo;
#  (2) replay that demonstration's npz in policy mode with replay_server.py (--episode-s = ticks * 0.1 + 5.0);
#  (3) judge the replay with ceiling_eval_bg_judge.py run -> write one-line PASS/FAIL verdict file:
#        mailbox    -> $O/ceilingB_4d071e9_mailbox_seed<SEED>.verdict.txt
#        droid2_270 -> $O/ceilingDp_4d071e9_droid2_270_seed<SEED>.verdict.txt
# usage: ceiling_eval_bg_realwrist_r2.sh <mailbox|droid2_270> [--check]
# realwrist r1 (12-10): ceiling_eval_bg_mat_r1.sh with the runner = 9bcf90f (teammate/real-wrist-resize) and the demonstrations' wrist camera
#   (--wrist-mount-json wrist_mount_real_20261208.json, --wrist-focal-mm 17.07221546875, --wrist-render-16-9-resize); META and WT overridable (CB_META, CB_WT).
# r2 (teammate, 12-10 16:5x): r1 judged every demonstration with ceiling_eval_bg_judge.py whose default CEILING_POLICY_DIR (the dprime_eval worktree) exists
#   only on ${SERVER}, so on ${SERVER} / ${SERVER} every judge call failed (ModuleNotFoundError) and no demonstration counted as accepted (exit 9). r2: the judge reads the
#   runner commit's tools ($ET/scripts/cutting/policy) on every call; a demonstration folder that already exists is judged, not run again (the rule is unchanged:
#   the first accepted of 1000 b .. +4, in seed order); the attempts go to <...>_attempts_r2.txt (r1's file is kept).
set -u
H=$(cd "$(dirname "$0")" && pwd)
BG=${1:-}
CHECK=${2:-}
case "$BG" in
  mailbox)
    B=2
    CEIL_TAG=ceilingB
    PLACE=${CB_PLACE:-${LOGS}/onearm_dice_policy/bg_placement_v9e/bg_placement_B_mailbox_v9e.json}
    PLACE_SHA=44b98a4885d827e66f93ceff69813b75dc71b9ffceab3afd6099a04a488d5c8f
    ;;
  droid2_270)
    B=4
    CEIL_TAG=ceilingDp
    PLACE=${CB_PLACE:-${LOGS}/onearm_dice_policy/bg_placement_v9e/bg_placement_Dp_droid2_270_v9e.json}
    PLACE_SHA=fbb447bdd331a2a331be3a48958cbff43e29f500f154f7791ca04988643e1d8b
    ;;
  *)
    echo "usage: ceiling_eval_bg_realwrist_r2.sh <mailbox|droid2_270> [--check] (got: ${BG:-none})"
    exit 1
    ;;
esac
[ -z "$CHECK" ] || [ "$CHECK" = "--check" ] || { echo "unknown option $CHECK (expected --check)"; exit 1; }

WT=${CB_WT:-${REPO}}
RUN_SHA=9bcf90f3eeca081b3598c704a51020029b23ec1b
ET=$WT; export CEILING_POLICY_DIR="$ET/scripts/cutting/policy"  # the evaluation tools (replay_server, ...) are in the runner commit: eval-tools a3b470c and fc196d7 are ancestors of it
ET_SHA=a3b470ca8a06faa7710b638497c45caf14d8e98c
R=${LOGS}/tofu_policy
P=${LOGS}/one_arm_elrobot/placement
O=${CB_O:-${LOGS}/one_arm_elrobot/dice_runner/policy_runs}
META=${CB_META:-${LOGS}/onearm_dice_policy/train_mat_r1/ds_main/dice_base/meta/elrobot_joint_state.json}  # the joint-state columns (the new training dataset's file via CB_META)
BASE=$P/v9e_robot_base_20261202_142143.json
BASE_SHA=62ba25e0128de5c59ec827fbb69441cbfd2ad37546591972d39f02bd3cddf44d
RULE=${LOGS}/one_arm_elrobot/dice_runner/runs/v9c/PEDESTAL_CRITERIA_v9e_ko.md
YAW=$P/v9e_tofu_nominal_yaw_20261202_142143.json
YAW_RULE=$P/RULE_v9b_addendum3_ko.md
CAM=$P/topdown_camera_20261128_214129.json
SCENE=${LOGS}/onearm_dice_policy/scenes/lidar_kitchen_full_lidar_boardfit
LOCK=${CB_LOCK:-${LOGS}/GPU_LOCK}
PY=${CB_PY:-${CONDA}/envs/simfoundry/bin/python}
JUDGE=${CB_JUDGE:-$H/ceiling_eval_bg_judge.py}
KNIFE=v5b_visual
GAP_MM=-1.0
FIRST_SEED=$((1000 * B))
MAX_DEMOS=5
MAXMIN=45
DEMO_MIN=15
RUN_MIN=12
S7=${RUN_SHA:0:7}
SEED=$FIRST_SEED
DEMO=$O/${CEIL_TAG}_demo_${S7}_${BG}_seed$SEED
NAME=${CEIL_TAG}_${S7}_${BG}_seed$SEED
ATT=$O/${CEIL_TAG}_${S7}_${BG}_attempts_r2.txt

[ "$(git -C "$WT" rev-parse HEAD)" = "$RUN_SHA" ] && [ -z "$(git -C "$WT" status --porcelain)" ] || { echo "the runner worktree is not $RUN_SHA, clean"; exit 4; }
[ "$(git -C "$ET" rev-parse HEAD)" = "$ET_SHA" ] || git -C "$ET" merge-base --is-ancestor "$ET_SHA" HEAD || { echo "eval-tools does not hold $ET_SHA"; exit 4; }
[ -f "$BASE" ] && [ "$(sha256sum "$BASE" | cut -c1-64)" = "$BASE_SHA" ] || { echo "not the v9e base ($BASE)"; exit 5; }
[ -f "$PLACE" ] && [ "$(sha256sum "$PLACE" | cut -c1-64)" = "$PLACE_SHA" ] || { echo "$BG placement sha256 mismatch ($PLACE, expected $PLACE_SHA)"; exit 5; }
[ -f "$META" ] || { echo "no meta $META"; exit 6; }
[ -f "$JUDGE" ] || { echo "no judge $JUDGE"; exit 6; }

COMMON=(--dx 4.0e-3 --robot-standoff 0.6 --robot-side stage14 --food-on-board --level-board --food-height 0.023 --fit-support tray
  --clear --approach-ang-speed 0.4 --dice 3 3 --dice-descend 0.04 --knife "$KNIFE" --knife-material realistic_stainless --robot-material white_painted --floor-plane-visible 0 --skybox og
  --scene "$SCENE" --photo "$R/scenes/kitchen_full_f20293.png" --background "$BG" --background-placement "$PLACE"
  --robot elrobot --robot-base-json "$BASE" --robot-base-rule "$RULE" --tofu-yaw-file "$YAW" --tofu-yaw-rule "$YAW_RULE"
  --top-camera "$CAM" --top-size 304 224 --cameras top,wrist
  --wrist-mount-json "$P/wrist_mount_real_20261208.json" --wrist-focal-mm 17.07221546875 --wrist-render-16-9-resize)
demo_args() {  # SEED OUT
  echo --mode dice --seeds "$1" 1 --dice-board-gap-mm "$GAP_MM" "${COMMON[@]}" --out "$2"
}
policy_args() {  # EPISODE_S PORT OUT
  echo --mode policy --dice-eval --action-mode joint --joint-state-meta "$META" --episode-s "$1" --policy-port "$2" --seeds "$SEED" 1 "${COMMON[@]}" --out "$3"
}
stub_check() {  # NAME ARGS...: the runner's checks on the CPU stub up to the environment (2 cores max)
  local name=$1; shift
  cd "$WT" && env -u GIT_DIR PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONPATH="$WT" taskset -c 12-13 nice -n 19 "$PY" -c "
import sys; sys.path[:0] = ['tests', 'scripts/cutting']
NM, ARGV = sys.argv[1], sys.argv[2:]
import onearm_stub_env as OS
from onearm_generator_harness import Stop, run_to_environment
def env(configs): raise Stop()
try:
    cap = run_to_environment(OS.GEN, ARGV, name=NM, environment=env)
    a = cap.get('args'); ok = cap.get('configs') is not None and a is not None
    print('CHECK OK' if ok else 'CHECK FAILED', NM, 'mode', getattr(a, 'mode', None), 'background', getattr(a, 'background', None), 'seeds', getattr(a, 'seeds', None))
    sys.exit(0 if ok else 1)
except SystemExit as e:
    if e.code == 0: raise
    print('CHECK REFUSED:', NM, e); sys.exit(1)
" "$name" "$@" 2>&1 | tail -n 3
}
if [ "$CHECK" = "--check" ]; then
  T=${CB_CHECK_DIR:-$H/.ceiling_eval_check_${BG}_$$}
  mkdir -p "$T"
  trap 'rm -rf "$T"' EXIT
  stub_check demo $(demo_args "$FIRST_SEED" "$T/demo") || exit 1
  stub_check policy $(policy_args 30.0 12345 "$T/policy") || exit 1
  echo "ceiling_eval_bg ($BG, b=$B): demo out $DEMO, run out $O/$NAME"
  exit 0
fi

[ -e "$ATT" ] && { echo "$ATT exists: ceiling $BG was already tried"; exit 3; }
mkdir -p "$O"
if [ -z "${CB_PY:-}" ] && [ -n "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ]; then
  echo "a GPU job is running"; exit 2
fi
LOCKLINE="teammate | ElRobot $BG 천장(시연 1–5 + 정책 모드 1) $S7 | start $(date +%H:%M) | max $MAXMIN min"
if ! ( set -o noclobber; echo "$LOCKLINE" > "$LOCK" ) 2>/dev/null; then
  echo "GPU_LOCK held: $(cat "$LOCK")"; exit 2
fi
SERVER=
trap '[ "$(cat "$LOCK" 2>/dev/null)" = "$LOCKLINE" ] && rm -f "$LOCK"; [ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null' EXIT

L=$O/$NAME.log
echo "ceiling $BG (b=$B) runner $RUN_SHA eval-tools $(git -C "$ET" rev-parse HEAD) knife $KNIFE seed $SEED start $(date +%F_%T)" > "$L"
cd "$WT" || exit 1
ENVV=(CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=${HOME}/work/compat_libs/lib OMNIGIBSON_DATA_PATH=$R/datasets_lidar OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH="$WT")

# (1) the demonstration: the first accepted of seeds FIRST_SEED .. FIRST_SEED + MAX_DEMOS - 1
ACCEPTED=
for ((k = 0; k < MAX_DEMOS; k++)); do
  SEED=$((FIRST_SEED + k))
  DEMO=$O/${CEIL_TAG}_demo_${S7}_${BG}_seed$SEED
  if [ -e "$DEMO" ]; then  # made by r1: judged here, never run again
    if [ -f "$DEMO/ep_$(printf %05d "$SEED").npz" ]; then V=$(env -u GIT_DIR CUDA_VISIBLE_DEVICES= "$PY" -I "$JUDGE" demo "$DEMO" "$B" 2>&1 | tail -n 1); else V="rejected: no npz in the existing folder"; fi
    echo "seed $SEED: $V (existing demonstration, judged by r2)" | tee -a "$ATT" >> "$L"
    [ "$V" = accepted ] && { ACCEPTED=$SEED; break; }
    continue
  fi
  env "${ENVV[@]}" timeout "$((DEMO_MIN * 60))" systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 \
    "$PY" scripts/cutting/tofu_policy_episodes.py $(demo_args "$SEED" "$DEMO") >> "$L" 2>&1 &
  CHILD=$!; echo "demo seed $SEED runner_pid $CHILD" >> "$L"; wait "$CHILD"; RC=$?
  echo "demo seed $SEED runner exit=$RC $(date +%F_%T)" >> "$L"
  if [ -f "$DEMO/ep_$(printf %05d "$SEED").npz" ]; then
    env -u GIT_DIR CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 taskset -c 12-23 nice -n 19 \
      "$PY" scripts/cutting/safety_posthoc.py "$DEMO" >> "$DEMO.safety.log" 2>&1
    V=$(env -u GIT_DIR CUDA_VISIBLE_DEVICES= "$PY" -I "$JUDGE" demo "$DEMO" "$B" 2>&1 | tail -n 1)
  else
    V="rejected: no npz (refused or skipped, runner exit $RC)"
  fi
  echo "seed $SEED: $V" | tee -a "$ATT" >> "$L"
  [ "$V" = accepted ] && { ACCEPTED=$SEED; break; }
done
[ -n "$ACCEPTED" ] || { echo "none of seeds $FIRST_SEED..$((FIRST_SEED + MAX_DEMOS - 1)) was accepted: ceiling $BG not run" >> "$L"; exit 9; }

SEED=$ACCEPTED
DEMO=$O/${CEIL_TAG}_demo_${S7}_${BG}_seed$SEED
NAME=${CEIL_TAG}_${S7}_${BG}_seed$SEED
L2=$O/$NAME.log
[ "$L2" != "$L" ] && { cat "$L" >> "$L2"; rm -f "$L"; }
L=$L2
NPZ=$DEMO/ep_$(printf %05d "$SEED").npz
NT=$("$PY" -I -c "import numpy as np,sys; print(len(np.load(sys.argv[1])['joint_cmd']))" "$NPZ")
E=$("$PY" -I -c "import sys; print(round(int(sys.argv[1]) * 0.1 + 5.0, 1))" "$NT")
echo "demo $NPZ sha256 $(sha256sum "$NPZ" | cut -c1-64) ticks $NT episode_s $E" >> "$L"

# (2) the replay server and the policy-mode run
PORT=$("$PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
CUDA_VISIBLE_DEVICES= taskset -c 12-13 "$PY" "$ET/scripts/cutting/policy/replay_server.py" \
  --episode "$NPZ" --port "$PORT" --log "$O/$NAME.replay.json" > "$O/$NAME.server.log" 2>&1 &
SERVER=$!
echo "server_pid $SERVER port $PORT" >> "$L"
for _ in $(seq 240); do
  grep -q -E '^ready|: ready' "$O/$NAME.server.log" && break
  kill -0 "$SERVER" 2>/dev/null || break
  sleep 0.5
done
grep -q -E '^ready|: ready' "$O/$NAME.server.log" || { echo "the server did not become ready" >> "$L"; cat "$O/$NAME.server.log" >> "$L"; exit 8; }
env "${ENVV[@]}" timeout "$((RUN_MIN * 60))" systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 \
  "$PY" scripts/cutting/tofu_policy_episodes.py $(policy_args "$E" "$PORT" "$O/$NAME") >> "$L" 2>&1 &
CHILD=$!; echo "runner_pid $CHILD" >> "$L"; wait "$CHILD"; RC=$?
echo "runner exit=$RC $(date +%F_%T)" >> "$L"
sleep 2
env -u GIT_DIR CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 taskset -c 12-23 nice -n 19 \
  "$PY" scripts/cutting/safety_posthoc.py "$O/$NAME" >> "$O/$NAME.safety.log" 2>&1
VER=$(env -u GIT_DIR CUDA_VISIBLE_DEVICES= "$PY" -I "$JUDGE" run "$O/$NAME" 2>&1 | tail -n 1)
echo "$VER (demo seed $SEED, run $NAME)" > "$O/$NAME.verdict.txt"
echo "verdict: $VER" >> "$L"
echo "done $(date +%F_%T)" >> "$L"
case "$VER" in PASS*) exit 0 ;; *) exit 1 ;; esac
