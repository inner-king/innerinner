#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Training-background policy-mode replay ceiling (TRAIN_RUNBOOK r6 §5a: kitchen_p1 b=1, or kitchen_mesh b=0).
# Picks the smallest-seed accepted 'train' demonstration from the background's selection (deterministic rule,
# identical to A mesh seed 0 in run_policy_gpu_r1.sh), verifies background args against the demo's setup.json
# (including P1 GS usdz md5), replays via eval_tools replay_server.py on floor_plane runner (7b9f741),
# and judges with ceiling_eval_bg_judge.py run (EVAL §2 recomputed basic + held + !sim_blown + safety clean
# + joint_clipped_ticks==0 + n_cuts==6; outcome.success is never used).
# Writes one-line PASS/FAIL to $O/ceiling_7b9f741_<BG>_seed<S>.verdict.txt.
#
# usage: ceiling_veg_box_standin_r1.sh [kitchen_p1|kitchen_mesh] [--dry-run|--check]
#   --dry-run: print runner command line and selection/setup checks without GPU or GPU_LOCK.
#   --check:   run runner CPU stub up to Environment on taskset -c 12-13 without GPU or GPU_LOCK.
# realwrist r1 (teammate, 12-10; teammate 14:3x): r1 with the runner AND the evaluation tools = 9bcf90f (teammate/real-wrist-resize; eval-tools a3b470c is an
#   ancestor), the demonstrations' arguments (the realwrist demos: --knife-material realistic_stainless --robot-material white_painted, the new wrist camera
#   --wrist-mount-json wrist_mount_real_20261208.json --wrist-focal-mm 17.07221546875 --wrist-render-16-9-resize; the same as run_eval_r12.sh's runner_args), the
#   demo's setup.json checked for them too (TRAIN_LAUNCH r2 line 38: mount md5 e65a0f4e, focal, wrist-only 16:9, img 224, floor False, skybox og, the commit,
#   dirty False), and the selection (CT_SEL) and the joint-state meta of the NEW dataset (CT_META) given, never defaulted.
# VEG box stand-in r1 (teammate, 12-10; VEG_EVAL_RULE r2): this ceiling for the cucumber-material 30 x 60 x 15 mm BOX STAND-IN on kitchen_mesh: the veg base + yaw,
#   --dice 2 0, --food-height 0.015, --food-footprint-mm 30 60, --material cucumber (the demonstrations' veg_args_kitchen_mesh_r1.txt), the demo's setup.json checked
#   for them too, the judge ceiling_eval_bg_judge_veg_box_standin_r1.py (cuts from args.dice, pinned to [2, 0], record agreeing), WT = the veg tree (same 9bcf90f).
set -u
H=$(cd "$(dirname "$0")" && pwd)
# FOOD UNSEEN BACKGROUNDS r2 (teammate, 12-11; FOOD_UNSEEN_BG_r1_ko.md 3a4a41c6, the positive control): r1 on mailbox or droid2_270 as well: the replayed
#   demonstration is still the kitchen_mesh one (its setup.json checked against kitchen_mesh), the runner gets --background BG and the row's own
#   --background-placement (food_bg_placements_r1.json row veg_box_standin, md5 pinned; the same rule v1.4 and writer as the tofu files, from the veg base).
#   Output ceiling_veg_box_standin_<commit7>_<BG>_seed<S>.* in ceilings_box_standin/ (run_eval_veg_box_standin_r2.sh requires it for B / D').
# usage: ceiling_veg_box_standin_r2.sh <kitchen_mesh|mailbox|droid2_270> [--dry-run|--check]
BG=${1:?background}
DEMO_BG=kitchen_mesh
MODE=${2:-}
PLACE_TABLE=${LOGS}/onearm_dice_policy/food_matrix_r1/food_bg_placements_r1.json
PLACE_TABLE_MD5=804b4dbff87ef5fb6346b81c9d696226

WT=${CT_WT:-${REPO}}
RUN_SHA=9bcf90f3eeca081b3598c704a51020029b23ec1b
ET=${CT_ET:-$WT}
ET_SHA=a3b470ca8a06faa7710b638497c45caf14d8e98c
R=${LOGS}/tofu_policy
P=${LOGS}/one_arm_elrobot/placement
O=${CT_O:-${LOGS}/onearm_dice_policy/veg_pilot_r1/ceilings_box_standin}
VBROOT=${CT_VBROOT:-${LOGS}/background_video/bgswap/renders/default_root}
P1_USDZ_MD5=f33327ca536c4491ce1a7496f17f5198
S1=${LOGS}/onearm_dice_policy/train_prep_research2/s1
META=${CT_META:?CT_META = meta/elrobot_joint_state.json of the new dataset}
WRIST=$P/wrist_mount_real_20261208.json
WRIST_MD5=e65a0f4e118a0eea075895ba0df27bae
WRIST_FOCAL=17.07221546875
BASE=$P/v9e_veg_base_20261210_125400.json
BASE_SHA=735cbf19eee76308bb4f0c46f38cd046ca70cc8d25d8189760aaf240d556013a
RULE=${LOGS}/one_arm_elrobot/dice_runner/runs/v9c/PEDESTAL_CRITERIA_v9e_ko.md
YAW=$P/v9e_veg_tofu_nominal_yaw_20261210_125400.json
YAW_RULE=$P/RULE_v9b_addendum3_ko.md
CAM=$P/topdown_camera_20261128_214129.json
SCENE=${LOGS}/onearm_dice_policy/scenes/lidar_kitchen_full_lidar_boardfit
LOCK=${CT_LOCK:-${LOGS}/GPU_LOCK}
PY=${CT_PY:-${CONDA}/envs/simfoundry/bin/python}
JUDGE=${CT_JUDGE:-${LOGS}/onearm_dice_policy/veg_pilot_r1/ceiling_eval_bg_judge_veg_box_standin_r1.py}
# the judge imports demo_selection / d3_smoke_judge / safety_verdict from CEILING_POLICY_DIR; its default (the dprime_eval worktree) exists only on ${SERVER}.
# 9bcf90f holds the same bytes of all three (md5 checked 12-10), so the runner's own commit is used, on every server.
# (CEILING_POLICY_DIR is set on the judge call itself, from $ET: the evaluation tools are the runner commit's)
KNIFE=v5b_visual
MAXMIN=20
RUN_MIN=12
S7=${RUN_SHA:0:7}

case "$BG" in
  kitchen_mesh)
    B=0
    EXTRA=()
    ;;
  mailbox|droid2_270)
    B=0  # the selection's (kitchen_mesh demonstrations)
    [ "$(md5sum "$PLACE_TABLE" | cut -c1-32)" = "$PLACE_TABLE_MD5" ] || { echo "$PLACE_TABLE md5 != pinned $PLACE_TABLE_MD5" >&2; exit 5; }
    read -r PLACE PLACE_SHA < <(python3 -I -c "import json,sys; e=json.load(open(sys.argv[1]))['rows']['veg_box_standin'][sys.argv[2]]; print(e['path'], e['sha256'])" "$PLACE_TABLE" "$BG") || { echo "no $BG placement for veg_box_standin" >&2; exit 5; }
    [ -f "$PLACE" ] && [ "$(sha256sum "$PLACE" | cut -c1-64)" = "$PLACE_SHA" ] || { echo "$BG placement $PLACE missing or not sha256 $PLACE_SHA" >&2; exit 5; }
    EXTRA=(--background-placement "$PLACE")
    ;;
  *)
    echo "usage: ceiling_veg_box_standin_r2.sh <kitchen_mesh|mailbox|droid2_270> [--dry-run|--check] (got: $BG)" >&2
    exit 1
    ;;
esac
[ -z "$MODE" ] || [ "$MODE" = "--dry-run" ] || [ "$MODE" = "--check" ] || { echo "unknown option $MODE" >&2; exit 1; }

DEMOS=${CT_DEMOS:-${LOGS}/one_arm_elrobot/dice_runner/demos/demo_${S7}_${DEMO_BG}_${KNIFE}}

[ "$(git -C "$WT" rev-parse HEAD)" = "$RUN_SHA" ] && [ -z "$(git -C "$WT" status --porcelain)" ] || { echo "the runner worktree is not $RUN_SHA, clean" >&2; exit 4; }
[ "$(git -C "$ET" rev-parse HEAD)" = "$ET_SHA" ] || git -C "$ET" merge-base --is-ancestor "$ET_SHA" HEAD || { echo "eval-tools does not hold $ET_SHA" >&2; exit 4; }
[ -f "$BASE" ] && [ "$(sha256sum "$BASE" | cut -c1-64)" = "$BASE_SHA" ] || { echo "not the veg base ($BASE)" >&2; exit 5; }
[ -f "$META" ] || { echo "no meta $META" >&2; exit 6; }
[ -f "$JUDGE" ] || { echo "no judge $JUDGE" >&2; exit 6; }

SEL=${CT_SEL:?CT_SEL = the final selection json of the background}
[ -f "${SEL:-}" ] || { echo "no selection in $DEMOS" >&2; exit 6; }

# Pick smallest-seed accepted train row and verify demo setup.json matches our background & flags
read -r SEED NPZ < <("$PY" -I - "$SEL" "$B" "$DEMO_BG" "$VBROOT" "$P1_USDZ_MD5" "$WRIST_MD5" "$WRIST_FOCAL" "$RUN_SHA" <<'PYEOF'
import hashlib
import json
import sys
from pathlib import Path

sel_p, b_want, bg_want, vbroot_want, p1_md5 = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
wrist_md5, wrist_focal, run_sha = sys.argv[6], float(sys.argv[7]), sys.argv[8]
doc = json.loads(sel_p.read_text(encoding="utf-8"))
if doc.get("status") not in ("final", "final_short"):
    sys.exit(f"selection {sel_p} is {doc.get('status')!r}: the ceiling replays from a final selection only")
if doc.get("background_index") != b_want:
    sys.exit(f"selection {sel_p} has background_index={doc.get('background_index')!r}, expected {b_want}")
rows = [r for r in doc.get("rows", []) if r.get("state") == "accepted" and r.get("role") == "train"]
if not rows:
    sys.exit(f"no accepted train rows in {sel_p}")
rows.sort(key=lambda r: int(r["seed"]))
pick = rows[0]
npz_p = Path(pick["npz"])
if not npz_p.is_file():
    sys.exit(f"picked npz missing: {npz_p}")
setup_p = npz_p.parent / "setup.json"
if not setup_p.is_file():
    sys.exit(f"demo setup.json missing: {setup_p}")
setup = json.loads(setup_p.read_text(encoding="utf-8"))
args = setup.get("args") or {}
if args.get("background") != bg_want:
    sys.exit(f"{setup_p}: args.background={args.get('background')!r}, expected {bg_want!r}")
fpv = setup.get("floor_plane_visible")
if not (isinstance(fpv, dict) and fpv.get("value") is False):
    sys.exit(f"{setup_p}: floor_plane_visible={fpv!r}, expected value=False")
sky = setup.get("skybox")
if not (isinstance(sky, dict) and sky.get("mode") == "og"):
    sys.exit(f"{setup_p}: skybox={sky!r}, expected mode='og'")
# the new wrist camera and the materials of the realwrist demonstrations (TRAIN_LAUNCH r2 line 38)
wm = args.get("wrist_mount_json")
if not wm or not Path(wm).is_file() or hashlib.md5(Path(wm).read_bytes()).hexdigest() != wrist_md5:
    sys.exit(f"{setup_p}: args.wrist_mount_json={wm!r} is not the mount with md5 {wrist_md5}")
if args.get("wrist_focal_mm") != wrist_focal:
    sys.exit(f"{setup_p}: args.wrist_focal_mm={args.get('wrist_focal_mm')!r}, expected {wrist_focal}")
if args.get("wrist_render_16_9_resize") is not True or args.get("render_16_9_resize"):
    sys.exit(f"{setup_p}: expected the wrist-only 16:9 option (wrist_render_16_9_resize True, render_16_9_resize absent)")
if args.get("dice") != [2, 0] or args.get("material") != "cucumber" or args.get("food_footprint_mm") != [30.0, 60.0] or args.get("food_height") != 0.015:
    sys.exit(f"{setup_p}: not the box stand-in: dice {args.get('dice')!r} material {args.get('material')!r} footprint {args.get('food_footprint_mm')!r} height {args.get('food_height')!r}")
if args.get("img") != 224:
    sys.exit(f"{setup_p}: args.img={args.get('img')!r}, expected 224")
if args.get("knife_material") != "realistic_stainless" or args.get("robot_material") != "white_painted":
    sys.exit(f"{setup_p}: materials {args.get('knife_material')!r}/{args.get('robot_material')!r}, expected realistic_stainless/white_painted")
run = setup.get("runner") or {}
if run.get("commit") != run_sha or run.get("dirty") is not False:
    sys.exit(f"{setup_p}: runner {run!r}, expected commit {run_sha} and dirty False")
if bg_want == "kitchen_p1":
    got_vbr = args.get("visual_background_root")
    if got_vbr != vbroot_want:
        sys.exit(f"{setup_p}: args.visual_background_root={got_vbr!r}, expected {vbroot_want!r}")
    vb = (setup.get("scene_changes") or {}).get("visual_background") or {}
    if vb.get("name") != "P1":
        sys.exit(f"{setup_p}: scene_changes.visual_background.name={vb.get('name')!r}, expected 'P1'")
    if vb.get("md5") != p1_md5:
        sys.exit(f"{setup_p}: scene_changes.visual_background.md5={vb.get('md5')!r}, expected {p1_md5!r}")
    usdz = Path(vbroot_want) / "PD_slab4_bg.usdz"
    if not usdz.is_file():
        sys.exit(f"P1 usdz missing: {usdz}")
    got_md5 = hashlib.md5(usdz.read_bytes()).hexdigest()
    if got_md5 != p1_md5:
        sys.exit(f"{usdz}: md5={got_md5}, expected {p1_md5}")
print(pick["seed"], pick["npz"])
PYEOF
) || exit 6

NT=$("$PY" -I -c "import numpy as np,sys; print(len(np.load(sys.argv[1])['joint_cmd']))" "$NPZ")
E=$("$PY" -I -c "import sys; print(round(int(sys.argv[1]) * 0.1 + 5.0, 1))" "$NT")
NAME=ceiling_veg_box_standin_${S7}_${BG}_seed$SEED

build_args() {  # PORT OUT_DIR
  ARGS=(--mode policy --dice-eval --action-mode joint --joint-state-meta "$META" --episode-s "$E" --policy-port "$1" --seeds "$SEED" 1
    --dx 4.0e-3 --robot-standoff 0.6 --robot-side stage14 --food-on-board --level-board --food-height 0.015 --food-footprint-mm 30 60 --material cucumber --fit-support tray
    --clear --approach-ang-speed 0.4 --dice 2 0 --dice-descend 0.04 --knife "$KNIFE" --knife-material realistic_stainless --robot-material white_painted
    --wrist-mount-json "$WRIST" --wrist-focal-mm "$WRIST_FOCAL" --wrist-render-16-9-resize --floor-plane-visible 0 --skybox og
    --scene "$SCENE" --photo "$R/scenes/kitchen_full_f20293.png" --background "$BG" "${EXTRA[@]}"
    --robot elrobot --robot-base-json "$BASE" --robot-base-rule "$RULE" --tofu-yaw-file "$YAW" --tofu-yaw-rule "$YAW_RULE"
    --top-camera "$CAM" --top-size 304 224 --cameras top,wrist --out "$2")
}

if [ "$MODE" = "--dry-run" ]; then
  build_args PORT "$O/$NAME"
  echo "bg=$BG b=$B seed=$SEED ticks=$NT episode_s=$E name=$NAME demo=$NPZ sel=$SEL"
  printf 'ARGS:'
  printf ' %q' "${ARGS[@]}"
  printf '\n'
  exit 0
fi

if [ "$MODE" = "--check" ]; then
  T=${CT_CHECK_DIR:-$H/.ceiling_train_check_${BG}_$$}
  mkdir -p "$T"
  trap 'rm -rf "$T"' EXIT
  build_args 12345 "$T/$NAME"
  cd "$WT" && env -u GIT_DIR PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONPATH="$WT" taskset -c 12-13 nice -n 19 "$PY" -c "
import sys; sys.path[:0] = ['tests', 'scripts/cutting']
import onearm_stub_env as OS
from onearm_generator_harness import Stop, run_to_environment
def env(configs): raise Stop()
try:
    cap = run_to_environment(OS.GEN, sys.argv[1:], name='ceiling_train_check', environment=env)
    a = cap.get('args')
    ok = cap.get('configs') is not None and a is not None and a.mode == 'policy' and a.dice_eval and a.action_mode == 'joint'
    print('CHECK OK' if ok else 'CHECK FAILED', 'bg', getattr(a, 'background', None), 'knife', getattr(a, 'knife', None), 'episode_s', getattr(a, 'episode_s', None), 'seeds', getattr(a, 'seeds', None))
    sys.exit(0 if ok else 1)
except SystemExit as e:
    if e.code == 0: raise
    print('CHECK REFUSED:', e); sys.exit(1)
" "${ARGS[@]}" 2>&1 | tail -n 5
  exit "${PIPESTATUS[0]}"
fi

[ -e "$O/$NAME" ] && { echo "$O/$NAME exists" >&2; exit 3; }
mkdir -p "$O"
if [ -z "${CT_SKIP_GPU_CHECK:-}" ] && [ -n "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ]; then
  echo "a GPU job is running" >&2
  exit 2
fi
LOCKLINE="teammate | 야채 box_standin $BG 천장(정책 모드 1) $S7 seed$SEED | start $(date +%H:%M) | max $MAXMIN min"
if ! ( set -o noclobber; echo "$LOCKLINE" > "$LOCK" ) 2>/dev/null; then
  echo "GPU_LOCK held: $(cat "$LOCK" 2>/dev/null)" >&2
  exit 2
fi
SERVER=
trap '[ "$(cat "$LOCK" 2>/dev/null)" = "$LOCKLINE" ] && rm -f "$LOCK"; [ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null' EXIT

PORT=$("$PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
build_args "$PORT" "$O/$NAME"
L="$O/$NAME.log"
echo "ceiling $BG (b=$B) runner $RUN_SHA eval-tools $(git -C "$ET" rev-parse HEAD) knife $KNIFE seed $SEED episode_s $E port $PORT start $(date +%F_%T)" > "$L"
echo "lock: $(cat "$LOCK")" >> "$L"
echo "demo $NPZ sha256 $(sha256sum "$NPZ" | cut -c1-64) ticks $NT selection $SEL" >> "$L"

REPLAY_PY=${CT_REPLAY_PY:-$ET/scripts/cutting/policy/replay_server.py}
CUDA_VISIBLE_DEVICES= taskset -c 12-13 nice -n 19 "$PY" "$REPLAY_PY" \
  --episode "$NPZ" --port "$PORT" --log "$O/$NAME.replay.json" > "$O/$NAME.server.log" 2>&1 &
SERVER=$!
echo "server_pid $SERVER" >> "$L"
for _ in $(seq 240); do
  grep -q -E '^ready|: ready' "$O/$NAME.server.log" && break
  kill -0 "$SERVER" 2>/dev/null || break
  sleep 0.5
done
grep -q -E '^ready|: ready' "$O/$NAME.server.log" || { echo "the server did not become ready" >> "$L"; cat "$O/$NAME.server.log" >> "$L"; exit 8; }

cd "$WT" || exit 1
if [ -n "${CT_RUNNER_CMD:-}" ]; then
  $CT_RUNNER_CMD "${ARGS[@]}" >> "$L" 2>&1 &
else
  CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=${HOME}/work/compat_libs/lib OMNIGIBSON_DATA_PATH=$R/datasets_lidar OMNIGIBSON_HEADLESS=1 \
  OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH="$WT" timeout "$((RUN_MIN * 60))" systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 \
    "$PY" scripts/cutting/tofu_policy_episodes.py "${ARGS[@]}" >> "$L" 2>&1 &
fi
CHILD=$!
echo "runner_pid $CHILD" >> "$L"
wait "$CHILD"; RC=$?
echo "runner exit=$RC $(date +%F_%T)" >> "$L"
sleep 2

if [ -n "${CT_SAFETY_CMD:-}" ]; then
  $CT_SAFETY_CMD "$O/$NAME" >> "$O/$NAME.safety.log" 2>&1
else
  env -u GIT_DIR CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 taskset -c 12-13 nice -n 19 \
    "$PY" scripts/cutting/safety_posthoc.py "$O/$NAME" >> "$O/$NAME.safety.log" 2>&1
fi
echo "safety exit=$? $(date +%F_%T)" >> "$L"

VER=$(env -u GIT_DIR CUDA_VISIBLE_DEVICES= CEILING_POLICY_DIR="$ET/scripts/cutting/policy" taskset -c 12-13 nice -n 19 "$PY" -I "$JUDGE" run "$O/$NAME" 2>&1 | tail -n 1)
echo "$VER (demo seed $SEED, run $NAME)" > "$O/$NAME.verdict.txt"
echo "verdict: $VER" >> "$L"
echo "done $(date +%F_%T)" >> "$L"
case "$VER" in PASS*) exit 0 ;; *) exit 1 ;; esac
