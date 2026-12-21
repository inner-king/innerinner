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
# FOOD MATRIX r1 (teammate, 12-10; FOOD_MATRIX_PILOT_r2): the box stand-in ceiling for one food = one row of food_matrix_r1/food_rows_r1.json, kitchen_mesh only.
#   The runner's arguments = the policy-mode flags + the row's own argument file (md5 pinned by the row; the demonstrations' file) without its two dice-mode-only
#   items (--mode dice, --dice-board-gap-mm V); the demo's setup.json must record the row's dice, material, food shape, scene, base and yaw; the judge is
#   ceiling_eval_bg_judge_food_r1.py (pinned to [0, 2]); the tree and commit = the row's ("tree" / "commit", only commits in FOOD_COMMITS_OK) or real-veg 9bcf90f.
#   Output food_matrix_r1/ceilings/ceiling_food_<key>_<commit7>_kitchen_mesh_seed<S>.* (run_eval_food_r1.sh requires that verdict to be PASS).
# usage: ceiling_food_r1.sh <row key> [--dry-run|--check]   (CT_SEL and CT_META required, as before)
# FOOD UNSEEN BACKGROUNDS r2 (teammate, 12-11; FOOD_UNSEEN_BG_r1_ko.md 3a4a41c6, the positive control): r1 with the evaluated background as the second argument
#   (kitchen_mesh, mailbox or droid2_270). The replayed demonstration is still the row's kitchen_mesh one (the smallest-seed accepted train row of the final
#   selection, its setup.json checked against kitchen_mesh as in r1); the runner gets that one --background value replaced by BG and, for mailbox / droid2_270,
#   the row's own --background-placement from food_bg_placements_r1.json (md5 pinned; run_eval_food_r2.sh reads the same table). Output name and verdict
#   ceiling_food_<key>_<commit7>_<BG>_seed<S>.* (run_eval_food_r2.sh requires that verdict). The judge is r1's, unchanged (it reads no background).
# usage: ceiling_food_r2.sh <row key> <kitchen_mesh|mailbox|droid2_270> [--dry-run|--check]
# REPEAT r2 (12-19 15:1x, before any run): r1 wrote into ceilings/, where the wrapper's ceiling_ok glob (seed*) would count the repeats; r2 writes only to ceilings_rep/.
# REPEAT r1 (teammate 12-19 15:0x; zucchini ceiling FAIL, teammate option A, prepared before the decision): ceiling_allveg_r1.sh (5a9c2d5e) with
#   only the output name changed: CT_REP=<1-9> required, NAME ..._seed<S>_rep<n>. Same demo (smallest-seed train), args, runner, judge. Measures whether
#   one ceiling FAIL is chance (GPU MPM divergence at knife contact) or systematic. run_eval_allveg_r*.sh reads only the name without _rep.
# ALL VEGETABLES r1 (teammate, 12-18; PLAN_demo_r1_ko.md 2d7b891e, teammate's evaluation plan): food r2 (ceiling_food_r2.sh e0d065fc) for one row of
#   allveg_r1/allveg_rows_r1.json (cucumber, zucchini, carrot, onion, potato, garlic) on kitchen_mesh only (the all-vegetable rows have no placement
#   table; mailbox / droid2_270 refused). Rows file, output folder (allveg_r1/ceilings/) and name (ceiling_allveg_<veg>_<commit7>_kitchen_mesh_seed<S>.*)
#   changed; the judge (food_matrix_r1/ceiling_eval_bg_judge_food_r1.py, pinned to [0, 2]) and everything else are r2's. CT_SEL = the vegetable's
#   final selection (allveg_select_r2.sh: 23 train + 2 holdout); CT_META = the meta/elrobot_joint_state.json of the dataset the policy trains on.
#   run_eval_allveg_r1.sh requires this verdict to be PASS.
# usage: ceiling_allveg_r1.sh <veg> kitchen_mesh [--dry-run|--check]
set -u
H=$(cd "$(dirname "$0")" && pwd)
FOOD_KEY=${1:?row key}
BG=${2:?background: kitchen_mesh, mailbox or droid2_270}
DEMO_BG=kitchen_mesh  # the demonstrations' background: the replayed plan and its setup.json are this
MODE=${3:-}
FV=${LOGS}/onearm_dice_policy/food_matrix_r1  # the judge
ROWS=$H/allveg_rows_r1.json
PLACE_TABLE=$FV/food_bg_placements_r1.json
PLACE_TABLE_MD5=804b4dbff87ef5fb6346b81c9d696226
EXTRA=()
case "$BG" in
  kitchen_mesh) ;;
  mailbox|droid2_270) echo "background $BG: the all-vegetable rows have no placement table: kitchen_mesh only" >&2; exit 1 ;;
  *) echo "background $BG: kitchen_mesh only" >&2; exit 1 ;;
esac
FOOD_COMMITS_OK="9bcf90f3eeca081b3598c704a51020029b23ec1b b27d56a2e6be4be76fe8a23faee5d5f48e3accd8 436e58b6f1695247def0841436d2ff5bb5a56339"  # 436e58b (--food-albedo, r3 v2): teammate review PASS, teammate code PASS 12-10 22:4x  # b27d56a (teammate/food-presets): teammate review PASS 12-10 17:3x
read -r ROW_TREE ROW_COMMIT < <(python3 -I -c "import json,sys; r=json.load(open(sys.argv[1]))['rows'][sys.argv[2]]; print(r.get('tree') or '-', r.get('commit') or '-')" "$ROWS" "$FOOD_KEY") || { echo "no row $FOOD_KEY" >&2; exit 1; }
[ -n "${ROW_TREE:-}" ] || { echo "no row $FOOD_KEY" >&2; exit 1; }
if [ "$ROW_COMMIT" = - ]; then
  WT=${REPO}; RUN_SHA=9bcf90f3eeca081b3598c704a51020029b23ec1b
else
  case " $FOOD_COMMITS_OK " in *" $ROW_COMMIT "*) ;; *) echo "row $FOOD_KEY names commit $ROW_COMMIT, not in FOOD_COMMITS_OK" >&2; exit 4 ;; esac
  WT=$ROW_TREE; RUN_SHA=$ROW_COMMIT
fi
ET=${CT_ET:-$WT}
ET_SHA=a3b470ca8a06faa7710b638497c45caf14d8e98c
R=${LOGS}/tofu_policy
P=${LOGS}/one_arm_elrobot/placement
O=$H/ceilings_rep  # rep r2: never ceilings/ (run_eval_allveg_r*.sh requires exactly ONE ceiling_allveg_<key>_..._seed*.verdict.txt there; _rep names match that glob); CT_O ignored
VBROOT=${CT_VBROOT:-${LOGS}/background_video/bgswap/renders/default_root}
P1_USDZ_MD5=f33327ca536c4491ce1a7496f17f5198
S1=${LOGS}/onearm_dice_policy/train_prep_research2/s1
META=${CT_META:?CT_META = meta/elrobot_joint_state.json of the new dataset}
WRIST=$P/wrist_mount_real_20261208.json
WRIST_MD5=e65a0f4e118a0eea075895ba0df27bae
WRIST_FOCAL=17.07221546875
LOCK=${CT_LOCK:-${LOGS}/GPU_LOCK}
PY=${CT_PY:-${CONDA}/envs/simfoundry/bin/python}
JUDGE=${CT_JUDGE:-$FV/ceiling_eval_bg_judge_food_r1.py}
# the judge imports demo_selection / d3_smoke_judge / safety_verdict from CEILING_POLICY_DIR; its default (the dprime_eval worktree) exists only on ${SERVER}.
# 9bcf90f holds the same bytes of all three (md5 checked 12-10), so the runner's own commit is used, on every server.
# (CEILING_POLICY_DIR is set on the judge call itself, from $ET: the evaluation tools are the runner commit's)
KNIFE=v5b_visual
MAXMIN=20
RUN_MIN=12
S7=${RUN_SHA:0:7}

B=0
# the row: argument file, base, yaw (md5 pinned), as run_food_r1.sh checks them for the demonstrations
read -r ROW_ARGS ROW_AMD5 BASE ROW_BMD5 YAW ROW_YMD5 < <(python3 -I -c "import json,sys; r=json.load(open(sys.argv[1]))['rows'][sys.argv[2]]; print(r['args'], r['args_md5'], r['base'], r['base_md5'], r['yaw'], r['yaw_md5'])" "$ROWS" "$FOOD_KEY")
[ "$(md5sum "$ROW_ARGS" | cut -c1-32)" = "$ROW_AMD5" ] || { echo "argument file md5 mismatch ($ROW_ARGS)" >&2; exit 5; }
[ "$(md5sum "$BASE" | cut -c1-32)" = "$ROW_BMD5" ] || { echo "base md5 mismatch ($BASE)" >&2; exit 5; }
[ "$(md5sum "$YAW" | cut -c1-32)" = "$ROW_YMD5" ] || { echo "yaw md5 mismatch ($YAW)" >&2; exit 5; }
grep -qx -- "$BASE" "$ROW_ARGS" && grep -qx -- "$YAW" "$ROW_ARGS" || { echo "the argument file does not name the row's base and yaw" >&2; exit 5; }
BASE_SHA=$(sha256sum "$BASE" | cut -c1-64)
mapfile -t ROW_TOK < <(python3 -I - "$ROW_ARGS" "$KNIFE" "$BG" <<'PYEOF'
import sys
t = [l.rstrip("\n") for l in open(sys.argv[1]) if l.strip()]
def one(flag):
    if t.count(flag) != 1:
        sys.exit(f"{flag} appears {t.count(flag)} times in {sys.argv[1]}")
    return t.index(flag)
i = one("--mode")
if t[i + 1] != "dice":
    sys.exit(f"the argument file's --mode is {t[i + 1]!r}, not dice")
del t[i:i + 2]
if "--dice-board-gap-mm" in t:
    i = one("--dice-board-gap-mm"); del t[i:i + 2]
for f in ("--seeds", "--out", "--policy-port", "--episode-s", "--joint-state-meta", "--dice-eval", "--action-mode", "--dice-plan-only"):
    if f in t:
        sys.exit(f"the argument file holds {f}, which the ceiling sets")
for f, want in (("--knife", sys.argv[2]), ("--background", "kitchen_mesh")):
    i = one(f)
    if t[i + 1] != want:
        sys.exit(f"the argument file's {f} is {t[i + 1]!r}, not {want!r}")
if "--background-placement" in t or "--visual-background-root" in t:
    sys.exit("the argument file names a background placement or root: the ceiling sets them")
t[t.index("--background") + 1] = sys.argv[3]  # the demonstrations' kitchen_mesh -> the replayed background (r2)
for f in ("--material", "--food-shape", "--scene", "--dice"):
    one(f)
print("\n".join(t))
PYEOF
)
[ "${#ROW_TOK[@]}" -gt 10 ] || { echo "could not read the row's argument file" >&2; exit 1; }
tokv() { printf '%s\n' "${ROW_TOK[@]}" | grep -A"${2:-1}" -x -- "$1" | tail -n +2 | tr '\n' ' ' | sed 's/ $//'; }
ROW_DICE=$(tokv --dice 2); ROW_MAT=$(tokv --material); ROW_SHAPE=$(tokv --food-shape); ROW_SCENE=$(tokv --scene)
[ -z "$MODE" ] || [ "$MODE" = "--dry-run" ] || [ "$MODE" = "--check" ] || { echo "unknown option $MODE" >&2; exit 1; }

DEMOS=${CT_DEMOS:-${LOGS}/one_arm_elrobot/dice_runner/demos/demo_${S7}_${DEMO_BG}_${KNIFE}}

[ "$(git -C "$WT" rev-parse HEAD)" = "$RUN_SHA" ] && [ -z "$(git -C "$WT" status --porcelain)" ] || { echo "the runner worktree is not $RUN_SHA, clean" >&2; exit 4; }
[ "$(git -C "$ET" rev-parse HEAD)" = "$ET_SHA" ] || git -C "$ET" merge-base --is-ancestor "$ET_SHA" HEAD || { echo "eval-tools does not hold $ET_SHA" >&2; exit 4; }
[ -f "$META" ] || { echo "no meta $META" >&2; exit 6; }
[ -f "$JUDGE" ] || { echo "no judge $JUDGE" >&2; exit 6; }

SEL=${CT_SEL:?CT_SEL = the final selection json of the background}
[ -f "${SEL:-}" ] || { echo "no selection in $DEMOS" >&2; exit 6; }

# Pick smallest-seed accepted train row and verify demo setup.json matches our background & flags
read -r SEED NPZ < <("$PY" -I - "$SEL" "$B" "$DEMO_BG" "$VBROOT" "$P1_USDZ_MD5" "$WRIST_MD5" "$WRIST_FOCAL" "$RUN_SHA" "$ROW_DICE" "$ROW_MAT" "$ROW_SHAPE" "$ROW_SCENE" "$BASE" "$YAW" <<'PYEOF'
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
row = dict(dice=[int(x) for x in sys.argv[9].split()], material=sys.argv[10], food_shape=sys.argv[11], scene=sys.argv[12], robot_base_json=sys.argv[13], tofu_yaw_file=sys.argv[14])
got = {k: args.get(k) for k in row}
if got != row or args.get("food_footprint_mm") is not None or args.get("food_height") is not None:
    sys.exit(f"{setup_p}: not this food row's demonstration: {got!r} vs row {row!r} (footprint {args.get('food_footprint_mm')!r} height {args.get('food_height')!r})")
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
REP=${CT_REP:?CT_REP = repeat number 1-9 (rep r1)}; [[ "$REP" =~ ^[1-9]$ ]] || { echo "CT_REP must be 1-9" >&2; exit 1; }
NAME=ceiling_allveg_${FOOD_KEY}_${S7}_${BG}_seed${SEED}_rep$REP  # rep r1: repeat number in the name; the main verdict file (no _rep) is never written here

build_args() {  # PORT OUT_DIR
  ARGS=(--mode policy --dice-eval --action-mode joint --joint-state-meta "$META" --episode-s "$E" --policy-port "$1" --seeds "$SEED" 1 "${ROW_TOK[@]}" "${EXTRA[@]}" --out "$2")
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
LOCKLINE="teammate | 모든 야채 천장 $FOOD_KEY $BG(정책 모드 1) $S7 seed$SEED | start $(date +%H:%M) | max $MAXMIN min"
if ! ( set -o noclobber; echo "$LOCKLINE" > "$LOCK" ) 2>/dev/null; then
  echo "GPU_LOCK held: $(cat "$LOCK" 2>/dev/null)" >&2
  exit 2
fi
SERVER=
trap '[ "$(cat "$LOCK" 2>/dev/null)" = "$LOCKLINE" ] && rm -f "$LOCK"; [ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null' EXIT

PORT=$("$PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
build_args "$PORT" "$O/$NAME"
L="$O/$NAME.log"
echo "food $FOOD_KEY args $ROW_ARGS md5 $ROW_AMD5 ceiling $BG (b=$B) runner $RUN_SHA eval-tools $(git -C "$ET" rev-parse HEAD) knife $KNIFE seed $SEED episode_s $E port $PORT start $(date +%F_%T)" > "$L"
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
