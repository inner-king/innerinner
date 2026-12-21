#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# r2 rows (teammate 12-19 01:4x, PLAN §4 fixes): the only change from the previous version is the rows file allveg_rows_r1.json -> allveg_rows_r2.json (r1 rows unchanged + "<veg>_gap2" rows).
# ElRobot dicing policy evaluation on one background, r6 (preserves EVERY guard of run_eval_r5.sh,
# restores hardcoded EVAL_SHA without env override, and requires >=24 GiB available RAM for local
# CPU PEFT servers; leaves r2/r3/r4/r5 untouched).
#
# Usage:
#   run_eval_food_r1.sh ROW_KEY WORKTREE BACKGROUND CKPT DATASET_ROOT E_JSON KNIFE [OPTIONS]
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
# FOOD MATRIX r1 (teammate, 12-10; FOOD_MATRIX_PILOT_r2): the box stand-in's evaluation for one food = one row of food_matrix_r1/food_rows_r1.json (first
#   argument ROW_KEY). The runner's food, scene, base, yaw, materials, wrist camera and dice come from the row's own argument file (md5 pinned by the row, the
#   same file the demonstrations ran): runner_args = the evaluation's policy-mode flags + that file without its two demonstration-only items (--mode dice and
#   --dice-board-gap-mm V, which the runner refuses outside --mode dice). So the options that set food, dice or materials are refused here (the row decides them).
#   E must be food_episode_s/v1 of this row (food_episode_s_r1.py); the row's food ceiling verdict (ceiling_food_r1.sh, food_matrix_r1/ceilings/) must be PASS
#   before a run; output under food_matrix_r1/evals/<ROW_KEY>. The policy server python from FOOD_LPY.
# FOOD UNSEEN BACKGROUNDS r2 (teammate, 12-11; FOOD_UNSEEN_BG_r1_ko.md 3a4a41c6): r1 on kitchen_mesh, mailbox (B, seeds 2900-2919) or droid2_270 (D', 4900-4919).
#   The row's argument file must still say --background kitchen_mesh (its demonstrations'); the evaluation replaces that one value with BACKGROUND. A replaced
#   background's placement is the row's own (food_bg_placements_r1.json, md5 pinned below: the same rule v1.4 and writer as the tofu bg_placement_v9e files, from
#   the row's base and scene, whose sha256 the runner checks), passed as --background-placement (r1 built EXTRA and never passed it). The ceiling is the row's
#   food ceiling of that background (ceiling_food_r2.sh, food_matrix_r1/ceilings/ceiling_food_<key>_<commit7>_<BG>_seed*), never the tofu ceilingB/ceilingDp.
#   kitchen_p1 and droid1_norobot are refused. Everything else is r1.
# r3 (teammate 12-11 10:5x, teammate: the 13:30 deadline): r2 plus --seed-start S, which runs ONE chunk of 10 seeds S..S+9 of the background's 20
#   (S = FIRST or FIRST + 10, FIRST = 1000 x b + 900), into its own folder <the r2 folder>_part<S> (eval.log ends "end: 10 episodes of <BG>"), so the two
#   halves of one cell can run on two servers with the same checkpoint and arguments. Without --seed-start: r2 exactly. The two parts' chunk_<S> folders
#   together are the cell's 20 episodes (each part refuses an existing folder of its own name; the cell's full r2 folder is not created).
# ALL VEGETABLES r1 (teammate 12-18, teammate's request; PLAN_demo_r1_ko.md 2d7b891e): food r3 (run_eval_food_r3.sh 8e647696) for one row of
#   allveg_r1/allveg_rows_r1.json (cucumber, zucchini, carrot, onion, potato, garlic), kitchen_mesh only (no placement table for these rows).
#   Changed: the rows file; E = allveg_episode_s/v1 of this row (allveg_episode_s_r1.py, written by allveg_select_r2.sh) whose common.commit is the
#   selection tool's (SEL_COMMITS_OK) and whose runner_commit is the row's; the ceiling = allveg_r1/ceilings/ceiling_allveg_<key>_<row commit7>_kitchen_mesh_seed*
#   (ceiling_allveg_r1.sh), named by the row's commit (r3 named it by the E file's commit, which was the runner's there); output allveg_r1/evals/<key> (on /).
#   Two optional server hooks, nothing else:
#     --server-script PATH   the policy server = "$LPY" PATH "$WT" <policy_server.py's arguments>, with SERVER_PRECISION_JSON=$D/server_precision.json in its
#                            environment (the script writes it once after its first inference); PATH and its sha256 go into eval.log and server_hook.json.
#     --server-env 'K=V ...' variables for the server process only (no spaces inside a value); the ones this script sets itself are refused
#                            (HF_HUB_OFFLINE, HF_HUB_CACHE: use --hf-hub-cache, CUDA_VISIBLE_DEVICES, OMP/MKL/OPENBLAS_NUM_THREADS, SERVER_PRECISION_JSON).
#   Without both: r3's server command (policy_server.py) and environment. --remote-port with either hook is refused.
# usage: run_eval_allveg_r1.sh VEG WORKTREE kitchen_mesh CKPT DATASET_ROOT E_JSON KNIFE [OPTIONS]
# r2 (teammate 12-18 23:xx, teammate's request after teammate's review item A): r1 (0d243b77) plus --per-chunk-min N (positive integer, default 75 = r1):
#   the timeout of each 10-seed chunk in minutes (r1's fixed PER_CHUNK_MIN; a slow policy over 75 min lost the whole chunk, rc 124 -> exit 9, as in
#   DP_P1_TIMEOUT_NOTE 12-10). Written to eval.log ("per_chunk_min N") and eval_run.json ("per_chunk_min"). The GPU_LOCK line's max = the larger of
#   r1's 150 and N x chunks (75 x 2 = 150, so r1's line without the option). Without the option: r1 exactly.
# usage: run_eval_allveg_r3.sh VEG WORKTREE kitchen_mesh CKPT DATASET_ROOT E_JSON KNIFE [OPTIONS]
# r4 (teammate 12-19 15:xx; teammate's rule (i) after the zucchini ceiling FAIL; RULE_zucchini_ceiling_rep_r1_ko.md 7e6da8a6): r3 (f5066e9a) with one
#   change in ceiling_ok, for any vegetable: when the row's ONE original verdict in allveg_r1/ceilings/ starts with FAIL, the ceiling counts as passed only
#   if ceilings_rep/ceiling_allveg_<key>_<commit7>_<BG>_rep_result.json (ceiling_rep_result_r1.py) names the rule file whose md5 is REP_RULE_MD5 (pinned
#   here, and the file itself must still have it), and the repeat verdict files in ceilings_rep/ (re-read here, not taken from the json) are exactly 5
#   repeats of the original's seed with PASS >= 3. Then it prints "CEILING_BASIS: original FAIL + repeats n/5 ..." (stdout of --check-ceiling, and
#   one line in eval.log). Anything else is refused as in r3 (rc 10). An original PASS: r3 exactly (no line written). The judge is not touched.
# usage: run_eval_allveg_r4.sh VEG WORKTREE kitchen_mesh CKPT DATASET_ROOT E_JSON KNIFE [OPTIONS]
set -u
FOOD_KEY=${1:-}; shift || true
FV=${LOGS}/onearm_dice_policy/allveg_r1

[ -n "$FOOD_KEY" ] && [ $# -ge 6 ] || { echo "usage: $0 ROW_KEY WORKTREE BACKGROUND CKPT DATASET_ROOT E_JSON KNIFE [OPTIONS]" >&2; exit 1; }
WT=$1; BG=$2; CKPT=$3; DS=$4; EJ=$5; KNIFE=$6
shift 6

DRY=""
SEED_START=""
KNIFE_MAT=""
ROBOT_MAT=""
N_ACTION_STEPS=""
TASK_STR=""
SERVER_DEVICE=""
HF_CACHE=${RUN_EVAL_HF_CACHE:-${LOGS}/tofu_policy/hf_cache}
BASE_MODEL_PATH=""
REMOTE_PORT=""
SERVER_CPUS="12-13"
SERVER_THREADS="2"
READY_TIMEOUT_S="120"
SERVER_SCRIPT=""
SERVER_ENV=""
PER_CHUNK_OPT=75
POSTHOC_CPUS="22-23"  # E-cores on i9-12900K so safety_posthoc never collides with P-cores (0,2,...,14)

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run|--check-ceiling|--check-ckpt) DRY="$1"; shift ;;
    --n-action-steps) N_ACTION_STEPS=${2:?missing --n-action-steps}; shift 2 ;;
    --task) TASK_STR=${2:?missing --task}; shift 2 ;;
    --device) SERVER_DEVICE=${2:?missing --device}; shift 2 ;;
    --hf-hub-cache) HF_CACHE=${2:?missing --hf-hub-cache}; shift 2 ;;
    --base-model-path) BASE_MODEL_PATH=${2:?missing --base-model-path}; shift 2 ;;
    --remote-port) REMOTE_PORT=${2:?missing --remote-port}; shift 2 ;;
    --knife-material|--robot-material|--dice|--food-height|--food-footprint-mm|--wrist-mount-json|--wrist-focal-mm|--wrist-render-16-9-resize|--top-camera|--material)
      echo "refused: $1 comes from the row's argument file (allveg_rows_r2.json $FOOD_KEY), not from an option" >&2; exit 1 ;;
    --server-cpus) SERVER_CPUS=${2:?missing --server-cpus}; shift 2 ;;
    --server-threads) SERVER_THREADS=${2:?missing --server-threads}; shift 2 ;;
    --ready-timeout-s) READY_TIMEOUT_S=${2:?missing --ready-timeout-s}; shift 2 ;;
    --posthoc-cpus) POSTHOC_CPUS=${2:?missing --posthoc-cpus}; shift 2 ;;
    --seed-start) SEED_START=${2:?missing --seed-start}; shift 2 ;;
    --server-script) SERVER_SCRIPT=${2:?missing --server-script}; shift 2 ;;
    --server-env) SERVER_ENV=${2?missing --server-env}; shift 2 ;;
    --per-chunk-min) PER_CHUNK_OPT=${2:?missing --per-chunk-min}; shift 2 ;;
    *) echo "error: unknown option: $1" >&2; exit 1 ;;
  esac
done

[[ "$SERVER_CPUS" =~ ^[0-9,-]+$ ]] || { echo "error: invalid --server-cpus: $SERVER_CPUS" >&2; exit 1; }
[[ "$POSTHOC_CPUS" =~ ^[0-9,-]+$ ]] || { echo "error: invalid --posthoc-cpus: $POSTHOC_CPUS" >&2; exit 1; }
[[ "$SERVER_THREADS" =~ ^[1-9][0-9]*$ ]] || { echo "error: --server-threads must be positive int (got $SERVER_THREADS)" >&2; exit 1; }
[[ "$READY_TIMEOUT_S" =~ ^[1-9][0-9]*$ ]] || { echo "error: --ready-timeout-s must be positive int (got $READY_TIMEOUT_S)" >&2; exit 1; }
[[ "$PER_CHUNK_OPT" =~ ^[1-9][0-9]*$ ]] || { echo "error: --per-chunk-min must be positive int (got $PER_CHUNK_OPT)" >&2; exit 1; }
SENV=(); read -r -a SENV <<< "$SERVER_ENV"
for kv in "${SENV[@]}"; do
  [[ "$kv" =~ ^[A-Za-z_][A-Za-z0-9_]*=.*$ ]] || { echo "refused: --server-env item $kv is not K=V" >&2; exit 1; }
  case "${kv%%=*}" in HF_HUB_OFFLINE|HF_HUB_CACHE|CUDA_VISIBLE_DEVICES|OMP_NUM_THREADS|MKL_NUM_THREADS|OPENBLAS_NUM_THREADS|SERVER_PRECISION_JSON)
    echo "refused: --server-env sets ${kv%%=*}, which this script sets itself" >&2; exit 1 ;; esac
done
SERVER_SCRIPT_SHA=
if [ -n "$SERVER_SCRIPT" ]; then
  SERVER_SCRIPT=$(realpath -e -- "$SERVER_SCRIPT" 2>/dev/null) && [ -f "$SERVER_SCRIPT" ] || { echo "refused: --server-script is not a file" >&2; exit 1; }
  SERVER_SCRIPT_SHA=$(sha256sum "$SERVER_SCRIPT" | cut -c1-64)
fi
if [ -n "$REMOTE_PORT" ] && { [ -n "$SERVER_SCRIPT" ] || [ "${#SENV[@]}" -gt 0 ]; }; then
  echo "refused: --remote-port uses a server started elsewhere: --server-script / --server-env do not apply" >&2; exit 1
fi

CEIL_DIR=${RUN_EVAL_CEIL_DIR:-${LOGS}/one_arm_elrobot/dice_runner/policy_runs}
EVAL_SHA="9bcf90f3eeca081b3598c704a51020029b23ec1b"  # hardcoded pinned: the commit the realwrist demonstrations were run from (runner + eval tools, one commit)
# food: a row may name its own tree + commit (food_rows_r1.json "commit", the B rows' material presets); only commits in this hardcoded list are accepted
SEL_COMMITS_OK="de0c914802ba377c20f622140d38f53a8f4b697d"  # the selection tool's commits an E file may name (teammate/allveg-quota)
FOOD_COMMITS_OK="9bcf90f3eeca081b3598c704a51020029b23ec1b b27d56a2e6be4be76fe8a23faee5d5f48e3accd8 436e58b6f1695247def0841436d2ff5bb5a56339"  # 436e58b (--food-albedo, r3 v2): teammate review PASS, teammate code PASS 12-10 22:4x  # b27d56a (teammate/food-presets): teammate review PASS 12-10 17:3x
[ -n "$KNIFE" ] && [ "$KNIFE" != "--dry-run" ] && [ "$KNIFE" != "--check-ceiling" ] || { echo "KNIFE is required" >&2; exit 1; }
DICE_TASK="dice the tofu on the board into a grid of cubes"
N=20
CHUNK=10
MAXMIN=150
PER_CHUNK_MIN=$PER_CHUNK_OPT  # r2: --per-chunk-min (default 75 = r1)
R=${LOGS}/tofu_policy
P=${LOGS}/one_arm_elrobot/placement
PL=${LOGS}/onearm_dice_policy/bg_placement_v9e
O=$FV/evals/$FOOD_KEY
VBROOT=${LOGS}/background_video/bgswap/renders/default_root
LOCK=${LOGS}/GPU_LOCK
PY=${CONDA}/envs/simfoundry/bin/python
LPY=${FOOD_LPY:-$R/envs/lerobot/bin/python}
# the row: its argument file (md5 pinned), base and yaw (md5 pinned, and named by the file), as run_food_r1.sh checks them for the demonstrations
ROW=$("$PY" -I - "$FV/allveg_rows_r2.json" "$FOOD_KEY" <<'PYEOF'
import json, sys
rows = json.load(open(sys.argv[1]))["rows"]
r = rows.get(sys.argv[2])
if r is None:
    sys.exit(f"refused: no row {sys.argv[2]!r} in allveg_rows_r2.json (rows: {sorted(rows)})")
print(r["args"], r["args_md5"], r["base"], r["base_md5"], r["yaw"], r["yaw_md5"])
PYEOF
) || exit 1
read -r ROW_ARGS ROW_AMD5 BASE ROW_BMD5 YAW ROW_YMD5 <<< "$ROW"
ROW_COMMIT=$("$PY" -I -c "import json,sys; print(json.load(open(sys.argv[1]))['rows'][sys.argv[2]].get('commit') or '')" "$FV/allveg_rows_r2.json" "$FOOD_KEY")
if [ -n "$ROW_COMMIT" ]; then
  case " $FOOD_COMMITS_OK " in *" $ROW_COMMIT "*) EVAL_SHA=$ROW_COMMIT ;; *) echo "refused: row $FOOD_KEY names commit $ROW_COMMIT, not in FOOD_COMMITS_OK" >&2; exit 4 ;; esac
fi
[ "$(md5sum "$ROW_ARGS" | cut -c1-32)" = "$ROW_AMD5" ] || { echo "refused: argument file md5 mismatch ($ROW_ARGS)" >&2; exit 5; }
[ "$(md5sum "$BASE" | cut -c1-32)" = "$ROW_BMD5" ] || { echo "refused: base md5 mismatch ($BASE)" >&2; exit 5; }
[ "$(md5sum "$YAW" | cut -c1-32)" = "$ROW_YMD5" ] || { echo "refused: yaw md5 mismatch ($YAW)" >&2; exit 5; }
grep -qx -- "$BASE" "$ROW_ARGS" && grep -qx -- "$YAW" "$ROW_ARGS" || { echo "refused: the argument file does not name the row's base and yaw" >&2; exit 5; }
# the demonstrations' tokens minus the two dice-mode-only items; the file must hold exactly one of each and nothing that the evaluation sets itself
mapfile -t ROW_TOK < <("$PY" -I - "$ROW_ARGS" "$KNIFE" "$BG" <<'PYEOF'
import sys
t = [l.rstrip("\n") for l in open(sys.argv[1]) if l.strip()]
def one(flag):
    if t.count(flag) != 1:
        sys.exit(f"refused: {flag} appears {t.count(flag)} times in {sys.argv[1]}")
    return t.index(flag)
i = one("--mode")
if t[i + 1] != "dice":
    sys.exit(f"refused: the argument file's --mode is {t[i + 1]!r}, not dice")
del t[i:i + 2]
if "--dice-board-gap-mm" in t:
    i = one("--dice-board-gap-mm"); del t[i:i + 2]
for f in ("--seeds", "--out", "--policy-port", "--episode-s", "--joint-state-meta", "--dice-eval", "--action-mode", "--dice-plan-only"):
    if f in t:
        sys.exit(f"refused: the argument file holds {f}, which the evaluation sets")
for f, want in (("--knife", sys.argv[2]), ("--background", "kitchen_mesh")):
    i = one(f)
    if t[i + 1] != want:
        sys.exit(f"refused: the argument file's {f} is {t[i + 1]!r}, not {want!r}")
if "--background-placement" in t or "--visual-background-root" in t:
    sys.exit("refused: the argument file names a background placement or root: the evaluation sets them")
t[t.index("--background") + 1] = sys.argv[3]  # the demonstrations' kitchen_mesh -> the evaluated background (r2)
for f in ("--material", "--food-shape", "--scene", "--dice"):
    one(f)
print("\n".join(t))
PYEOF
) || exit 1
[ "${#ROW_TOK[@]}" -gt 10 ] || { echo "refused: could not read the row's argument file" >&2; exit 1; }
FOOD_MAT=$(printf '%s\n' "${ROW_TOK[@]}" | grep -A1 -x -- --material | tail -1)
KNIFE_MAT=$(printf '%s\n' "${ROW_TOK[@]}" | grep -A1 -x -- --knife-material | tail -1)
ROBOT_MAT=$(printf '%s\n' "${ROW_TOK[@]}" | grep -A1 -x -- --robot-material | tail -1)

PLACE=; PLACE_SHA=; CEIL_TAG=
food_place() {  # the row's placement for $BG from the md5-pinned table: "path sha256"
  [ "$(md5sum "$PLACE_TABLE" | cut -c1-32)" = "$PLACE_TABLE_MD5" ] || { echo "refused: $PLACE_TABLE md5 != pinned $PLACE_TABLE_MD5" >&2; return 1; }
  "$PY" -I -c "import json,sys; e=json.load(open(sys.argv[1]))['rows'][sys.argv[2]][sys.argv[3]]; print(e['path'], e['sha256'])" "$PLACE_TABLE" "$FOOD_KEY" "$BG" \
    || { echo "refused: no $BG placement for row $FOOD_KEY in $PLACE_TABLE" >&2; return 1; }
}
case "$BG" in kitchen_mesh) ;; *) echo "refused: an all-vegetable row is evaluated on kitchen_mesh only (got $BG)" >&2; exit 1 ;; esac
PLACE_TABLE=$FV/food_bg_placements_r1.json
PLACE_TABLE_MD5=804b4dbff87ef5fb6346b81c9d696226
case "$BG" in
  kitchen_mesh) B=0; EXTRA=() ;;
  kitchen_p1) B=1; EXTRA=(--visual-background-root "$VBROOT") ;;
  mailbox)
    B=2
    read -r PLACE PLACE_SHA < <(food_place) || exit 5
    EXTRA=(--background-placement "$PLACE")
    ;;
  droid1_norobot)
    B=3; CEIL_TAG=ceilingC
    PLACE=${RUN_EVAL_PLACE_OVERRIDE:-$PL/bg_placement_C_droid1_norobot_v9e.json}
    PLACE_SHA=e5db361bc49f9c478f1bdff8d66650d90c7d1434911d67bde00be8cee4ee0f38
    EXTRA=(--background-placement "$PLACE")
    ;;
  droid2_270)
    B=4
    read -r PLACE PLACE_SHA < <(food_place) || exit 5
    EXTRA=(--background-placement "$PLACE")
    ;;
  *) echo "unknown background $BG (kitchen_mesh, kitchen_p1, mailbox, droid1_norobot, droid2_270)" >&2; exit 1 ;;
esac

if [ -n "$PLACE" ]; then
  [ -f "$PLACE" ] || { echo "$BG: missing placement file $PLACE" >&2; exit 5; }
  GOT_PLACE_SHA=$(sha256sum "$PLACE" | cut -c1-64)
  [ "$GOT_PLACE_SHA" = "$PLACE_SHA" ] || { echo "$BG: placement sha256 $GOT_PLACE_SHA != pinned $PLACE_SHA ($PLACE)" >&2; exit 5; }
fi

REP_RULE_MD5=7e6da8a640d91462731f1535cf22a6d9  # r4: RULE_zucchini_ceiling_rep_r1_ko.md
rep_ok() {  # r4: <original verdict file>: the repeats of an original FAIL (teammate's rule (i)); prints CEILING_BASIS and returns 0 when they pass
  "$PY" -I - "$FV" "$FOOD_KEY" "${EVAL_SHA:0:7}" "$BG" "$1" "$REP_RULE_MD5" <<'PYEOF'
import glob, hashlib, json, os, re, sys
fv, key, c7, bg, orig, pin = sys.argv[1:7]
def no(why):
    print(f"{key}: original ceiling FAIL and the repeats do not pass: {why}", file=sys.stderr); sys.exit(1)
rj = f"{fv}/ceilings_rep/ceiling_allveg_{key}_{c7}_{bg}_rep_result.json"
if not os.path.isfile(rj):
    no(f"no repeat result file {rj}")
j = json.load(open(rj))
if j.get("schema") != "ceiling_rep_result/v1" or (j.get("key"), j.get("commit7"), j.get("bg")) != (key, c7, bg):
    no(f"{rj} is not this row's repeat result")
if j.get("rule_md5") != pin or not os.path.isfile(j.get("rule_file", "")) or hashlib.md5(open(j["rule_file"], "rb").read()).hexdigest() != pin:
    no(f"rule md5 is not the pinned {pin} (json {j.get('rule_md5')}, file {j.get('rule_file')})")
m = re.search(r"_seed(\d+)\.verdict\.txt$", orig)
if not m or j.get("seed") != int(m.group(1)) or os.path.abspath(j.get("original_verdict", "")) != os.path.abspath(orig):
    no("the repeat result names another original verdict or seed")
seed = int(m.group(1))
files = sorted(glob.glob(f"{fv}/ceilings_rep/ceiling_allveg_{key}_{c7}_{bg}_seed*_rep*.verdict.txt"))
if sorted(os.path.abspath(r["file"]) for r in j.get("repeats", [])) != [os.path.abspath(f) for f in files]:
    no("the repeat verdict files on disk are not the ones the result file lists")
words = []
for f in files:
    if not re.search(rf"_seed{seed}_rep[0-9]\.verdict\.txt$", f):
        no(f"{f} is not a repeat of seed {seed}")
    w = (open(f).readline().split() or [""])[0]
    if w not in ("PASS", "FAIL"):
        no(f"{f} starts with {w!r}")
    words.append(w)
if len(words) != 5:
    no(f"{len(words)} repeats with a verdict, the rule needs 5")
n = words.count("PASS")
if n < 3:
    no(f"{n}/5 PASS, the rule needs 3")
print(f"CEILING_BASIS: original FAIL ({os.path.basename(orig)}) + repeats {n}/5 PASS (rule md5 {pin}, result {os.path.basename(rj)} md5 {hashlib.md5(open(rj, 'rb').read()).hexdigest()})")
PYEOF
}
ceiling_ok() {  # food: the row's own ceiling (ceiling_food_r1.sh) of e.json common.commit, exactly one verdict, PASS
  if [ -z "$CEIL_TAG" ]; then
    [ -n "${E_COMMIT:-}" ] && [ "$E_COMMIT" != None ] || { echo "$FOOD_KEY: the E file has no common.commit to name the ceiling by" >&2; return 10; }
    local fc fl
    mapfile -t fc < <(ls "$FV/ceilings/ceiling_allveg_${FOOD_KEY}_${EVAL_SHA:0:7}_${BG}_seed"*.verdict.txt 2>/dev/null)
    [ "${#fc[@]}" -eq 1 ] || { echo "$FOOD_KEY: ${#fc[@]} ceiling verdicts ($FV/ceilings/ceiling_allveg_${FOOD_KEY}_${EVAL_SHA:0:7}_${BG}_seed*.verdict.txt): expected 1" >&2; return 10; }
    fl=$(head -n 1 "${fc[0]}" 2>/dev/null)
    case "$fl" in
      PASS*) return 0 ;;
      FAIL*) rep_ok "${fc[0]}" && return 0; echo "$FOOD_KEY: the food ceiling did not pass (${fc[0]}): $fl" >&2; return 10 ;;  # r4
      *) echo "$FOOD_KEY: the food ceiling did not pass (${fc[0]}): $fl" >&2; return 10 ;;
    esac
  fi
  [ -n "${E_COMMIT:-}" ] && [ "$E_COMMIT" != None ] || { echo "$BG: the e.json has no common.commit to name the ceiling by" >&2; return 10; }
  local c=${E_COMMIT:0:7} fs first_line
  mapfile -t fs < <(ls "$CEIL_DIR"/"${CEIL_TAG}_${c}_${BG}_seed"*.verdict.txt 2>/dev/null)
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
[ "${E_SCHEMA:-}" = allveg_episode_s/v1 ] || { echo "refused: $EJ is not allveg_episode_s/v1" >&2; exit 1; }
case " $SEL_COMMITS_OK " in *" ${E_COMMIT:-none} "*) ;; *) echo "refused: $EJ names selection commit ${E_COMMIT:-none}, not in SEL_COMMITS_OK" >&2; exit 1 ;; esac
[ "$("$PY" -I -c "import json,sys; print(json.load(open(sys.argv[1])).get('runner_commit'))" "$EJ")" = "$EVAL_SHA" ] || { echo "refused: $EJ is not of the row's runner commit $EVAL_SHA" >&2; exit 1; }
[ "$("$PY" -I -c "import json,sys; print(json.load(open(sys.argv[1])).get('food_key'))" "$EJ")" = "$FOOD_KEY" ] || { echo "refused: $EJ is not row $FOOD_KEY's" >&2; exit 1; }
[ "$E_KNIFE" = "$KNIFE" ] || { echo "refused: e.json knife $E_KNIFE != $KNIFE" >&2; exit 1; }

META_SHA=$(sha256sum "$META" | cut -c1-64)
TC_SHA=$(sha256sum "$CKPT/train_config.json" | cut -c1-64)
E_SHA=$(sha256sum "$EJ" | cut -c1-64)
CK_MD5=$(md5sum "$WEIGHT_FILE" | cut -c1-32)
SHA=$(git -C "$WT" rev-parse HEAD)
S7=${SHA:0:7}
FIRST=$((1000 * B + 900))
MAT_TAG="_${FOOD_KEY}"
D=$O/eval_${S7}_${BG}_${KNIFE}${MAT_TAG}_${CK_MD5:0:8}
if [ -n "$SEED_START" ]; then  # r3: one chunk of the cell
  [ "$SEED_START" = "$FIRST" ] || [ "$SEED_START" = "$((FIRST + CHUNK))" ] || { echo "refused: --seed-start $SEED_START is not $FIRST or $((FIRST + CHUNK)) ($BG)" >&2; exit 1; }
  [ -e "$D" ] && { echo "refused: the cell's full folder $D exists: not split afterwards" >&2; exit 3; }
  FIRST=$SEED_START; N=$CHUNK; D=${D}_part$SEED_START
fi
LOCKMAX=$((PER_CHUNK_MIN * ((N + CHUNK - 1) / CHUNK))); [ "$LOCKMAX" -gt "$MAXMIN" ] && MAXMIN=$LOCKMAX  # r2

chunk_files() {
  local s; for ((s = $1; s < $1 + $2; s++)); do printf 'ep_%05d.json\n' "$s"; done
}

runner_args() {  # the evaluation's flags + the row's argument file (no path in it holds a space: checked below)
  echo --mode policy --dice-eval --action-mode joint --joint-state-meta "$META" --episode-s "$E_S" --policy-port "$3" --seeds "$1" "$2" "${ROW_TOK[@]}" "${EXTRA[@]}"
}
for t in "${ROW_TOK[@]}"; do case "$t" in *[[:space:]]*) echo "refused: an argument holds whitespace ($t)" >&2; exit 1 ;; esac; done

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
  echo "SERVER_HOOK: script=${SERVER_SCRIPT:-policy_server.py} sha256=${SERVER_SCRIPT_SHA:-none} env=[${SENV[*]}]"
  echo "CHUNK_TIMEOUT: per_chunk_min=$PER_CHUNK_MIN lock_max_min=$MAXMIN"
  echo "SERVER_CPU_CFG: cpus=$SERVER_CPUS threads=$SERVER_THREADS ready_timeout_s=$READY_TIMEOUT_S posthoc_cpus=$POSTHOC_CPUS"
  echo "RUNNER_ARGS_SAMPLE: $(runner_args "$FIRST" "$CHUNK" "${REMOTE_PORT:-PORT}")"
  exit 0
fi

CEIL_BASIS=$(ceiling_ok) || exit 10  # r4: its stdout is empty for an original PASS
[ -n "$CEIL_BASIS" ] && echo "$CEIL_BASIS"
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
LOCKLINE="teammate | 모든 야채 평가 $FOOD_KEY $BG ($KNIFE${MAT_TAG}, ckpt ${CK_MD5:0:8}) $N개 $S7 | start $(date +%H:%M) | max $MAXMIN min"
if ! ( set -o noclobber; echo "$LOCKLINE" > "$LOCK" ) 2>/dev/null; then
  echo "GPU_LOCK held: $(cat "$LOCK")" >&2; exit 2
fi
SERVER=; SAFETY_PIDS=()
trap '[ "$(cat "$LOCK" 2>/dev/null)" = "$LOCKLINE" ] && rm -f "$LOCK"; [ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null' EXIT

SUMMARY=$D/eval.log
echo "food $FOOD_KEY material $FOOD_MAT args $ROW_ARGS md5 $ROW_AMD5 commit $SHA bg $BG b $B knife $KNIFE knife_mat=${KNIFE_MAT:-none} robot_mat=${ROBOT_MAT:-none} policy_type=$POLICY_TYPE is_peft=$IS_PEFT ckpt $CKPT md5 $CK_MD5 dataset_match=$DATASET_MATCH_MODE script_pid $$ start $(date +%F_%T)" >> "$SUMMARY"
echo "lock: $(cat "$LOCK")" >> "$SUMMARY"
echo "per_chunk_min $PER_CHUNK_MIN lock_max_min $MAXMIN" >> "$SUMMARY"
[ -n "$CEIL_BASIS" ] && echo "ceiling_basis $CEIL_BASIS" >> "$SUMMARY"  # r4: only for an original FAIL passed by its repeats
echo "server_hook script=${SERVER_SCRIPT:-policy_server.py} sha256=${SERVER_SCRIPT_SHA:-none} env=[${SENV[*]}]" >> "$SUMMARY"

if [ -n "$REMOTE_PORT" ]; then
  PORT="$REMOTE_PORT"
  echo "using remote policy server port $PORT" >> "$SUMMARY"
else
  PORT=$("$PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  SPRE=("${SENV[@]}")
  if [ -n "$SERVER_SCRIPT" ]; then
    SRV_CMD=("$LPY" "$SERVER_SCRIPT" "$WT" --ckpt "$CKPT" --port "$PORT" --device "$SERVER_DEVICE")
    SPRE+=(SERVER_PRECISION_JSON="$D/server_precision.json")
    "$PY" -I -c "import json,sys; json.dump({'server_script': sys.argv[1], 'sha256': sys.argv[2], 'server_env': sys.argv[3].split(), 'precision_json': sys.argv[4]}, open(sys.argv[5], 'w'), indent=1)" \
      "$SERVER_SCRIPT" "$SERVER_SCRIPT_SHA" "${SENV[*]}" "$D/server_precision.json" "$D/server_hook.json"
  else
    SRV_CMD=("$LPY" "$WT/scripts/cutting/policy/policy_server.py" --ckpt "$CKPT" --port "$PORT" --device "$SERVER_DEVICE")
  fi
  [ -n "$N_ACTION_STEPS" ] && SRV_CMD+=(--n-action-steps "$N_ACTION_STEPS")
  [ -n "$TASK_STR" ] && SRV_CMD+=(--task "$TASK_STR")
  [ -n "$BASE_MODEL_PATH" ] && SRV_CMD+=(--base-model-path "$BASE_MODEL_PATH")
  if [ "$SERVER_DEVICE" = "cpu" ]; then
    env "${SPRE[@]}" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS="$SERVER_THREADS" MKL_NUM_THREADS="$SERVER_THREADS" OPENBLAS_NUM_THREADS="$SERVER_THREADS" \
      HF_HUB_OFFLINE=1 HF_HUB_CACHE="$HF_CACHE" \
      taskset -c "$SERVER_CPUS" "${SRV_CMD[@]}" > "$D/server.log" 2>&1 &
  else
    env "${SPRE[@]}" HF_HUB_OFFLINE=1 HF_HUB_CACHE="$HF_CACHE" "${SRV_CMD[@]}" > "$D/server.log" 2>&1 &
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
  'dataset_match_mode': sys.argv[24], 'food_key': sys.argv[25], 'food_args': {'path': sys.argv[26], 'md5': sys.argv[27]},
  'per_chunk_min': int(sys.argv[28])
}, open(sys.argv[12], 'w'), indent=1)" \
    "$BG" "$B" "$CKPT" "$CK_MD5" "$EJ" "$E_SHA" "$E_S" "$start" "$n" "$SHA" "$KNIFE" "$C/eval_run.json" \
    "$TC_STEPS" "$TC_SHA" "$DS/dice_base" "$META" "$META_SHA" "$POLICY_TYPE" "$IS_PEFT" "$KNIFE_MAT" "$ROBOT_MAT" \
    "$N_ACTION_STEPS" "$TASK_STR" "$DATASET_MATCH_MODE" "$FOOD_KEY" "$ROW_ARGS" "$ROW_AMD5" "$PER_CHUNK_MIN"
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
