#!/usr/bin/env bash
# Dicing policy evaluation on this machine: starts the repository's CPU policy server for one dice variant, runs the
# simulator-side evaluator (tofu_policy_episodes.py --mode policy --dice-eval) on a scene, then stops the server.
#
#   dice_eval.sh --scene DIR --photo FILE --out-root DIR --omnigibson-data DIR \
#     --ckpt DIR --variant A|B --name NAME --first SEED --count N --port PORT \
#     --k1 K1 --k2 K2 --episode-s S --dx M --robot-standoff M \
#     --food-thickness-mm MM --food-thickness-source TEXT --food-density KG_M3 --food-density-source TEXT \
#     --food-mass-source TEXT [--server-python PY] [--python PY] [--dry-run] [-- extra tofu_policy_episodes.py flags]
#
# Results: OUT_ROOT/NAME/ep_<seed>.json (outcome.dice holds the verdict), OUT_ROOT/NAME.log, OUT_ROOT/NAME.server.log.
# Nothing is defaulted that changes a result: every number of the run is an option. The mode flags below (robot side
# stage 14, food on board, board levelled, support from the tray) are what makes this the dicing evaluation.
# --dry-run prints the two commands and exits without starting anything.
set -u

usage() { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; }
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
PY=${PYTHON:-$HOME/miniforge3/envs/simfoundry/bin/python}
SERVER_PY=${DICE_SERVER_PYTHON:-}
DRY=0
SCENE= PHOTO= OUT_ROOT= OMNI= CKPT= VARIANT= NAME= FIRST= COUNT= PORT= K1= K2= EPS= DX= STANDOFF=
THK= THK_SRC= DENS= DENS_SRC= MASS_SRC=
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --scene) SCENE=$2; shift 2 ;;
    --photo) PHOTO=$2; shift 2 ;;
    --out-root) OUT_ROOT=$2; shift 2 ;;
    --omnigibson-data) OMNI=$2; shift 2 ;;
    --ckpt) CKPT=$2; shift 2 ;;
    --variant) VARIANT=$2; shift 2 ;;
    --name) NAME=$2; shift 2 ;;
    --first) FIRST=$2; shift 2 ;;
    --count) COUNT=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --k1) K1=$2; shift 2 ;;
    --k2) K2=$2; shift 2 ;;
    --episode-s) EPS=$2; shift 2 ;;
    --dx) DX=$2; shift 2 ;;
    --robot-standoff) STANDOFF=$2; shift 2 ;;
    --food-thickness-mm) THK=$2; shift 2 ;;
    --food-thickness-source) THK_SRC=$2; shift 2 ;;
    --food-density) DENS=$2; shift 2 ;;
    --food-density-source) DENS_SRC=$2; shift 2 ;;
    --food-mass-source) MASS_SRC=$2; shift 2 ;;
    --server-python) SERVER_PY=$2; shift 2 ;;
    --python) PY=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

missing=()
for v in SCENE PHOTO OUT_ROOT OMNI CKPT VARIANT NAME FIRST COUNT PORT K1 K2 EPS DX STANDOFF THK THK_SRC DENS DENS_SRC MASS_SRC SERVER_PY; do
  [ -n "${!v}" ] || missing+=("$v")
done
if [ ${#missing[@]} -gt 0 ]; then
  echo "missing: ${missing[*]} (see --help; SERVER_PY can come from DICE_SERVER_PYTHON)" >&2
  exit 2
fi
case "$VARIANT" in A|B) ;; *) echo "--variant must be A or B" >&2; exit 2 ;; esac
for v in FIRST COUNT PORT K1 K2; do
  [[ "${!v}" =~ ^[0-9]+$ ]] || { echo "--${v,,} must be a whole number, got ${!v}" >&2; exit 2; }
done

OUT=$OUT_ROOT/$NAME
SERVER_CMD=(env CUDA_VISIBLE_DEVICES= "$SERVER_PY" "$REPO/scripts/cutting/policy/policy_server.py"
            --ckpt "$CKPT" --port "$PORT" --device cpu --dice-variant "$VARIANT")
RUN_CMD=(env OMNIGIBSON_DATA_PATH="$OMNI" OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH="$REPO"
         "$PY" "$REPO/scripts/cutting/tofu_policy_episodes.py" --mode policy --dice-eval --seeds "$FIRST" "$COUNT"
         --policy-port "$PORT" --episode-s "$EPS" --dx "$DX" --robot-standoff "$STANDOFF" --robot-side stage14
         --food-on-board --level-board --fit-support tray --food-thickness-mm "$THK" --food-thickness-source "$THK_SRC"
         --food-density "$DENS" --food-density-source "$DENS_SRC" --food-mass-source "$MASS_SRC" --clear
         --scene "$SCENE" --photo "$PHOTO" --dice "$K1" "$K2" --out "$OUT" "${EXTRA[@]}")

if [ "$DRY" = 1 ]; then
  printf 'server: '; printf '%q ' "${SERVER_CMD[@]}"; echo
  printf 'run:    '; printf '%q ' "${RUN_CMD[@]}"; echo
  exit 0
fi

mkdir -p "$OUT"
srv_log=$OUT_ROOT/$NAME.server.log
log=$OUT_ROOT/$NAME.log
"${SERVER_CMD[@]}" > "$srv_log" 2>&1 &
srv=$!
# Stop only this run's server, however the run ends (an error, Ctrl-C, a failed start): the pid is this script's own.
trap '[ -n "${srv:-}" ] && kill "$srv" 2>/dev/null' EXIT
until grep -q "^ready" "$srv_log" || ! kill -0 "$srv" 2>/dev/null; do sleep 1; done
# A server that died (a stale policy server on this machine, a bad checkpoint) must stop the run here, not 40 s into the simulator.
kill -0 "$srv" 2>/dev/null || { echo "exit=2 policy server did not start, see $srv_log $(date +%T)" > "$log"; exit 2; }
cd "$REPO" || exit 1
"${RUN_CMD[@]}" > "$log" 2>&1
echo "exit=$? $(date +%T)" >> "$log"
