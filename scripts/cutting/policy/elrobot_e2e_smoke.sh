#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The ElRobot joint policy end to end on the CPU, outside pytest (it needs the LeRobot env too):
#   three fake episodes -> dice_to_lerobot.py -> train_dice.sh for a few ACT steps -> policy_server.py -> the generator on the
#   CPU stub in --mode policy, which writes the server's joint targets to the drive.
# Usage: elrobot_e2e_smoke.sh <out dir, new> [train steps, default 10]
# SIM_PYTHON (the simfoundry env) and LEROBOT_BIN (lerobot 0.6.1's bin, used read only: no bytecode is written) override the
# paths. Nothing is downloaded: the Hugging Face hub is offline, and ACT's ResNet-18 weights come from the torch cache.
set -euo pipefail
OUT=${1:?usage: elrobot_e2e_smoke.sh <out dir> [steps]}
STEPS=${2:-10}
[ -e "$OUT" ] && { echo "e2e: $OUT is already there: give a new folder" >&2; exit 2; }
mkdir -p "$OUT"
OUT=$(realpath "$OUT")
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
SIM_PY=${SIM_PYTHON:-${SIMFOUNDRY_CONDA_ENVS:-$HOME/miniforge3/envs}/simfoundry/bin/python}
LEROBOT_BIN=${LEROBOT_BIN:-${SIMFOUNDRY_LOGS:-simfoundry_logs}/research3_tofu_policy/envs/lerobot/bin}
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME="$OUT/hf" OPENBLAS_NUM_THREADS=1
SERVER_PID=
cleanup() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true; }  # only the server this script started
trap cleanup EXIT
t0=$(date +%s)
step() { echo "== $1 ($(( $(date +%s) - t0 )) s)"; }

step "fake episodes"
PYTHONPATH="$REPO" "$SIM_PY" "$REPO/tests/elrobot_e2e_helpers.py" episodes "$OUT/run"
ls "$OUT"/run/ep_*.npz > "$OUT/accepted.txt"

step "convert"
# the ElRobot's converter takes the selection its list was picked in and a stated end of episode: a final selection of exactly these
# fake episodes (as demo_selection.py writes one; here only its rows are read), and --no-pad-end
"$SIM_PY" - "$OUT/accepted.txt" "$OUT/selection_fake.json" <<'PY'
import hashlib, json, sys
from pathlib import Path

paths = Path(sys.argv[1]).read_text().split()
rows = [{"role": "train", "npz": p, "npz_sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in paths]
Path(sys.argv[2]).write_text(json.dumps({"status": "final", "rows": rows}))
PY
"$LEROBOT_BIN/python" "$HERE/dice_to_lerobot.py" --list "$OUT/accepted.txt" --root "$OUT/ds" --variant base --skip-ticks 1 \
  --selection "$OUT/selection_fake.json" --no-pad-end --knife v4_handmade
META="$OUT/ds/dice_base/meta/elrobot_joint_state.json"
cat "$META"

step "train $STEPS steps on the CPU"
LEROBOT_BIN="$LEROBOT_BIN" OUT_ROOT="$OUT" POLICY_DEVICE=cpu SAVE_FREQ="$STEPS" bash "$HERE/train_dice.sh" base e2e "$OUT/ds" "$STEPS" 2 \
  --num_workers=0 --dataset.image_transforms.enable=false --log_freq=1
LOG="$OUT/train_dicebasee2e.log"
tail -1 "$LOG"
tail -1 "$LOG" | grep -q "DONE rc=0" || { tail -30 "$LOG" >&2; exit 1; }
grep -o "loss:[0-9.]*" "$LOG" | sed -n '1p;$p' | paste -sd' ' - | sed 's/^/loss first and last: /'
CKPT="$OUT/train/act_dicebasee2e/checkpoints/last/pretrained_model"

step "policy server"
PORT=$("$SIM_PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
"$LEROBOT_BIN/python" "$HERE/policy_server.py" --ckpt "$CKPT" --port "$PORT" --device cpu > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 600); do
  grep -q "^ready" "$OUT/server.log" && break
  kill -0 "$SERVER_PID" 2>/dev/null || { cat "$OUT/server.log" >&2; exit 1; }
  sleep 0.5
done
grep -q "^ready" "$OUT/server.log" || { cat "$OUT/server.log" >&2; exit 1; }

step "the generator on the CPU stub, --mode policy --action-mode joint"
PYTHONPATH="$REPO" "$SIM_PY" "$REPO/tests/elrobot_e2e_helpers.py" run "$OUT/policy" "$META" "$PORT" > "$OUT/runner.log" 2>&1 \
  || { tail -40 "$OUT/runner.log" >&2; exit 1; }
grep -E "^policy ticks|^first target|\[eps\] seed 0 timing" "$OUT/runner.log"
sleep 1
grep -E "inputs:|client gone" "$OUT/server.log"
step "done"
