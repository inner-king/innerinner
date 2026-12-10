#!/usr/bin/env bash
# [12-10] Warp 닫힌 고리 시험 묶음: 정책 서버(lerobot 환경)를 띄우고 시험 장면마다 closed_loop_w.py(시뮬 환경) → 서버 끝.
# GPU 에 학습·다른 시뮬이 없을 때 돌린다(서버 + Warp 물리 + 그림이 한 GPU 에 같이 뜸).
# 사용: CKPT=outputs/tofu_w/w1_smolvla_s1/checkpoints/last/pretrained_model OUT=reports/90_tofu_warp/closed_loop/w1_last \
#       [EPS="ep0900 ep0901"] [TASK=own|swap|thick|thin] [EXTRA="--max_s 12"] bash scripts/cutting/tofu_warp/run_closed_loop_w.sh > <OUT>.log 2>&1 &
# 끝난 장면(result.json 있음)은 건너뜀.
set -u
cd "$(dirname "$0")/../../.."
CKPT=${CKPT:?CKPT 필요}
OUT=${OUT:?OUT 필요}
EPS=${EPS:-"ep0900 ep0901 ep0902 ep0903 ep0904 ep0905 ep0906 ep0907"}
TASK=${TASK:-own}
PORT=${PORT:-6100}
SRC=${SRC:-data/tofu_warp/test_scenes}
LR=${LEROBOT_PY:-python3}
mkdir -p "$OUT"
HF_HUB_OFFLINE=1 $LR scripts/cutting/tofu_warp/vla/policy_server_tofu.py --ckpt "$CKPT" --port $PORT --log "$OUT/server_ticks.jsonl" > "$OUT/server.log" 2>&1 &
SP=$!
for i in $(seq 1 150); do grep -q "기다림" "$OUT/server.log" && break; kill -0 $SP 2>/dev/null || break; sleep 2; done
grep -q "기다림" "$OUT/server.log" || { echo "정책 서버가 안 뜸: $OUT/server.log"; kill $SP 2>/dev/null; exit 2; }
echo "$(date '+%m-%d %H:%M') 정책 서버 뜸: $(head -1 "$OUT/server.log" | cut -c1-200)"
for ep in $EPS; do
  d=$OUT/${ep}_$TASK
  if [ -f "$d/result.json" ]; then echo "$ep 이미 있음"; continue; fi
  echo "$(date '+%m-%d %H:%M') $ep($TASK) 시작"
  ${PYTHON:-python3} scripts/cutting/tofu_warp/closed_loop_w.py --src "$SRC" --ep $ep --task $TASK --policy server --port $PORT --out "$d" ${EXTRA:-} > "$d.log" 2>&1
  echo "$(date '+%m-%d %H:%M') $ep 끝: $(tail -1 "$d.log" | cut -c1-320)"
done
$LR - <<PY
from multiprocessing.connection import Client
c = Client(("127.0.0.1", $PORT), authkey=b"tofu"); c.send({"cmd": "shutdown"}); c.close()
PY
wait $SP
echo "$(date '+%m-%d %H:%M') 모두 끝"
