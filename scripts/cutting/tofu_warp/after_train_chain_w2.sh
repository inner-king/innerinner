#!/usr/bin/env bash
# [12-10 w2] w2 SmolVLA 학습이 끝나면 Warp(w2) 닫힌 고리 시험 8장면(test_scenes_w2)을 돌리고 요약한다.
set -u
cd "$(dirname "$0")/../../.."
OUT_T=${OUT_T:-outputs/tofu_w/w2_smolvla_s1}
OUT_C=${OUT_C:-reports/90_tofu_warp/closed_loop/w2_last}
SRC=${SRC:-data/tofu_warp/test_scenes_w2}
echo "$(date '+%m-%d %H:%M:%S') w2 학습 시작 기다림"
while ! pgrep -f "[l]erobot-train" >/dev/null && [ ! -f "$OUT_T/RUN.json" ]; do sleep 30; done
echo "$(date '+%m-%d %H:%M:%S') w2 학습 도는 중 → 끝 기다림"
while pgrep -f "[l]erobot-train" >/dev/null; do sleep 30; done
sleep 20
[ -f "$OUT_T/RUN.json" ] || { echo "$(date '+%m-%d %H:%M:%S') 학습이 정상으로 안 끝남(RUN.json 없음) → 멈춤"; exit 2; }
echo "$(date '+%m-%d %H:%M:%S') 학습 끝 → 닫힌 고리 시험 8장면($SRC)"
mkdir -p "$(dirname "$OUT_C")"
CKPT=$OUT_T/checkpoints/last/pretrained_model OUT=$OUT_C SRC=$SRC bash scripts/cutting/tofu_warp/run_closed_loop_w.sh > "$OUT_C.log" 2>&1
tail -5 "$OUT_C.log"
${PYTHON:-python3} scripts/cutting/tofu_warp/summarize_cl_w.py "$OUT_C" 2>&1 | tail -15
echo "$(date '+%m-%d %H:%M:%S') 모두 끝"
