#!/usr/bin/env bash
# [12-09 밤] 두부 Warp(w1) 에피소드(gen_tofu_episode_w.py) 여러 판을 차례로 만든다(GPU 하나에 하나씩).
# 이미 끝난 판(meta.json 있음)은 건너뜀 → 끊겨도 다시 실행하면 이어 감. seed 짝수 = 두껍게, 홀수 = 얇게(--kind auto) → 번갈아 만들어져
# 언제 멈춰도 두 과제가 거의 반반.
# 사용: scripts/cutting/tofu_warp/gen_batch_w.sh <출력 폴더> <첫 seed> <마지막 seed> [추가 인자...]
# 멈추기: pkill -f "[g]en_batch_w.sh" 먼저, 그다음 pkill -f "[g]en_tofu_episode_w.py"
set -u
OUT=$1; S0=$2; S1=$3; shift 3
ROOTD=$(cd "$(dirname "$0")/../../.." && pwd)
mkdir -p "$OUT"
LIST=${SEEDS:-$(seq "$S0" "$S1")}   # SEEDS="100 101 ..." 를 주면 그 순서대로(사전 점검 통과 seed)
for s in $LIST; do
  d=$(printf "%s/ep%04d" "$OUT" "$s")
  if [ -f "$d/meta.json" ]; then echo "$(date '+%m-%d %H:%M') seed $s 이미 있음"; continue; fi
  rm -rf "$d"
  echo "$(date '+%m-%d %H:%M') seed $s 시작"
  "$ROOTD/${PYTHON:-python3}" "$ROOTD/scripts/cutting/tofu_warp/gen_tofu_episode_w.py" --out "$d" --seed "$s" "$@" > "$d.log" 2>&1
  if [ -f "$d/meta.json" ]; then echo "$(date '+%m-%d %H:%M') seed $s 끝: $(grep '물리 요약' "$d.log" | cut -c1-200) | $(tail -1 "$d.log" | cut -c1-200)"
  else echo "$(date '+%m-%d %H:%M') seed $s 실패 (로그 $d.log)"; fi
done
echo "$(date '+%m-%d %H:%M') 모두 끝"
