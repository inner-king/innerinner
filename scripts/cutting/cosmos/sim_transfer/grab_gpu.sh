#!/bin/bash
# Colab CLI 로 GPU 잡기(12-11, 이슈 #2 Sim-Transfer 시험): A100(40/80 GB 무엇이든, 고용량 RAM) → G4 → H100 순서로 시도,
# 실패하면 바로 다음 것, 한 바퀴 다 실패하면 5분 쉬고 다시. 하나 잡히면 GPU 이름·메모리를 찍고 끝난다(세션 이름 st).
#   bash scripts/cutting/cosmos/sim_transfer/grab_gpu.sh            (멈추기: Ctrl-C)
# 잡힌 뒤 반납: colab stop -s st
set -u
ORDER="${ORDER:-A100 G4 H100}"
LOG=outputs/sim_transfer_r1/grab_gpu.log
mkdir -p "$(dirname "$LOG")"
n=0
while :; do
  n=$((n + 1))
  for g in $ORDER; do
    extra=""; [ "$g" = A100 ] && extra="--high-mem"
    echo "[$(date +%T)] #$n colab new -s st --gpu $g $extra" | tee -a "$LOG"
    if colab new -s st --gpu "$g" $extra </dev/null >>"$LOG" 2>&1; then
      echo "[$(date +%T)] 잡힘: $g" | tee -a "$LOG"
      colab ssh -s st -- 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader' </dev/null 2>&1 | tee -a "$LOG"
      echo GRAB_DONE | tee -a "$LOG"
      exit 0
    fi
    tail -3 "$LOG" | sed 's/^/    /'
    colab stop -s st </dev/null >/dev/null 2>&1   # 반쯤 만들어진 기록 정리
  done
  echo "[$(date +%T)] 한 바퀴 실패 → 5분 뒤 다시" | tee -a "$LOG"
  sleep 300
done
