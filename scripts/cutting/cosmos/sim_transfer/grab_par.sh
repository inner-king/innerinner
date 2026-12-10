#!/bin/bash
# Colab CLI 로 GPU 여러 종류를 동시에 시도(12-11 사용자 요청 "여러 세션 동시에"). 종류마다 일꾼 하나:
#   세션 이름 = g_<종류>, 상태 파일 = outputs/sim_transfer_r1/cli/<이름>.json (일꾼끼리 상태 파일을 나눠 덮어쓰기 막음)
# 먼저 잡힌 일꾼이 WON 파일에 자기 이름·상태 파일을 쓰고, 나머지 일꾼은 멈춘다. 늦게 잡힌 것은 바로 반납(colab stop).
# 실패하면 바로 다시(30초 뒤), 한 번 시도가 오래 걸리면 그대로 기다린다.
#   bash scripts/cutting/cosmos/sim_transfer/grab_par.sh
# 잡힌 뒤: colab --config $(cut -d' ' -f2 WON) ... -s $(cut -d' ' -f1 WON)
set -u
D=outputs/sim_transfer_r1/cli
mkdir -p "$D"
WON=$D/WON
rm -f "$WON"
WORKERS="${WORKERS:-A100hm A100 G4 H100}"

worker() {
  local w=$1 g=${1%hm} extra="" n=0 cfg=$D/g_$1.json log=$D/g_$1.log
  [ "$w" != "$g" ] && extra="--high-mem"
  while [ ! -f "$WON" ]; do
    n=$((n + 1))
    echo "[$(date +%T)] $w #$n 시도" | tee -a "$log"
    if colab --config "$cfg" new -s "g_$w" --gpu "$g" $extra </dev/null >>"$log" 2>&1; then
      if ( set -o noclobber; echo "g_$w $cfg" > "$WON" ) 2>/dev/null; then
        echo "[$(date +%T)] 잡힘 $w" | tee -a "$log"
        colab --config "$cfg" ssh -s "g_$w" -- 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader' </dev/null 2>&1 | tee -a "$log"
        echo "GRAB_DONE g_$w"
      else
        echo "[$(date +%T)] $w 도 잡혔지만 이미 다른 것이 잡혀 반납" | tee -a "$log"
        colab --config "$cfg" stop -s "g_$w" </dev/null >>"$log" 2>&1
      fi
      return 0
    fi
    echo "[$(date +%T)] $w 실패: $(grep -o 'HTTP [0-9]*[^.]*' "$log" | tail -1)" | tee -a "$log"
    colab --config "$cfg" stop -s "g_$w" </dev/null >/dev/null 2>&1
    sleep 30
  done
}

for w in $WORKERS; do worker "$w" & sleep 2; done
wait
echo "ALL_WORKERS_DONE $(cat "$WON" 2>/dev/null)"
