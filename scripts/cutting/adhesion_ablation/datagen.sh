#!/bin/bash
# 칼 접착 실험(2026-11-28) — 학습 데이터 만들기(전문가 썰기 + 떼기). 계획 docs/plan_2026-11-28_adhesion_ablation.md 3절.
#   ARMS="A0 A1" S0=0 N=100 CHUNK=10 bash scripts/cutting/adhesion_ablation/datagen.sh > Data/adh/logs/datagen.log 2>&1
#   시범(pilot): ARMS="A0 A1" N=20 bash scripts/cutting/adhesion_ablation/datagen.sh …
# - 묶음(CHUNK seed)마다 실행기 프로세스 하나(Isaac Sim 시작 약 1~2분). 판은 묶음 안에서 번갈아(A0 0~9 → A1 0~9 → A0 10~19 …):
#   중간에 멈춰도 두 판의 seed 수가 같다(짝 맞춤 유지).
# - 이어 하기: 다시 돌리면 .done 있는 seed 는 건너뜀(--skip_done). 끊긴 seed 는 처음부터 다시(그 seed 의 옛 파일은 덮어씀).
# - GPU: 다른 GPU 계산(다른 프로젝트 학습 등)이 있으면 비기를 기다린 뒤 묶음을 시작(wait_gpu, 20초 간격 두 번 빔).
# - 시간(추정): 오이 썰기+떼기 한 판 약 7~8분(reports/74·81 실측 썰기 약 6.6분 + 강체·떼기 약 1분) → 판마다 100개 약 12~13시간.
# 멈추기: pkill -f "[d]atagen.sh" 뒤(다른 호출에서) pkill -f "[f]ood_robot_episodes.py"
set -u
cd "$(dirname "$0")/../../.."
source scripts/cutting/adhesion_ablation/common.sh
ARMS=${ARMS:-"A0 A1"}
S0=${S0:-0}
N=${N:-100}
CHUNK=${CHUNK:-10}
mkdir -p $ADH/runs $ADH/logs
echo "== datagen 시작 $(date '+%F %T') ARMS=$ARMS S0=$S0 N=$N CHUNK=$CHUNK"
for ((s=S0; s<S0+N; s+=CHUNK)); do
  n=$(( CHUNK < S0 + N - s ? CHUNK : S0 + N - s ))
  for arm in $ARMS; do
    D=$ADH/runs/$arm/c$(printf %05d $s)
    if all_done $D $s $n; then echo "-- $arm seed $s~$((s+n-1)) 이미 끝남"; continue; fi
    wait_gpu
    echo "== $arm seed $s~$((s+n-1)) 시작 $(date +%T)"
    run_sim $D $D.log --task_kind cut_unstick --episodes $n --seed0 $s --skip_done $SCENE ${ARM_R[$arm]} --task "$TASK" \
      -- $FOODA ${ARM_F[$arm]}
    rc=$?
    echo "== $arm seed $s~$((s+n-1)) 끝 $(date +%T) (코드 $rc)"
    grep -E "^\[food_robot\] (seed [0-9]+:|칼에 붙은|unstick seed|실패)" $D.log | tail -$((3 * n)) | cut -c1-220
  done
done
echo "== datagen 모두 끝 $(date '+%F %T')"
