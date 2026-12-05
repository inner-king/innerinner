#!/bin/bash
# 칼 접착 실험(2026-11-28) — 시험 수준마다 전문가(대본 경로)를 시험 seed 로 돌림. 계획 4-3절.
#   LEVELS="L0 L060 L084 L120 L200" N_TEST=20 bash scripts/cutting/adhesion_ablation/reference.sh > Data/adh/logs/reference.log 2>&1
# 쓰임: ① 수준마다 '할 수 있는 최대'(전문가 성공률)와 그 수준의 붙음 정도(붙은 편 수·치기 횟수) — 결과 표의 기준 줄
#        ② 평가 도구 확인(정책 서버 --mode replay 가 이 기록을 그대로 돌려줌 → eval.sh MODELS=replay)
#        ③ 오프라인 평가(offline_eval.py: 정책이 전문가 화면을 보고 낸 행동 ↔ 전문가 행동)
set -u
cd "$(dirname "$0")/../../.."
source scripts/cutting/adhesion_ablation/common.sh
LEVELS=${LEVELS:-$LEVELS_ALL}
N_TEST=${N_TEST:-20}
mkdir -p $ADH/ref $ADH/logs
echo "== reference 시작 $(date '+%F %T') LEVELS=$LEVELS N_TEST=$N_TEST"
for lv in $LEVELS; do
  D=$ADH/ref/$lv
  if all_done $D $TEST_SEED0 $N_TEST; then echo "-- $lv 이미 끝남"; continue; fi
  wait_gpu
  echo "== $lv 시작 $(date +%T)"
  run_sim $D $D.log --task_kind cut_unstick --episodes $N_TEST --seed0 $TEST_SEED0 --skip_done $SCENE ${LV_R[$lv]} --task "$TASK" \
    -- $FOODA ${LV_F[$lv]}
  echo "== $lv 끝 $(date +%T) (코드 $?)"
  $LR scripts/cutting/adhesion_ablation/merge_episodes.py merge --src $D --out $ADH/merged_ref/$lv | tail -1 | cut -c1-300
done
echo "== reference 모두 끝 $(date '+%F %T')"
