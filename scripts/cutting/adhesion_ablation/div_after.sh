#!/bin/bash
# 12-05 밤 — 시험 환경 넓히기(div_chain.sh)가 끝나면 지름 조건 A0 s1 놓임 1009 한 판만 다시 돌린다.
#   까닭: 그 판(체인 첫 판)만 '넘기기 문턱'을 고치기 전 규칙으로 돌았다(칼질 4번 뒤 25 초 시간 끝까지 약 14 초 더 기다림).
#   19:58 에 food_policy_eval.py 가 굵은 오이의 넘기기 문턱도 기준 오이 높이로 재게 고쳤고, 그 뒤 판은 모두 새 규칙이다.
#   옛 판은 Data/adh_main/eval/A0_smolvla_s1/L084dia/old_handoff_rule/ 에 둠(집계에 안 씀). 계획 문서 '12-05 밤 축소' 절.
# 띄우기: setsid nohup bash scripts/cutting/adhesion_ablation/div_after.sh >> Data/adh_main/logs/div_chain.log 2>&1 < /dev/null &
# 멈추기: Data/adh_main/STOP_DIV 가 있으면 다시 돌리지 않음. 이 스크립트 자체는 pkill -f "[d]iv_after.sh".
cd "$(dirname "$0")/../../.."
export ADH=Data/adh_main
export SCENE="--fast3 --shift 0.01 --yaw_deg 15 --look real --tap_tick 1"
L=$ADH/logs
CS=${CS:-python}
[ -f $ADH/overrides.sh ] && source $ADH/overrides.sh   # 본 실험과 같은 설정(SRV_EXTRA="--n_exec_lift 25")
echo "######## div_after 대기 시작 $(date '+%F %T') — div_chain.sh 가 끝나면 A0 s1 L084dia 1009 다시"
while pgrep -f "[d]iv_chain.sh" > /dev/null; do sleep 60; done
[ -f $ADH/STOP_DIV ] && { echo "######## div_after: STOP_DIV 있음 → 안 함 $(date '+%F %T')"; exit 0; }
if [ -f $ADH/eval/A0_smolvla_s1/L084dia/ep_01009.done ]; then
  echo "######## div_after: 이미 있음 → 건너뜀"
else
  echo "######## div_after 시작 $(date '+%F %T')"
  MODELS="A0_smolvla_s1" LEVELS="L084dia" SEED_LIST="1009" CKPT_ROOT=outputs/adh_main DEVICE=cpu ENCODING=v3 \
    EXTRA_POLICY="--handoff_rise_any 0.06" TAG_SUFFIX="" bash scripts/cutting/adhesion_ablation/eval.sh >> $L/div_eval.log 2>&1
fi
$CS scripts/cutting/adhesion_ablation/div_eval/div_summary.py --out_dir ${REP:-Data/adh_results}/results_div > /dev/null 2>> $L/div_summary.log
echo "######## div_after 끝 $(date '+%F %T') — 정리 ${REP:-Data/adh_results}/results_div/summary.txt"
