#!/bin/bash
# 접착 없는 시험장(L0)에서 A1 평가 (2026-12-06, 기말 발표 준비 — docs/FOOD_CUTTING_PROGRESS_ko.md 9절)
#   물음: A1(접착 시연 + 도마 쳐서 떼기로 배운 정책)이 '칼에 붙은 편을 보고' 도마를 치나, 붙은 편이 없어도 늘 치나?
#   본 실험(L084)에서는 A1 이 칼을 넘겨받은 판이 모두 편이 붙어 있어 가를 수 없었다(9절).
#   L0 = 물막·강체 접착 모두 끔(common.sh LV_R/LV_F) → 넘길 때 붙은 편 0 → 판 기록 outcome.after.taps 가 '쓸데없이 친 횟수'.
#   A1 학습 seed 1·2 × 놓임 1000~1009(본 실험에서 칼 방향이 안 튄 놓임) = 20판. 본 실험 L084 같은 놓임의 A1 판과 짝으로 견줌.
#   장면·서버·정책 설정은 시험 환경 넓히기(div_chain.sh)와 같음(부호 고친 서버 기본, 정책 CPU, v3, n_exec_lift 25, handoff_rise_any 0.06).
# 시간(어림): 판당 약 7~8 분(12-06 넓히기 실측 평균 7.4~8.7 분) → 약 2.5~3 시간.
# 띄우기(이 파일을 쓴 호출과 다른 호출에서):
#   setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --who=adh_l0 --why="접착 없는 시험장 평가" \
#     bash scripts/cutting/adhesion_ablation/l0_tap_eval.sh >> Data/adh_main/logs/l0_tap.log 2>&1 < /dev/null &
# 멈추기: pkill -f "[l]0_tap_eval.sh" 뒤(다른 호출에서) pkill -f "[e]val.sh", pkill -f "[f]ood_robot_episodes.py", pkill -f "[p]olicy_server.py"
# 이어 하기: 다시 띄우면 .done 있는 판은 건너뜀. 결과: Data/adh_main/eval/A1_smolvla_s{1,2}/L0/ep_<seed>.json
set -u
cd "$(dirname "$0")/../../.."
export ADH=Data/adh_main
export SCENE="--fast3 --shift 0.01 --yaw_deg 15 --look real --tap_tick 1"
[ -f $ADH/overrides.sh ] && source $ADH/overrides.sh   # SRV_EXTRA="--n_exec_lift 25"(본 실험과 같음)
SEEDS=${SEEDS:-"1000 1001 1002 1003 1004 1005 1006 1007 1008 1009"}
mkdir -p $ADH/logs
echo "######## L0 떼기 시험 시작 $(date '+%F %T') pid $$ SRV_EXTRA=${SRV_EXTRA:-} SEEDS=$SEEDS"
for m in A1_smolvla_s1 A1_smolvla_s2; do
  MODELS="$m" LEVELS="L0" SEED_LIST="$SEEDS" CKPT_ROOT=outputs/adh_main DEVICE=cpu ENCODING=v3 \
    EXTRA_POLICY="--handoff_rise_any 0.06" bash scripts/cutting/adhesion_ablation/eval.sh >> $ADH/logs/l0_tap_eval.log 2>&1
  echo "  $m 끝 $(date '+%F %T') — 끝난 판 $(ls $ADH/eval/$m/L0/ep_*.done 2>/dev/null | wc -l)"
done
echo "######## L0 떼기 시험 모두 끝 $(date '+%F %T')"
