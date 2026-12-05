#!/bin/bash
# 시험 환경 넓히기 (2026-12-05 사용자 "시험 환경 다양하게 해서 실험 진행해 봐") — 계획·까닭: docs/plan_2026-12-05_div_eval.md
#   본 실험 정책 6개(A0·A1c·A1 × 학습 seed 1·2, outputs/adh_main)를 다시 학습하지 않고, 시험 장면을 한 요인씩 바꿔 닫힌 고리 평가한다.
#   모든 평가는 사원수 부호를 고친 정책 서버(policy_server.py --quat_fix 1, 기본 — docs/analysis_2026-12-05_yaw_jump_quaternion.md)로.
#   조건(scripts/cutting/adhesion_ablation/common.sh 의 수준): L084cam(앞 카메라 ±3 cm·보는 점 ±2 cm) · L084wide(오이 자리 ±20 mm·방향 ±25°)
#     · L084dia(오이 지름 30 mm, CV 14 %) · L200(접착 아주 셈) · L0(접착 없음). 나머지는 본 실험 L084 와 같음.
#   놓임 10개(DIV_SEEDS) = 본 실험 놓임 20개를 오이 방향 순으로 하나 건너 고른 것 → 같은 놓임의 L084 결과와 짝으로 견줌.
# 차례: div_smoke(시험 6판, 자동 점검) → div_base(L084q = 튐 놓임 4개를 부호 고친 서버로 다시, 24판)
#       → div_L084cam → div_L084wide → div_L084dia → div_L200 → div_L0 (조건마다 놓임 10 × 정책 6 = 60판)
# 시간(어림, 본 실험 실측 판당 8~10분): 시험 약 1 시간, 기준 약 4 시간, 조건 하나 8~10 시간 → 모두 약 47~55 시간.
# 띄우기(이 파일을 쓴 호출과 다른 호출에서):
#   setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --who=adh_div --why="시험 환경 넓히기 평가" \
#     bash scripts/cutting/adhesion_ablation/div_chain.sh >> Data/adh_main/logs/div_chain.log 2>&1 < /dev/null &
# 설정 바꾸기: 돌고 있을 때 이 파일을 고치지 않는다 — Data/adh_main/div_overrides.sh 에 변수(SKIP_STAGES·CONDS·DIV_SEEDS·MODELS_ALL)를 적으면
#   단계·모델마다 다시 읽음(예: 조건 순서 바꾸기 CONDS="L200 L0 L084cam L084wide L084dia" — 단, 반복문 목록은 시작 때 정해지므로 다음 띄울 때부터).
# 멈추기: 모델 사이 = touch Data/adh_main/STOP_DIV / 바로 = pkill -f "[d]iv_chain.sh" 뒤(다른 호출에서)
#         pkill -f "[e]val.sh", pkill -f "[f]ood_robot_episodes.py", pkill -f "[p]olicy_server.py"
# 이어 하기: 그냥 다시 띄우면 됨(단계 표시 Data/adh_main/stage_div_<단계>.done, 평가는 .done 있는 판 건너뜀).
# 결과: reports/87_adhesion_ablation/results_div/summary.txt(모델 하나 끝날 때마다 다시 만듦), 판 기록 Data/adh_main/eval/<모델>/<조건>/.
# 12-05 밤 실제 실행(사용자 결정으로 줄임, 12-05 19:34 시작 · 12-06 오전 끝 예상): Data/adh_main/div_overrides.sh 에
#   SKIP_STAGES="div_base"  CONDS="L084dia L084cam L084wide"  DIV_SEEDS="1009 1015 1002 1004 1008"  → 조건 3 × 놓임 5 × 정책 6 = 90판.
#   기본 장면은 다시 돌리지 않고 본 실험(L084) 중 칼 방향이 안 튄 판을 쓴다(div_eval/div_summary.py 1절).
set -u
cd "$(dirname "$0")/../../.."
export ADH=Data/adh_main
export SCENE="--fast3 --shift 0.01 --yaw_deg 15 --look real --tap_tick 1"
L=$ADH/logs
REP=${REP:-Data/adh_results}
RES=$REP/results_div
CS=${CS:-python}   # numpy 만 있으면 됨(정리 스크립트)
mkdir -p $L $ADH/eval $RES
OVR=$ADH/overrides.sh          # 본 실험과 같은 설정(SRV_EXTRA="--n_exec_lift 25")
OVR3=$ADH/div_overrides.sh

# ---- 기본값(바꾸려면 OVR3)
EXTRA_POLICY="--handoff_rise_any 0.06"; EVAL_DEVICE=cpu
MODELS_ALL="A0_smolvla_s1 A1c_smolvla_s1 A1_smolvla_s1 A0_smolvla_s2 A1c_smolvla_s2 A1_smolvla_s2"
DIV_SEEDS="1009 1001 1008 1005 1016 1000 1015 1013 1018 1010"
BASE_SEEDS="1010 1014 1017 1018"
CONDS="L084cam L084wide L084dia L200 L0"
SKIP_STAGES=""

reload() { [ -f $OVR ] && source $OVR; [ -f $OVR3 ] && source $OVR3; return 0; }
stop_check() { [ -f $ADH/STOP_DIV ] && { echo "######## STOP_DIV 파일 → 끝냄 $(date '+%F %T')"; exit 0; }; reload; }
stage() {
  stop_check
  if [[ " $SKIP_STAGES " == *" $1 "* ]]; then echo "######## $1 건너뜀"; return 1; fi
  if [ -f $ADH/stage_$1.done ]; then echo "######## $1 이미 끝남"; return 1; fi
  echo "######## $1 시작 $(date '+%F %T')"
}
fin() { touch $ADH/stage_$1.done; echo "######## $1 끝 $(date '+%F %T')"; }
ev() {  # ev <조건(수준)> "<놓임들>" "<모델들>" [결과 폴더 꼬리]
  MODELS="$3" LEVELS="$1" SEED_LIST="$2" CKPT_ROOT=outputs/adh_main DEVICE=$EVAL_DEVICE ENCODING=v3 EXTRA_POLICY="$EXTRA_POLICY" \
    TAG_SUFFIX="${4:-}" bash scripts/cutting/adhesion_ablation/eval.sh >> $L/div_eval.log 2>&1
}
summarize() {
  $CS scripts/cutting/adhesion_ablation/div_eval/div_summary.py --out_dir $RES > /dev/null 2>> $L/div_summary.log
  awk '/^## 계획 없는 썰기 — 조건 × 정책/{f=1; n=0; next} f && /^$/{exit} f {n++; if (n > 2) print "    " $0}' $RES/summary.txt
}

echo "######## 시험 환경 넓히기 시작 $(date '+%F %T') pid $$"
reload
echo "  SCENE=$SCENE SRV_EXTRA=${SRV_EXTRA:-} EXTRA_POLICY=$EXTRA_POLICY CONDS=$CONDS DIV_SEEDS=$DIV_SEEDS"

if stage div_smoke; then
  ev L084q "1017" "A0_smolvla_s2" _smoke         # 칼 방향이 튀었던 판 — 이제 안 튀어야
  ev L084cam "1000" "A0_smolvla_s1" _smoke
  ev L084wide "1010" "A0_smolvla_s1" _smoke      # 넓힌 범위에서 오이 +20.8°
  ev L084dia "1009 1015" "A0_smolvla_s1" _smoke  # 가장 굵은(약 35 mm)·가는(약 25 mm) 오이
  ev L200 "1000" "A0_smolvla_s1" _smoke
  $CS scripts/cutting/adhesion_ablation/div_eval/smoke_check.py > $L/div_smoke_check.log 2>&1
  rc=$?
  sed 's/^/    /' $L/div_smoke_check.log
  [ $rc = 0 ] || { echo "!! 시험 판 점검 실패 → 멈춤 $(date '+%F %T')"; exit 1; }
  fin div_smoke
fi

if stage div_base; then
  for m in $MODELS_ALL; do
    stop_check
    ev L084q "$BASE_SEEDS" "$m"
    echo "  기준(L084q) $m 끝 $(date '+%F %T')"
  done
  summarize
  fin div_base
fi

for cond in $CONDS; do
  if stage div_$cond; then
    for m in $MODELS_ALL; do
      stop_check
      ev $cond "$DIV_SEEDS" "$m"
      echo "  $cond $m 끝 $(date '+%F %T') — 끝난 판 $(ls $ADH/eval/$m/$cond/ep_*.done 2>/dev/null | wc -l)"
      summarize
    done
    fin div_$cond
  fi
done
summarize
echo "######## 시험 환경 넓히기 모두 끝 $(date '+%F %T') — 정리 $RES/summary.txt"
