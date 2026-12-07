#!/bin/bash
# 접착 세기 넓히기 평가 (2026-12-07 사용자 "접착 정도를 다양하게(아예 안 붙게 ~ 기존보다 좀 더 두껍게 썰어도 잘 붙게) 해서 실험 진행해 봐")
#   설명: docs/FOOD_CUTTING_PROGRESS_ko.md 10절, 결과: Data/adh_results/adh_sweep/
#   본 실험 정책 6개(A0·A1c·A1 × 학습 seed 1·2, outputs/adh_main)를 다시 학습하지 않고, 시험장 접착 세기(물막 세기 배율 --wet)만 5단계로 바꿔
#   닫힌 고리 평가한다. 붙는 두께는 r52 의 두께별 경계(두 놓임 평균 어림)로 읽은 것:
#     L0   접착 없음(물막·강체 접착 모두 끔)
#     L060 w 0.60 — 3 mm 경계(경계 0.605~0.705): 2.5 mm 편은 붙고 3.3 mm 편은 놓임에 따라 떨어짐
#     L084 w 0.837 — 본 실험(현실 추정 가운데): 약 4 mm 까지 붙음
#     L120 w 1.20 — 약 5~6 mm 까지 붙음(5 mm 경계 0.93~0.98, 6 mm 경계 1.08~1.33) = 사용자 "좀 더 두껍게 썰어도 잘 붙게"
#     L200 w 2.00 — 아주 셈: 6 mm 보다 두꺼워도 붙을 세기(6 mm 넘게는 잰 적 없음), A1 학습 분포(로그정규 0.837·σ 0.228) 밖
#   모든 판은 12-07 투명 조각 고침(food_policy_eval.py — 메쉬 칸을 못 받은 강체도 보이게, --hide_all_rigid_visuals 0)으로 돌린다.
#     → L084 도 다시 돌린다(본 실험 L084 는 옛 코드라 칼 깨끗 비교에 못 씀. 썰기는 넘기기 전 일이라 옛 판과도 견줄 수 있음).
#   놓임 5개(1000~1004): 본 실험 L084·L0 A1 과 같은 놓임(칼 방향 튐 버그 없던 놓임, 결과를 보고 고른 것 아님).
#   차례: 학습 seed 1 의 A0 → A1c → A1(각각 수준 5개) → seed 2 같은 차례. seed 1 만 끝나도(약 10 시간) 다섯 수준을 다 볼 수 있게.
# 시간(어림, 12-06 실측 판당 7.4~8.7 분): 시험 1판 + 150판 ≈ 19~22 시간.
# 띄우기(이 파일을 쓴 호출과 다른 호출에서):
#   setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --who=adh_sweep --why="접착 세기 넓히기 평가" \
#     bash scripts/cutting/adhesion_ablation/sweep_chain.sh >> Data/adh_main/logs/sweep_chain.log 2>&1 < /dev/null &
# 설정 바꾸기: 돌고 있을 때 이 파일을 고치지 않는다 — Data/adh_main/sweep_overrides.sh 에 SWEEP_LEVELS·SWEEP_SEEDS 를 적으면 모델마다 다시 읽음
#   (모델 목록 SWEEP_MODELS 는 시작 때 정해지므로 다음 띄울 때부터).
# 멈추기: 모델 사이 = touch Data/adh_main/STOP_SWEEP / 바로 = pkill -f "[s]weep_chain.sh" 뒤(다른 호출에서)
#         pkill -f "[e]val.sh", pkill -f "[f]ood_robot_episodes.py", pkill -f "[p]olicy_server.py"
# 이어 하기: 그냥 다시 띄우면 됨(시험 판은 stage_sweep_smoke.done 이 있으면 건너뜀, 평가는 .done 있는 판 건너뜀).
# 결과: 판 기록 Data/adh_main/eval/<모델>_vf/<수준>/ep_<놓임>.json, 정리 Data/adh_results/adh_sweep/summary.txt
#       (모델 하나 끝날 때마다 다시 만듦 — sweep_summary.py).
set -u
cd "$(dirname "$0")/../../.."
export ADH=Data/adh_main
export SCENE="--fast3 --shift 0.01 --yaw_deg 15 --look real --tap_tick 1"
L=$ADH/logs
RES=${REP:-Data/adh_results}/adh_sweep
CS=${CS:-python}   # numpy·matplotlib 만 있으면 됨(정리 스크립트)
mkdir -p $L $RES
OVR=$ADH/overrides.sh            # 본 실험과 같은 서버 설정(SRV_EXTRA="--n_exec_lift 25")
OVR4=$ADH/sweep_overrides.sh     # 이 체인만의 덮어쓰기

SWEEP_MODELS="A0_smolvla_s1 A1c_smolvla_s1 A1_smolvla_s1 A0_smolvla_s2 A1c_smolvla_s2 A1_smolvla_s2"
SWEEP_LEVELS="L0 L060 L084 L120 L200"
SWEEP_SEEDS="1000 1001 1002 1003 1004"
EXTRA_POLICY="--handoff_rise_any 0.06 --hide_all_rigid_visuals 0"   # 넘기기 설정은 본 실험·넓히기와 같음, 투명 조각 고침은 기본값을 밝혀 적음

reload() { [ -f $OVR ] && source $OVR; [ -f $OVR4 ] && source $OVR4; return 0; }
ev() {  # ev <모델> "<수준들>" "<놓임들>" <결과 폴더 꼬리>
  MODELS="$1" LEVELS="$2" SEED_LIST="$3" CKPT_ROOT=outputs/adh_main DEVICE=cpu ENCODING=v3 EXTRA_POLICY="$EXTRA_POLICY" \
    TAG_SUFFIX="$4" bash scripts/cutting/adhesion_ablation/eval.sh >> $L/sweep_eval.log 2>&1
}

echo "######## 접착 세기 넓히기 시작 $(date '+%F %T') pid $$"
reload
echo "  SCENE=$SCENE SRV_EXTRA=${SRV_EXTRA:-} EXTRA_POLICY=$EXTRA_POLICY"
echo "  MODELS=$SWEEP_MODELS LEVELS=$SWEEP_LEVELS SEEDS=$SWEEP_SEEDS"

# ---- 시험 판: 고친 코드로 A1 s1 · L200 · 놓임 1000 하나 → 자동 점검(끝까지 돎·넘기기 기록에 새 칸·칼에 편이 붙음)
if [ -f $ADH/stage_sweep_smoke.done ]; then
  echo "######## 시험 판 이미 끝남"
else
  echo "######## 시험 판 시작 $(date '+%F %T')"
  ev A1_smolvla_s1 L200 1000 _vf_smoke
  $CS scripts/cutting/adhesion_ablation/adh_sweep/sweep_smoke_check.py > $L/sweep_smoke_check.log 2>&1
  rc=$?
  sed 's/^/    /' $L/sweep_smoke_check.log
  [ $rc = 0 ] || { echo "!! 시험 판 점검 실패 → 멈춤 $(date '+%F %T')"; exit 1; }
  touch $ADH/stage_sweep_smoke.done
  echo "######## 시험 판 끝 $(date '+%F %T')"
fi

for m in $SWEEP_MODELS; do
  [ -f $ADH/STOP_SWEEP ] && { echo "######## STOP_SWEEP 파일 → 끝냄 $(date '+%F %T')"; exit 0; }
  reload
  echo "######## $m 시작 $(date '+%F %T') (수준 $SWEEP_LEVELS · 놓임 $SWEEP_SEEDS)"
  ev $m "$SWEEP_LEVELS" "$SWEEP_SEEDS" _vf
  n=0; for lv in $SWEEP_LEVELS; do n=$((n + $(ls $ADH/eval/${m}_vf/$lv/ep_*.done 2>/dev/null | wc -l))); done
  echo "######## $m 끝 $(date '+%F %T') — 끝난 판 $n"
  $CS scripts/cutting/adhesion_ablation/adh_sweep/sweep_summary.py --out_dir $RES > /dev/null 2>> $L/sweep_summary.log || echo "  (정리 실패 — $L/sweep_summary.log)"
done
echo "######## 접착 세기 넓히기 모두 끝 $(date '+%F %T')"
