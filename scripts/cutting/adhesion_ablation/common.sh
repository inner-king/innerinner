#!/bin/bash
# 칼 접착 학습 효과 실험(2026-11-28) 공통 설정 — 다른 adh 스크립트가 source 한다(직접 돌리지 않음).
# 계획·까닭: docs/plan_2026-11-28_adhesion_ablation.md, 결과 폴더: reports/87_adhesion_ablation/.
# 바꿀 때는 계획 문서 2·3절 표도 같이 고칠 것(학습 판·시험 수준·장면이 문서와 같아야 결과를 읽을 수 있음).
source scripts/cutting/adhesion_ablation/foods.sh          # COMMON(솔버 고침·film3 접착·K010), FOOD[...], SAW15, PYB(simfoundry 파이썬)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LR=${LR:-python}   # lerobot 0.6.1 환경의 python(정책 서버·변환·학습) — simfoundry 환경과 따로
LRBIN=$(dirname "$LR")
ADH=${ADH:-Data/adh}                          # 큰 데이터(git 밖): runs/ merged/ lerobot/ ref/ eval/
REP=${REP:-Data/adh_results}   # 정리 결과(우리 기록 reports/87_adhesion_ablation 에 해당)

# ---- 과제·장면(모든 판·수준이 같음)
TASK=${TASK:-"slice the cucumber into 3 mm slices, then knock off any slices stuck to the knife"}
SCENE=${SCENE:-"--fast3 --shift 0.01 --yaw_deg 15 --look real --tap_tick 1"}   # 자리 ±1 cm·방향 ±15°(시범 3판과 같음), 현실 장면 겉모습 고정
# --tap_tick 1(11-28): 도마 내리치기를 0.1 s 틱 경계 목표점을 곧게 잇는 꼴로 — 원래 판은 10 Hz 정책 행동으로 다시 할 수 없었음(reports/87 3절)
FOODA="--veg cucumber $COMMON ${FOOD[cucumber]} $SAW15 --force_cap elrobot_motor"   # 오이 3 mm × 4, 밀며 썰기 ξ1.5, ElRobot 힘 한계 18.6 N
# 덮어쓰기는 뒤에 붙인다(argparse 는 같은 인자의 마지막 값을 씀): FOODA 안의 --adhesion film3 · --wet 0.837 을 판·수준이 바꿈

# ---- 학습 데이터 판(arm): 실행기 인자 ARM_R, 식재료(og_veg_cut) 인자 ARM_F
declare -A ARM_R ARM_F
ARM_R[A0]="--glue off";                               ARM_F[A0]="--adhesion none"   # 접착 끔: 물막 없음 + 강체 단계 접착 없음(편이 안 붙음 → 떼기 없음)
ARM_R[A1]="--glue on --wet_lognormal 0.837 0.228";    ARM_F[A1]=""                  # 현실 추정 접착(reports/52 확률표: 3 mm 85 %·6 mm 8 %) + 떼기(도마 내리치기)
ARM_R[A2]="--glue on --wet_loguniform 0.45 2.2";      ARM_F[A2]=""                  # (선택, 11-28 — 시연 안 만듦) 넓은 접착: 시험 수준 범위를 덮는 log 균등
# 12-07 의 A2 는 위 정의가 아니다: 새 시뮬 없이 짝수 seed A0 시연 + 홀수 seed A1 시연을 섞은 것(a2_chain.sh, docs/FOOD_CUTTING_PROGRESS_ko.md 11절)
# A1c(선택) = A1 데이터에서 떼기 부분만 뺀 것(새 시뮬 없음, merge_episodes.py --cut_only)

# ---- 시험 접착 수준(level): 실제 접착 세기를 모르므로 끔 ~ 아주 셈까지 고정 값으로
declare -A LV_R LV_F
LV_R[L0]="--glue off";  LV_F[L0]="--adhesion none"   # 접착 없음
LV_R[L060]="--glue on"; LV_F[L060]="--wet 0.60"      # 3 mm 경계 근처(놓임에 따라 붙거나 안 붙음, reports/52: 0.605~0.705)
LV_R[L084]="--glue on"; LV_F[L084]="--wet 0.837"     # 현실 추정 가운데(A1 학습 분포 가운데)
LV_R[L120]="--glue on"; LV_F[L120]="--wet 1.20"      # 셈(A1 분포 위 약 6 %)
LV_R[L200]="--glue on"; LV_F[L200]="--wet 2.00"      # 아주 셈(A1 분포 밖, A2 안)
LEVELS_ALL="L0 L060 L084 L120 L200"
# ---- 12-05 시험 환경 넓히기(사용자 "시험 환경 다양하게 해서 실험 진행해 봐", docs/plan_2026-12-05_div_eval.md): 접착은 L084 그대로, 한 요인씩만 바꿈.
#   모든 판은 사원수 부호를 고친 정책 서버(policy_server.py --quat_fix 1, 기본)로 돌린다. 결과 폴더 이름 = 수준 이름.
LV_R[L084q]="--glue on";                                       LV_F[L084q]="--wet 0.837"     # L084 와 같은 장면, 부호 고친 서버로 다시(폴더만 나눔)
LV_R[L084cam]="--glue on --cam_jitter 0.03 0.02";              LV_F[L084cam]="--wet 0.837"   # 앞 카메라 자리 ±3 cm·보는 점 ±2 cm(0.45 m 에서 약 2~4°), 겉모습 그대로
LV_R[L084wide]="--glue on --shift 0.02 --yaw_deg 25";          LV_F[L084wide]="--wet 0.837"  # 오이 자리 ±20 mm·방향 ±25°(학습 ±10 mm·±15°) — 같은 seed 면 같은 뽑기를 키운 꼴
LV_R[L084dia]="--glue on --vary_food --vary_scale 2 --vary_fix E=0,Gc=0,rho=0,sag=0 --rearm_ref_D 0.030"; LV_F[L084dia]="--wet 0.837"  # 오이 지름만 30 mm, CV 14 %(±2σ ≈ 22~38 mm), 단단함 등은 가운데 값
#   12-05 밤: --rearm_ref_D 0.030 더함 — 굵은 오이(35.4 mm, 시험 판 1009)에서 결합기의 "다시 칼질 받는 문턱"(윗면 + 10 mm = 도마 위 45.4 mm)이
#   정책이 칼을 드는 높이(44.4~44.9 mm, 30 mm 오이에서 배운 높이)보다 높아 칼질 4번 중 1번만 세어짐 → 문턱 절대 높이를 30 mm 오이 것(40 mm)으로. 30 mm 이하는 그대로

# ---- seed: 학습 0..(N−1)(모든 판이 같은 seed = 같은 자리·방향·겉모습, 접착만 다름), 시험 1000..(팀원 관례: 시연에 안 씀)
TEST_SEED0=${TEST_SEED0:-1000}

run_sim() {  # 실행기 한 번: run_sim <출력 폴더> <로그> <실행기 인자…> -- <식재료 인자…>
  local d=$1 lg=$2; shift 2
  mkdir -p "$d"
  PYTHONPATH=${SIMFOUNDRY_ROOT:-$PWD} OMNIGIBSON_HEADLESS=1 $PYB scripts/cutting/food/food_robot_episodes.py --out "$d" "$@" >> "$lg" 2>&1
}

all_done() {  # all_done <폴더> <첫 seed> <개수> → 모두 .done 이면 0
  local d=$1 s0=$2 n=$3 s
  for ((s=s0; s<s0+n; s++)); do [ -f "$d/ep_$(printf %05d $s).done" ] || return 1; done
  return 0
}

wait_gpu() {  # 다른 GPU 계산(다른 프로젝트 학습·다른 시뮬)이 끝날 때까지: 20초 간격 두 번 연달아 비면 돌아옴. ALLOW_PIDS(빈칸 구분)는 셈에서 뺌
  # 12-04: GPU 메모리 300 MiB 미만 프로세스는 셈에서 뺌(Unity 에셋 가져오기 일꾼 12 MiB 같은 것이 학습을 영원히 막던 것)
  local free=0 p busy
  while [ $free -lt 2 ]; do
    busy=0
    for p in $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', *' '$2 >= 300 {print $1}'); do
      [[ " ${ALLOW_PIDS:-} " == *" $p "* ]] || busy=1
    done
    if pgrep -f "[f]ood_robot_episodes.py" > /dev/null; then busy=1; fi
    if [ $busy = 0 ]; then free=$((free+1)); else free=0; fi
    [ $free -lt 2 ] && sleep 20
  done
}
