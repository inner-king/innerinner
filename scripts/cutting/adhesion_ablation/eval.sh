#!/bin/bash
# 칼 접착 실험(2026-11-28) — 닫힌 고리 평가: 정책 서버(lerobot 환경) + 시뮬(정책이 칼을 움직임). 계획 4절.
#   MODELS="A0_smolvla_s1 A1_smolvla_s1" LEVELS="L0 L060 L084 L120 L200" N_TEST=10 bash scripts/cutting/adhesion_ablation/eval.sh > Data/adh/logs/eval.log 2>&1
#   평가 도구 확인: MODELS=replay LEVELS="L084" N_TEST=2 …   (전문가 기록 Data/adh/merged_ref/<수준> 을 그대로 돌려줌 — reference.sh 먼저)
#                  MODELS=hold   …                          (가만히 — 연결·채점 시험)
# - 모델 = <CKPT_ROOT(기본 outputs/adh)>/<이름>/checkpoints/<STEP(기본 last)>/pretrained_model. Colab 에서 받은 것도 그 자리에 두면 됨.
# - (모델, 수준)마다 서버 하나. 실행기는 판마다 새 프로세스(EP_PER_PROC=1, 기본 — 11-29): 모든 판이 처음 쥐기(칼–손 관계가 프로세스끼리 0.002 mm 안,
#   학습 시연과 같음)로 시작한다. 한 프로세스에 여러 판을 돌리면, 도마 내리치기 때 칼이 손 안에서 잠깐 휜 것(최대 3.5 mm)을 '밀림'으로 보고 다시 쥐는데,
#   다시 쥔 칼–손 관계가 처음과 1.6 mm 달라 다음 판을 엉뚱한 자리에서 썬다(reports/87 5-4절, replay seed 1001). EP_PER_PROC=0 이면 예전처럼 한 프로세스.
#   판마다 프로세스를 띄우는 데 약 1 분 더 듦. 이어 하기: 다시 돌리면 .done 있는 seed 건너뜀.
# - 결과: Data/adh/eval/<모델>/<수준>/ep_<seed>.json(outcome), 정리는 analyze.py.
# - 시간(추정): 한 판 7~10분(썰기 MPM 이 대부분, 정책이 느리면 최대 --policy_cut_s 25 s 시뮬 = 약 15분) → 모델 2 × 수준 5 × 10 판 ≈ 12~16시간.
# 11-29 pilot2: ENCODING=v2(정책 서버 표현), EXTRA_POLICY="--handoff_rise_any 0.06"(칼질 수와 상관없이 칼이 크게 오르면 강체로 넘김)
# 12-01: SRV_EXTRA = 정책 서버에 더할 인자(예: "--n_exec_lift 25"). 결과 폴더를 나누려면 TAG_SUFFIX 도 함께.
# 12-05: SEED_LIST="1009 1001 …" 이면 TEST_SEED0·N_TEST 대신 이 놓임 seed 들만(판마다 새 프로세스일 때만).
# 멈추기: pkill -f "[e]val.sh" 뒤(다른 호출에서) pkill -f "[f]ood_robot_episodes.py" 와 pkill -f "[p]olicy_server.py"
set -u
cd "$(dirname "$0")/../../.."
source scripts/cutting/adhesion_ablation/common.sh
MODELS=${MODELS:?MODELS 필요(체크포인트 폴더 이름들, replay, hold)}
LEVELS=${LEVELS:-$LEVELS_ALL}
N_TEST=${N_TEST:-10}
STEP=${STEP:-last}
CKPT_ROOT=${CKPT_ROOT:-outputs/adh}
PORT=${PORT:-6000}
NEXEC=${NEXEC:-10}          # SmolVLA 묶음 50 틱 중 몇 틱을 쓰고 다시 예측할지(1 초)
DEVICE=${DEVICE:-cuda}
SRV_THREADS=${SRV_THREADS:-8}   # 11-29: 정책 서버 CPU 스레드(common.sh 가 OMP_NUM_THREADS=1 을 내보내 CPU 추론이 코어 하나만 쓰던 것). 추론 동안 시뮬은 기다리므로 안 다툼
EXTRA_SIM=${EXTRA_SIM:-"--overview 640 480 --overview_fps 10"}   # 영상용 넓은 카메라(학습 입력 아님). 빼려면 EXTRA_SIM=""
SEEDS_EVAL=${SEED_LIST:-$(seq $TEST_SEED0 $((TEST_SEED0 + N_TEST - 1)))}
[ -n "${SEED_LIST:-}" ] && [ "${EP_PER_PROC:-1}" != 1 ] && { echo "!! SEED_LIST 는 EP_PER_PROC=1 에서만"; exit 2; }
done_all() { local d=$1 s; for s in $SEEDS_EVAL; do [ -f "$d/ep_$(printf %05d $s).done" ] || return 1; done; return 0; }
mkdir -p $ADH/eval $ADH/logs
echo "== eval 시작 $(date '+%F %T') MODELS=$MODELS LEVELS=$LEVELS SEEDS=$(echo $SEEDS_EVAL) STEP=$STEP NEXEC=$NEXEC"
for m in $MODELS; do
  for lv in $LEVELS; do
    tag=$m; [ "$STEP" != last ] && [ "$m" != replay ] && [ "$m" != hold ] && tag=${m}@$STEP
    tag=${tag}${TAG_SUFFIX:-}   # 11-29: 같은 모델을 다른 방식으로 다시 평가할 때 결과 폴더를 나눔(예: TAG_SUFFIX=_pp → eval/replay_pp/)
    D=$ADH/eval/$tag/$lv
    if done_all $D; then echo "-- $tag $lv 이미 끝남"; continue; fi
    mkdir -p $D
    case $m in
      replay) SRV=(--mode replay --replay_dir $ADH/merged_ref/$lv) ;;
      hold) SRV=(--mode hold) ;;
      *) CK=$CKPT_ROOT/$m/checkpoints/$STEP/pretrained_model
         [ -f $CK/config.json ] || { echo "!! 체크포인트 없음: $CK"; continue; }
         SRV=(--mode policy --ckpt $CK --n_action_steps $NEXEC)
         [ -n "${ENCODING:-}" ] && SRV+=(--encoding $ENCODING)
         [ -n "${SRV_EXTRA:-}" ] && SRV+=($SRV_EXTRA) ;;   # 12-01: 서버 인자 더하기(예: SRV_EXTRA="--n_exec_lift 25" = 칼을 든 뒤 묶음 25 틱 실행)
    esac
    wait_gpu
    echo "== $tag $lv 시작 $(date +%T)"
    HF_HUB_OFFLINE=1 OMP_NUM_THREADS=$SRV_THREADS MKL_NUM_THREADS=$SRV_THREADS $LR scripts/cutting/adhesion_ablation/policy_server.py "${SRV[@]}" --port $PORT --device $DEVICE --task "$TASK" --log $D/server_ticks.jsonl \
      >> $D/server.log 2>&1 &
    spid=$!
    for i in $(seq 1 90); do grep -q "^ready" $D/server.log 2>/dev/null && break; kill -0 $spid 2>/dev/null || break; sleep 2; done
    if ! kill -0 $spid 2>/dev/null; then echo "!! 서버가 안 뜸: $(tail -3 $D/server.log)"; continue; fi
    if [ "${EP_PER_PROC:-1}" = 1 ]; then
      rc=0
      for s in $SEEDS_EVAL; do
        [ -f $D/ep_$(printf %05d $s).done ] && continue
        kill -0 $spid 2>/dev/null || { echo "!! 서버가 죽음: $(tail -3 $D/server.log)"; rc=9; break; }
        run_sim $D $D/sim.log --task_kind policy --policy_port $PORT --episodes 1 --seed0 $s --skip_done \
          $SCENE $EXTRA_SIM ${EXTRA_POLICY:-} ${LV_R[$lv]} --task "$TASK" -- $FOODA ${LV_F[$lv]} || rc=$?
      done
    else
      run_sim $D $D/sim.log --task_kind policy --policy_port $PORT --episodes $N_TEST --seed0 $TEST_SEED0 --skip_done \
        $SCENE $EXTRA_SIM ${EXTRA_POLICY:-} ${LV_R[$lv]} --task "$TASK" -- $FOODA ${LV_F[$lv]}
      rc=$?
    fi
    kill $spid 2>/dev/null; wait $spid 2>/dev/null
    echo "== $tag $lv 끝 $(date +%T) (코드 $rc)"
    grep -E "^\[policy\] seed [0-9]+: \{" $D/sim.log | tail -$(echo $SEEDS_EVAL | wc -w) | cut -c1-260
  done
done
echo "== eval 모두 끝 $(date '+%F %T')"
