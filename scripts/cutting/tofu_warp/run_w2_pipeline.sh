#!/usr/bin/env bash
# [12-10 w2] 두부 Warp(w2) 전체 파이프라인:
#   1) 얇게 18판 + 두껍게 4판 + 예비 얇게 2판 생성 (기존 두껍게 16판·얇게 2판 재사용, 09:15 상한)
#   2) QC(칼 관통 검사 포함) → LeRobot 변환·점검(data/lerobot/tofu_warp_w2)
#   3) SmolVLA 15,000 스텝 로컬 학습(outputs/tofu_w/w2_smolvla_s1)
#   4) Warp(w2) 닫힌 고리 8장면 평가(reports/90_tofu_warp/closed_loop/w2_last) + 요약
set -u
cd "$(dirname "$0")/../../.."
STOP_AT=${STOP_AT:-09:15}
STEPS=${STEPS:-15000}
BATCH=${BATCH:-16}
LR=${LEROBOT_PY:-python3}
SEEDS_LIST="103 105 107 109 111 113 115 119 121 123 125 127 131 133 135 137 139 141 138 140 142 144 143 145"

echo "=== [$(date '+%m-%d %H:%M:%S')] 1단계: w2 배치 생성 시작 (상한 $STOP_AT) ===" | tee -a data/tofu_warp/episodes_w2.log
for s in $SEEDS_LIST; do
  if [ ! "$(date +%H:%M)" \< "$STOP_AT" ]; then
    echo "$(date '+%m-%d %H:%M') 상한 시각($STOP_AT) 도달 → 생성 마감" | tee -a data/tofu_warp/episodes_w2.log
    break
  fi
  d=$(printf "data/tofu_warp/episodes_w2/ep%04d" "$s")
  if [ -f "$d/meta.json" ]; then
    echo "$(date '+%m-%d %H:%M') seed $s 이미 있음" | tee -a data/tofu_warp/episodes_w2.log
    continue
  fi
  rm -rf "$d"
  echo "$(date '+%m-%d %H:%M') seed $s 시작" | tee -a data/tofu_warp/episodes_w2.log
  ${PYTHON:-python3} scripts/cutting/tofu_warp/gen_tofu_episode_w.py --out "$d" --seed "$s" > "$d.log" 2>&1
  if [ -f "$d/meta.json" ]; then
    echo "$(date '+%m-%d %H:%M') seed $s 끝: $(grep '물리 요약' "$d.log" | cut -c1-220) | $(tail -1 "$d.log" | cut -c1-200)" | tee -a data/tofu_warp/episodes_w2.log
  else
    echo "$(date '+%m-%d %H:%M') seed $s 실패 (로그 $d.log)" | tee -a data/tofu_warp/episodes_w2.log
  fi
done

echo "=== [$(date '+%m-%d %H:%M:%S')] 2단계: QC + LeRobot 변환·점검 ===" | tee -a data/tofu_warp/episodes_w2.log
rm -rf data/tofu_warp/episodes_w2_keep
${PYTHON:-python3} scripts/cutting/tofu_warp/qc_episodes_w.py data/tofu_warp/episodes_w2 data/tofu_warp/episodes_w2_keep | tee data/tofu_warp/qc_w2.log
n=$(ls data/tofu_warp/episodes_w2_keep | wc -l)
[ "$n" -ge 24 ] || { echo "남긴 판이 $n 개뿐 → 멈춤"; exit 2; }

rm -rf data/lerobot/tofu_warp_w2
$LR scripts/cutting/tofu_gs/to_lerobot.py --src data/tofu_warp/episodes_w2_keep --root data/lerobot/tofu_warp_w2 --repo_id local/elrobot_tofu_warp_w2 \
  > data/tofu_warp/to_lerobot_w2.log 2>&1 || { echo "변환 실패: data/tofu_warp/to_lerobot_w2.log"; exit 3; }
tail -2 data/tofu_warp/to_lerobot_w2.log
$LR scripts/cutting/tofu_gs/check_lerobot.py --root data/lerobot/tofu_warp_w2 --repo_id local/elrobot_tofu_warp_w2 \
  > data/tofu_warp/check_lerobot_w2.log 2>&1 || { echo "점검 실패: data/tofu_warp/check_lerobot_w2.log"; exit 4; }
grep -v "^\[mp4" data/tofu_warp/check_lerobot_w2.log | grep "PSNR\|지시문\|프레임" | tail -4

echo "=== [$(date '+%m-%d %H:%M:%S')] 3단계: SmolVLA 로컬 학습 ($STEPS 스텝, batch $BATCH) ===" | tee -a data/tofu_warp/episodes_w2.log
mkdir -p outputs/tofu_w
DS=data/lerobot/tofu_warp_w2 REPO=local/elrobot_tofu_warp_w2 OUT=outputs/tofu_w/w2_smolvla_s1 \
  STEPS=$STEPS BATCH=$BATCH bash scripts/cutting/tofu_warp/train_w.sh > outputs/tofu_w/w2_smolvla_s1.log 2>&1
rc=$?
[ "$rc" = 0 ] && [ -f outputs/tofu_w/w2_smolvla_s1/RUN.json ] || { echo "학습 실패 rc=$rc"; exit 5; }

echo "=== [$(date '+%m-%d %H:%M:%S')] 4단계: Warp(w2) 닫힌 고리 8장면 평가 ===" | tee -a data/tofu_warp/episodes_w2.log
mkdir -p reports/90_tofu_warp/closed_loop
CKPT=outputs/tofu_w/w2_smolvla_s1/checkpoints/last/pretrained_model \
  OUT=reports/90_tofu_warp/closed_loop/w2_last \
  SRC=data/tofu_warp/test_scenes_w2 \
  bash scripts/cutting/tofu_warp/run_closed_loop_w.sh > reports/90_tofu_warp/closed_loop/w2_last.log 2>&1
${PYTHON:-python3} scripts/cutting/tofu_warp/summarize_cl_w.py reports/90_tofu_warp/closed_loop/w2_last 2>&1 | tee reports/90_tofu_warp/closed_loop/w2_last_summary.txt
echo "=== [$(date '+%m-%d %H:%M:%S')] w2 전체 파이프라인 완료 ===" | tee -a data/tofu_warp/episodes_w2.log
