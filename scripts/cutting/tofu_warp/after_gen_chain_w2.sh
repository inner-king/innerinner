#!/usr/bin/env bash
# [12-10 w2] 두부 Warp(w2: 부침용 단단함 + 칼날 관통 방지 + 기존 두껍게 16판 재사용) 생성 마감 → 거르기 → LeRobot 변환·점검 → SmolVLA 학습.
# 사용: STOP_AT=09:15 nohup bash scripts/cutting/tofu_warp/after_gen_chain_w2.sh > data/tofu_warp/after_gen_chain_w2.log 2>&1 &
set -u
cd "$(dirname "$0")/../../.."
STOP_AT=${STOP_AT:-09:15}
LR=${LEROBOT_PY:-python3}
echo "$(date '+%m-%d %H:%M:%S') 기다림: w2 배치 끝 또는 $STOP_AT 마감"
while pgrep -f "[g]en_batch_w.sh data/tofu_warp/episodes_w2" >/dev/null; do
  if [ ! "$(date +%H:%M)" \< "$STOP_AT" ]; then
    echo "$(date '+%m-%d %H:%M:%S') $STOP_AT 도달 → w2 배치 루프 멈춤"
    pkill -f "[g]en_batch_w.sh data/tofu_warp/episodes_w2" || true
    break
  fi
  sleep 20
done
echo "$(date '+%m-%d %H:%M:%S') 마지막 판 끝 기다림"
while pgrep -f "[g]en_tofu_episode_w.py --out data/tofu_warp/episodes_w2" >/dev/null; do sleep 10; done
echo "$(date '+%m-%d %H:%M:%S') 생성 완료 → 거르기"
echo "$(date '+%m-%d %H:%M') 생성 마감(after_gen_chain_w2.sh)" >> data/tofu_warp/episodes_w2.log
rm -rf data/tofu_warp/episodes_w2_keep
${PYTHON:-python3} scripts/cutting/tofu_warp/qc_episodes_w.py data/tofu_warp/episodes_w2 data/tofu_warp/episodes_w2_keep > data/tofu_warp/qc_w2.log 2>&1
tail -15 data/tofu_warp/qc_w2.log
n=$(ls data/tofu_warp/episodes_w2_keep | wc -l)
[ "$n" -ge 24 ] || { echo "남긴 판이 $n 개뿐 → 멈춤"; exit 2; }
echo "$(date '+%m-%d %H:%M:%S') LeRobot 변환 시작($n 판)"
rm -rf data/lerobot/tofu_warp_w2
$LR scripts/cutting/tofu_gs/to_lerobot.py --src data/tofu_warp/episodes_w2_keep --root data/lerobot/tofu_warp_w2 --repo_id local/elrobot_tofu_warp_w2 \
  > data/tofu_warp/to_lerobot_w2.log 2>&1 || { echo "변환 실패: data/tofu_warp/to_lerobot_w2.log"; exit 3; }
tail -2 data/tofu_warp/to_lerobot_w2.log
$LR scripts/cutting/tofu_gs/check_lerobot.py --root data/lerobot/tofu_warp_w2 --repo_id local/elrobot_tofu_warp_w2 \
  > data/tofu_warp/check_lerobot_w2.log 2>&1 || { echo "점검 실패: data/tofu_warp/check_lerobot_w2.log"; exit 4; }
grep -v "^\[mp4" data/tofu_warp/check_lerobot_w2.log | grep "PSNR\|지시문\|프레임" | tail -4
echo "$(date '+%m-%d %H:%M:%S') 변환·점검 끝 → SmolVLA 학습 시작"
mkdir -p outputs/tofu_w
DS=data/lerobot/tofu_warp_w2 REPO=local/elrobot_tofu_warp_w2 OUT=outputs/tofu_w/w2_smolvla_s1 \
  STEPS=${STEPS:-15000} BATCH=${BATCH:-16} nohup bash scripts/cutting/tofu_warp/train_w.sh > outputs/tofu_w/w2_smolvla_s1.log 2>&1 &
echo "$(date '+%m-%d %H:%M:%S') 학습 띄움 pid $! (로그 outputs/tofu_w/w2_smolvla_s1.log)"
