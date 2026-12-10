#!/bin/bash
# [12-09 밤] 두부 Warp(w1) 데이터로 SmolVLA 로컬 학습(이 노트북 RTX 5060 8 GB, lerobot 환경). 학습 중에는 GPU 로 시뮬을 돌리지 않는다.
#   STEPS=15000 BATCH=16 bash scripts/cutting/tofu_warp/train_w.sh > outputs/tofu_w/w1_smolvla_s1.log 2>&1
# - lerobot/smolvla_base 미세조정(시각·언어 모델 얼림 = SmolVLA 기본), 카메라 top→camera1, wrist→camera2
# - 같은 OUT 으로 다시 돌리면 마지막 체크포인트에서 이어 함
# - 시간(10-12 실측): 배치 16 초당 약 23 샘플 → 1만 5천 스텝 약 2.9 시간
set -u
cd "$(dirname "$0")/../../.."
LRBIN=${LEROBOT_BIN:-$HOME/.local/bin}
DS=${DS:-data/lerobot/tofu_warp_w1}
REPO=${REPO:-local/elrobot_tofu_warp_w1}
SEED=${SEED:-1}
STEPS=${STEPS:-15000}
BATCH=${BATCH:-16}
SAVE=${SAVE:-5000}
OUT=${OUT:-outputs/tofu_w/w1_smolvla_s${SEED}}
[ -f $DS/meta/info.json ] || { echo "데이터 없음: $DS"; exit 2; }
ck=$OUT/checkpoints/last/pretrained_model/train_config.json
if [ -f $ck ]; then
  args=(--config_path=$ck --resume=true)
  echo "[$(date +%T)] 이어 하기: $ck"
else
  [ -e $OUT ] && mv $OUT ${OUT}_stale_$(date +%m%d_%H%M)
  args=(--policy.path=lerobot/smolvla_base
        '--rename_map={"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
        --dataset.repo_id=$REPO --dataset.root=$DS --batch_size=$BATCH --steps=$STEPS --save_freq=$SAVE --log_freq=200
        --seed=$SEED --output_dir=$OUT --policy.device=cuda --policy.push_to_hub=false --wandb.enable=false)
fi
mkdir -p "$(dirname $OUT)"
echo "[$(date +%T)] 학습 시작 seed $SEED steps $STEPS batch $BATCH 데이터 $DS → $OUT"
HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} "$LRBIN/lerobot-train" "${args[@]}"
rc=$?
echo "[$(date +%T)] 학습 끝 코드 $rc"
[ $rc = 0 ] && echo "{\"data\": \"$DS\", \"seed\": $SEED, \"steps\": $STEPS, \"batch\": $BATCH, \"done\": \"$(date '+%F %T')\"}" > $OUT/RUN.json
exit $rc
