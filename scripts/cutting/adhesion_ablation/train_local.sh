#!/bin/bash
# 칼 접착 실험(2026-11-28) — 학습 하나(우리는 RTX 5060 8 GB 노트북, 학습 seed 2 는 Colab 에서 같은 인자로 — Colab 노트북은 이 브랜치에 없음).
#   ARM=A1 SEED=1 POLICY=smolvla STEPS=20000 BATCH=16 bash scripts/cutting/adhesion_ablation/train_local.sh > outputs/adh/A1_smolvla_s1.log 2>&1
# - POLICY: smolvla(lerobot/smolvla_base 미세조정, 시각·언어 모델은 얼림 = SmolVLA 기본) | act(처음부터, 팀원 두부와 같은 묶음 20·실행 10)
# - 같은 판(ARM)·같은 학습 seed 로 다시 돌리면 마지막 체크포인트에서 이어 함. 판끼리 바뀌는 것은 데이터뿐(스텝·배치·학습률 같음).
# - 시간(실측 10-12): SmolVLA 배치 16 은 초당 약 23 샘플 → 2만 스텝 약 3.9 시간. 학습 중에는 이 GPU 로 시뮬을 돌리지 않는다.
# - ENCODING=v3(11-30 3차 시범): lerobot-train 대신 train_rel.py(같은 인자, 행동을 묶음 시작 손 자리 기준 상대 이동으로 바꿔 학습).
set -u
cd "$(dirname "$0")/../../.."
source scripts/cutting/adhesion_ablation/common.sh
ARM=${ARM:?ARM 필요(A0·A1·A1c·A2)}
SEED=${SEED:-1}
POLICY=${POLICY:-smolvla}
STEPS=${STEPS:-20000}
BATCH=${BATCH:-16}
SAVE=${SAVE:-5000}
DS=$ADH/lerobot/adh_$ARM
OUT=${OUT_ROOT:-outputs/adh}/${ARM}_${POLICY}_s${SEED}
[ -f $DS/meta/info.json ] || { echo "데이터 없음: $DS (build_datasets.sh 먼저)"; exit 2; }
case $POLICY in
  smolvla) P=(--policy.path=lerobot/smolvla_base
              '--rename_map={"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}') ;;
  act) P=(--policy.type=act --policy.chunk_size=20 --policy.n_action_steps=10) ;;
  *) echo "POLICY 는 smolvla 또는 act"; exit 2 ;;
esac
ck=$OUT/checkpoints/last/pretrained_model/train_config.json
if [ -f $ck ]; then
  args=(--config_path=$ck --resume=true)
  echo "[$(date +%T)] 이어 하기: $ck"
else
  [ -e $OUT ] && mv $OUT ${OUT}_stale_$(date +%m%d_%H%M)   # 체크포인트 없이 끊긴 폴더(lerobot-train 은 있는 폴더에 새로 못 씀)
  args=("${P[@]}" --dataset.repo_id=local/adh_$ARM --dataset.root=$DS --batch_size=$BATCH --steps=$STEPS --save_freq=$SAVE --log_freq=200
        --seed=$SEED --output_dir=$OUT --policy.device=cuda --policy.push_to_hub=false --wandb.enable=false)
fi
mkdir -p "$(dirname $OUT)"
wait_gpu
echo "[$(date +%T)] 학습 시작 $ARM $POLICY seed $SEED steps $STEPS batch $BATCH → $OUT"
ENTRY=("$LRBIN/lerobot-train")
[ "${ENCODING:-}" = v3 ] && ENTRY=("$LRBIN/python" scripts/cutting/adhesion_ablation/train_rel.py)
echo "[$(date +%T)] 실행기: ${ENTRY[*]}"
# 12-07: 잠자기 막기(systemd-inhibit)가 "Failed to inhibit: Access denied" 로 거부되는 셸에서는 학습 명령이 아예 안 돈다
#   → 먼저 되는지 보고, 안 되면 막기 없이 돌린다(그때는 컴퓨터가 잠들지 않게 따로 설정할 것).
INH=(systemd-inhibit --what=sleep:idle:handle-lid-switch --who=adh-train --why="접착 실험 학습")
if ! "${INH[@]}" true 2>/dev/null; then
  echo "[$(date +%T)] systemd-inhibit 거부됨 → 잠자기 막기 없이 학습"
  INH=()
fi
HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} "${INH[@]}" "${ENTRY[@]}" "${args[@]}"
rc=$?
echo "[$(date +%T)] 학습 끝 코드 $rc"
[ $rc = 0 ] && { echo "{\"arm\": \"$ARM\", \"policy\": \"$POLICY\", \"seed\": $SEED, \"steps\": $STEPS, \"batch\": $BATCH, \"dataset\": \"$DS\", \"encoding\": \"${ENCODING:-}\", \"where\": \"local\", \"done\": \"$(date '+%F %T')\"}" > $OUT/RUN.json; }
exit $rc
