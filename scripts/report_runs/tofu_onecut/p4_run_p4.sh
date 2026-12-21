#!/usr/bin/env bash
# Proposal-4 control C0 evaluation (p4/plan_ko.md): the image ACT trained on the --skip-ticks 2 dataset, training seeds 0-2
# (ckpt/image_lidar_c0_s<k>, the final 30,000-step checkpoints), each served with --n-action-steps 10 (the checkpoint's
# default, the main arm) and 5, evaluation seeds 1000-1049 in the D1 layout (1000/13, 1013/12, 1025/13, 1038/12), two Isaac
# Sims at a time, runner and policy server of the pinned D1 worktree (ffa310e) unchanged, so the only difference from D1
# is the dataset (the sigma-0 demos of the DART generator, p4/plan_ko.md). GPU_LOCK_PROTOCOL.md: four free checks in a row a minute apart (no lock, under 1 GB, no compute process
# but ComfyUI or Ollama), noclobber, release only our own lock.
# Usage: run_p2.sh <training seed>... | summary
set -u
R=${LOGS}/tofu_policy
D=${LOGS}/final_veg/policy_design/p4
D1=${LOGS}/final_veg/policy_design/d1
P=$R/envs/lerobot/bin/python
SF=${CONDA}/envs/simfoundry/bin/python
WT=${REPO}
# --support-meta: the client builds the state layout the dataset was converted with; check_p2.py found it equal to D1's
MODE="--action-mode support-log --support-meta $D/ds/tofu_image/meta/support_height.json"
LOCK=${LOGS}/GPU_LOCK
log() { echo "$(date +%T) $*"; }

if [ "${1:-}" = summary ]; then
  # no "=" inside a label: eval_summary.py splits each argument at the first "="
  cd $R/scripts
  IGNORE_DIG=1 $SF eval_summary.py \
    "(나) 이미지 ACT 시드 0, P2 n10"=$R/evals_lidar/merged_p2n10_image_s0 \
    "(나) 이미지 ACT 시드 1, P2 n10"=$R/evals_lidar/merged_p2n10_image_s1 \
    "(나) 이미지 ACT 시드 2, P2 n10"=$R/evals_lidar/merged_p2n10_image_s2 \
    "(나) 이미지 ACT 시드 0, P2 n5"=$R/evals_lidar/merged_p2n5_image_s0 \
    "(나) 이미지 ACT 시드 1, P2 n5"=$R/evals_lidar/merged_p2n5_image_s1 \
    "(나) 이미지 ACT 시드 2, P2 n5"=$R/evals_lidar/merged_p2n5_image_s2 \
    "(나) 이미지 ACT 시드 0, P3 n10"=$R/evals_lidar/merged_p3n10_image_s0 \
    "(나) 이미지 ACT 시드 1, P3 n10"=$R/evals_lidar/merged_p3n10_image_s1 \
    "(나) 이미지 ACT 시드 2, P3 n10"=$R/evals_lidar/merged_p3n10_image_s2 \
    "(나) 이미지 ACT 시드 0, P3 n5"=$R/evals_lidar/merged_p3n5_image_s0 \
    "(나) 이미지 ACT 시드 1, P3 n5"=$R/evals_lidar/merged_p3n5_image_s1 \
    "(나) 이미지 ACT 시드 2, P3 n5"=$R/evals_lidar/merged_p3n5_image_s2 \
    "(나) 이미지 ACT 시드 0, C0 n10"=$R/evals_lidar/merged_c0n10_image_s0 \
    "(나) 이미지 ACT 시드 1, C0 n10"=$R/evals_lidar/merged_c0n10_image_s1 \
    "(나) 이미지 ACT 시드 2, C0 n10"=$R/evals_lidar/merged_c0n10_image_s2 \
    "(나) 이미지 ACT 시드 0, C0 n5"=$R/evals_lidar/merged_c0n5_image_s0 \
    "(나) 이미지 ACT 시드 1, C0 n5"=$R/evals_lidar/merged_c0n5_image_s1 \
    "(나) 이미지 ACT 시드 2, C0 n5"=$R/evals_lidar/merged_c0n5_image_s2 \
    > /dev/null || { log "P4-SUMMARY-FAILED"; exit 1; }
  cp $R/evals/eval_summary.json $D/eval_summary_p4.json
  $SF results_table.py $D/eval_summary_p4.json > $D/table_p4.md
  log "P4-SUMMARY-DONE"
  exit 0
fi

gpu_free() {
  [ -e $LOCK ] && return 1
  local used pid
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$used" -lt 1024 ] || return 1
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    ps -o args= -p $pid 2>/dev/null | grep -qiE "comfyui|ollama" || return 1
  done
  return 0
}
serve() {  # serve <ckpt dir> <port> <n_action_steps>   (its wait loop must not touch the caller's variables)
  local i
  (nohup $P $WT/scripts/cutting/policy/policy_server.py --ckpt $1 --port $2 --device cuda --n-action-steps $3 > $D/server_$2.log 2>&1 &)
  for i in $(seq 120); do grep -q "^ready" $D/server_$2.log 2>/dev/null && break; sleep 1; done
}
unserve() {  # unserve <ckpt dir> <port>
  local p
  for p in $(pgrep -f "[p]olicy_server.py --ckpt $1 --port $2"); do kill $p; done
}
run_pair() {  # run_pair <tag> <ckpt dir> <port> <first> <count> <port> <first> <count> <n_action_steps>
  local tag=$1 ck=$2
  serve $ck $3 $9; serve $ck $6 $9
  D1_WT=$WT $D1/eval_d1.sh ${SERVER} policy ${tag}_$4 $4 $5 --policy-port $3 --episode-s 10 $MODE &
  local a=$!
  sleep 20
  D1_WT=$WT $D1/eval_d1.sh ${SERVER} policy ${tag}_$7 $7 $8 --policy-port $6 --episode-s 10 $MODE &
  local b=$!
  wait $a $b
  unserve $ck $3; unserve $ck $6
}
run_one() {  # run_one <training seed> <n_action_steps>
  local s=$1 n=$2 tag=c0n$2_image_s$1 ck=$R/ckpt/image_lidar_c0_s$1/pretrained_model pb=$((7811 + 10 * $1 + 100 * ($2 == 5)))
  [ -f $ck/model.safetensors ] || { log "$tag: no checkpoint at $ck"; return 1; }
  log "$tag start"
  run_pair $tag $ck $pb 1000 13 $((pb + 1)) 1013 12 $n
  run_pair $tag $ck $((pb + 2)) 1025 13 $((pb + 3)) 1038 12 $n
  local M=$R/evals_lidar/merged_$tag
  rm -rf $M; mkdir -p $M
  cp $R/evals_lidar/${tag}_10*/ep_* $M/
  log "$tag done: $(ls $M/*.json | wc -l) episodes, exits $(grep -h '^exit=' $R/evals_lidar/${tag}_10*.log | tr '\n' ' ')"
}

k=0 said=0
while :; do
  if gpu_free; then k=$((k + 1)); else k=0; fi
  if [ $k -ge 4 ]; then
    ( set -o noclobber; echo "teammate | 제안 4 C0 평가 시드 $* (n 10, 5) | start $(date +%H:%M) | max $((55 * $#)) min" > $LOCK ) 2>/dev/null && break
    k=0  # someone took the lock between the checks
  fi
  [ $said = 1 ] || { log "P4-WAITING: lock '$(cat $LOCK 2>/dev/null)', GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; said=1; }
  sleep 60
done
trap 'grep -q "^teammate | 제안 4 C0 평가" $LOCK 2>/dev/null && rm -f $LOCK && log "P4-GPU-LOCK-RELEASED"' EXIT
log "P4-GPU-LOCK-TAKEN: $(cat $LOCK) (GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader))"
for s in "$@"; do run_one $s 10; run_one $s 5; done
grep -h "n_action_steps" $D/server_7*.log | sort | uniq -c | sed "s/^/$(date +%T) server: /"
log "P4-EVAL-DONE $*"
