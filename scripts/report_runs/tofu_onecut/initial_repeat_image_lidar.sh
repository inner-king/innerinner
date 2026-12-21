#!/usr/bin/env bash
# Re-evaluation after the first-episode fix (19:05: every episode, the first included, re-grasps the knife), teammate
# 19:05: (나) image seed 0, (나) state seed 0, (가) image v2, each with its original seed layout and server device, one
# policy at a time and never more than three Isaac Sims per box. The old results stay where they are ("고치기 전").
R=${LOGS}/tofu_policy
P=$R/envs/lerobot/bin/python
WT=${REPO}
SF=${CONDA}/envs/simfoundry/bin/python
log() { echo "$(date +%T) $*"; }
nsims() {
  if [ $1 = ${SERVER} ]; then pgrep -fc "[t]ofu_policy_episodes.py"
  else ssh -o BatchMode=yes ${USER}@${SERVER} "pgrep -fc '[t]ofu_policy_episodes.py'"; fi
}
# (the fixed generator is on both boxes since 19:25)



serve() {  # serve <host> <ckpt dir> <port> <cpu|cuda>   (its wait loop must not touch the caller's part counter i)
  local env="" i; [ $4 = cpu ] && env="CUDA_VISIBLE_DEVICES="
  if [ $1 = ${SERVER} ]; then
    (env $env nohup $P $R/scripts/policy_server.py --ckpt $2 --port $3 --device $4 > $R/evals_fix_server_$3.log 2>&1 &)
    for i in $(seq 120); do grep -q "^ready" $R/evals_fix_server_$3.log 2>/dev/null && break; sleep 1; done
  else
    ssh -o BatchMode=yes ${USER}@${SERVER} "(env $env nohup $P $R/scripts/policy_server.py --ckpt $2 --port $3 --device $4 > $R/evals_fix_server_$3.log 2>&1 &); for i in \$(seq 120); do grep -q '^ready' $R/evals_fix_server_$3.log 2>/dev/null && break; sleep 1; done"
  fi
}
unserve() {  # unserve <host> <ckpt dir> <port>   (a command of its own: the pattern must not be in its shell's text)
  if [ $1 = ${SERVER} ]; then for p in $(pgrep -f "[p]olicy_server.py --ckpt $2 --port $3"); do kill $p; done
  else ssh -o BatchMode=yes ${USER}@${SERVER} "for p in \$(pgrep -f '[p]olicy_server.py --ckpt $2 --port $3'); do kill \$p; done"; fi
}
run_policy() {  # run_policy <scene: lidar|chefd> <tag> <ckpt> <cpu|cuda> <port base>
  local scene=$1 tag=$2 ck=$R/ckpt/$3/pretrained_model dev=$4 pb=$5
  until [ "$(nsims ${SERVER})" -le 1 ] && [ "$(nsims ${SERVER})" -le 1 ]; do sleep 30; done
  [ $scene = chefd ] && rsync -a $R/ckpt/$3 ${USER}@${SERVER}:$R/ckpt/
  local i=0
  for part in "${SERVER} 1000 13" "${SERVER} 1013 12" "${SERVER} 1025 13" "${SERVER} 1038 12"; do
    set -- $part
    local host=$1 first=$2 count=$3 port=$((pb + i)); i=$((i + 1))
    serve $host $ck $port $dev
    if [ $scene = lidar ]; then
      if [ $host = ${SERVER} ]; then
        nohup $R/scripts/eval_lidar.sh ${SERVER} policy ${tag}_$first $first $count --policy-port $port --episode-s 10 > /dev/null 2>&1 &
      else
        ssh -o BatchMode=yes ${USER}@${SERVER} "nohup $R/scripts/eval_lidar.sh ${SERVER} policy ${tag}_$first $first $count --policy-port $port --episode-s 10 > /dev/null 2>&1 &"
      fi
    else
      if [ $host = ${SERVER} ]; then
        nohup $R/scripts/eval_local.sh ${SERVER} policy ${tag}_$first $first $count --policy-port $port --episode-s 10 > /dev/null 2>&1 &
      else
        ssh -o BatchMode=yes ${USER}@${SERVER} "nohup $R/scripts/eval_local.sh ${SERVER} policy ${tag}_$first $first $count --policy-port $port --episode-s 10 > /dev/null 2>&1 &"
      fi
    fi
    sleep 20
  done
  log "$tag started"
  sleep 120
  if [ $scene = lidar ]; then L3=$R/evals_lidar; L2=$R/evals_lidar; else L3=$R/evals; L2=${HOME}/tofu_policy/evals; fi
  until [ "$(grep -l '^exit=' $L3/${tag}_1000.log $L3/${tag}_1013.log 2>/dev/null | wc -l)" -ge 2 ] && \
        [ "$(ssh -o BatchMode=yes ${USER}@${SERVER} "grep -l '^exit=' $L2/${tag}_1025.log $L2/${tag}_1038.log 2>/dev/null | wc -l")" -ge 2 ]; do sleep 60; done
  rsync -a ${USER}@${SERVER}:$L2/${tag}_1025 ${USER}@${SERVER}:$L2/${tag}_1038 $L3/
  i=0
  for part in "${SERVER} 1000" "${SERVER} 1013" "${SERVER} 1025" "${SERVER} 1038"; do
    set -- $part
    unserve $1 $ck $((pb + i)); i=$((i + 1))
  done
  local M=$L3/merged_$tag
  rm -rf $M; mkdir -p $M
  cp $L3/${tag}_10*/ep_* $M/
  log "$tag done: $(ls $M/*.json | wc -l) episodes, exits $(grep -h '^exit=' $L3/${tag}_10*.log | tr '\n' ' ')"
}
# Second evaluation of the (나) image policy, seed 0, fixed generator (teammate: important comparisons twice, same
# checkpoint, seeds and guards); before the image-seed evaluations take the slots (~20:22).
run_policy lidar fix2_image_lidar image_lidar cuda 6531
cd $R/scripts
IGNORE_DIG=1 $SF eval_summary.py "(나) 이미지 ACT, 학습 시드 0 (고친 뒤)"=$R/evals_lidar/merged_fix_image_lidar+$R/evals_lidar/merged_fix2_image_lidar > /dev/null
cp $R/evals/eval_summary.json $R/evals_lidar/eval_summary_image_s0_repeat.json
$SF results_table.py $R/evals_lidar/eval_summary_image_s0_repeat.json > $R/evals_lidar/table_image_s0_repeat.md
IGNORE_DIG=1 $SF det_compare.py $R/evals_lidar/image_s0_repeat_compare.json \
  "(나) 이미지 시드 0, 고친 뒤 1회차 vs 2회차"=$R/evals_lidar/merged_fix_image_lidar:$R/evals_lidar/merged_fix2_image_lidar > $R/evals_lidar/image_s0_repeat_compare.md
log "REPEAT-IMAGE-LIDAR-DONE"
