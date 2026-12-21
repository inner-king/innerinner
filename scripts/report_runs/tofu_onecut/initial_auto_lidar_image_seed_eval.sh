#!/usr/bin/env bash
# Session-independent: fetch the (나) image policies of training seeds 1 and 2, stop their L4s, then (after the state-seed
# evaluation) evaluate each with seed 0's layout (${SERVER}: 1000+13, 1013+12; ${SERVER}: 1025+13, 1038+12; GPU servers),
# one training seed at a time so a box never holds more than three Isaac Sims, and tabulate with seed 0.
R=${LOGS}/tofu_policy
C=${CONFIG}/colab-cli/sessions.json
P=$R/envs/lerobot/bin/python
log() { echo "$(date +%T) $*"; }
for s in 1 2; do
  RT=r3li$s
  [ -f $R/colab/ssh_config_$RT ] || { log "$RT missing"; continue; }
  until timeout 60 ssh -F $R/colab/ssh_config_$RT $RT "grep -q TRAIN-image_lidar_s$s-DONE /content/train_image_lidar_s$s.log" 2>/dev/null; do sleep 60; done
  CK=$R/ckpt/image_lidar_s$s
  for i in 1 2 3 4 5; do
    rm -rf $CK; mkdir -p $CK
    timeout 900 ssh -F $R/colab/ssh_config_$RT $RT "cd /content/train/act_image_lidar_s$s/checkpoints/last && tar cf - pretrained_model" 2>/dev/null | tar xf - -C $CK
    [ -f $CK/pretrained_model/model.safetensors ] && break
    sleep 30
  done
  mkdir -p $R/colab/train_logs
  timeout 300 ssh -F $R/colab/ssh_config_$RT $RT "cd /content && tar cf - train_image_lidar_s$s.log" 2>/dev/null | tar xf - -C $R/colab/train_logs
  touch $R/colab/STOP_KEEPALIVE_LOCAL_$RT
  timeout 120 colab --config $C stop -s $RT > /dev/null 2>&1
  mv $R/colab/ssh_config_$RT $R/colab/ssh_config_$RT.stopped
  log "image seed $s trained, checkpoint $( [ -f $CK/pretrained_model/model.safetensors ] && echo ok || echo MISSING ), $RT stopped"
done
until grep -q "LIDAR-SEEDS-EVAL-DONE" $R/evals_lidar/auto_lidar_seed_eval.log 2>/dev/null; do sleep 60; done
rsync -a ${REPO}/scripts/cutting/ ${USER}@${SERVER}:~/tofu_policy/code/scripts/cutting/
start() {  # start <tag> <host> <port> <first> <count>
  CK=$R/ckpt/$1/pretrained_model
  if [ $2 = ${SERVER} ]; then
    (nohup $P $R/scripts/policy_server.py --ckpt $CK --port $3 --device cuda > $R/evals_lidar/server_$3.log 2>&1 &)
    for i in $(seq 120); do grep -q "^ready" $R/evals_lidar/server_$3.log 2>/dev/null && break; sleep 1; done
    nohup $R/scripts/eval_lidar.sh ${SERVER} policy $1_$4 $4 $5 --policy-port $3 --episode-s 10 > /dev/null 2>&1 &
  else
    rsync -a $R/ckpt/$1 ${USER}@${SERVER}:$R/ckpt/
    ssh -o BatchMode=yes ${USER}@${SERVER} "(nohup $P $R/scripts/policy_server.py --ckpt $CK --port $3 --device cuda > $R/evals_lidar/server_$3.log 2>&1 &); for i in \$(seq 120); do grep -q '^ready' $R/evals_lidar/server_$3.log 2>/dev/null && break; sleep 1; done; nohup $R/scripts/eval_lidar.sh ${SERVER} policy $1_$4 $4 $5 --policy-port $3 --episode-s 10 > /dev/null 2>&1 &"
  fi
  sleep 20
}
for s in 1 2; do
  T=image_lidar_s$s
  [ -f $R/ckpt/$T/pretrained_model/model.safetensors ] || { log "$T: no checkpoint"; continue; }
  start $T ${SERVER} 617$s 1000 13; start $T ${SERVER} 618$s 1013 12
  start $T ${SERVER} 627$s 1025 13; start $T ${SERVER} 628$s 1038 12
  log "$T evaluations started"
  sleep 120
  until [ "$(grep -l '^exit=' $R/evals_lidar/${T}_1000.log $R/evals_lidar/${T}_1013.log 2>/dev/null | wc -l)" -ge 2 ] && \
        [ "$(ssh -o BatchMode=yes ${USER}@${SERVER} "grep -l '^exit=' $R/evals_lidar/${T}_1025.log $R/evals_lidar/${T}_1038.log 2>/dev/null | wc -l")" -ge 2 ]; do sleep 60; done
  rsync -a ${USER}@${SERVER}:$R/evals_lidar/${T}_1025 ${USER}@${SERVER}:$R/evals_lidar/${T}_1038 $R/evals_lidar/
  rm -rf $R/evals_lidar/merged_image_s$s; mkdir -p $R/evals_lidar/merged_image_s$s
  cp $R/evals_lidar/${T}_10*/ep_* $R/evals_lidar/merged_image_s$s/
  for p in $(pgrep -f "[p]olicy_server.py --ckpt $R/ckpt/$T/"); do kill $p; done
  ssh -o BatchMode=yes ${USER}@${SERVER} "for p in \$(pgrep -f '[p]olicy_server.py --ckpt $R/ckpt/$T/'); do kill \$p; done"
  log "$T evaluated: $(ls $R/evals_lidar/merged_image_s$s/*.json | wc -l) episodes"
done
cd $R/scripts && IGNORE_DIG=1 ${CONDA}/envs/simfoundry/bin/python eval_summary.py "(나) 이미지 ACT, 학습 시드 0"=$R/evals_lidar/merged_image \
  "(나) 이미지 ACT, 학습 시드 1"=$R/evals_lidar/merged_image_s1 "(나) 이미지 ACT, 학습 시드 2"=$R/evals_lidar/merged_image_s2 > /dev/null
cp $R/evals/eval_summary.json $R/evals_lidar/eval_summary_lidar_image_seeds.json
${CONDA}/envs/simfoundry/bin/python results_table.py $R/evals_lidar/eval_summary_lidar_image_seeds.json > $R/evals_lidar/table_lidar_image_seeds.md
log "LIDAR-IMAGE-SEEDS-EVAL-DONE"
