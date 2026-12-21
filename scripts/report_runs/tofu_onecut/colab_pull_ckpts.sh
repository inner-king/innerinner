#!/usr/bin/env bash
# Every 10 min, copies the newest checkpoint of every training run on the training L4s to ${SERVER}
# (ckpt_pull/<runtime>/<run>/checkpoints/<step>), so a reclaimed runtime costs at most 2000 steps.
# Session-independent (start with nohup setsid). Stop with: touch .../colab/STOP_PULL
# A runtime takes one `colab ssh` at a time (a second gets HTTP 429), so every ssh holds colab/locks/ssh_<runtime>.lock,
# the lock the D1 scripts (final_veg/policy_design/d1) take too. Added 2026-11-02 after a collision lost r3sa's upload.
R=${LOGS}/tofu_policy
C=${CONFIG}/colab-cli/sessions.json
lk() { local rt=$1; shift; flock -w 300 $R/colab/locks/ssh_$rt.lock "$@"; }
while [ ! -e $R/colab/STOP_PULL ]; do
  listing=$(timeout 60 colab --config $C sessions 2>/dev/null)
  for RT in $(ls $R/colab/ | sed -n 's/^ssh_config_\(r3[a-z0-9]*\)$/\1/p'); do  # every runtime with a live ssh config
    grep -q "^\[$RT\]" <<< "$listing" || continue
    newest=$(lk $RT timeout 60 ssh -F $R/colab/ssh_config_$RT $RT 'cd /content/train 2>/dev/null && for d in act_*; do ls -d $d/checkpoints/[0-9]* 2>/dev/null | sort | tail -1; done' 2>/dev/null)
    for c in $newest; do
      dst=$R/ckpt_pull/$RT/$c
      [ -f $dst/pretrained_model/model.safetensors ] && continue
      mkdir -p $(dirname $dst)
      lk $RT timeout 900 ssh -F $R/colab/ssh_config_$RT $RT "cd /content/train && tar cf - $c" 2>/dev/null | tar xf - -C $R/ckpt_pull/$RT
      if [ -f $dst/pretrained_model/model.safetensors ]; then echo "$(date +%T) pulled $RT:$c"; else echo "$(date +%T) FAILED $RT:$c"; rm -rf $dst; fi
    done
  done
  sleep 600
done
