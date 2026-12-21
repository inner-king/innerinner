#!/usr/bin/env bash
# Colab side of the proposal-4 (control C0) run (p4/plan_ko.md; a copy of d1/finish_d1.sh), every 2 min, session-independent (nohup setsid):
#  - a seed is done when its training log ends with "TRAIN-image_c0_s<k>-DONE rc=0" and the pulled 030000
#    model.safetensors is as long as the remote one; this script pulls that final checkpoint itself as soon as the
#    DONE line is there (pull_ckpts.sh pulls only every 10 min, and an idle L4 costs about 2 CU/h);
#  - a done seed's checkpoint is copied to ckpt/image_lidar_c0_s<k> at once (seeds 0 and 1 are evaluated before seed 2
#    has finished);
#  - a runtime is stopped only when all its seeds are done, after its logs are copied (the 10-17 lesson: an
#    unconditional stop lost a run);
#  - when both are stopped: `colab usage` and `colab sessions` are recorded and the pull loop is stopped.
set -u
R=${LOGS}/tofu_policy
D=${LOGS}/final_veg/policy_design/p4
C=${CONFIG}/colab-cli/sessions.json
log() { echo "$(date +%T) $*"; }
# one `colab ssh` per runtime at a time (HTTP 429 otherwise): the lock pull_ckpts.sh and watch_p4.sh take too
lk() { local rt=$1; shift; flock -w 300 $R/colab/locks/ssh_$rt.lock "$@"; }

while :; do
  left=0
  for spec in "r3ca:0 2" "r3cb:1"; do
    RT=${spec%%:*}; seeds=${spec#*:}
    [ -f $R/colab/ssh_config_$RT ] || continue  # stopped already (or never created)
    left=$((left + 1))
    all=1
    for s in $seeds; do
      [ -f $R/ckpt/image_lidar_c0_s$s/pretrained_model/model.safetensors ] && continue  # done earlier
      # one ssh: has the run written its DONE line, and how long is its final model file
      remote=$(lk $RT timeout 60 ssh -F $R/colab/ssh_config_$RT $RT "grep -c 'TRAIN-image_c0_s$s-DONE rc=0' /content/train_image_c0_s$s.log 2>/dev/null; stat -c %s /content/train/act_image_c0_s$s/checkpoints/030000/pretrained_model/model.safetensors 2>/dev/null" 2>/dev/null | tr '\n' ' ')
      set -- $remote
      if [ "${1:-0}" -lt 1 ] || [ -z "${2:-}" ]; then all=0; continue; fi
      c=act_image_c0_s$s/checkpoints/030000
      loc=$R/ckpt_pull/$RT/$c/pretrained_model/model.safetensors
      if [ "$(stat -c %s $loc 2>/dev/null)" != "$2" ]; then  # not pulled yet, or a short copy: pull it now
        rm -rf $R/ckpt_pull/$RT/$c; mkdir -p $(dirname $R/ckpt_pull/$RT/$c)
        lk $RT timeout 900 ssh -F $R/colab/ssh_config_$RT $RT "cd /content/train && tar cf - $c" 2>/dev/null | tar xf - -C $R/ckpt_pull/$RT
      fi
      if [ "$(stat -c %s $loc 2>/dev/null)" = "$2" ]; then
        dst=$R/ckpt/image_lidar_c0_s$s
        rm -rf $dst; mkdir -p $dst
        cp -r $(dirname $loc) $dst/
        log "seed $s done on $RT: checkpoint copied to $dst ($2 bytes, same as remote)"
      else
        log "seed $s on $RT: pull of the final checkpoint failed ($(stat -c %s $loc 2>/dev/null) vs $2 bytes), retrying"
        all=0
      fi
    done
    [ $all = 1 ] || continue
    mkdir -p $D/logs/$RT
    lk $RT timeout 120 scp -F $R/colab/ssh_config_$RT -q "$RT:/content/train_image_c0_s*.log" "$RT:/content/lerobot_setup.out" $D/logs/$RT/ \
      || { log "$RT: log copy failed, stop postponed"; continue; }
    touch $R/colab/STOP_KEEPALIVE_LOCAL_$RT
    lk $RT timeout 60 ssh -F $R/colab/ssh_config_$RT $RT "touch /content/STOP_KEEPALIVE" 2>/dev/null
    timeout 120 colab --config $C stop -s $RT < /dev/null > $D/logs/stop_$RT.log 2>&1
    mv $R/colab/ssh_config_$RT $R/colab/ssh_config_$RT.stopped
    log "$RT stopped (seeds $seeds done, logs copied to logs/$RT)"
  done
  [ $left = 0 ] && break
  sleep 120
done
sleep 60
{ date +"%F %T"; timeout 60 colab --config $C usage < /dev/null 2>&1; } > $D/logs/usage_end.txt
{ date +"%F %T"; timeout 60 colab --config $C sessions < /dev/null 2>&1; } > $D/logs/sessions_end.txt
touch $R/colab/STOP_PULL
log "FINISH-DONE usage: $(tr '\n' ' ' < $D/logs/usage_end.txt | cut -c1-200) | sessions: $(tr '\n' ' ' < $D/logs/sessions_end.txt | cut -c1-200)"
