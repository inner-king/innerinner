#!/usr/bin/env bash
# Proposal-4 (control C0) training (p4/plan_ko.md; a copy of d1/launch_d1.sh): two new Colab L4s on the teammate sessions file. r3ca trains seeds 0 then 2, r3cb seed 1,
# on the support-log dataset p4/ds/tofu_image (--skip-ticks 2), with the same ACT settings as the (나) image baselines (30,000 steps,
# batch 32, image transforms, 10 workers). Starts each runtime's keepalive loop and the checkpoint pull loop outside the
# Claude session, records `colab usage` before anything is created. Usage: launch_p4.sh <pinned worktree>
set -u
WT=$1
R=${LOGS}/tofu_policy
D=${LOGS}/final_veg/policy_design/p4
C=${CONFIG}/colab-cli/sessions.json
P=$WT/scripts/cutting/policy
log() { echo "$(date +%T) $*"; }

[ -f $D/ds/tofu_image/meta/info.json ] || { log "no dataset under $D/ds"; exit 1; }
timeout 60 colab whoami < /dev/null 2>&1 | grep -E "^(Email|Expires)" | sed -E 's/([A-Za-z0-9._%+-]{3})[A-Za-z0-9._%+-]*@/\1***@/'
{ date +"%F %T"; timeout 60 colab --config $C usage < /dev/null 2>&1; } > $D/logs/usage_start.txt
log "usage at start: $(tr '\n' ' ' < $D/logs/usage_start.txt | cut -c1-200)"
rm -f $R/colab/STOP_PULL

for spec in "r3ca:0 2" "r3cb:1"; do
  RT=${spec%%:*}; seeds=${spec#*:}
  date +%s > $D/logs/created_$RT  # the CU guard counts from here, a little before the runtime exists
  timeout 300 colab --config $C new -s $RT --gpu L4 < /dev/null > $D/logs/new_$RT.log 2>&1
  timeout 60 colab --config $C sessions < /dev/null | grep -q "^\[$RT\]" || { log "$RT not created: $(tail -2 $D/logs/new_$RT.log)"; continue; }
  log "$RT created"
  sed "s/r3tofu/$RT/g" $R/colab/ssh_config.runtime_gone_1539 > $R/colab/ssh_config_$RT
  rm -f $R/colab/STOP_KEEPALIVE_LOCAL_$RT
  nohup setsid $R/colab/keepalive_loop2.sh $RT > $R/colab/keepalive_loop_$RT.log 2>&1 < /dev/null &
  sleep 5
  timeout 120 scp -F $R/colab/ssh_config_$RT -q $P/lerobot_env.sh $P/train_act.sh $RT:/content/ || { log "$RT scp failed"; continue; }
  # the seed loop runs on the VM: \$s is the VM's, $seeds is filled in here
  tar cf - -C $D/ds tofu_image | timeout 600 ssh -F $R/colab/ssh_config_$RT $RT \
    "mkdir -p /content/ds_c0 && tar xf - -C /content/ds_c0 && (nohup bash -c 'bash /content/lerobot_env.sh; for s in $seeds; do bash /content/train_act.sh image _c0_s\$s /content/ds_c0 30000 32 --num_workers=10 --dataset.image_transforms.enable=true --seed=\$s; done' > /dev/null 2>&1 &) && echo $RT-launched"
done
pgrep -f "[p]ull_ckpts.sh" > /dev/null || { nohup setsid $R/colab/pull_ckpts.sh >> $R/colab/pull_ckpts.log 2>&1 < /dev/null & }
log "launch done"
