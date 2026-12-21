#!/usr/bin/env bash
RT=${1:-r3train}
# Keeps a training L4 (first argument, default r3train) busy from ${SERVER}, independent of any Claude session: re-runs the keepalive exec
# whenever it ends, but only while 'colab sessions' still lists the runtime (an exec or ssh to a missing name could
# create a new CPU runtime). Stop with: touch ${LOGS}/tofu_policy/colab/STOP_KEEPALIVE_LOCAL_<runtime>
while [ ! -e ${LOGS}/tofu_policy/colab/STOP_KEEPALIVE_LOCAL_$RT ]; do
  if timeout 60 colab --config ${CONFIG}/colab-cli/sessions.json sessions 2>/dev/null | grep -q "^\[$RT\]"; then
    echo "$(date +%T) exec keepalive"
    timeout 86000 colab --config ${CONFIG}/colab-cli/sessions.json exec -s $RT -f ${LOGS}/tofu_policy/colab/keepalive.py --timeout 86000 > /dev/null 2>&1
    echo "$(date +%T) keepalive exec ended rc=$?"
  else
    echo "$(date +%T) $RT not listed: stopping the loop"; break
  fi
  sleep 30
done
