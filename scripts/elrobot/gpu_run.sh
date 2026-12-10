#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# coder 2 (2026-11-12): runs ONE GPU job under the GPU locks. The same lock line is written to two files:
#   /path/to/simfoundry_logs/GPU_LOCK  (the coordinator's protocol, simfoundry_logs/GPU_LOCK_PROTOCOL.md)
#   /path/to/GPU_LOCK                  (read by run_test6_scene.sh, the render script and research 1's scripts)
# so every GPU job that checks either file sees this job.
#   1. refuse (75) if either lock file exists, if nvidia-smi is unreadable, or if a compute app other than ComfyUI or
#      Ollama is running
#   2. take the first lock with noclobber, then the second the same way; if the second fails, give the first back
#      (only when it still carries our token) and refuse (75)
#   3. run the job under timeout, in its own process group, so TERM and INT stop the whole group
#   4. release both locks on any exit, each one only if its token matches, and only when no non-shared GPU process
#      of ours is left
#
# Usage: gpu_run.sh [--who NAME] [--what TEXT] [--max-min N] [--log FILE] -- COMMAND [ARGS...]
#   --who NAME names the executor on the lock line; without it, GPU_RUN_WHO, then the default '코드 리드 (코더 2)'.
# Test-only overrides (real runs use the defaults): GPU_LOCK_MAIN, GPU_LOCK_ALT, GPU_RUN_NVIDIA_SMI.
# Exit: the job's status; 64 usage; 75 refused (a lock held or taken, GPU busy or unreadable); 143 stopped by TERM or INT.

set -u

WHAT="job"
MAX_MIN=30
LOG=""
WHO_ARG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --who) WHO_ARG="$2"; shift 2 ;;
    --what) WHAT="$2"; shift 2 ;;
    --max-min) MAX_MIN="$2"; shift 2 ;;
    --log) LOG="$2"; shift 2 ;;
    --) shift; break ;;
    *) echo "usage: gpu_run.sh [--who NAME] [--what TEXT] [--max-min N] [--log FILE] -- COMMAND [ARGS...]" >&2; exit 64 ;;
  esac
done
[ $# -ge 1 ] || { echo "no command given after --" >&2; exit 64; }
case "$MAX_MIN" in ''|*[!0-9]*) echo "--max-min must be a whole number" >&2; exit 64 ;; esac
# the executor's name on the lock line: --who, else GPU_RUN_WHO, else the default the lock line always had
WHO="$WHO_ARG"
[ -n "$WHO" ] || WHO="${GPU_RUN_WHO:-}"
[ -n "$WHO" ] || WHO="코드 리드 (코더 2)"
case "$WHO" in *'|'*) echo "--who must not contain '|'" >&2; exit 64 ;; esac
case "$WHO" in *"
"*) echo "--who must be one line" >&2; exit 64 ;; esac

MAIN=${GPU_LOCK_MAIN:-${SIMFOUNDRY_LOGS:-simfoundry_logs}/GPU_LOCK}
ALT=${GPU_LOCK_ALT:-${SIMFOUNDRY_GPU_LOCK:-GPU_LOCK}}
SMI=${GPU_RUN_NVIDIA_SMI:-nvidia-smi}
if [ -z "$LOG" ]; then LOG=${SIMFOUNDRY_LOGS:-simfoundry_logs}/twoarm/logs/gpu_run_$(date +%Y%m%d_%H%M%S)_$$.log; fi
mkdir -p "$(dirname "$LOG")" || exit 64
echo "log: $LOG"

# A GPU process of another job blocks the start. ComfyUI and Ollama are shared servers and may stay (run_test6_scene.sh's rule).
shared() { ps -o args= -p "$1" 2>/dev/null | grep -qiE "comfyui|main\.py --listen|ollama"; }

# Gate: either lock file, then the GPU's compute apps.
[ -e "$MAIN" ] && { echo "lock held: $(cat "$MAIN")"; exit 75; }
[ -e "$ALT" ] && { echo "lock held (run_test6 lock): $(cat "$ALT")"; exit 75; }
pids=$("$SMI" --query-compute-apps=pid --format=csv,noheader) || { echo "nvidia-smi unreadable: no start"; exit 75; }
for pid in $pids; do
  shared "$pid" || { echo "GPU process $pid busy: $(ps -o args= -p "$pid" | cut -c1-120)"; exit 75; }
done

# Take both locks with the same line. noclobber makes each write fail if another session took that file first.
TOKEN=$(od -An -N8 -tx1 /dev/urandom | tr -d ' \n')
LINE="$WHO | $WHAT | token $TOKEN | start $(date +%H:%M) | max $MAX_MIN min"
( set -o noclobber; echo "$LINE" > "$MAIN" ) 2>/dev/null \
  || { echo "lock taken by someone else: $(cat "$MAIN" 2>/dev/null)"; exit 75; }
if ! ( set -o noclobber; echo "$LINE" > "$ALT" ) 2>/dev/null; then
  # the second lock failed: give the first one back, but only if it still carries our token
  grep -qF -- "token $TOKEN" "$MAIN" 2>/dev/null && rm -f -- "$MAIN"
  echo "second lock taken by someone else: $(cat "$ALT" 2>/dev/null); first lock released"
  exit 75
fi

JOBPG=""
release() {
  local left pid p2 i f ours=""
  trap "" TERM INT
  # stop the job's whole process group first, so no GPU process of ours outlives the locks
  if [ -n "$JOBPG" ] && kill -0 -- -"$JOBPG" 2>/dev/null; then
    kill -TERM -- -"$JOBPG" 2>/dev/null
    for i in $(seq 60); do kill -0 -- -"$JOBPG" 2>/dev/null || break; sleep 1; done
    kill -KILL -- -"$JOBPG" 2>/dev/null
  fi
  for f in "$MAIN" "$ALT"; do
    grep -qF -- "token $TOKEN" "$f" 2>/dev/null && ours="$ours $f"
  done
  [ -z "$ours" ] && return 0
  # an unreadable nvidia-smi counts as "a process may remain": the locks are kept, not released
  for i in $(seq 20); do
    left=""
    if p2=$("$SMI" --query-compute-apps=pid --format=csv,noheader 2>/dev/null); then
      for pid in $p2; do shared "$pid" || left="$left $pid"; done
    else
      left=" (nvidia-smi unreadable)"
    fi
    [ -z "$left" ] && break
    sleep 3
  done
  if [ -n "$left" ]; then echo "$(date +%T) LOCKS-KEPT: GPU processes$left remain"; return 0; fi
  for f in $ours; do rm -f -- "$f"; done
  echo "$(date +%T) GPU-LOCKS-RELEASED:$ours"
}
trap 'exit 143' TERM INT
trap release EXIT

{
  echo "$(date '+%F %T') locks: $LINE"
  echo "$(date '+%F %T') nvidia-smi: $("$SMI" --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | tr '\n' ' ')"
  echo "$(date '+%F %T') command: $*"
} > "$LOG"

# Job control gives the background job its own process group (its pid is the group id), which release() signals.
set -m
timeout -k 60 $(( MAX_MIN * 60 )) "$@" < /dev/null >> "$LOG" 2>&1 &
JOBPG=$!
wait "$JOBPG"
rc=$?
set +m
echo "$(date '+%F %T') job rc=$rc" >> "$LOG"
exit $rc
