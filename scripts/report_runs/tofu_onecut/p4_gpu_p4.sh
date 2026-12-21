#!/usr/bin/env bash
# Proposal-4 (control C0) generation (p4/plan_ko.md): seeds 0-179 with the DART generator commit (5b05fe3) at sigma 0,
# i.e. without --dart-sigma-mm, the scene arguments of P3's generation (p3/gpu_p3.sh gen), written to
# tofu_policy/runs_p4/c0_<first>. Three processes of 60; if the GPU passes 10 GB in the first 3 min with three,
# they are stopped (SIGTERM, SIGKILL after 60 s) and the seeds run as two of 90 on an empty GPU. GPU_LOCK_PROTOCOL.md.
# Usage: gpu_p4.sh <dart worktree at 5b05fe3>
set -u
R=${LOGS}/tofu_policy
D=${LOGS}/final_veg/policy_design/p4
SF=${CONDA}/envs/simfoundry/bin/python
PIN=${REPO}
LOCK=${LOGS}/GPU_LOCK
# sigma 0: no noise argument is passed (the generator default)
log() { echo "$(date +%T) $*"; }
mode=gen
WT=${1:?usage: gpu_p4.sh <dart worktree at 5b05fe3>}

gen() {  # gen <worktree> <name> <first> <count> [extra...]
  local wt=$1 name=$2 first=$3 count=$4 rc
  shift 4
  mkdir -p $R/runs_p4
  (cd $wt && OMNIGIBSON_DATA_PATH=$R/datasets_lidar OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH=$wt \
    $SF scripts/cutting/tofu_policy_episodes.py --mode expert --seeds $first $count \
    --dx 4.0e-3 --robot-standoff 0.60 --robot-side stage14 --food-on-board --level-board --food-height 0.03 --fit-support tray \
    --clear --scene $R/scenes/lidar_kitchen_full_lidar --photo $R/scenes/kitchen_full_f20293.png --out $R/runs_p4/$name "$@" \
    > $R/runs_p4/$name.log 2>&1)
  rc=$?  # before any command substitution: $(date) would overwrite $?
  echo "exit=$rc $(date +%T) commit $(git -C $wt rev-parse --short HEAD)" >> $R/runs_p4/$name.log
}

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

what="C0 데모 생성 (시드 0-179, σ 0, 5b05fe3)"; max=90
[ -d $WT ] || { log "no DART worktree"; exit 2; }
[ "$(git -C $WT rev-parse --short HEAD)" = 5b05fe3 ] || { log "worktree is not at 5b05fe3"; exit 2; }
for n in c0_0 c0_60 c0_120 c0_90; do [ -e $R/runs_p4/$n ] && { log "runs_p4/$n exists"; exit 1; }; done

k=0 said=0
while :; do
  if gpu_free; then k=$((k + 1)); else k=0; fi
  if [ $k -ge 4 ]; then
    (set -o noclobber; echo "teammate | 제안 4 $what | start $(date +%H:%M) | max $max min" > $LOCK) 2>/dev/null && break
    k=0  # someone took the lock between the checks
  fi
  [ $said = 1 ] || { log "P4-WAITING: lock '$(cat $LOCK 2>/dev/null)', GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; said=1; }
  sleep 60
done
mon=""
trap '[ -n "$mon" ] && kill $mon 2>/dev/null; grep -q "^teammate | 제안 4" $LOCK 2>/dev/null && rm -f $LOCK && log "P4-GPU-LOCK-RELEASED"' EXIT
log "P4-GPU-LOCK-TAKEN: $(cat $LOCK)"
# GPU memory every 10 s, to choose how many processes the 180-seed run can take
(while :; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"; sleep 10; done) \
  >> $D/logs/gpu_mem_$mode.log 2>&1 &
mon=$!

case $mode in
  gen)
    gen $WT c0_0 0 60 &
    p1=$!
    sleep 20
    gen $WT c0_60 60 60 &
    p2=$!
    sleep 20
    gen $WT c0_120 120 60 &
    p3=$!
    # the teammate's rule (2026-11-04): if the GPU passes 10 GB in the first 3 minutes with three processes, stop them
    # and make the 180 seeds in two processes of 90 instead
    over=0
    for i in $(seq 36); do
      m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
      [ "$m" -gt 10240 ] && { over=$m; break; }
      sleep 5
    done
    if [ "$over" != 0 ]; then
      log "P4-GEN-MEM-OVER: $over MiB with three processes (> 10240): stopping them, two processes of 90 instead"
      pids=""
      for n in c0_0 c0_60 c0_120; do
        pids="$pids $(pgrep -f -- "--out $R/runs_p4/$n " | tr '\n' ' ')"
      done
      [ -n "${pids// /}" ] && kill $pids 2>/dev/null
      # Kit has its own exit handlers and its teardown sometimes hangs: SIGKILL whatever is alive 60 s after SIGTERM,
      # so that the wait below cannot block while we hold the GPU lock
      alive=""
      for i in $(seq 60); do
        alive=""
        for pid in $pids; do kill -0 $pid 2>/dev/null && alive="$alive $pid"; done
        [ -z "$alive" ] && break
        sleep 1
      done
      [ -n "$alive" ] && { log "P4-GEN-KILL9:$alive (alive 60 s after SIGTERM)"; kill -9 $alive 2>/dev/null; }
      wait $p1 $p2 $p3
      for n in c0_0 c0_60 c0_120; do
        mv $R/runs_p4/$n.log $R/runs_p4/$n.killed_3proc.log
        rm -rf $R/runs_p4/$n
      done
      # two new processes only on an empty GPU (under 1 GB, no compute process but ComfyUI or Ollama), up to 2 min:
      # stacked on a process that did not go away they would really run out of memory
      free=0
      for i in $(seq 24); do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        busy=0
        for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
          ps -o args= -p $pid 2>/dev/null | grep -qiE "comfyui|ollama" || busy=1
        done
        [ "$used" -lt 1024 ] && [ $busy = 0 ] && { free=1; break; }
        sleep 5
      done
      [ $free = 1 ] || { log "P4-GEN-NOT-FREE: GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) 2 min after stopping the three; two of 90 not started"; exit 1; }
      gen $WT c0_0 0 90 &
      p1=$!
      sleep 20
      gen $WT c0_90 90 90 &
      wait $p1 $!
    else
      log "P4-GEN-MEM-OK: three processes stayed under 10240 MiB for 3 min"
      wait $p1 $p2 $p3
    fi
    ;;
esac
log "P4-GPU-$mode-DONE: $(grep -h '^exit=' $R/runs_p4/*.log 2>/dev/null | tr '\n' ' ')"
