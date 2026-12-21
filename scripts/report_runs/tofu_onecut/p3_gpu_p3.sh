#!/usr/bin/env bash
# Proposal-3 GPU windows (p3/plan_ko.md, md5 a8a6ef90ef1367138ff1145d8f1294df). Expert episodes with the scene arguments
# of d1/eval_d1.sh and tofu_policy/scripts/gen_lidar.sh (3.0 cm tofu on the levelled board, robot from stage
# 14's side, standoff 0.60), written to tofu_policy/runs_p3/<name>. GPU_LOCK_PROTOCOL.md: four free checks in a
# row a minute apart (no lock, under 1 GB, no compute process but ComfyUI or Ollama), noclobber, release only our lock.
# Usage: gpu_p3.sh a                    A  = ffa310e, seeds 0-3 (the twin's reference, and T1)
#        gpu_p3.sh bs <dart worktree>   B  = new branch sigma 0, S = new branch sigma 10 mm, seeds 0-3
#        gpu_p3.sh c                    C  = ffa310e again, seeds 0-3 (only when T0 condition 2 fails)
#        gpu_p3.sh gen <dart worktree>  seeds 0-179 at sigma 10 mm, three processes of 60 seeds
#        gpu_p3.sh gen2 <dart worktree> the same in two processes of 90 seeds (when three do not fit in the GPU)
set -u
R=${LOGS}/tofu_policy
D=${LOGS}/final_veg/policy_design/p3
SF=${CONDA}/envs/simfoundry/bin/python
PIN=${REPO}
LOCK=${LOGS}/GPU_LOCK
SIGMA=10
log() { echo "$(date +%T) $*"; }
mode=${1:?usage: gpu_p3.sh a | bs <wt> | c | gen <wt> | gen2 <wt>}
WT=${2:-}

gen() {  # gen <worktree> <name> <first> <count> [extra...]
  local wt=$1 name=$2 first=$3 count=$4 rc
  shift 4
  mkdir -p $R/runs_p3
  (cd $wt && OMNIGIBSON_DATA_PATH=$R/datasets_lidar OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH=$wt \
    $SF scripts/cutting/tofu_policy_episodes.py --mode expert --seeds $first $count \
    --dx 4.0e-3 --robot-standoff 0.60 --robot-side stage14 --food-on-board --level-board --food-height 0.03 --fit-support tray \
    --clear --scene $R/scenes/lidar_kitchen_full_lidar --photo $R/scenes/kitchen_full_f20293.png --out $R/runs_p3/$name "$@" \
    > $R/runs_p3/$name.log 2>&1)
  rc=$?  # before any command substitution: $(date) would overwrite $?
  echo "exit=$rc $(date +%T) commit $(git -C $wt rev-parse --short HEAD)" >> $R/runs_p3/$name.log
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

case $mode in
  a | c) what="쌍둥이 기준 ${mode^^} (ffa310e, 시드 0-3)"; max=15 ;;
  bs) what="쌍둥이 B와 맛보기 S (새 가지, 시드 0-3)"; max=20 ;;
  gen | gen2) what="DART 데모 생성 (시드 0-179, σ ${SIGMA} mm, $mode)"; max=90 ;;
  *) echo "unknown mode $mode"; exit 2 ;;
esac
case $mode in bs | gen | gen2) [ -n "$WT" ] && [ -d $WT ] || { log "no DART worktree given"; exit 2; } ;; esac

k=0 said=0
while :; do
  if gpu_free; then k=$((k + 1)); else k=0; fi
  if [ $k -ge 4 ]; then
    (set -o noclobber; echo "teammate | 제안 3 $what | start $(date +%H:%M) | max $max min" > $LOCK) 2>/dev/null && break
    k=0  # someone took the lock between the checks
  fi
  [ $said = 1 ] || { log "P3-WAITING: lock '$(cat $LOCK 2>/dev/null)', GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; said=1; }
  sleep 60
done
mon=""
trap '[ -n "$mon" ] && kill $mon 2>/dev/null; grep -q "^teammate | 제안 3" $LOCK 2>/dev/null && rm -f $LOCK && log "P3-GPU-LOCK-RELEASED"' EXIT
log "P3-GPU-LOCK-TAKEN: $(cat $LOCK)"
# GPU memory every 10 s, to choose how many processes the 180-seed run can take
(while :; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"; sleep 10; done) \
  >> $D/logs/gpu_mem_$mode.log 2>&1 &
mon=$!

case $mode in
  a) gen $PIN twin_a 0 4 ;;
  c) gen $PIN twin_c 0 4 ;;
  bs)
    gen $WT twin_b 0 4 &
    p=$!
    sleep 20
    gen $WT smoke_s 0 4 --dart-sigma-mm $SIGMA &
    wait $p $!
    ;;
  gen)
    gen $WT dart_0 0 60 --dart-sigma-mm $SIGMA &
    p1=$!
    sleep 20
    gen $WT dart_60 60 60 --dart-sigma-mm $SIGMA &
    p2=$!
    sleep 20
    gen $WT dart_120 120 60 --dart-sigma-mm $SIGMA &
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
      log "P3-GEN-MEM-OVER: $over MiB with three processes (> 10240): stopping them, two processes of 90 instead"
      pids=""
      for n in dart_0 dart_60 dart_120; do
        pids="$pids $(pgrep -f -- "--out $R/runs_p3/$n " | tr '\n' ' ')"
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
      [ -n "$alive" ] && { log "P3-GEN-KILL9:$alive (alive 60 s after SIGTERM)"; kill -9 $alive 2>/dev/null; }
      wait $p1 $p2 $p3
      for n in dart_0 dart_60 dart_120; do
        mv $R/runs_p3/$n.log $R/runs_p3/$n.killed_3proc.log
        rm -rf $R/runs_p3/$n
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
      [ $free = 1 ] || { log "P3-GEN-NOT-FREE: GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) 2 min after stopping the three; two of 90 not started"; exit 1; }
      gen $WT dart_0 0 90 --dart-sigma-mm $SIGMA &
      p1=$!
      sleep 20
      gen $WT dart_90 90 90 --dart-sigma-mm $SIGMA &
      wait $p1 $!
    else
      log "P3-GEN-MEM-OK: three processes stayed under 10240 MiB for 3 min"
      wait $p1 $p2 $p3
    fi
    ;;
  gen2)
    gen $WT dart_0 0 90 --dart-sigma-mm $SIGMA &
    p1=$!
    sleep 20
    gen $WT dart_90 90 90 --dart-sigma-mm $SIGMA &
    wait $p1 $!
    ;;
esac
log "P3-GPU-$mode-DONE: $(grep -h '^exit=' $R/runs_p3/*.log 2>/dev/null | tr '\n' ' ')"
