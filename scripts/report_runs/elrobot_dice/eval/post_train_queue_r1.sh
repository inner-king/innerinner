#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Post-training GPU queue (teammate, 2026-12-04):
#   Waits for the ACT main training wrapper PID -> verifies training completion (5 conditions + dprime_eval clean) ->
#   runs adhesion GPU check (retry on rc 2) + CPU adhesion judge (never blocks eval) ->
#   runs eval pre-flight (TRAIN_RUNBOOK_r8 §9: test_run_eval_r2 + --check-ceiling + --dry-run) ->
#   runs 4-background serial evaluation (kitchen_mesh -> kitchen_p1 -> mailbox -> droid2_270; retry rc 2; continue on rc!=0).
#   Does NOT run §10 summary or C2/C3.
#
# usage: post_train_queue_r1.sh <TRAIN_WRAPPER_PID>
set -u

WRAPPER_PID=${1:-}
if ! [[ "$WRAPPER_PID" =~ ^[0-9]+$ ]]; then
  echo "usage: post_train_queue_r1.sh <TRAIN_WRAPPER_PID>" >&2
  exit 1
fi

RB=${PTQ_RB:-${LOGS}/onearm_dice_policy/train_main}
WT=${PTQ_WT:-${REPO}}
DR=${PTQ_DR:-${LOGS}/one_arm_elrobot/dice_runner}
POST_DIR=${PTQ_POST_DIR:-${LOGS}/onearm_dice_policy/post_train}
ADH_OUT=${PTQ_ADH_OUT:-${LOGS}/onearm_dice_policy/adhesion_gpu_r1}
ADH_CHECK=${PTQ_ADH_CHECK:-$POST_DIR/adhesion_gpu_check_r1.sh}
ADH_JUDGE=${PTQ_ADH_JUDGE:-$POST_DIR/adhesion_judge_r1.py}
EVAL_TEST=${PTQ_EVAL_TEST:-$DR/test_run_eval_r2.sh}
RUN_EVAL=${PTQ_RUN_EVAL:-$DR/run_eval_r2.sh}
KNIFE=${PTQ_KNIFE:-v5b_visual}
EVAL_SHA=${PTQ_EVAL_SHA:-ab2b39b5a0da3c05fea4fa8e89f6efa92c641552}
PY=${PTQ_PY:-${CONDA}/envs/simfoundry/bin/python}
POLL_S=${PTQ_POLL_S:-60}
RETRY_S=${PTQ_RETRY_S:-60}
RETRY_MAX=${PTQ_RETRY_MAX:-30}
WAIT_PATTERN=${PTQ_WAIT_PATTERN:-train_main_r1.sh}
CPU_SET=${PTQ_CPU_SET:-12-13}

mkdir -p "$POST_DIR" "$RB/log"
LOG="$POST_DIR/post_train_queue.log"
PIDS_FILE="$POST_DIR/post_train_queue.pids"

log() {
  echo "$(date +%F_%T) $*" | tee -a "$LOG"
}

record_pid() {
  echo "$(date +%F_%T) $1 $2" >> "$PIDS_FILE"
}

record_pid queue_pid "$$"
log "post_train_queue START pid=$$ wrapper_pid=$WRAPPER_PID wait_pattern=$WAIT_PATTERN"

# 0. Wait while training wrapper PID is alive and matches expected cmdline (never treat empty log as done)
while kill -0 "$WRAPPER_PID" 2>/dev/null; do
  CMDLINE=$(tr '\0' ' ' < "/proc/$WRAPPER_PID/cmdline" 2>/dev/null || true)
  if ! printf '%s' "$CMDLINE" | grep -Fq "$WAIT_PATTERN"; then
    log "wrapper_pid=$WRAPPER_PID cmdline no longer matches [$WAIT_PATTERN]: wait loop ended"
    break
  fi
  sleep "$POLL_S"
done
log "wait_done wrapper_pid=$WRAPPER_PID"

# 1. Training verification (5 conditions + dprime_eval worktree clean at EVAL_SHA)
verify_training() {
  local exit_file="$RB/train_main_r1.exit"
  local log_file="$RB/log/train_main_r1.log"
  local md5_file="$RB/log/ckpt.md5"
  local ckpt_root="$RB/out/train/act_dicebase_main/checkpoints"

  [ -s "$exit_file" ] || { echo "missing_or_empty:$exit_file"; return 1; }
  grep -Eq 'train_main_r1 exit=0(\s|$)' "$exit_file" || { echo "bad_exit_file:$(cat "$exit_file")"; return 1; }

  [ -s "$log_file" ] || { echo "missing_or_empty:$log_file"; return 1; }
  grep -Fq 'train_main_r1 DONE rc=0' "$log_file" || { echo "missing_DONE_in_log:$log_file"; return 1; }

  [ -s "$md5_file" ] || { echo "missing_or_empty:$md5_file"; return 1; }

  local step
  for step in 010000 020000 030000 040000 050000 060000 070000 080000 090000 100000; do
    [ -d "$ckpt_root/$step" ] || { echo "missing_ckpt_dir:$ckpt_root/$step"; return 1; }
  done
  [ -f "$ckpt_root/100000/pretrained_model/model.safetensors" ] || { echo "missing_100000_model"; return 1; }
  local last_target
  last_target=$(readlink "$ckpt_root/last" 2>/dev/null || true)
  if [ "$last_target" != "100000" ] && [ "$(basename -- "$(realpath "$ckpt_root/last" 2>/dev/null || true)")" != "100000" ]; then
    echo "bad_last_link:${last_target:-missing}"
    return 1
  fi

  local got_sha
  got_sha=$(git -C "$WT" rev-parse HEAD 2>/dev/null || true)
  [ "$got_sha" = "$EVAL_SHA" ] || { echo "wt_head_mismatch:$got_sha!=$EVAL_SHA"; return 1; }
  [ -z "$(git -C "$WT" status --porcelain 2>/dev/null)" ] || { echo "wt_dirty:$WT"; return 1; }
  return 0
}

TRAIN_ERR=$(verify_training)
if [ $? -ne 0 ]; then
  log "post_train_queue STOP training-check ($TRAIN_ERR)"
  exit 4
fi
log "step1 training-check PASS"

# Helper: run command with retry on rc 2 (GPU busy / lock held)
run_with_rc2_retry() {
  local label=$1 out_log=$2
  shift 2
  local attempt=0 rc=0
  while true; do
    attempt=$((attempt + 1))
    log "run $label attempt=$attempt start"
    if [ -n "$out_log" ]; then
      "$@" > "$out_log" 2>&1 &
    else
      "$@" >> "$LOG" 2>&1 &
    fi
    local cpid=$!
    record_pid "$label" "$cpid"
    wait "$cpid"
    rc=$?
    log "run $label attempt=$attempt pid=$cpid rc=$rc end"
    if [ "$rc" -ne 2 ] || [ "$attempt" -gt "$RETRY_MAX" ]; then
      return "$rc"
    fi
    log "run $label rc=2 (GPU busy/locked): retrying in ${RETRY_S}s ($attempt/$RETRY_MAX)"
    sleep "$RETRY_S"
  done
}

# 2. Adhesion GPU confirmation + CPU judge (never blocks evaluation)
run_with_rc2_retry "adhesion_gpu_check" "$POST_DIR/adhesion_gpu_check.out" bash "$ADH_CHECK"
ADH_RC=$?
log "step2 adhesion_gpu_check rc=$ADH_RC"

CUDA_VISIBLE_DEVICES= taskset -c "$CPU_SET" nice -n 19 "$PY" "$ADH_JUDGE" --run-dir "$ADH_OUT" \
  > "$POST_DIR/adhesion_judge.out" 2>&1 &
JUDGE_PID=$!
record_pid "adhesion_judge" "$JUDGE_PID"
wait "$JUDGE_PID"
JUDGE_RC=$?
log "step2 adhesion_judge pid=$JUDGE_PID rc=$JUDGE_RC"

# 3. Evaluation pre-flight checks (TRAIN_RUNBOOK_r8 §9)
CK="$RB/out/train/act_dicebase_main/checkpoints/100000/pretrained_model"
CUDA_VISIBLE_DEVICES= taskset -c "$CPU_SET" nice -n 19 bash "$EVAL_TEST" "$WT" \
  > "$RB/log/test_run_eval_r2.out" 2>&1 &
TEST_PID=$!
record_pid "test_run_eval_r2" "$TEST_PID"
wait "$TEST_PID"
TEST_RC=$?
log "step3 test_run_eval_r2 pid=$TEST_PID rc=$TEST_RC"
if [ "$TEST_RC" -ne 0 ]; then
  log "post_train_queue STOP eval-preflight (test_run_eval_r2 rc=$TEST_RC)"
  exit 5
fi

RUN_BGS=()
SKIPPED_BGS=()
for bg in kitchen_mesh kitchen_p1 mailbox droid2_270; do
  bash "$RUN_EVAL" "$WT" "$bg" "$CK" "$RB/ds_main" "$RB/e.json" "$KNIFE" --check-ceiling \
    > "$RB/log/preflight_ceiling_${bg}.out" 2>&1 &
  CPID=$!
  record_pid "preflight_ceiling_${bg}" "$CPID"
  wait "$CPID"
  CRC=$?
  log "step3 preflight check-ceiling bg=$bg rc=$CRC"

  if [ "$CRC" -ne 0 ]; then
    if [ "$bg" = "kitchen_mesh" ] || [ "$bg" = "kitchen_p1" ]; then
      log "post_train_queue STOP eval-preflight (train bg $bg check-ceiling rc=$CRC)"
      exit 5
    elif [ "$CRC" -eq 10 ]; then
      log "step3 exclude eval-only bg=$bg (check-ceiling rc=10)"
      SKIPPED_BGS+=("${bg}:ceiling10")
      continue
    else
      log "post_train_queue STOP eval-preflight (eval-only bg $bg check-ceiling rc=$CRC)"
      exit 5
    fi
  fi

  bash "$RUN_EVAL" "$WT" "$bg" "$CK" "$RB/ds_main" "$RB/e.json" "$KNIFE" --dry-run \
    > "$RB/log/preflight_dryrun_${bg}.out" 2>&1 &
  DPID=$!
  record_pid "preflight_dryrun_${bg}" "$DPID"
  wait "$DPID"
  DRC=$?
  log "step3 preflight dry-run bg=$bg rc=$DRC"

  if [ "$DRC" -ne 0 ]; then
    if [ "$bg" = "kitchen_mesh" ] || [ "$bg" = "kitchen_p1" ]; then
      log "post_train_queue STOP eval-preflight (train bg $bg dry-run rc=$DRC)"
      exit 5
    else
      log "post_train_queue STOP eval-preflight (eval-only bg $bg dry-run rc=$DRC)"
      exit 5
    fi
  fi
  RUN_BGS+=("$bg")
done

# 4. Serial evaluation across backgrounds (pre-registered order; continue even if one bg fails)
SUMMARY_PARTS=("adh_rc=$ADH_RC" "judge_rc=$JUDGE_RC")
for sk in "${SKIPPED_BGS[@]}"; do
  SUMMARY_PARTS+=("skip=$sk")
done

for bg in "${RUN_BGS[@]}"; do
  run_with_rc2_retry "eval_${bg}" "$RB/log/eval_${bg}.out" \
    bash "$RUN_EVAL" "$WT" "$bg" "$CK" "$RB/ds_main" "$RB/e.json" "$KNIFE"
  ERC=$?
  log "step4 eval bg=$bg final_rc=$ERC"
  SUMMARY_PARTS+=("${bg}=${ERC}")
done

log "post_train_queue DONE (${SUMMARY_PARTS[*]})"
exit 0
