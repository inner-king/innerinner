#!/usr/bin/env bash
# Local side of the proposal-4 control C0 run (p4/plan_ko.md), session-independent (nohup setsid): window 1 evaluates training seeds
# 0 and 1 once finish_p4.sh has copied both checkpoints, window 2 seed 2; each window takes the GPU lock itself
# (run_p4.sh). Then the summary table and the verdict with its figure (p4_analyze.py). The session watching this log
# tells teammate and teammate when a window starts and ends.
set -u
R=${LOGS}/tofu_policy
D=${LOGS}/final_veg/policy_design/p4
SF=${CONDA}/envs/simfoundry/bin/python
log() { echo "$(date +%T) $*"; }
have() { [ -f $R/ckpt/image_lidar_c0_s$1/pretrained_model/model.safetensors ]; }

until have 0 && have 1; do sleep 120; done
log "WINDOW-1-READY seeds 0 1"
$D/run_p4.sh 0 1
log "WINDOW-1-END"
until have 2; do sleep 120; done
log "WINDOW-2-READY seed 2"
$D/run_p4.sh 2
log "WINDOW-2-END"
$D/run_p4.sh summary && CUDA_VISIBLE_DEVICES= $SF $D/p4_analyze.py && log "EVAL-CHAIN-DONE" || log "EVAL-CHAIN-ANALYZE-FAILED"
