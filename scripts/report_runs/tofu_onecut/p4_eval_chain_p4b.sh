#!/usr/bin/env bash
# Local side of the proposal-4 control C0 evaluation after the teammate moved window 2 (training seed 2) to ${SERVER}
# (2026-11-04 22:16): window 1 (training seeds 0 and 1, n10 then n5 each) on ${SERVER} as eval_chain_p4.sh did; training
# seed 2's two cells (n10, n5) run whole on ${SERVER} (teammate, ${SERVER}/policy_eval/run_c0_s4.sh), are pulled into
# evals_lidar_s4/, checked and moved into evals_lidar by teammate, and merged here with run_one's cp. This script waits for
# both merged seed-2 folders before the summary and the verdict (p4_analyze.py). Session-independent (nohup setsid).
set -u
R=${LOGS}/tofu_policy
D=${LOGS}/final_veg/policy_design/p4
SF=${CONDA}/envs/simfoundry/bin/python
log() { echo "$(date +%T) $*"; }
have() { [ -f $R/ckpt/image_lidar_c0_s$1/pretrained_model/model.safetensors ]; }
merged() { [ -d $R/evals_lidar/merged_c0n$1_image_s2 ] && [ "$(ls $R/evals_lidar/merged_c0n$1_image_s2/ep_*.json 2>/dev/null | wc -l)" = 50 ]; }

until have 0 && have 1; do sleep 120; done
log "WINDOW-1-READY seeds 0 1 (${SERVER})"
$D/run_p4.sh 0 1
log "WINDOW-1-END"
until merged 10 && merged 5; do sleep 120; done
log "SEED-2-MERGED (${SERVER} window, checked and merged by teammate)"
$D/run_p4.sh summary && CUDA_VISIBLE_DEVICES= $SF $D/p4_analyze.py && log "EVAL-CHAIN-DONE" || log "EVAL-CHAIN-ANALYZE-FAILED"
