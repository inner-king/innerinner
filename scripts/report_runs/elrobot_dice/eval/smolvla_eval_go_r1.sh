#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# SmolVLA (POLICY_ALT_DP_SMOLVLA_r1) on ${SERVER} (teammate, 12-11): waits for the training's DONE line; on rc=0 and the training's GPU_LOCK released,
# alt_eval_chain_r1.sh smolvla on kitchen_mesh then kitchen_p1 (the training background seeds 900-919, 1900-1919). Log: eval_alt_r1/smolvla_go.log.
set -u
T=${DATA}/simfoundry_train_20261210/train_alt_smolvla_r1; L=$T/out/train_smolvla_main.log
H=${LOGS}/one_arm_elrobot/dice_runner; G=$H/eval_alt_r1/smolvla_go.log; mkdir -p $H/eval_alt_r1
log() { echo "[$(date +%F_%T)] $*" >> $G; }
log "waiting for the training DONE line"
until grep -q 'TRAIN-smolvla_main-DONE' $L 2>/dev/null; do sleep 60; done
grep -q 'TRAIN-smolvla_main-DONE rc=0' $L || { log "training DONE rc != 0: stop"; exit 6; }
CK=$T/out/train/smolvla_main/checkpoints/last/pretrained_model
log "training done; ckpt $(realpath $CK) model md5 $(md5sum < $CK/model.safetensors | cut -c1-32)"
cd $H && ALT_HF_HOME=${HF_HOME} bash alt_eval_chain_r1.sh smolvla $CK ${DATA}/simfoundry_train_20261210/train_main_realwrist_r1/ds_main 39812 kitchen_mesh kitchen_p1
log "chain rc=$?"
