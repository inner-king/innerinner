#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# DP B / D' (teammate, 12-11; POLICY_ALT_DP_SMOLVLA_r1: B/D' only if done by 08:30): waits for this server's DP training-background chain to log
# "chain done", then alt_eval_chain_r1.sh diffusion on the given background (seeds from run_eval_r12.sh's background index). usage: dp_bd_go_r1.sh <background>
set -u
H=${LOGS}/one_arm_elrobot/dice_runner; C=$H/eval_alt_r1/chain_diffusion.log
until grep -q 'chain done' $C 2>/dev/null; do grep -q 'exit\|rc=[1-9]' <(grep -E 'end rc=[1-9]|not ready' $C) && { echo "[$(date +%F_%T)] earlier chain failed: not starting $1" >> $H/eval_alt_r1/dp_bd_go.log; exit 3; }; sleep 60; done
echo "[$(date +%F_%T)] training-background chain done: $1" >> $H/eval_alt_r1/dp_bd_go.log
cd $H && ALT_PYTHONPATH=${DATA}/dp_eval_pylib_r1 bash alt_eval_chain_r1.sh diffusion ${DATA}/simfoundry_train_20261210/train_alt_dp_r1/colab_out/train/diffusion_main/checkpoints/last/pretrained_model ${DATA}/simfoundry_train_20261210/train_alt_dp_r1/ds_main_dp224 39811 $1
echo "[$(date +%F_%T)] $1 chain rc=$?" >> $H/eval_alt_r1/dp_bd_go.log
