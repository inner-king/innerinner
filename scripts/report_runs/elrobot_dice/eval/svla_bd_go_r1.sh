#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# SmolVLA B / D' (teammate, 12-11; POLICY_ALT_DP_SMOLVLA_r1: B/D' only if done by 08:30) on a server whose food v2 chain must end first: waits for
# "EVAL DONE" (or any "stop" line) in that chain's log, then alt_eval_chain_r1.sh smolvla on the given background, with the SmolVLA checkpoint copied
# here from ${SERVER} (pretrained_model md5 list a684e271a565, hf_home_codelead 2748d3c09412). r2-in-place 05:0x: log offset. usage: svla_bd_go_r1.sh <background> <food chain log>
set -u
H=${LOGS}/one_arm_elrobot/dice_runner; G=$H/eval_alt_r1/svla_bd_go.log; mkdir -p $H/eval_alt_r1
K=$(( $(wc -l < $2) + 1 ))  # only lines written after this start count (r_v2_go_r1's log holds the 03:43 ceiling "stop" line)
until tail -n +$K $2 | grep -q 'EVAL DONE\|stop'; do sleep 60; done
echo "[$(date +%F_%T)] food chain ended ($(tail -n +$K $2 | grep -m1 'EVAL DONE\|stop')): smolvla $1" >> $G
cd $H && ALT_HF_HOME=${HF_HOME} bash alt_eval_chain_r1.sh smolvla ${DATA}/simfoundry_train_20261210/train_alt_smolvla_r1/out/train/smolvla_main/checkpoints/last/pretrained_model ${DATA}/simfoundry_train_20261210/train_main_realwrist_r1/ds_main 39812 $1
echo "[$(date +%F_%T)] $1 chain rc=$?" >> $G
