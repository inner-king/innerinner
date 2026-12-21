#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# The Diffusion Policy candidate on this server (teammate, 12-10; POLICY_ALT_DP_SMOLVLA_r1 8b4113aa + the 224 rider): waits for a free GPU, then
#  (1) a 30-step training probe (train_alt_r1.sh diffusion) and the alt server's CPU self-test on that probe checkpoint (an action of 7 must come back),
#  (2) the 600-step rate run, (3) the steps decision from the step-500 average rate, written once to STEPS_DECISION_dp_r1.txt (the rule: the largest multiple
#      of 1000 that ends by 04:30, 60 s margin, at most the default 100000; batch 8 = the default), (4) the real run. Stops at the first failure. Log dp_go.log.
set -u
A=${DATA}/simfoundry_train_20261210/train_alt_dp_r1; DS=$A/ds_main_dp224/dice_base; D=${LOGS}/one_arm_elrobot/dice_runner
B=${LOGS}/tofu_policy/envs/lerobot/bin; WT=${REPO}; G=$A/dp_go.log
log() { echo "[$(date +%T)] $*" >> $G; }
gpu_free() { [ ! -e ${LOGS}/GPU_LOCK ] && [ -z "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ]; }
[ -f $DS/meta/info.json ] || { log "no dataset $DS: stop"; exit 2; }
log "waiting for a free GPU"; until gpu_free; do sleep 20; done; log "GPU free"
cd /tmp
LEROBOT_BIN=$B $D/train_alt_r1.sh diffusion probe30 $DS $A/probe 30 8 30
grep -q "DONE rc=0" $A/probe/train_diffusion_probe30.log || { log "probe failed: $(tail -c 300 $A/probe/train_diffusion_probe30.log | tr '\n\r' '  ')"; exit 3; }
P=$A/probe/train/diffusion_probe30/checkpoints/last/pretrained_model
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 taskset -c 12-13 $B/python $D/alt_policy_server_r1.py $WT --ckpt $P --port 6124 --device cpu > $A/probe/selftest_server.log 2>&1 & S=$!
for i in $(seq 120); do grep -q "^ready" $A/probe/selftest_server.log && break; kill -0 $S 2>/dev/null || break; sleep 2; done
$B/python $D/alt_server_selftest_r1.py $WT 6124 3 > $A/probe/selftest_client.log 2>&1; kill $S 2>/dev/null
grep -q "^2 (7,)" $A/probe/selftest_client.log || { log "server self-test failed: $(cat $A/probe/selftest_client.log | tr '\n' ' ' | cut -c1-300)"; exit 4; }
log "probe + server self-test OK ($(grep -E '^[0-9] ' $A/probe/selftest_client.log | tr '\n' ' '))"
until gpu_free; do sleep 10; done
LEROBOT_BIN=$B $D/train_alt_r1.sh diffusion rate600 $DS $A/rate 600 8 600
L=$A/rate/train_diffusion_rate600.log; grep -q "DONE rc=0" $L || { log "rate run failed"; exit 5; }
R=$(tr '\r' '\n' < $L | grep -E " 500/600 \[" | head -1)
EL=$(echo "$R" | grep -o '\[[0-9:]*<' | tr -d '[<'); SEC=$(echo "$EL" | awk -F: '{ if (NF==3) print $1*3600+$2*60+$3; else print $1*60+$2 }')
NOW=$(date +%s); END=$(date -d "$(date -d tomorrow +%F) 04:30:00" +%s); [ "$(date +%H)" -lt 12 ] && END=$(date -d "$(date +%F) 04:30:00" +%s)
AVAIL=$(( END - NOW - 60 - 20 ))
STEPS=$(python3 -c "import sys; r=500/float(sys.argv[1]); s=int(float(sys.argv[2])*r//1000*1000); print(min(s,100000), round(r,3))" $SEC $AVAIL)
read -r N RATE <<< "$STEPS"
[ "$N" -ge 1000 ] || { log "steps $N < 1000: stop"; exit 6; }
cat > $A/STEPS_DECISION_dp_r1.txt <<EOF2
Diffusion Policy steps decision (teammate, written by dp_go_r1.sh at $(date +%F_%T); POLICY_ALT_DP_SMOLVLA_r1 8b4113aa, decided once from the 500-step rate)
rate run: train_alt_r1.sh diffusion rate600 ($(hostname -I | cut -d' ' -f1), batch 8, the same dataset and arguments as the real run), log $L
step 500 at tqdm elapsed $EL = $SEC s -> 500 / $SEC = $RATE step/s (average)
available: now -> 04:30:00 = $(( END - NOW )) s, minus 60 s margin and ~20 s start-up = $AVAIL s
$AVAIL s x $RATE step/s -> the largest multiple of 1000, at most the default 100000: $N
batch: 8 (LeRobot TrainPipelineConfig default; the rate run ran it on 12 GB). save_freq: $N (the last checkpoint only is evaluated)
STEPS $N BATCH 8
EOF2
log "decision: $N steps at $RATE step/s ($(md5sum $A/STEPS_DECISION_dp_r1.txt | cut -c1-8))"
LEROBOT_BIN=$B $D/train_alt_r1.sh diffusion main $DS $A/out $N 8 $N &
log "real run launched ($N steps)"; wait
log "real run ended: $(grep -o 'DONE rc=[0-9]* [0-9:]*' $A/out/train_diffusion_main.log)"
