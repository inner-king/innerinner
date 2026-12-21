#!/usr/bin/env bash
set -u
E=${LOGS}/one_arm_elrobot/dice_runner/evals
S=c518daea
OUT=${LOGS}/onearm_dice_policy/pi05_eval_016500_a3012cb_r3
T=${REPO}/scripts/cutting/policy/elrobot_eval_summary.py
PY=${CONDA}/envs/simfoundry/bin/python
args=()
for bg in kitchen_mesh kitchen_p1 mailbox droid2_270; do
  d=$(ls -d $E/eval_a3012cb_${bg}_v5b_visual_realistic_stainless_white_painted_$S)
  for c in $d/chunk_?????; do [ -d "$c" ] && args+=("${bg}_$(basename $c | sed 's/chunk_0*//')=$c"); done
done
printf '%s\n' "${args[@]}"
cd ${REPO}
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 19 taskset -c 12-13 $PY $T --knife v5b_visual \
  --e-file ${LOGS}/onearm_dice_policy/train_mat_r1/e.json \
  --out $OUT/teammate_final80_summary_r1.json "${args[@]}"
echo "rc=$?"
