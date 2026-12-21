#!/usr/bin/env bash
# (나) image ACT on r3train after the (나) state checkpoint has been fetched (one ssh transfer at a time).
R=${LOGS}/tofu_policy
until grep -q "checkpoint fetched\|NO CHECKPOINT" $R/evals_lidar_state_auto.log 2>/dev/null; do sleep 30; done
sleep 30
for i in 1 2 3; do
  tar cf - -C $R/ds_lidar tofu_image | timeout 600 ssh -F $R/colab/ssh_config_r3train r3train 'mkdir -p /content/ds_lidar && rm -rf /content/ds_lidar/tofu_image && tar xf - -C /content/ds_lidar && (nohup bash /content/train_r3.sh image _lidar /content/ds_lidar 30000 32 --num_workers=10 --dataset.image_transforms.enable=true > /dev/null 2>&1 &) && echo LIDAR-IMAGE-TRAIN-STARTED' 2>/dev/null && break
  sleep 30
done
date +%T
