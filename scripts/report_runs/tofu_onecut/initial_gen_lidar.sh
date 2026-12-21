#!/usr/bin/env bash
# Expert episodes in the LiDAR kitchen scene (나): gen_lidar.sh <host> <name> <first_seed> <count>
# Tofu moved onto the levelled board, 3.0 cm thick (teammate default until the user decides), robot from stage 14's side.
set -u
host=$1; name=$2; first=$3; count=$4
R=${LOGS}/tofu_policy
if [ "$host" = ${SERVER} ]; then WT=${REPO}; else WT=$HOME/tofu_policy/code; fi
mkdir -p $R/runs_lidar
cd $WT || exit 1
OMNIGIBSON_DATA_PATH=$R/datasets_lidar OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH=$WT \
  $HOME/miniforge3/envs/simfoundry/bin/python scripts/cutting/tofu_policy_episodes.py --mode expert --seeds $first $count \
  --dx 4.0e-3 --robot-standoff 0.60 --robot-side stage14 --food-on-board --level-board --food-height 0.03 --fit-support tray \
  --clear --scene $R/scenes/lidar_kitchen_full_lidar --photo $R/scenes/kitchen_full_f20293.png --out $R/runs_lidar/$name \
  > $R/runs_lidar/$name.log 2>&1
echo "exit=$? $(date +%T)" >> $R/runs_lidar/$name.log
