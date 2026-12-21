#!/usr/bin/env bash
# (나) evaluation run: eval_lidar.sh <host> <mode: expert|blind|policy> <name> <first> <count> [extra...]
# Same scene settings as gen_lidar.sh (3.0 cm tofu on the levelled board, robot from stage 14's side, standoff 0.60).
set -u
host=$1; mode=$2; name=$3; first=$4; count=$5; shift 5
R=${LOGS}/tofu_policy
if [ "$host" = ${SERVER} ]; then WT=${REPO}; else WT=$HOME/tofu_policy/code; fi
mkdir -p $R/evals_lidar
cd $WT || exit 1
OMNIGIBSON_DATA_PATH=$R/datasets_lidar OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH=$WT \
  $HOME/miniforge3/envs/simfoundry/bin/python scripts/cutting/tofu_policy_episodes.py --mode $mode --seeds $first $count \
  --dx 4.0e-3 --robot-standoff 0.60 --robot-side stage14 --food-on-board --level-board --food-height 0.03 --fit-support tray \
  --clear --scene $R/scenes/lidar_kitchen_full_lidar --photo $R/scenes/kitchen_full_f20293.png --out $R/evals_lidar/$name "$@" \
  > $R/evals_lidar/$name.log 2>&1
echo "exit=$? $(date +%T)" >> $R/evals_lidar/$name.log
