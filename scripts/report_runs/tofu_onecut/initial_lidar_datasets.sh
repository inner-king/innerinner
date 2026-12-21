#!/usr/bin/env bash
# (나): waits for the four generation runs, collects them, selects demos (dig rule off: its in-sim measure is not trusted
# in this scene), draws the contact sheet, builds the state and image datasets.
R=${LOGS}/tofu_policy
until [ "$(grep -l '^exit=' $R/runs_lidar/gen_a.log $R/runs_lidar/gen_b.log 2>/dev/null | wc -l)" -ge 2 ] && \
      [ "$(ssh -o BatchMode=yes ${USER}@${SERVER} "grep -l '^exit=' $R/runs_lidar/gen_c.log $R/runs_lidar/gen_d.log 2>/dev/null | wc -l")" -ge 2 ]; do sleep 20; done
rsync -a ${USER}@${SERVER}:$R/runs_lidar/gen_c ${USER}@${SERVER}:$R/runs_lidar/gen_d $R/runs_lidar/
P=${CONDA}/envs/simfoundry/bin/python
IGNORE_DIG=1 $P $R/scripts/select_demos.py --runs $R/runs_lidar/gen_a $R/runs_lidar/gen_b $R/runs_lidar/gen_c $R/runs_lidar/gen_d \
  --out $R/demos_lidar --sheet $R/figures/fig14_lidar_demo_contact_sheet.png
L=$R/envs/lerobot/bin/python
rm -rf $R/ds_lidar
CUDA_VISIBLE_DEVICES= $L $R/colab/lerobot_tools/npz_to_lerobot.py --list $R/demos_lidar/accepted.txt --root $R/ds_lidar --kinds state 2>&1 | grep -E "^state|Traceback"
CUDA_VISIBLE_DEVICES= $L $R/colab/lerobot_tools/npz_to_lerobot.py --list $R/demos_lidar/accepted.txt --root $R/ds_lidar --kinds image --skip-ticks 5 --vcodec h264 2>&1 | grep -E "^image|Traceback"
echo LIDAR-DS-DONE
