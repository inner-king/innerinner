#!/bin/bash
# 손 없음 판 다시 그리기(dataset_inputs.py --variant nh export)가 도는 동안, 다 만든 4개 묶음(part)을 3분마다 Drive 에 올린다(10-24).
# Colab 노트북 6s 셀이 새로 올라온 묶음만 풀어 이어 만든다 → 다시 그리기가 다 끝나기 전에 Colab 을 시작할 수 있다.
#   nohup bash scripts/cutting/cosmos/stream_upload.sh > outputs/cosmos_stream_upload.log 2>&1 &
# 다시 그리기가 끝나면 마지막으로 한 번 더 묶고 올린 뒤 STREAM_UPLOAD_DONE 을 찍고 끝난다. 멈추기: kill <이 셸 pid>.
set -u
cd "$(dirname "$0")/../../.."
P=$HOME/miniconda3/envs/cutsim/bin/python
UP=outputs/cosmos_dataset_upload_nh
DST="gdrive_rw:cutting-vla/cosmos/dataset_inputs_nh"
PID=$(cat outputs/cosmos_dataset_inputs_logs/export_nh.pid)
echo "[$(date +%T)] 다시 그리기 pid $PID 를 보며 4개 묶음을 올림"
while :; do
  alive=0; kill -0 "$PID" 2>/dev/null && alive=1
  $P scripts/cutting/cosmos/dataset_inputs.py --variant nh pack --part_size 4 2>&1 | grep "새로 씀"
  rclone copy "$UP" "$DST" --include "cosmos_ds_inputs_part*.zip" 2>&1 | grep -v NOTICE
  n=$(ls $UP/cosmos_ds_inputs_part*.zip 2>/dev/null | wc -l)
  echo "[$(date +%T)] 올린 묶음 $n/20"
  [ "$alive" -eq 0 ] && break
  sleep 180
done
echo "[$(date +%T)] STREAM_UPLOAD_DONE"
