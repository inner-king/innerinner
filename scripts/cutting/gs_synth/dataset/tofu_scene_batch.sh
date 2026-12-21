#!/bin/bash
# [ours] 부엌 장면 두부 썰기 에피소드(라벨 포함): 시드 $1..$2 → $OUT/ep_<seed>/
#   SCENE=<배경 가우시안 .ply>  SCAN=<손목 스캔 폴더(카메라 자세)>  TOP=<탑 배경 폴더>  OUT=<출력>  ./tofu_scene_batch.sh 0 9
#   12-07 값: SCENE=~/tofu_gs/gs_runs/all2b/point_cloud.ply SCAN=arm_viewer/synth/scans/all2_sfm TOP=arm_viewer/synth/scans/top_median
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${SCENE:?}" "${SCAN:?}" "${TOP:?}" "${OUT:?}"
for s in $(seq $1 $2); do
  python "$HERE/tofu_cut_scene.py" --scene "$SCENE" --scan "$SCAN" --top "$TOP" \
      --out "$OUT/ep_$(printf %03d $s)" --seed $s 2>&1 | grep -E "^scene|frames"
done
