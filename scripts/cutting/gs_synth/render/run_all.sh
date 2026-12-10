#!/bin/bash
# [ours] 시나리오 녹화본 → Blender Cycles 영상(비스듬히 · 위에서). 있는 파일은 건너뜀.
#   REC=<innercut_rec.py --out>  ASSETS=<scen_assets.py 출력>  OUT=<영상 폴더>  ELROBOT_URDF=…  KNIFE_GLB=…  ./run_all.sh [01 02 …]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${REC:?REC=녹화본 폴더}" "${ASSETS:?ASSETS=부엌 재료 폴더}" "${OUT:?OUT=출력 폴더}"
for i in ${@:-01 02 03 04 05 06 07 08 09 10}; do
  id=tofu_slice4_$i
  for v in oblique top; do
    [ -f "$OUT/$id/video/${id}_$v.mp4" ] || blender -b -P "$HERE/scen_render_blender.py" -- --scen "$REC/$id" --assets "$ASSETS" \
        --out "$OUT/$id" --mode video --view $v --spp ${SPP:-64} 2>&1 | grep -E "VIDEO|Error"
  done
  echo "$(date +%H:%M) $id 끝"
done
