#!/bin/bash
# 12-10: 이미 끝난 썰기 물리(og_veg_cut.py 의 frames.npz + mesh_export.py 의 mesh/)를 그대로 쓰고, 팀원 장면(주방) 위에 ElRobot 팔(그림만)과 함께 다시 그린다.
# 사용: SCENE_ARGS="--bg_scene … --place x,y,z,ψ …" [ARM=<arm_track npz>] [RARGS="식재료별 재질 인자"] \
#         bash scripts/cutting/kitchen/rend_kitchen.sh <식재료> <출력폴더> "<영상 제목>"
# 카메라(기본 3대): top = 팀원 위 카메라(--cam_json), room = 비스듬히 위 넓게, face = 칼 가까이(단면 쪽).
#   더 쓸 수 있는 것: orbit(한 바퀴), side(칼날 옆), wrist(손목, ARM 있을 때) → CAMS=top,room,orbit,side,face,wrist
# 모두 960×706(팀원 위 카메라 화면비 1179:867). 카메라마다 단독 mp4 = <출력폴더>/og_mesh/<카메라>.mp4, 묶음 + 2배속.
# 필요한 환경 변수: PYB(simfoundry 환경 python), PY(numpy·imageio·av·PIL 이 있는 python), SIMFOUNDRY_ROOT(OmniGibson 데이터 deps 가 있는 곳)
set -u
cd "$(dirname "$0")/../../.."
food=$1; O=$2; title=$3
R=${R:-Data/food_runs/$food}
PY=${PY:-python3}
CAMS=${CAMS:-top,room,face}
[ -z "${ARM:-}" ] && CAMS=$(echo $CAMS | sed 's/,wrist//')
mkdir -p $O
export OMNIGIBSON_HEADLESS=1 OMNIGIBSON_DATA_PATH=$SIMFOUNDRY_ROOT/deps/BEHAVIOR-1K/datasets PYTHONPATH=$(pwd)
echo "== $food 렌더 $(date +%T) cams=$CAMS arm=${ARM:-}"
$PYB scripts/cutting/food/og_mesh_render.py $R --mesh $R/mesh --out $O/og_mesh \
  --width 960 --height 706 --cam_json_width 960 --warmup 120 --cams $CAMS ${ARM:+--arm $ARM} $SCENE_ARGS ${RARGS:-} > $O/render.log 2>&1 \
  || { echo "렌더 실패"; tail -5 $O/render.log; exit 1; }
ST=$($PY -c "import numpy as np; t=float(np.load('$R/frames.npz')['t'].max()); print(','.join('%.1f' % (t*f) for f in (0.08,0.25,0.42,0.58,0.75,0.95)))")
declare -A LB=([top]="위(팀원 카메라)" [room]="비스듬히 위 넓게" [orbit]="한 바퀴 도는 카메라" [side]="칼날 옆" [face]="칼 가까이(단면 쪽)" [wrist]="손목 카메라")
ITEMS=(); for c in ${CAMS//,/ }; do ITEMS+=("$O/og_mesh/$c.mp4:${LB[$c]}"); done
NC=$(echo $CAMS | tr , " " | wc -w); [ $NC -gt 3 ] && NC=3
$PY scripts/cutting/food/montage.py $O/${food}_kitchen_cams.mp4 --cols $NC --title "$title" "${ITEMS[@]}" --tile 480,354 --fps 25 --stills $ST 2>&1 | tail -1
ffmpeg -y -loglevel error -i $O/${food}_kitchen_cams.mp4 -filter:v "setpts=0.5*PTS" -r 25 -an -c:v libx264 -pix_fmt yuv420p -crf 20 $O/${food}_kitchen_cams_2x.mp4
# 카메라마다 검은 프레임(평균 밝기 < 20 — 카메라가 벽·메시 안에 들어감) 세기
$PY -c "
import imageio.v2 as io, numpy as np
for c in '$CAMS'.split(','):
    m = np.array([f.mean() for f in io.get_reader('$O/og_mesh/%s.mp4' % c)]); b = np.flatnonzero(m < 20)
    print('dark', c, len(b), '/', len(m), ('프레임 %d~%d' % (b[0], b[-1])) if len(b) else '')
" | tee $O/dark_frames.txt
echo "== $food 끝 $(date +%T)"
