#!/bin/bash
# 12-10: 한빈 주방 위 식재료 한 편(오른팔 ElRobot 그림 + 카메라 3대). 식재료별 재질 인자·제목은 열 가지 썰기 영상(편썰기 → 옮겨 쌓기 → 채썰기)과 같다.
# 사용: KITCHEN=<한빈 장면 폴더> HANBIN_SETUP=<setup.json> bash scripts/cutting/kitchen/render_food.sh <식재료>
#   먼저: python scripts/cutting/food/mesh_export.py Data/food_runs/<식재료>   → mesh/
#         python scripts/cutting/kitchen/arm_track.py Data/food_runs/<식재료>/mesh --out Data/kitchen10/arm/<식재료>_arm.npz
# 결과: Data/kitchen10/<식재료>/<식재료>_kitchen_cams.mp4(+_2x·_stills·og_mesh/<카메라>.mp4·dark_frames.txt)
cd "$(dirname "$0")/../../.."
food=$1
source scripts/cutting/kitchen/kitchen_scene_args.sh
export SCENE_ARGS ARM=${ARM:-Data/kitchen10/arm/${food}_arm.npz}
case $food in
  cucumber)    RARGS="";                                                              T="오이: 편썰기 3 mm × 4 → 편 4장 옮겨 눕혀 쌓기 → 채썰기 3 mm × 4" ;;
  zucchini)    RARGS="";                                                              T="주키니: 편썰기 3 mm × 4 → 편 4장 옮겨 눕혀 쌓기 → 채썰기 3 mm × 4" ;;
  carrot)      RARGS="";                                                              T="당근: 편썰기 3 mm × 4 → 편 4장 옮겨 눕혀 쌓기 → 채썰기 3 mm × 4" ;;
  potato)      RARGS="";                                                              T="감자: 편썰기 3 mm × 4 → 편 4장 옮겨 눕혀 쌓기 → 채썰기 3 mm × 4" ;;
  onion)       RARGS="--flesh_rough 0.18 --flesh_spec 0.65 --skin_coat 0.3";           T="반쪽 양파: 반달썰기 3 mm × 4 → 편 4장 옮겨 눕혀 쌓기 → 채썰기 3 mm × 4" ;;
  green_onion) RARGS="--skin_coat 0.35";                                              T="대파: 송송썰기 3 mm × 6 → 고리 6개 옮겨 눕혀 쌓기 → 채썰기 3 mm × 2" ;;
  garlic)      RARGS="--zoom 2.0 --aim 0,0,-0.009 --flesh_rough 0.2 --flesh_spec 0.6 --skin_coat 0.3"; T="마늘: 편썰기 3 mm × 4 → 편 4장 옮겨 눕혀 쌓기 → 채썰기 3 mm × 2" ;;
  sausage)     RARGS="--skin_coat 0.5 --skin_coat_rough 0.1";                         T="껍질 소시지: 동그랑썰기 5 mm × 4 → 4장 옮겨 눕혀 쌓기 → 채썰기 4 mm × 4" ;;
  luncheon)    RARGS="";                                                              T="런천미트: 편썰기 5 mm × 4 → 편 4장 옮겨 눕혀 쌓기 → 채썰기 5 mm × 4" ;;
  pork_v2)     RARGS="--skin_rough 0.22 --flesh_rough 0.18 --flesh_spec 0.6";          T="생 돼지 10 mm: 편썰기 3 mm × 4 → 편 4장 옮겨 눕혀 쌓기 → 채썰기 3 mm × 2" ;;
  *) echo "모르는 식재료 $food"; exit 1 ;;
esac
export RARGS
bash scripts/cutting/kitchen/rend_kitchen.sh $food Data/kitchen10/$food "한빈 주방 · ElRobot 오른팔 — $T"
