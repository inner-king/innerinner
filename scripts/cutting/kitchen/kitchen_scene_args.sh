# 12-10 한빈 주방 장면(lidar_kitchen_full_lidar_boardfit) 위에 그리기 위한 og_mesh_render.py 인자.
# 값 근거: 한빈 kitchen_mesh 시연의 setup.json(드라이브 innerinner/archive_2026-12-10/demos_old/demo_4d071e9_kitchen_mesh_v5b_visual_mat_r1_smoke/chunk_00000/setup.json)
#   scene_changes.board_levelled_by_shape.pos = (-0.2010, 0.0133) → 도마 자리, board_top_m 0.0105 → 윗면 높이
#   돌림 ψ = 180°: 우리 도마를 놓는 돌림(arm_track.py 가 한빈 로봇 받침 자리에서 팔이 닿는 ψ 로 고른 값과 같음, 한빈 도마 179.4° 에 가까움)
#   숨김: iter_0·iter_4(칼·두부, 한빈 실행에서도 뺌), iter_1(장면 도마 → 우리 도마로 바꿈), robot*(Franka → ElRobot 그림으로)
#   top_camera.content = 위 카메라(--cam_json 이 setup.json 의 top_camera.content 를 그대로 읽음)
#   받침대 아래 끝 = 바닥(배경 스캔 맨 아래), 넓은 카메라 room = 앞쪽 오른편 위(벽 쪽은 스캔 밖)
# 장면 폴더: 드라이브 innerinner/scenes_2026-12-10/lidar_kitchen_full_lidar_boardfit/ (+ real2sim-assets/objects/ 소품 USD)
# 사용: KITCHEN=<장면 폴더> HANBIN_SETUP=<setup.json> source 이 파일
KITCHEN=${KITCHEN:-Data/scenes/lidar_kitchen_full_lidar_boardfit}
HANBIN_SETUP=${HANBIN_SETUP:-Data/scenes/hanbin_kitchen_mesh_setup.json}
SCENE_ARGS="--bg_scene $KITCHEN/s14_og/reconstructed_og_scene.json --bg_root $KITCHEN --bg_skip robot*,iter_1,iter_0,iter_4 \
 --place=-0.2010,0.0133,0.0105,180 --board_size 0.30,0.22,0.012 --pedestal_bottom -0.925 \
 --cam_json $HANBIN_SETUP \
 --cam_def room=-0.45,0.56,0.54@0.05,0.05,0.05@65"
