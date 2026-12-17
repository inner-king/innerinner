# 껍질 렌더러를 다른 야채로 넓히기 (r1)

결과와 판정 규칙은 [docs/gs_food_multiveg_r1](../../../../docs/gs_food_multiveg_r1/README.md)에 있습니다. 이 폴더의 코드는 실행한 판과 같고, 로컬 경로 줄(데이터 위치, 저장소 위치)만 바꿨습니다.

## 순서

| 단계 | 스크립트 | 하는 일 | 어디서 |
|---|---|---|---|
| 0 | `select_mv_r1.py` | 장면들의 물체 중 시뮬 재질 색 표의 음식 라벨을 가진 것을 모아 품질 검사(Q1–Q4)를 하고, 종류마다 부피가 가장 큰 것을 고릅니다 → `selection_mv_r1.json` | CPU |
| 1a | `piece_mv_r1.py <tag> ...` | 복원 메시를 닫고, 주축 방향 60 mm 끝 조각을 잘라 단면을 막습니다 → `piece_<tag>.ply` · `.json`. 단면을 막을 때 삼각분할 라이브러리(`mapbox_earcut`)가 있는 환경이 필요합니다 | CPU |
| 1b | `build_mv_r1.py <tag> [--band-check]` | 속 가우시안 · 껍질 원판 · 32시점 카메라 · 텍스처 정답 그림을 묶습니다 → `pkg_<tag>.npz` | CPU |
| 2 | `fit_train_mv_r1.py out <tag>=<pkg>[:<cpu_ref>] ...` | dense r1, 바닥 규칙만, fit r3d를 그리고 fit r3d를 학습합니다. `p1=<fit_package_r3.npz>`는 원래 fit r3d를 다시 돌리는 코드 확인입니다 | GPU(gsplat 1.5.3) |
| 3 | `gates_mv_r1.py <out>` | 1단계 숫자와 판정 → `gates_mv_r1.json` | CPU |
| 4 | `replay_mv_r1.py <tag> <out.npz> --device cuda` | 복원 애호박 에피소드의 측정된 칼 궤적으로 야채 조각을 MPM에서 자릅니다. 높이 조건을 넘는 조각은 돌리지 않고 끝납니다(종료 코드 3) | GPU(warp) |
| 5 | `render_stage2_mv_r1.py <tag>` | 자르는 동안 손목 카메라의 T3_mv · S3_ep, 마지막 틱 그림 → `stage2/stage2_<tag>.json` | CPU |

## 필요한 것

- 데이터 위치: 환경 변수 `SIMFOUNDRY_LOGS`(꼭 설정해야 합니다) 아래 `final_veg/yt/runs/Data/<장면>`. 복원 장면은 Hugging Face [veg_recon_multiveg_20261211](https://huggingface.co/datasets/hanbin5/innerking-sim-cutting-demos/tree/main/veg_recon_multiveg_20261211)의 `raw_scenes/`에 LiDAR 부엌 장면만 있습니다(YouTube 장면 6개는 영상 사용 조건 때문에 2026-12-17에 내렸고, 실험에 쓴 메시는 `meshes/`에 있습니다). 학습 묶음과 2단계 입자 기록도 같은 폴더에 있습니다.
- 상위 폴더(`scripts/cutting/gs_food`)의 렌더러 모듈과, 그 폴더의 에피소드 입력(`ep_v2_s0/`, `particles_v2_s0_cuda.npz`, `fit/run_pkg_r3/fit_package_r3.npz`)을 씁니다. 이 입력들은 저장소에 없습니다.
- 재질 색 표는 `simfoundry/cutting/food_albedo.py`, 칼과 팔은 `scripts/cutting/elrobot_knife.py` · `elrobot_onearm.py`입니다.
