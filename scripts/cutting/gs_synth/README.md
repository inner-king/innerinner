# 두부 썰기 합성 데이터셋: MPM → 가우시안 → 영상 (`scripts/cutting/gs_synth/`)

iPhone 스캔 한 번으로 만든 부엌 3D 가우시안(3DGS) 위에, innerinner Warp MPM 으로 자른 두부와 로봇·칼을 올려
**합성 영상(비스듬히 · 위 · 손목)과 라벨 프레임**을 만드는 모듈이에요. 2026-12-07 ~ 12-11 작업을 arm_viewer(8_DoF_arm)에서 떼어 왔어요.

- 뷰어(콘솔 Spark 웹뷰어, 네이티브 Metal `scenview`)는 넣지 않았어요. 아래 최종 영상(01d)은 그 네이티브 렌더러로 뽑은 것이라 이 모듈의 Blender 경로와 렌더러가 달라요(같은 녹화본 · 같은 가우시안).
- 1 MB 넘는 파일(원본 영상, 녹화본, 가우시안 .ply, 로봇 STL, 칼 glb)은 저장소 규칙에 따라 빼고 **구글 드라이브 [`8DoF_gs_synth_20261211`](https://drive.google.com/drive/folders/1G3DquJF0mX2pQ3DkdD-h8L-h9DM1wmFI)**(882 MB, 191 개)에 올렸어요 → [자산](#자산). 아래 `reports/93_gs_synth/` 는 이 폴더를 내려받은 자리예요.
- 출처 표시: **[ours]** 우리 코드 · **[innerinner]** 팀 코드 그대로 · **[논문]** 공개 방법. 실험 수치는 [EXPERIMENTS.md](EXPERIMENTS.md), 참고문헌은 [REFERENCES.md](REFERENCES.md).

## 결과 (12-11, 시나리오 `tofu_slice4_01d`)

| 비스듬히 | 위(탑 카메라, 구면 렌즈) | 손목 카메라 |
|---|---|---|
| [`media/video/tofu_slice4_01d_oblique_preview.mp4`](media/video/tofu_slice4_01d_oblique_preview.mp4) | [`…_top_preview.mp4`](media/video/tofu_slice4_01d_top_preview.mp4) | [`…_wrist_preview.mp4`](media/video/tofu_slice4_01d_wrist_preview.mp4) |

![01d: 위 → 아래 = 비스듬히 · 탑 · 손목, 왼 → 오 = 2 · 7 · 12 · 18 s](media/figures/tofu_slice4_01d_grid.jpg)

- 두부 8.4 × 5.0 × 2.8 cm(E 24.2 kPa, G_c 3.0 J/m², ρ 1072) → 칼질 3번 → 4 조각(입자 9,781 / 8,639 / 8,362 / 7,968), 19.4 s, 583 프레임 @ 30 fps.
- 데모(카메라가 움직이는 40 s): [`media/video/tofu_demo_01d_preview.mp4`](media/video/tofu_demo_01d_preview.mp4), 조각 비교 [`part_cmp_preview.mp4`](media/video/part_cmp_preview.mp4) · [`part_3d_preview.mp4`](media/video/part_3d_preview.mp4).
- 실제 녹화(12-08) 대비 합성: [`media/figures/compare/`](media/figures/compare/) (탑 렌즈 직선성 · 손목 칼 쥐기 · 나란히/겹침).
- 논문 그림(파이프라인 · 정성 비교 · ablation 표, 한/영): [`figures/paper_fig/index.html`](figures/paper_fig/index.html).
- 미리보기는 640 px · 약 0.9 MB 로 줄인 판이에요. 원본(1280×720 / 1920×1080)은 드라이브 `videos/` — 먼저 볼 것: [데모 1920×1080 40 s](https://drive.google.com/open?id=1nh9DljLpJIXkDxfUgfyh75cnEvU48e1L), [논문 그림 페이지](https://drive.google.com/open?id=1TqST-wLBGpURzi-NnFkfsxA13YfG51cP).

## 파이프라인 (입력 → 출력)

좌표는 모두 로봇 베이스(URDF, z 위, m). 부엌 가우시안은 `k1207_sfm.json` 의 `M_base_file` 로 베이스에 맞춰요.

| # | 단계 | 파일 | 입력 | 출력 | 어디서 · 시간 |
|---|---|---|---|---|---|
| 0 | 스캔 정리 [ours] | `scan/iphone_to_scan.py` | iPhone LiDAR 녹화(`frames.jsonl`: ARKit 카메라→월드 4×4 · K, `rgb/*.jpg` 1920×1440, `depth/*.png` uint16 mm, `conf/*.png`) | `--step` 프레임마다 가장 선명한 한 장을 960×720 으로, `samples.jsonl`(행마다 카메라→월드 · `K`), `cams.json`, `init.npy`(신뢰도 2 깊이 0.15~2.5 m 역투영, 5 mm 복셀) | CPU |
| 1 | 자세 보정 [ours + COLMAP] | `scan/arkit_sfm.py` | 스캔 폴더 | ARKit K 고정 · ARKit 자세로 고른 쌍 매칭 → 증분 SfM → Umeyama 로 ARKit 좌표 복귀 → 같은 꼴의 스캔 폴더(`"pose": "sfm"`) + `sfm/report.json`. k1207: 1008/1008 등록, 재투영 0.63 px | CPU(pycolmap) |
| 2 | 가우시안 학습 [논문 3DGS + ours] | `gaussian/gs_train.py` | 스캔 폴더(+ `--lidar-si 0.2` LiDAR 스케일 불변 깊이 손실) | `point_cloud.ply`(SH 3차), `metrics.json`(held-out PSNR) | CUDA(gsplat) |
| 3 | 정리 [ours] | `gaussian/gs_carve.py` → `gs_region_fix.py` → `gs_board_snap.py` → `gs_train.py --resume --no-densify --means-lr 0` | 2 의 .ply | 도마 위 뜬 가우시안 17,372 개를 LiDAR 윗면(+8.9 mm)으로 눕히고 위치 고정 색 재학습 3000 회 → `k1207_sfm.ply`(1,830,840 개), held-out 26.99 dB | CUDA |
| 3' | 평가 | `gaussian/gs_eval.py`, `gs_views.py`, `gs_novel_render.py` | .ply + 스캔 | held-out PSNR, 낮은 시점(도마 둘레 고도 6°/15°) 렌더 | CUDA |
| 4 | 시나리오 [ours, innerinner 물리] | `mpm/innercut_scen.py` | 두부 변형 10 개(`food/food_variation.py --food tofu --seeds 0-9` → `Data/food/variants/`) | `scenarios/tofu_slice4.json`: 두부 자리 · 방향 · 재질 · 일자 칼질 3번(판마다 MPM 확인 결과 `check`) | CUDA |
| 4' | 궤적 | (콘솔 `scenTrajectory`, 이 모듈 밖) | 시나리오 | `scenarios/traj/<id>.json`: 관절 Q 7개 @ 60 Hz, 집게 링크 T 4×4, phases, IK 오차 `miss` (11 개 들어 있음) | — |
| 5 | MPM 녹화 [innerinner 물리 + ours] | `mpm/innercut_rec.py` | 4 · 4' | `<out>/<id>/parts.trp`(입자 위치 int16 · 법선 int8 · 조각 번호, 청크 gzip) + `traj.json`. dx 3 mm, 입자 약 3.5만, 583 프레임, 29~40 MB, 3060 에서 94~114 s | CUDA(Warp) |
| 6a | 부엌 재료 굽기 [ours] | `render/scen_assets.py` | `k1207_sfm.ply` + `.json` | `bg_<view>.png`(1280×720 가우시안 배경), `env.hdr`(도마 위 10 cm 360°, 2048×1024 선형), `surf.npz`(높이 지도 3 mm + 색), `views.json` | CUDA(gsplat) |
| 6b | 영상 [ours] | `render/scen_render_blender.py`, `render/run_all.sh` | 5 의 녹화본 + 6a + URDF + 칼 glb | `video/<id>_<view>.mp4`(1280×720 × `--res`, 30 fps, 19.4 s) · `3d/<id>.usdz`. Cycles 로 로봇 · 칼 · 두부(입자 → 볼륨 → 메쉬)를 그리고, 높이 지도를 그림자 받이로, env.hdr 을 빛으로 → 배경 위 합성 | Blender 5.x(Cycles) |
| 7 | 라벨 프레임 [ours] | `dataset/tofu_cut_gs.py`, `dataset/tofu_cut_scene.py`, `tofu_scene_batch.sh` | 부엌 가우시안 + 손목 스캔 자세 + 실제 탑 프레임, `--seed` | `wrist/{rgb,depth,label}/%04d`, `top/{rgb,depth,label}/%04d`(라벨 0 장면 · 1 두부 · 2 단면 · 3 칼 · 4 집게), `frames.jsonl`, `meta.json`, `preview.mp4` | CUDA(gsplat + Taichi) · 약 100 ms/프레임 |

**알아 둘 것**

- 7 단계는 12-07 판이라 물리가 우리 Taichi MPM(`vworld/mpm_tofu.py`)이에요. 5 단계 Warp MPM 녹화본(`parts.trp`)을 라벨 프레임으로 바꾸는 변환은 아직 없어요(다음 할 일).
- 12-11 결정(사용자): 로봇은 조리대 위로 15 mm 올라서 있어요. 물리는 `--board-z -0.015`(로봇 기준 도마 바닥), 렌더는 두부도 로봇과 같이 +15 mm. 칼 쥐기 = spine 0.022 · front 0.0375(볼스터 바로 뒤).
- Blender 경로(6b)는 12-11 로봇 자리 보정(조리대 끝면 맞춤 y −1.57 cm, +15 mm 올림)을 아직 넣지 않았어요(네이티브 렌더러에만 있음). 로봇 · 칼 · 두부는 서로 맞고, 부엌 배경과 1~2 cm 어긋날 수 있어요. 12-11 시험: 01d 1 · 291 · 583 프레임 렌더 정상(8 spp, 640×360, 33 s).
- 탑 카메라 렌즈는 구면(r = f·sin θ)이 맞았어요. OpenCV k1 k2 다항식은 r ≈ 0.84 넘으면 압축이 되돌아가 모서리 선이 다시 펴져요(`media/figures/compare/탑_구면_구석비교.jpg`).
- 같은 설정도 기계마다 PSNR 이 약 1 dB 달라요(super 24.49 vs A100 23.50). 비교는 같은 기계 · 같은 회차끼리만.

## 실행

```bash
# 저장소 루트에서. CUDA 쪽 환경: torch 2.4.1+cu124, gsplat 1.5.3, warp-lang 1.19, taichi 1.7.4 (requirements.txt)
python scripts/cutting/food/food_variation.py --food tofu --seeds 0-9                    # 4 의 두부 변형
python scripts/cutting/gs_synth/mpm/innercut_scen.py --out runs/gs_synth/tofu_slice4.json # 4 (이미 scenarios/ 에 있음)

# 5: 최종본 01d 와 같은 설정
python scripts/cutting/gs_synth/mpm/innercut_rec.py --only tofu_slice4_01d \
    --scenarios scripts/cutting/gs_synth/scenarios/tofu_slice4_deep.json --board-z -0.015 --knife-front 0.0375 --knife-spine 0.022 --out runs/gs_synth/scenrec

# 6a (CUDA): 부엌 재료
python scripts/cutting/gs_synth/render/scen_assets.py reports/93_gs_synth/gaussian/k1207_sfm.ply \
    reports/93_gs_synth/gaussian/k1207_sfm.json runs/gs_synth/assets

# 6b (Blender, Mac Metal 또는 CUDA)
ELROBOT_URDF=reports/93_gs_synth/assets/elrobot/elrobot_follower.urdf KNIFE_GLB=reports/93_gs_synth/assets/knife_real.glb \
REC=runs/gs_synth/scenrec ASSETS=runs/gs_synth/assets OUT=runs/gs_synth/video scripts/cutting/gs_synth/render/run_all.sh 01

# 2~3: 부엌 가우시안 (12-10 lsi02 → 12-11 snapft2)
python scripts/cutting/gs_synth/gaussian/gs_train.py --help
```

경로: `mpm/innercut_live.py` 가 `INNERINNER_ROOT`(기본 = 이 파일 기준 저장소 루트)에서 `scripts/cutting/{tofu_warp,tofu_gs,food}` 와 이 모듈의 `vworld/` 를 찾아요.

## 폴더

| 폴더 | 내용 |
|---|---|
| `mpm/` | `innercut_live.py`(Warp MPM 장면 구성 `Live.build` + 콘솔 실시간 서버), `innercut_rec.py`(녹화), `innercut_scen.py`(시나리오), `warp_fastlaunch.py`(Warp 커널 실행 오버헤드 줄임) |
| `vworld/` | arm_viewer 12-11 사본 그대로: `world.py`(칼 · 쥐기 · 도마 상수, `tofu_surface`), `mpm_tofu.py`(우리 Taichi MPM, 7 단계용) |
| `scenarios/` | `tofu_slice4.json`(10 판), `tofu_cut4.json`(십자 4 조각), `tofu_slice4_deep.json`(01d), `traj/`(콘솔 궤적 11 개) |
| `scan/` | iPhone 스캔 정리 · ARKit 초기화 SfM · 영상 SfM(`sfm_video.py`, 손목 카메라 궤도) |
| `gaussian/` | 학습 · 평가 · 정리 스크립트. `experiments/` = 해 봤지만 안 쓴 것(수치는 EXPERIMENTS.md) |
| `render/` | 부엌 재료 굽기, Blender 영상 |
| `dataset/` | MPM 입자 = 가우시안 라벨 프레임 생성기(12-07) |
| `calibrations/` | `cameras.json`(11-29 탑 · 손목 K · 왜곡 · 자세) |
| `figures/` | 논문 그림 페이지(`paper_fig/`), 그림 · 실제 비교 영상 만드는 스크립트 |
| `media/` | 미리보기 영상 · 그림(파일마다 1 MB 아래) |
| `vla/` | VLA(SmolVLA) 학습 데이터 정리 · LeRobot 변환 · 학습 명령. 데이터는 드라이브 [`8DoF_vla_tofu_20261211`](https://drive.google.com/drive/folders/19wE-MR4F3qCjQn0km2QcKnt0EPn7f8pQ) → [vla/README.md](vla/README.md) |

## 자산

구글 드라이브 [`8DoF_gs_synth_20261211`](https://drive.google.com/drive/folders/1G3DquJF0mX2pQ3DkdD-h8L-h9DM1wmFI) (링크가 있으면 누구나 보기). 내려받아 저장소 루트의 `reports/93_gs_synth/`(git 밖)에 두면 위 명령이 그대로 돌아가요. super 에는 `~/innercut/innerinner/reports/93_gs_synth/` 에 같은 것이 있어요. 파일 안내는 폴더 안 `FILES.md`.

```bash
rclone copy gdrive:8DoF_gs_synth_20261211 reports/93_gs_synth   # 또는 드라이브 웹에서 폴더 내려받기
```

| 폴더 | 내용 |
|---|---|
| `videos/` | 원본 영상: 01d · 01 (비스듬히 · 탑 · 손목, 1280×720), 데모 1920×1080 |
| `rec/` | MPM 녹화본 11 개: `tofu_slice4_01`~`10`(12-11 01:26, 칼 front 0.060, 도마 z 0) + `index.json`, `tofu_slice4_01d`(로봇 +15 mm, 최종) + `index_01d.json` |
| `gaussian/` | `k1207_sfm.ply`(콘솔 최종 부엌, 190 MB) + `.json`, 표면 프록시 `k1207_sfm_surf.ply` |
| `assets/` | `_assets/`(6a 결과), `knife_real.glb`, `elrobot/`(URDF + STL), `cameras.json` |
| `compare/` · `demo/` · `paper_fig/` | 실제 vs 합성 비교 페이지와 영상, 데모 재료, 논문 그림 원본 |
