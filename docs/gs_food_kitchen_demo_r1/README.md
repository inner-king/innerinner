# 과제 D: 팀원 3DGS 주방에서 ElRobot이 복원 애호박을 자르는 시연 (r1, 2026-12-11)

과제 D의 PhysGaussian 음식 렌더러(MPM 입자에 묶인 가우시안, 껍질 fit r3d)를 팀원(LHC0312)의 3DGS 주방 k1207 위에 올렸습니다. 로봇 팔, 칼, 그림자까지 넣어 세 카메라 시점의 시연 영상과 데이터를 만들었습니다. 이 작업은 다른 팀원이 이어서 개선하기로 해서, 지금까지 한 것을 모두 이 브랜치에 정리했습니다. 결론부터 적습니다.

- **됐습니다:** 우리 시뮬 에피소드 5개(복원 애호박, 오이 재질, 2컷)를 k1207 주방 위에 CPU만으로 다시 그렸습니다. 한 틱에 세 시점(위, 비스듬히, 손목)을 그리는 데 2.3 s 걸립니다(2코어).
- **맞는지 확인했습니다:**
  - FK로 놓은 칼이 재생 기록의 칼과 130틱 모두 0.0 mm로 같습니다.
  - 칼 모델을 시뮬의 손목 카메라에 다시 투영하면 시뮬 화면의 칼과 겹칩니다.
  - 이 저장소 사본은 로컬 원본과 픽셀까지 같습니다.
- **아직 실제와 다릅니다:**
  - 로봇이 15 cm 받침 위에 있습니다(실제는 조리대 위).
  - 칼이 손목에 고정돼 있습니다(실제는 집게로 쥠).
  - 칼 붙음이 꺼져 있어 조각이 칼에 붙어 올라오지 않습니다.
- 음식은 복원한 **애호박**입니다. 오이 재질로 시뮬레이션했고, 기록 이름이 "cucumber"입니다.

![에피소드 0, 틱 90. 왼쪽 위 실제 위 카메라 시점(어안 왜곡 적용), 오른쪽 위 비스듬한 시점, 아래 손목 카메라](figures/demo_ep0_t090_3view.png)

영상: [figures/demo_ep0_800px.gif](figures/demo_ep0_800px.gif) (에피소드 0, 130틱, 10 fps, 글자 없음). mp4는 저장소 규칙(LFS 밖 바이너리 금지)에 따라 넣지 않았습니다.

## 1. 판 순서 (r1 → r5)

| 판 | 바뀐 것 |
|---|---|
| r1 | 음식(fit r3d, 인과 묶기)과 상자 모양 칼을 주방 위에 합성. 주방 보드 색으로 음식 색을 맞춤(k = 주방 보드 / 사진 보드, 선형) |
| r2 | ElRobot 팔: URDF 링크 메시 표면에 원판 가우시안, 에피소드 관절값으로 FK. 우리 시뮬의 15 cm 받침을 회색 상자로 |
| r3 | 부드러운 그림자: 팀원 env.hdr 위쪽 반구의 밝기 가중 평균 방향 빛 하나, 빛 공간 불투명도 지도(1 mm/픽셀, 4 mm 흐림), 세기 0.5 |
| r4 | 에피소드 번호 인자(`--ep 0..4`). 재생에서 떨어지지 않은 컷은 인과 묶기에서 뺌(에피소드 1) |
| r5 | 칼을 시뮬이 쓰는 칼 모델(v5b 시각 메시, 텍스처)로 바꿈. 강철이라 env.hdr를 거울 방향으로 반사 |

![같은 틱(80)의 위 카메라 시점. 왼쪽부터 r1, r2, r3, r5](figures/versions_r1_r2_r3_r5_top_t080.png)

![칼: 왼쪽 r3의 상자 칼, 오른쪽 r5의 시뮬 칼 모델. 위부터 틱 40, 70, 100](figures/knife_box_r3_vs_sim_model_r5.png)

## 2. 코드와 실행

코드는 [scripts/cutting/gs_food/kitchen_demo](../../scripts/cutting/gs_food/kitchen_demo)에 있습니다. 모두 로컬에서 돌린 판이고, 경로만 `$SIMFOUNDRY_LOGS` 기준으로 바꿨습니다.

| 파일 | 하는 일 |
|---|---|
| `demo_k1207_r5.py` | 한 에피소드의 세 시점 프레임과 `cameras.npz`(카메라 K와 자세, k1207 좌표, OpenCV 축)를 만듭니다 |
| `extract_knife_usd.py` | 칼 USD(`knife_wrist_v5b_visual.usda`)의 시각 메시, UV, 텍스처 경로를 npz로 뽑습니다. usd-core가 있는 환경(`simfoundry-editor`)에서 돌립니다 |
| `check_knife_in_sim_cam.py` | 양성 대조: 칼 표본만 시뮬의 위/손목 카메라에 투영해 시뮬 화면 위에 빨갛게 겹칩니다 |
| `package_r5.py` | 에피소드별 `data.npz`(시간, 로봇 상태 16, 관절 명령 7, 명령 9, 단계, 컷 수, 카메라), `episode.json`, 영상 프레임을 만듭니다 |
| `run_all_r5.sh` | 에피소드 0–4 렌더 → 묶기 → 영상까지 한 번에 돌립니다 |
| `cut_timing/cut_timing_ep*.json` | 에피소드별 컷 시작 틱. 프로토타입의 `cut_timing_r1.py`로 만들었고, 다섯 개 모두 재생과 에피소드의 컷 수가 틱마다 같습니다(`ticks_cuts_done_differ 0`) |
| `height_check_each_r1.py`, `groups_height_r2.json` | 받침 높이별 도달 검사(§4.1) |

```bash
export SIMFOUNDRY_LOGS=<데이터 루트>
python -I extract_knife_usd.py <knife_wrist_v5b_visual.usda> $SIMFOUNDRY_LOGS/gs_synth_drive_20261211/demo_r5/knife_v5b_visual_tris.npz   # simfoundry-editor 환경
cd $SIMFOUNDRY_LOGS/render_gs_food_2026-12/proto_r1
python -I <저장소>/scripts/cutting/gs_food/kitchen_demo/demo_k1207_r5.py --ep 0 --ticks 90 --out /tmp/k1207_test
PY=python FF=ffmpeg CPUS=0,1 <저장소>/scripts/cutting/gs_food/kitchen_demo/run_all_r5.sh <출력 폴더>
```

**필요한 입력은 저장소에 없습니다.** 모두 `$SIMFOUNDRY_LOGS` 아래에서 읽습니다.

- `render_gs_food_2026-12/proto_r1`: 과제 D 프로토타입 폴더입니다.
  - 에피소드 `ep_v2_s0*`
  - 틱별 입자 재생 `particles_v2_s0*_cuda.npz`
  - 맞춤 결과 `fit/run_pkg_r3/out/fit_result_r3d.npz`
  - 사진 목록 `../inventory_r2/*`
- `gs_synth_drive_20261211/gs_synth`: 팀원 Drive 공유 폴더 `8DoF_gs_synth_20261211`의 `gs_synth`예요.
  - `gaussian/k1207_sfm.ply`(가우시안 183만 개, SH 1차)와 `.json`(`M_base_file`)
  - `assets/_assets/{surf.npz, views.json, env.hdr}`
- 칼 삼각형 npz(`KNIFE_TRIS`, 위 첫 명령으로 만듭니다)
- 복원 애호박 메시와 ElRobot URDF는 각 `setup.json`이 가리키는 곳에서 읽습니다.

## 3. 확인한 것

| 확인 | 결과 |
|---|---|
| 팔 FK가 맞는가 | 손 = `Gripper_Base_v1_1` × 고정 오프셋 (1.6, 88.5, −0.2) mm. 오프셋의 틱별 차이는 0.003 mm, 0.0013°입니다. 이 손에 놓은 칼이 재생 기록 `knife_world`와 130틱 모두 0.0 mm로 같습니다 |
| 칼 자세가 맞는가 | 칼 링크 = MPM 칼 좌표 × x축 −80 mm(half_length). 시뮬 손목 카메라에서 칼 표본이 시뮬 화면의 칼 위에 겹칩니다(틱 40, 70, 100). 아래 그림 |
| 판을 바꿔도 같은가 | r4 `--ep 0`이 r3와 픽셀까지 같습니다(틱 80, 세 시점) |
| 저장소 사본이 같은가 | 경로만 바꾼 이 사본이 로컬 r5와 픽셀까지 같습니다(에피소드 3, 틱 90, 세 시점) |
| 컷 시점이 맞는가 | 다섯 에피소드 모두 재생과 원래 에피소드의 틱별 컷 수가 같습니다 |

![양성 대조: 칼 표본(빨강)을 시뮬의 위 카메라(왼쪽 두 열)와 손목 카메라(오른쪽 두 열)에 투영. 각 쌍에서 왼쪽이 시뮬 원본, 위부터 틱 40, 70, 100](figures/knife_overlay_sim_cameras.png)

## 4. 실제 장비와 다른 점, 그리고 그 근거

- **배치:**
  - 우리 시뮬의 로봇은 15 cm 받침 위에 있습니다. 팀원 실제 장비는 조리대 위에 있습니다.
  - 음식 자리의 수평 위치는 실제와 약 1.6 cm 안에서 맞습니다. 높이는 약 14 cm 다릅니다.
  - 그래서 위 카메라 화면에서 팔이 실제보다 높이 서 있습니다.
- **칼:** 우리 시뮬은 칼을 손목에 고정합니다. 실제 장비는 손잡이를 집게로 쥡니다(팀원 기록: 손잡이 길이 0.10 m, 칼날 0.17 × 0.04 m).
- **카메라:**
  - 위 카메라는 팀원 실제 위 카메라(어안, K 905.41, 1280 × 720)를 씁니다.
  - 손목 카메라는 우리 시뮬 손목 카메라(핀홀)를 씁니다. 실제 손목 렌즈 왜곡은 넣지 않았습니다.
- **칼 붙음:**
  - 이 에피소드들은 칼 붙음(물막 접착)을 끄고 돌렸습니다. 그래서 조각이 칼에 붙어 올라오지 않습니다.
  - 켠 시험은 사전 기준을 잠갔고, 아직 돌리지 않았습니다(§4.2).
- **그림자:** 빛 하나만 썼습니다. 팔, 칼, 음식끼리 서로 드리우는 그림자는 없습니다.
- **에피소드 1:** 원래 실행에서도 두 번째 컷이 조각을 떼지 못했습니다(조각 2개). 영상도 그대로입니다.

### 4.1 받침을 낮추면 닿는가 (도달 검사)

같은 경로 검사 도구(`path_check_v9c.full_group`, 시드 5개, 기본 그리기 범위)로 받침 높이만 바꿔 봤습니다. 결과는 [records/height_check_r2.json](records/height_check_r2.json)에 있습니다.

| 받침 높이 | 결과 |
|---|---|
| 0.15 m (지금) | 3/5 통과. 실패는 시드 3(돌릴 때 손잡이 5.3 mm), 시드 4(자를 때 IK 잔차 28 mm) |
| 0.10 m, 0.06 m, 0.015 m | 시작 자세 자체가 없음(home 후보 0개) |

- 결론: 지금의 손목 고정 칼로는 받침을 낮출 수 없습니다.
- 실제 배치로 가려면 실제 칼 쥐기(팀원 기록: grasp_R, 손잡이 위치, IK 오차 0.2 mm)부터 우리 시뮬에 넣어야 합니다.
- 실제 쥐기로 깍둑썰기의 90° 회전까지 닿는지는 아직 검사하지 않았습니다.

### 4.2 칼 붙음 시험 (사전 기준만 잠금)

애호박을 4 mm로 얇게 썰 때 칼 붙음이 생기는지 보는 GPU 시험입니다. 사전 기준을 잠갔고, 아직 돌리지 않았습니다.

- 사본: [records/PREREG_adhesion_zucchini_r2_ko.md](records/PREREG_adhesion_zucchini_r2_ko.md)
- 판정: 12-04 두부 시험의 `stuck_episode`예요.
- 판 구성: 켬 3판, 끔 1판, 양성 대조 1판(젖음 3.0)이에요.
- 자르는 위치: 메시의 평평한 자른 면에서 4, 8, 12 mm예요.
- 힘 균형 예측: 사용자가 본 두꺼운 조각(19 mm 원판, 15–21 g 반쪽)은 판정 구간에서 붙지 않습니다. 그래서 이 시험이 붙어도 그 장면이 고쳐진다는 뜻은 아닙니다.

### 4.3 다른 야채 r1의 "당근" 무늬

[docs/gs_food_multiveg_r1](../gs_food_multiveg_r1/README.md)의 당근 표면에 있는 소용돌이 무늬는 실제 당근에 없습니다. 복원 단계 5가 만든 흔적입니다.

- 단계 5는 물체를 하나씩 지우고 그 자리를 그림 모델로 다시 칠합니다. 썬 당근 더미를 지운 자리의 흐릿한 흔적이 22번째 물체 "carrot"으로 다시 잡혔습니다.
- 그 그림에 이미 무늬가 있었고, Hunyuan이 그것을 색과 요철로 옮겼습니다.
- 단계 5의 흔적 검사는 이번 실행에서도 켜져 있었습니다. 같은 단계에서 토마토 흔적은 걸렀지만 이 흔적은 놓쳤습니다. 수정은 코드 리드가 맡았습니다.
- 그래서 다른 야채 r1의 당근 숫자는 "이 자산을 잘 옮긴다"는 뜻입니다.
- 기록: [records/CARROT_PATTERN_CHECK_ko.md](records/CARROT_PATTERN_CHECK_ko.md)

![왼쪽부터 원본 프레임, 21번 지운 뒤 같은 자리, 잘라 낸 22번째 물체, Hunyuan 메시](figures/carrot_pattern_chain.png)

## 5. 데이터 (GitHub에 없음)

에피소드 0–4의 프레임, `data.npz`, 영상은 약 0.4 GB라 이 브랜치에 넣지 않았습니다.

- 에피소드 폴더에는 `top_t###.png`, `oblique_t###.png`, `wrist_t###.png`, `cameras.npz`, `data.npz`, `episode.json`, `demo_meta.json`이 있습니다.
- `cameras.npz`의 키는 다음과 같습니다.
  - 위 카메라: `top_K_fisheye`, `top_dist`, `top_T_world_cam`, `top_size`
  - 비스듬한 카메라: `oblique_K`, `oblique_T_world_cam`, `oblique_size`
  - 손목 카메라(틱별): `wrist_K`, `wrist_T_world_cam`, `wrist_tick`, `wrist_size`
- 좌표는 k1207(팀원 로봇 받침 좌표, z 위)이고, 카메라 자세는 OpenCV 축의 camera → world입니다.
- 필요하면 위 §2의 `run_all_r5.sh`로 다시 만들 수 있습니다. 2코어로 에피소드당 약 5분 걸립니다.

## 6. 이어서 개선할 때

- **실제 배치:** 실제 칼 쥐기를 시뮬에 넣고, 받침을 없앤 배치로 도달 검사를 다시 합니다(§4.1).
- **손목 카메라:** 실제 손목 카메라(radtan, K 1040/1045, `Gripper_Base_v1_1`에 장착)로 바꿉니다.
- **그림자와 빛:** 자기 그림자와 여러 빛을 넣습니다. 지금은 env.hdr의 평균 방향 하나만 씁니다.
- **팔 재질:** 지금은 흰 출력 부품 0.72와 서보 0.025의 램버트 음영입니다.
- **속도:** 주방 183만 가우시안을 손목 시점마다 다시 그리는 것이 가장 느립니다. GPU(gsplat)로 옮기면 크게 빨라집니다.
- **애호박 외관:** 껍질 fit r3d의 남은 실패 2개(S1 22.70 > 22.55, S2 8.10 > 6.37)는 텍스처 무늬 때문으로 진단했습니다. 기준을 평평한 색에서 정했기 때문입니다.
