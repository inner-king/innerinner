# 주방 두부 깍둑썰기 시연 데이터셋 (ElRobot 한 팔, 2026-12-03, 옛 손목 카메라)

Kitchen tofu-dicing demonstrations for a one-arm ElRobot in simulation (LeRobot dataset v3.0).

## 무엇인가요
- SimFoundry로 사람 요리 영상에서 복원한 **우리 주방** 장면에서, 한 팔 ElRobot이 칼로 두부를 4 × 4 = 16조각으로 써는 **정해진 경로(전문가) 시연** 150개예요. 모두 시뮬레이션(OmniGibson + MPM 두부)이에요.
- 배경 두 가지(주방 메시 75개, 주방 P1 75개), 시드마다 두부 자리 · 각도와 조명이 달라요.
- 손목 카메라는 **옛 장착 위치**예요(2026-12-10에 실물 위치로 바꾼 판은 따로 있어요).
- 이 데이터로 학습한 ACT 정책(100k 스텝)의 평가: 학습 배경 17/40, 처음 보는 장소 B 0/20, D′ 0/20(시뮬레이션).

## 형식
| 항목 | 값 |
|---|---|
| 형식 | LeRobot dataset v3.0 (`dice_base/`) |
| 에피소드 · 프레임 | 150 · 44 250, 10 fps |
| `observation.state`, `action` | 관절 7개(q0–q6), 행동은 다음 관절 목표 |
| `observation.images.top` | 224 × 304 RGB 영상(위 카메라) |
| `observation.images.wrist` | 224 × 224 RGB 영상(손목 카메라) |
| 과제 문장 | "dice the tofu on the board into a grid of cubes" |

`dice_base/meta/elrobot_joint_state.json`은 상태 열 정의, `end_pad.json`은 에피소드 끝 채움 길이, `episode_sources.json`은 각 에피소드의 원본 시연 이름이에요. 원본 경로는 로컬 기록이라 `local:`로 바꿔 적었어요.

## 쓰는 법
```bash
git lfs install
git clone --branch dataset/kitchen-tofu-dice-demos-oldwrist-20261203 --single-branch https://github.com/inner-king/innerinner.git
# LeRobotDataset(repo_id="local/dice_base", root="innerinner/dice_base")
```

영상과 parquet 파일은 Git LFS로 올라가 있어요. 코드는 기본 브랜치 `integration`에 있어요(이 브랜치는 데이터만 담은 별도 줄기예요).
