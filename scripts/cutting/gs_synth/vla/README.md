# 두부 썰기 VLA 학습 데이터 (`scripts/cutting/gs_synth/vla/`, 12-11)

시뮬레이션 에피소드 10개와 실기 녹화 2개를 SmolVLA(LeRobot 0.7.1) 미세조정용으로 정리한 스크립트예요.
데이터 원본(1.09 GB, 75개)은 저장소 규칙(1 MB 상한)에 따라 **구글 드라이브 [`8DoF_vla_tofu_20261211`](https://drive.google.com/drive/folders/19wE-MR4F3qCjQn0km2QcKnt0EPn7f8pQ)**(링크가 있으면 누구나 보기)에 올렸어요. 폴더 안 `README.md`에 파일 형식이 자세히 있어요.

## 데이터

| 드라이브 폴더 | 내용 |
|---|---|
| `sim/` (121 MB) | 시뮬레이션 10개: `tofu_var_01`–`08`, `tofu_slice4_01`, `01d`. 각 583프레임(30 fps, 19.43 s), 칼질 3번 → 4조각. `top`·`wrist`·`oblique.mp4`(1280×720), `joints_30fps.csv`(q1..q7 rad, gripper, pieces), `joints_60hz.csv`, `meta.json` |
| `real/` (995 MB) | 실기 녹화 2개(12-08): 영상 512×288·30 fps 축소본, `states.jsonl`(약 20 Hz, `q_deg` 8개), `real_segments.json`(에피소드 2개) |
| `scripts/` | 이 폴더와 같은 스크립트 |

- `tofu_slice4_01d`는 `01`과 같은 두부를 다시 녹화한 것이라, 서로 다른 두부는 9개예요. `tofu_var_09`는 top 영상이 154/583프레임에서 잘려 있어서 뺐어요.
- 실기 `q_deg`는 `degrees(q_from(...))`(보정 `leader_v1`)이라 시뮬레이션과 같은 URDF 관절 기준이에요. `radians(q_deg[:7])`로 바로 맞아요.
- 실기 에피소드: `real_ep1` = part1 730–1491 s + part2 0–805 s(세로 2번 → 3조각), `real_ep2` = part2 840–1901 s(돌려 놓은 조각에 3번 → 4조각). 사람 손 구간(807–840 s, 1250–1258 s)은 빼고, 정지 구간(1 s 창 관절 변화 < 0.3°가 2 s 넘게)은 0.5 s만 남겨요 → 257 s · 239 s.

## 스크립트 (입력 → 출력)

| 파일 | 입력 → 출력 |
|---|---|
| `export_dataset.py` | 녹화본 `_rec/<id>/traj.json` + 렌더 영상 → `sim/<id>/` |
| `real_segments.py` | `real/<녹화>/states.jsonl` → `real_segments.json` |
| `convert.py` | `sim/` 10개 → LeRobotDataset |
| `convert_mix.py` | `sim/` 10개 + `real/` 2개 → LeRobotDataset |
| `train.py` | `lerobot-train` SmolVLA 미세조정 (Colab에서 백그라운드) |

LeRobot 특성(30 fps): `observation.images.top`·`wrist` (288, 512, 3), `observation.state` 관절 1–7 [rad] (집게는 칼을 쥔 채 고정이라 뺌), `action` = 다음 프레임 관절 1–7 [rad], `task` = `slice the tofu into four pieces with the knife`.

학습: `lerobot/smolvla_base`, `top → camera1`, `wrist → camera2`, `empty_cameras=1`, batch 64, 20,000 step. A100 40 GB에서 1.41–1.48 step/s, 메모리 19 GB.
변환 스크립트의 경로는 Colab 기준(`/content/tofu_raw`, `/content/real_raw`, `/content/real_segments.json`)이에요. 드라이브의 `sim/`을 `tofu_raw/`로 두면 돼요.
