# T2 에피소드 기록 형식 (`T2_RECORD_SCHEMA_ko.md`)

작성: 코더 1, 2026-11-15 (W6, 착수 한 시간 안). 대상: 코더 2의 V1 러너(`episode_t2.py`)와 판정 · 기록 쪽.
기준 커밋: `codelead/t2-mpm` = 4623b84. 이름과 형식은 여기에 적힌 대로예요. 이름을 바꾸면 코더 1(W6 `t2_record.py`)과 코더 2에게 알려 주세요.
이 문서는 `episode.json`의 키와 `episode.npz`의 배열 이름을 정해요. 근거는 요청서 `tofu/REQUEST_T2_mpm_ko.md` 6절,
`review_codelead_1114/RUNNER_CONTRACT_T2_ko.md`(facts 표와 세 추가 단락), `W5_brief_todo_ko.md` 1–17번, `tofu_outcome_t2.py`(W4의 facts 표).

## 0. 공통 규칙

- **시간**: 초(s). **길이**: 미터(m) 또는 밀리미터(mm)는 이름의 접미사로 적어요(`_m`, `_mm`, `_um`). **힘**: 뉴턴(N), **모멘트**: N·m. **압력**: kPa.
- **틀**: 세계(world) = 부엌 틀(PhysX 장면 틀, `t2_runtime.RigKitchen`의 결과). 칼 · 판의 자세는 세계 틀로 기록해요. 솔버 틀 값에는 `_solver` 접미사를 붙여요.
- **물리 스텝 번호**: `physics_step`, 1부터 셈해요(W5a 결합 기록의 `physics_step`과 같아요). 스텝 배열에서 스텝 s는 행 `s-1`이에요. 창의 시작 · 끝 번호는 둘 다 포함(끝점 포함)이에요.
- **틱**: 물리 스텝 12개. 틱 배열에서 틱 t는 행 `t` (0부터)이고, 스텝 `12t+1 … 12t+12`에 해당해요.
- **NaN 규칙**: 측정하지 않은 값은 NaN이에요(쉰 스텝의 판 힘 등). **0으로 바꾸지 않아요.** 정수 배열도 실수(float64)로 두고 측정이 없으면 NaN이에요. 쉰 스텝의 이유는 문자열 배열에 같이 적어요(`""` 측정됨, `"near"`, `"not_near"`).
- **키가 없음 = 원천이 없음**: 측정이나 계산이 없으면 그 키를 **빼요**. 0, False, 빈 문자열로 채우지 않아요. 판정기(`tofu_outcome_t2`)는 키가 없으면 그 종류를 unchecked로 둬요.
- **null**: 스키마가 null을 값으로 쓰는 곳만 null이에요: `stopped`, `stop_source`, `begin_cut_commanded_step`, `solver.plate`, `camera_frames.*.first_bad_tick` · `last_bad_tick`(나쁜 틱이 없다는 값). 나머지 빈 원천은 키를 빼요.
- **숫자의 형식**: JSON에는 유한한 실수 · 정수 · 문자열 · 불리언 · 목록 · 사전만 써요. NaN · inf · 불리언을 숫자 자리에 넣지 않아요.

## 1. `episode.json` (요약 · 사건 · 판정 입력)

### 1.1 머리 (`head`)
| 키 | 형식 · 단위 | 채우는 쪽 | 설명 |
|---|---|---|---|
| `schema` | str | 러너 | `"t2_episode/1"` |
| `frames` | dict | 러너 | 틀 이름: `"world": "kitchen"` (PhysX 장면 틀), `"press_tangential_step_N": "world"`, `"press_tangential_solver_step_N": "solver"`, `"press_force_N": "world"` |
| `episode_id` | str | 러너 | 에피소드 이름 |
| `seed` | int | 러너 | 난수 씨 |
| `cut_force_basis` | str | 러너 | `"P3 MPM (G_c 3 J/m², estimate)"` 같은 문장 |
| `material` | dict | 러너 | `name`, `E_Pa`, `nu`, `rho_kg_m3`, `viscosity`, `G_c_J_m2`, `relax_E_Pa`, `tau_s`, `tensile_strength_Pa` (재료 상수, 요청서 6절) |
| `solver` | dict | 러너 (풀이기 객체에서, 기록용 `solver_record`의 값) | `commit`; `dx_m` (= `config.dx`); `particles_per_axis` (= `config.particles_per_axis`); `particles_per_cell` (= `particles_per_axis`의 세제곱: 셀당 3차원 입자 수); `dt_s` (= `sim.dt`); `n_particles` (= `sim.n_particles`); `device`; `material` (재료 이름); `knife` (= 풀이기 칼의 `as_record()` + `knife_in_link` + `usd_sha256`); `knife_in_link`; `config` (= `asdict(SimConfig)`); `coupling` (결합의 아홉 키); `plate` (판 객체의 기록: `half_u_m`, `half_v_m`, `footprint`, `kappa`, `eta`, `mu`, 판이 없으면 null); `plate_source` (판을 읽은 곳); `solver_from_world` (4×4, 있을 때). `partial_substeps`는 없어요(§6) |
| `batch_sha256` | str | 러너 | 배치 파일의 sha256. 배치가 없는 실행(V1)은 키를 빼요 |
| `layout_sha256`, `cart_sha256` | str | 러너 | 레이아웃(`f81b6610…`)과 카트(`1a42ad82…`)의 sha256 |
| `input` | dict | 러너 | `t2_runtime.input_record(...)`의 결과: `asset_identity`(AssetReport.records), `input_environment`(capture_input_environment()) |
| `thresholds` | dict | 러너 | `judge`: `tofu_thresholds_t2.as_dict()`; `controller`: `F_touch_N`, `sigma_membrane`, `sigma_gate`, `upward_bounce_N` (요청서 5.1절) |
| `margins` | dict | 러너 | `t2_runtime.margins(...)`의 결과: 이름별 `threshold_mm`, `measured_mm`, `sense`, `margin_mm` (여섯 얇은 여유) |
| `finish_timing_s` | dict (선택) | 러너 (`t2_finish`가 파일을 쓰기 직전에 덧붙임) | `board_geometry`, `readings_and_record`: 초, 소수 셋째 자리. 도마 기하를 읽는 시간과, 읽기와 기록 전체의 시간. `build_episode_record`가 쓰는 키가 아니에요. 기록 전용이고 판정에 쓰지 않아요. finish를 거치지 않은 기록에는 키를 빼요 |

### 1.2 시도와 멈춤
| 키 | 형식 · 단위 | 채우는 쪽 | 판정 |
|---|---|---|---|
| `stopped` | str 또는 null | 러너 | 멈춤 이름(`press_early_contact`, `press_no_contact`, `press_force_out_of_range`, `ik_residual`, `time_out`, `press_tick_cap`) 또는 null |
| `stop_source` | str 또는 null | 러너 | `"controller"`, `"runner_ik"`, `"guard"`, `"gate"` |
| `press_stage_reached` | str | 러너 | `P2a` … `GATE` |
| `phases_run` | list of str | 러너 | 실행한 R 단계 (`R3b` 포함) |
| `tick_names` | list of str | 러너 | 틱마다 단계 이름, 틱 0부터 (RunState `tick_names`). 판정 항목 줄의 단계 표시가 이걸 읽음 |
| `gate` | dict | 러너 | `{"conditions": {"1_force": {"passed": bool}, "2_move_yaw": …, "3_normal": …, "4_face_spot": …, "5_other_link": …, "6_two_arm": …}}` — 여섯 키 전부(게이트에서 멈춰도) |
| `pose_error` | dict (있을 때만) | 러너 | W5a의 `pose_error` 그대로: `tool`, `tools`, `t`, `after_steps`, `count` |
| `sim_blown` | bool | 러너 (`assemble_facts`) | 틱마다 채움. `pose_error`가 있으면 True |
| `sim_blown_reason` | str (있을 때만) | 러너 | `"pose_error"` |
| `blown_reasons` | list of str | 결합 | 결합의 `blown_reasons`(nonfinite_wrench 등; 없으면 키를 빼요) |

### 1.3 칼 (요청서 6절 "칼(틱마다)")
| 키 | 형식 · 단위 | 채우는 쪽 | 판정 |
|---|---|---|---|
| `v_cut_m_s` | float | 러너 | R3b 칼 속도(기본 0.030; todo 14) |
| `ticks` | int | 러너 | 에피소드의 틱 수 (= 물리 스텝 수 / 12). `t2_ticks` 열의 원천 |
| `begin_cut_commanded_step` | int 또는 null | 러너 | 러너가 `begin_cut=True`를 준 물리 스텝(1부터). R3b의 첫 스텝과 같아야 해요. null은 명령이 없었다는 값이에요 |
| `begin_cut_observed_step` | int 또는 null | 러너 (결합에서) | `CouplingStep.cut`이 처음 None이 아닌 물리 스텝(1부터). null은 칼이 시작하지 않았다는 값이에요. 키가 없으면 측정하지 않은 것이에요 |
| `pre_cut_contact` | dict | 러너 | R2c · R3 동안(칼이 윗면에 35 µm 파고들지만 시작 전): `first_step`, `last_step` (물리 스텝, 끝점 포함), `max_force_N` (`window_max_force`), `min_edge_mm` (날끝 최저 높이, MPM 도마 평면 기준). 기록 전용 |
| `r3b` | dict | 러너 | `first_step`, `last_step`: R3b의 **내림 다리만**(물리 스텝, 끝점 포함; 요청서 덧붙임 1). `ticks` = (last − first + 1)/12 (0.075 m/s에서 4, 30 mm/s에서 10). `complete`: 내림이 끝까지 갔는지(부분 내림이면 false). `max_force_N`: 창 안 `knife_force_meas_N`의 최대 \|F\| (상한 전; 창 안에 NaN이면 키를 빼요). `median_force_N`: 같은 창의 \|F\| 중앙값(1부터, 양 끝 포함; 판정이 쓰는 통계와 같은 정의; 창 안 NaN이면 키를 빼요). 바닥 머물기 틱은 창이 아니에요 |
| `r3b_phase` | dict (새 키) | 러너 | `first_step`, `last_step`, `ticks`: R3b **단계 전체**(내림 + 바닥 머물기; 30 mm/s에서 13틱 = 156 스텝, 0.075 m/s에서 7틱 = 84 스텝). `knife_not_down`의 창. `begin_cut_commanded_step == r3b.first_step`은 그대로예요 |
| `force_whole_max_N` | float 또는 키 없음 | 러너 | 에피소드 전체 최대 |F| (기록 전용) |
| `wrench_cap_steps` | int | 결합 | 상한이 칼 힘을 바꾼 스텝 수 |
| `knife_not_down` | dict | 러너 | `min_mm`: R3b **단계 전체**(`r3b_phase`, 바닥 머물기 포함) 동안 날끝의 최소 높이(MPM 도마 평면 기준). 단계가 없으면 키를 빼요 | `board_dig` · `knife_not_down` 판정 |
| `blade_edge_min_mm` | float | 러너 | 전 구간 날끝 최소 높이(MPM 도마 평면 기준) |
| `knife_mount_drift` | dict | 러너 | `max_mm`, `max_deg`, `phase`, `tick` |
| `after_gate` | dict | 러너 | `centroid_move_mm`, `axis_turn_deg`, `first_tick`, `last_tick` (게이트 뒤) |
| `arm_collision` | bool | 러너 | 실행한 모든 스텝의 두 팔 접촉 |
| `arm_scene_contact` | bool | 러너 | 팔 ↔ 부엌 기하 접촉 |
| `knife_background_contact` | dict | 러너 | `count`, `first_tick` (0이어야 해요; 충돌체가 아니면 0) |

### 1.4 누름 (요청서 6절 "누름(틱마다)"의 사건 요약)
| 키 | 형식 · 단위 | 채우는 쪽 | 판정 |
|---|---|---|---|
| `visual_penetration` | dict | 러너 | W4 형식: `shell_min_mm`, `particle_min_mm`, `part`, `phase`, `tick`, `steps`, `unmeasured_steps`, (`window_ended_by` {event, step}), (`steps_not_reached`). `particle_min_mm`: 음수는 정확한 침투 깊이(mm)이고, 양수는 정확한 거리가 아니라 면 검사(볼록껍질 면 평면까지의 거리)로 구한 보수적인 하한으로 정확한 거리보다 최대 약 3 mm 작을 수 있어요. 부호(0 아래인지)는 정확해요. 부분 이름 · 틱 · 단계는 최솟값의 위치예요. 값이 12 mm 이상이면 12 mm(띠)로 기록해요; 띠에 걸린 스텝의 부분 번호는 의미가 없어요(부분 번호 -1이고, 그 스텝에는 `part`를 적지 않아요). 입자 위치가 유한하지 않은 스텝은 값 없는 스텝으로 세고(`particle_unmeasured_steps`), 띠로 바꾸지 않아요. 부분 자세 하나라도 유한하지 않은 스텝은 측정 불가 스텝이라 모든 값이 NaN이고 모든 부분이 -1이에요(그래서 최솟값에서 빠지고 `part`를 적지 않아요). 입자 탐침이 없는 실행(V1 등)에서는 `particle_min_mm` 키가 빠져요. `shell_min_mm`(셸 검사 값)에는 이 보수적 하한 문장이 해당하지 않아요 |
| `vis_particle_probe_median_ms` | float | 러너 | 스텝별 입자 탐침 시간의 중앙값(ms, 복사 포함). 측정 값; 예산 10 ms 중앙값은 V2 전에 이 값으로 확인. 선택 키: 시간 목록이 비었으면 없음 |
| `vis_particle_probe_max_ms` | float | 러너 | 스텝별 입자 탐침 시간의 최댓값(ms, 복사 포함). 측정 값; 예산 10 ms 중앙값은 V2 전에 이 값으로 확인. 선택 키 |
| `vis_particle_probe_steps` | int | 러너 | 탐침 시간을 잰 스텝 수. 측정 값. 선택 키 |
| `vis_particle_probe_rebuilds` | int | 러너 | 후보 목록을 새로 지은 횟수. 측정 값. 시간 목록이 있고 재구성 횟수를 넘겼을 때만 있어요. 선택 키 |
| `cut_plane_solver_y_m` | float | 러너 | V1이 begin_cut에서 실제로 자른 칼 평면의 솔버 y(m). 힘 기준 선택에 씀(힘 프리레그 4.3판 §2b): 기준 파일의 plane_y_arg_m이 이 값과 정확히 같고 속도가 같을 때만 판정하고, 아니면 대기(INCONCLUSIVE, reference_plane_pending). 허용 오차 없이 값 그대로 비교해요. 측정하지 않았으면 키가 없어요 |
| `cut_plane_from_plus_v_mm` | float | 러너 | 같은 칼 평면을 plus-v 가장자리에서 잰 값(mm). 기록 전용; 판정에 쓰지 않아요. 정의는 러너 쪽 문서를 따라요 |
| `cut_plane_plan_solver_y_m` | float | 러너 | 계획의 첫 R3b 자세(이상 자세)에서 같은 식으로 잰 평면 y(m). 기록 전용, 반올림 없음(코더 2 원천: t2_run_readings.cut_plane_plan_at_start; 코너 64 CPU 값 0.12231472936454514) |
| `cut_plane_angle_deg` | float | 러너 | begin_cut 스텝의 칼 날 축과 솔버 x축의 각(도, 부호 포함, atan2(u_y, u_x)). 기록 전용, 반올림 없음. ±180 근처(날이 −x를 향함)에서 비교는 360으로 나눈 나머지로 해요 |
| `bolster` | dict | 러너 | `clearance_mm` (받침 · 손잡이 상자 ↔ 입자 최소 거리, mm, 요청서 12번. 상자는 칼 좌표계의 `knife.bolster_box_knife_m`과 `knife.handle_box_knife_m`; 값은 `bolster_clearance_step_mm`의 모든 스텝 최솟값이에요. 음수는 정확한 침투 깊이(mm), 양수는 면 검사 기반 보수적 하한으로 정확한 거리보다 작을 수 있어요(음수: 면 값이 안쪽일 때; 양수: 평면이 거리의 하한. 부호는 정확)), `min_step`, `min_tick`, `min_phase` (위 최솟값의 물리 스텝(1부터), 틱, 단계), `r3b_min_mm` (R3b 단계 창(`r3b_phase_window`, 1부터, 양 끝 포함)의 최솟값; 기록용이고 판정은 전체 최솟값을 읽어요. 음수는 정확한 침투 깊이(mm), 양수는 보수적 하한(부호는 정확)), `unmeasured_steps` (읽지 못한 스텝 수(NaN). 0 아래로 보지 않아요: 음수 최솟값이면 판정 FAIL, 그 밖에는 INCONCLUSIVE), `first_touch_tick`, `axis_offset_mm` (기록 전용) |
| `torque_at_cap` | dict | 러너 | `max_run_steps`, `arm`, `joint`, `start_stage`, `end_stage`, `first_step`, `total_steps_at_cap` (`total_steps_at_cap`은 고른 관절 하나의 상한 스텝 수예요. T1과 달리 어느 관절이든이 아니고, 기록 전용이에요. 판정 8b는 `max_run_steps`만 읽어요) |
| `joint_limit` | dict | 러너 | `left`: {`failed`: bool, `longest_run_first_step`: int 또는 null}, `right`: {…} (선택 키 `longest_run_first_step`: 관절 배열 `joint_q_steps`·`joint_limit_lo`·`joint_limit_hi`가 있을 때만 들어가요. 그 팔의 일곱 관절 중 한계 `press_gates.JOINT_LIMIT_TOL_RAD`(0.001 rad) 안에 든 가장 긴 연속 구간의 첫 물리 스텝, 1부터; 같은 길이면 더 이른 스텝; 한계 근처 스텝이 없으면 null. 길이는 `press_gates.joint_limit_record`의 `longest_run_steps` 최댓값과 같아요) |
| `background_collider` | dict | 러너 | `visual_only` (bool), `collision_prims` (int; 0이어야 해요; 장면을 만든 직후 한 번) |
| `press_depth_mm` | dict | 러너 | 틱 요약(§2): `mean`, `min`, `max`. 깊이 = `press_top_face_m` − 판 밑면 가운데의 z (`plate_centre_m`의 z), mm, 아래가 +, 기록 전용 |
| `press_force_N` | dict | 러너 | `mean_xyz`, `min_xyz`, `max_xyz` (판 힘, 세계 틀, 쉰 스텝 제외; 기록 전용) |
| `press_load_centre_uv_mm` | dict | 러너 | `mean_u`, `mean_v` (기록 전용) |
| `press_pressure_nominal_kpa` | dict | 러너 | `mean`, `max` (판 힘 ÷ 판 면적 4·3.0·9.4 mm²; 기록 전용) |
| `press_fk_check` | dict | 러너 | G1: `layout_mm`, `tick_mm` (PhysX 손 자세에서 구한 판 자세 대 측정 관절 FK의 판 자세 차이, 두 번; todo 12) |
| `press_controller` | dict | 러너 | 쓴 `F_touch_N`, `sigma_membrane`, `sigma_gate`, `upward_bounce_N` (요청서 6절) |
| `press_edge_sag_mm` | dict (있을 때만) | 러너 | 판 가장자리 처짐(−v, −u), 기록 전용(요청서 덧붙임 2, 8515c4e4c6cc). `ref_step` (P2s의 마지막 물리 스텝), `axis_check` (bool; `length_mm`이 배치의 테두리 거리와 2 mm 안이면 True), `minus_v` · `minus_u` 각각 `n` (띠 입자 수), `length_mm` (판 테두리에서 가장 먼 입자까지 + 1.0 mm), `gate` (관문 창 = P4 틱 2–5, 틱 평균의 네 값 `max`, `mean`, `near`, `face`), `r3b_end` (R3b **단계**의 마지막 틱 행, 즉 `r3b_phase`의 마지막 스텝이 든 틱, 네 값), `press_max` {`mm`, `tick`, `phase`} (전 구간 `max`의 최대); `far` {`gate`, `r3b_end`} (먼 곳은 `mean` 하나). 띠에 입자가 0개면 그 띠의 키를 빼요. 게이트 창 = P4의 측정된 틱 2–5(P4 안에서 1부터, 양 끝 포함; 4틱, 48 스텝; 출처 press_control_mpm._p4의 `st.ticks`, 쉰 틱은 세지 않아요). 틱 번호 → 행은 `st.ticks`를 거쳐 옮기는 맵으로 받아요(행 계산 아님) |

### 1.5 장부 · 도마 · MPM 결과
| 키 | 형식 · 단위 | 채우는 쪽 | 판정 |
|---|---|---|---|
| `blade_force_N` | dict | 러너 | `mean`, `max` (칼 힘 크기, 틱 평균 · 최대의 전체 평균 · 최대; 기록 전용, §2.2 `blade_force_tick_*`에서) |
| `force_balance_residual_N` | dict | 러너 | `mean` (틱 평균의 평균; 기록 전용) |
| `board` | dict | 러너 | `max_move_mm`, `max_turn_deg`, `max_move_step` (`max_move_step`: 가장 크게 움직인 틱의 첫 물리 스텝, 1부터. 자세가 틱당 한 번이라 틱 안의 어느 스텝인지는 기록에 없어요) (PhysX 도마. 최대 이동 = 첫 틱 위치에서 가장 먼 거리 mm, 최대 회전 = 첫 틱 자세에서 가장 큰 각 deg. T1과 정의가 같은지 확인할 것) ; `plane_height_mm` (MPM 평면), `physx_top_mm` (PhysX 충돌체 윗면), `highest_point_mm` (AABB 윗면 − 평면, mm, 양수는 평면 위; 기록만, 판정은 읽지 않아요), 판정 6c: `collider_above_plane_under_path_max_mm` (mm; 칼 지나가는 자리 F 안에서 실제로 만든 PhysX 도마 충돌체 윗면 − MPM 평면의 최댓값; 양수는 평면 위; 값이 없으면 board_collider_not_read), 기록 전용 `collider_above_plane_under_live_path_max_mm` (선택; mm; 같은 양이되 F만 기록된 칼 자세(R3b와 R4 구간의 실제 스텝)로 만든 값; 판정 6c는 읽지 않아요; 유한한 스칼라일 때만 써요), 기록 전용: `footprint_gap_mm`, `path_gap_mm`, `visible_footprint_gap_mm`, `visible_path_gap_mm` (각각 {min, median, max}, mm, 평면 − 충돌체 윗면), `bolster_handle_clearance_mm` (칼 받침 · 손잡이 상자 ↔ 도마 충돌체 최소 거리, mm), `bolster_handle_plan_mm` (계획 값, mm); 키가 없으면 그 키를 빼요 |
| `board_plane_rig_vs_p3_um` | float | 러너 | **리그 − P3**(µm). 현재 −4.0 (리그 도마 윗면 0.01104 − P3 0.011044) |
| `n_cuts` | int | 러너 | 받아들인 절단 사건 수 |
| `ligament_mm` | float | 러너 | 끝에 붙어 남은 두께(0 = 완전 절단) |
| `connected_pieces` | int | 러너 | 연결된 조각 수 |
| `smallest_piece_frac` | float | 러너 | 작은 조각 입자 비율(0–1) |
| `small_piece_thickness_mm` | float | 러너 | 작은 조각의 날 법선 방향 두께 |
| `slice_thickness_mm` | float | 러너 | 러너가 그린 얇은 조각의 두께 t |
| `mpm_step_ms` | dict | 러너 | `mean` (풀이기 한 물리 스텝의 벽시계 ms의 평균, 진행한 스텝 전체; 판정 6a가 읽어요: 5판), `median`, `p90` (기록 전용). 쉬는 · 건너뛴 스텝은 NaN이라 셈에서 빠져요 |
| `vram_mb` | dict | 러너 | `max` (GPU 메모리 최대, MB) |
| `solver_steps` | int | 러너 | 풀이기가 돈 스텝 수 (기록 전용) |
| `idle_steps` | int | 러너 | 쉰 스텝 수 (기록 전용) |
| `wall_region_hits` | int | 러너 | 영역 벽 닿음 수 (요청서 6절) |
| `bottom_layer_height_mm` | float | 러너 | 기록 전용 (판정에 안 씀) |
| `floating_count` | int | 러너 | 기록 전용 (판정에 안 씀) |
| `camera_frames` | dict | 러너 | `front`, `wrist_left`, `wrist_right`: `frames`, `black`, `flat`, `occluded`, `bad_frames`, `first_bad_tick`, `last_bad_tick`, `max_dark_fraction`. `first_bad_tick` · `last_bad_tick`은 나쁜 틱이 없으면 null(측정했고 없다는 값) |
| `record_errors` | dict | 러너 | `{기록 이름: {"first_error": 첫 줄}}` (T1과 같음) |
| `cut_log` | (없음) | | 요청서 6절: T1 칸은 남기지 않아요 |

### 1.6 판 힘 (요청서 6절 · 계약 04:12 단락 · todo 7)
판 힘의 스텝별 값은 npz(§2)에 있고, json에는 요약만 있어요(§1.4). 쉰 스텝은 NaN과 이유를 함께 남겨요.

## 2. `episode.npz` (배열)

길이 N은 물리 스텝 수, T는 틱 수(N/12)예요. 모든 값은 float64(NaN 규칙, §0).

### 2.1 스텝별 (길이 N)
| 이름 | 모양 | 단위 | 채우는 쪽 |
|---|---|---|---|
| `step_t_s` | (N,) | s | 결합 `t` (og.sim.current_time) |
| `step_advanced` | (N,) | 0/1 | 결합 `advanced` (풀이기가 돈 스텝 1) |
| `step_rest_reason` | (N,) str | | 결합 `rest_reason` (`""`, `"near"`, `"not_near"`) |
| `knife_force_meas_N` | (N,3) | N, 세계 | **잰 힘** (상한 전; todo 16의 |F|) |
| `knife_force_applied_N` | (N,3) | N, 세계 | 칼에 건 힘(상한 뒤) |
| `knife_moment_meas_Nm` | (N,3) | N·m, 세계 | 잰 모멘트 |
| `knife_moment_applied_Nm` | (N,3) | N·m, 세계 | 칼에 건 모멘트 |
| `knife_capped` | (N,) | 0/1 | 상한이 바꾼 스텝 |
| `knife_pos_m` | (N,3) | m, 세계 | 칼 몸 위치 (PhysX) |
| `knife_quat_xyzw` | (N,4) | | 칼 몸 자세 |
| `blade_min_z_mm` | (N,) | mm | **칼날 최저점 높이, MPM 도마 평면 기준**(todo 16; 음수는 평면 아래) — 러너가 칼 자세와 칼 기하로 구함 |
| `plate_centre_m` | (N,3) | m, 세계 | 판 바닥 가운데 (PlatePose; 결합 기록, 쉰 스텝도 값이 있음) |
| `plate_yaw_rad` | (N,) | rad | 판 u축의 yaw |
| `press_force_step_N` | (N,3) | N, 세계 | 판 반력 (쉰 스텝 NaN) |
| `press_moment_step_Nm` | (N,3) | N·m | 판 모멘트 (판 바닥 가운데 기준) |
| `press_load_centre_step_mm` | (N,2) | mm | 하중 가운데 (u, v), 판 틀 |
| `press_penetration_step_mm` | (N,) | mm | 침투 최대 |
| `press_penetration_wmean_step_mm` | (N,) | mm | 침투 가중 평균 |
| `press_work_step_J` | (N,) | J | 판 일 |
| `press_contacts_step` | (N,) | 개수 | 접촉 수 (정수를 실수로) |
| `press_capped_step` | (N,) | 개수 | 상한 걸린 입자 수 |
| `press_area_step_m2` | (N,) | m² | 접촉 면적 |
| `press_tangential_step_N` | (N,2) | N, **세계(부엌) 틀** | 판의 옆 힘 (마찰 커밋 뒤). 솔버 틀 원본에서 `t2_record.tangential_to_world(v, S)`로 돌린 값 (회전만, S는 `solver_frame`의 4×4). 같은 기록 블록의 `press_force_N`과 틀이 같아요 |
| `press_tangential_solver_step_N` | (N,2) | N, 솔버 틀 | 같은 힘, 솔버 틀 원본 (기록용 둘째 키; 필수는 아님) |
| `press_clamped_step` | (N,) | 개수 | 마찰 한계에 닿은 입자-부분스텝 수 |
| `press_xi_max_step_m` | (N,) | m | 최대 미끄럼 |
| `press_slip_step_m` | (N,) | m | 미끄럼 거리 합 |
| `press_rest_reason_step` | (N,) str | | 판 쪽 쉰 이유 (`""`, `"near"`, `"not_near"`; 판이 없으면 `""`) |

### 2.2 틱별 (길이 T)
| 이름 | 모양 | 단위 | 채우는 쪽 |
|---|---|---|---|
| `press_force_tick_mean_N` | (T,) | N | 그 틱의 측정 판 힘 크기 (`tick_stats`; 쉰 스텝 제외) |
| `press_force_tick_min_N` | (T,) | N | 그 틱의 측정 판 힘 크기 (`tick_stats`; 쉰 스텝 제외) |
| `press_force_tick_max_N` | (T,) | N | 그 틱의 측정 판 힘 크기 (`tick_stats`; 쉰 스텝 제외) |
| `press_depth_tick_mean_mm` | (T,) | mm | 판 바닥 깊이 (처음 윗면 − 판 바닥, 아래가 +) |
| `press_depth_tick_min_mm` | (T,) | mm | 판 바닥 깊이 (처음 윗면 − 판 바닥, 아래가 +) |
| `press_depth_tick_max_mm` | (T,) | mm | 판 바닥 깊이 (처음 윗면 − 판 바닥, 아래가 +) |
| `press_load_centre_tick_mm` | (T,2) | mm | 하중 가운데 평균 (u, v) |
| `press_pressure_tick_kpa` | (T,) | kPa | 평균 힘 ÷ 판 면적 4·3.0·9.4 mm² |
| `force_balance_residual_tick_N` | (T,) | N | 장부 잔차 (틱 평균) |
| `blade_force_tick_mean_N` | (T,) | N | MPM 칼 운동량 변화 ÷ dt의 크기 (12 스텝 평균 · 최대; 요청서 6절) 데이터 소비자는 단일 스텝이 아니라 이 틱 평균을 읽어요. |
| `blade_force_tick_max_N` | (T,) | N | MPM 칼 운동량 변화 ÷ dt의 크기 (12 스텝 평균 · 최대; 요청서 6절) 격자 교차 튐(한계): 격자 간격 4 mm(dx). 튐 비 = 창 최대 ÷ 창 중앙값은 0.075 m/s에서 10.3, 30 mm/s에서 18.4예요(연구 2의 풀이기만 기준 실행; 출처: `spike_study_research2/REPORT_ko.md`, sha256 앞 16자 57ff429f32faf5ef; 기준 파일 `t2_ref_1.json` 72a466305b602437, `t2_ref_v030.json` 78d71b7d22f01b8c). 단일 스텝 힘의 최대는 날과 격자 면이 평행한 정도에 달려 있어서 판정은 중앙값이고 최대는 기록 전용이에요. 30 mm/s에서는 튐 간격 16 스텝이 틱(12 스텝)보다 길어 틱 평균으로도 튐이 다 줄지 않아요. |
| `blade_force_tick_down_N` | (T,) | N | 같은 힘의 내려가는 방향 성분 (평균) |
| `tick_phase` | (T,) str | | 그 틱의 R 단계 이름 |
| `press_edge_sag_tick_mm` | (T, 2, 4) | mm, 아래가 + | 가장자리 처짐 (기록 전용). 축 1 = (minus_v, minus_u), 축 2 = (max, mean, near, face). 판 처음 틱(P2b 첫 틱)부터 판을 떼는 틱(L5 시작)까지만 재고 그 밖은 NaN. 각 틱의 마지막 물리 스텝(12t+12) 입자 위치로 잼 |
| `press_edge_sag_far_tick_mm` | (T,) | mm, 아래가 + | 먼 곳의 처짐 `mean` (같은 창 규칙) |

## 3. 순수 함수 (`scripts/elrobot/twoarm/t2_record.py`, W6)

| 함수 | 뜻 |
|---|---|
| `tick_stats(values12)` | 12 스텝의 `{mean, min, max}`. NaN은 무시하고, 전부 NaN이면 세 값 모두 NaN. 쉰 스텝을 0으로 바꾸지 않아요. |
| `window_max_force(force_steps, first_step, last_step)` | 창(물리 스텝 번호, 끝점 포함)의 최대 |F|. `force_steps`는 (N,) 또는 (N,3). 창 밖 값은 안 봐요. 창 안에 NaN이 있으면 **None**(측정 안 된 스텝이 있으면 최대를 말하지 않아요). |
| `whole_episode_max(force_steps)` | 전 구간의 최대 |F| (유한한 값만; 없으면 None). 기록 전용. |
| `facts_from_record(rec)` | `episode.json`의 `rec`에서 W4 facts를 만들어요(§4). 원천이 없는 키는 **빼요**. `pose_error`가 있으면 `t2_runtime.assemble_facts`로 `sim_blown` 규칙을 씁니다. thresholds는 facts에 넣지 않고 `evaluate_outcome_t2`의 인자로 따로 가요. |
| `cut_start_check(rec)` | 칼 시작 판정 `{status, commanded, observed, r3b_first}`: `ok` · `auto` · `not_began` · `r3b_mismatch` · `none` · `no_r3b` · `invalid`(§1.3). V1 판정기의 `commanded == r3b.first_step == observed` 단언에 씁니다. |
| `tangential_to_world(solver_xy, S)` | 판 옆 힘을 솔버 틀에서 세계 틀로 돌려요(회전만). S는 `solver_frame`의 4×4이고, S의 회전이 z축 회전이 아니면 ValueError. |
| `EdgeSag` (`t2_edge_sag.py`, W6b) | 판 가장자리 처짐 계산기(기록 전용). 생성자 `EdgeSag(positions_ref, plate_centre, plate_yaw, expected_edge_mm, knife_plane=None, ref_step=None)`: `positions_ref`는 P2s 마지막 물리 스텝(`ref_step`)의 입자 위치(부엌 틀, m), 입자는 그때 한 번 고르고 띠별 윗면 한 층(띠 최고 z − 1.0 mm). `record(tick, z_sel_m, in_window)`는 고른 입자의 z만 받아요. `npz_arrays(T)`, `summary(gate_rows, r3b_end_row, phase_of_row)`. 거리 한계는 1 µm 정수로 비교해요. 틱 → 행 맵은 호출자가 줘요 |
| `episode_columns(rec, outcome)` | LeRobot `--episode-extra` 열(§5). `outcome`은 `evaluate_outcome_t2`의 결과. |

## 4. facts 매핑 (`facts_from_record`: W4 키 ← 기록 키)

판정기(`tofu_outcome_t2.evaluate_outcome_t2`)가 읽는 키와 계약 표의 키를 **이름과 형식 그대로** 옮겨요. 아래 키 중 기록에 없는 것은 facts에서도 빠져요.

`stopped`, `stop_source`, `press_stage_reached`, `phases_run`, `tick_names`, `gate`, `arm_collision`, `arm_scene_contact`, `sim_blown`, `visual_penetration`, `vis_particle_probe_median_ms`, `vis_particle_probe_max_ms`, `vis_particle_probe_steps`, `vis_particle_probe_rebuilds`, `knife_mount_drift`, `bolster`, `torque_at_cap`, `joint_limit`, `after_gate`, `ligament_mm`, `n_cuts`, `knife_not_down`, `connected_pieces`, `small_piece_thickness_mm`, `slice_thickness_mm`, `smallest_piece_frac`, `blade_edge_min_mm`, `board`, `camera_frames`, `record_errors`, `bottom_layer_height_mm`, `floating_count`

기록 전용(계약 표의 마지막 줄; 판정에는 안 쓰이지만 있으면 기록): `blade_force_N`(= `blade_force_tick_mean_N`의 평균과 최대: `{mean, max}`), `press_force_N`, `press_depth_mm`, `press_pressure_nominal_kpa`, `press_load_centre_uv_mm`, `force_balance_residual_N`, `mpm_step_ms`, `solver_steps`, `idle_steps`, `cut_force_basis`.

`pose_error`, `sim_blown_reason`, `begin_cut_commanded_step`, `begin_cut_observed_step`, `pre_cut_contact`, `background_collider`, `knife_background_contact`, `board_plane_rig_vs_p3_um`, `r3b`, `v_cut_m_s`, `wrench_cap_steps`는 facts에 옮기지 않고 기록에만 있어요(W4는 안 읽어요).

## 5. LeRobot 열 (`episode_columns`, `--episode-extra`)

열 이름은 모두 `t2_` 접두사예요.

| 열 | 형식 | 뜻 |
|---|---|---|
| `t2_failure` | str 또는 null | 첫 실패 종류 (`outcome["failure"]`) |
| `t2_failures` | str | 실패 종류를 `\|`로 이은 것 |
| `t2_failure_where` | str 또는 null | 첫 실패의 where |
| `t2_success` | bool | `outcome["success"]` |
| `t2_basic_success` | bool 또는 null | `outcome["basic_success"]` |
| `t2_unchecked` | str | unchecked 종류를 `\|`로 이은 것 |
| `t2_stopped` | str 또는 null | `stopped` |
| `t2_sim_blown` | bool 또는 null | `sim_blown` (없으면 null) |
| `t2_pose_error_tool` | str 또는 null | `pose_error.tool` |
| `t2_margin_<이름>_mm` | float | 여섯 여유의 `margin_mm` (`margins`) |
| `t2_r3b_max_force_N` | float 또는 null | `r3b.max_force_N` (V1 힘; 요청서 V1) |
| `t2_force_whole_max_N` | float 또는 null | 전 구간 최대 |F| (기록 전용) |
| `t2_v_cut_m_s` | float | 칼 속도 |
| `t2_r3b_ticks` | int | R3b 틱 수 |
| `t2_ticks` | int | 에피소드 틱 수 (N/12) |
| `t2_n_cuts` | int 또는 null | `n_cuts` |
| `t2_knife_not_down_min_mm` | float 또는 null | `knife_not_down.min_mm` |
| `t2_begin_cut_commanded_step` | int 또는 null | `begin_cut_commanded_step` |
| `t2_begin_cut_observed_step` | int 또는 null | `begin_cut_observed_step` |
| `t2_cut_start_status` | str | `cut_start_check`의 판정: `ok` (명령 = R3b 첫 스텝 = 관측), `auto` (명령 없이 또는 명령과 다른 스텝에서 시작), `not_began` (명령은 있었는데 시작 안 함), `r3b_mismatch` (명령이 R3b 첫 스텝이 아님), `none`, `no_r3b`, `invalid` |

## 6. 바뀌는 것 · 열린 것 (코더 2와 맞출 것)

1. ~~`press_tangential_step_N`의 틀~~: 결정(코디네이터, 11-15): **세계(부엌) 틀**이에요. 같은 블록의 `press_force_N`과 틀이 같아요. 솔버 원본은 `press_tangential_solver_step_N`에 둬요.
2. 판 가장자리 처짐은 요청서 덧붙임 2(8515c4e4c6cc)의 정의로 넣었어요(§1.4 `press_edge_sag_mm`, §2.2 `press_edge_sag_tick_mm`, `press_edge_sag_far_tick_mm`). 계산기(`EdgeSag`, 입자 선택과 띠 계산)는 W6b에서 써요. 틱 번호의 기준은 정해졌어요(게이트 창 = P4 측정 틱 2–5, 1부터).
3. `blade_min_z_mm`(todo 16)은 러너가 칼 자세와 칼 기하로 구해요. 결합의 기록에는 없어요.
4. `vram_mb`의 측정 방법(nvidia-smi 또는 CUDA API)은 러너가 정해요. 여기서는 최대 MB만 받아요.
5. 틱별 배열의 이름과 단위는 V1 러너의 틱 루프가 정해요. 바뀌면 이 문서부터 고쳐요.

## 7. 추가형 개정 (2026-11-15, W6c 2단계)

모두 추가형이에요. 기존 키 이름은 그대로예요. 위 §1–§2에 이미 반영했고, 여기서는 목록으로 남겨요.

### 7.1 json에 추가
- `r3b_phase` {first_step, last_step, ticks} (§1.3): R3b 단계 전체. `r3b`는 내림 다리만.
- `coupling_blown_first` (최상위, 선택): 결합이 처음 무너진 때의 기록이에요. 키는 step(결합의 스텝 세기 값, 0부터), solver_t(솔버 시각 [s]), reason(이유 문자열)이에요. 결합이 무너지지 않았으면 키를 빼요. 기록 전용이라 판정에 쓰지 않아요.
- `solver_warnings` (최상위, 선택): 솔버가 낸 경고 문자열 목록이에요(run당 한 번만 나오는 경고도 여기 남아요). 경고가 없었던 run은 빈 목록이고 키는 있어요. 기록되지 않았으면 키를 빼요. 기록 전용이라 판정에 쓰지 않아요.
- `small_piece_pca_thickness_mm` (최상위, 선택): 11판 3h의 판정값이에요. 작은 조각 입자의 가장 짧은 주축 방향 두께[mm]예요. 입자의 평균을 뺀 모분산(n으로 나눔)의 가장 작은 고유벡터 위로 잰 극값 차이예요. 8g가 이 값을 t와 견줘요. 그룹이 둘보다 적거나 절단이 없으면 키를 빼요. 키가 없으면 8g는 INCONCLUSIVE(pca_thickness_not_measured)이고, 아래 `small_piece_thickness_mm`(§1.5의 e_v 방향 폭)로 대신하지 않아요.
- `small_piece_pca_axis_vs_ev_deg` (최상위, 선택): 그 주축과 칼 법선 e_v 사이 각[도], 0–90이에요(|내적|으로 잼). 기록 전용이라 판정에 쓰지 않아요. 키가 없는 조건은 `small_piece_pca_thickness_mm`와 같아요.
- `block_height_mm` (최상위, 선택): 두부 블록의 높이[mm]예요(마감: 1e3 × (block_max[2] − block_min[2])). 8g가 읽어요. 자른 두께 t가 이 높이보다 같거나 크면 주축이 블록의 높이 방향이 되어 8g는 INCONCLUSIVE(thickness_axis_ambiguous)예요. 키가 없으면 INCONCLUSIVE(block_height_not_measured)이고, 상수로 대신하지 않아요.
- `small_piece_thickness_mm`(§1.5)는 11판 3h부터 기록 전용이에요: 날 법선 e_v 방향 폭이고, 기울어진 조각에서는 두께보다 커요. 판정은 위의 주축 값을 써요.
- `ended_by` (최상위, 선택): 결합이 스텝을 건너뛰어 멈춤 이름 없이 끝난 경우에만 그 이유를 적어요(값은 "pose_error"뿐). 정상 종료나 멈춤 이름이 있는 종료에는 키가 없어요. `stopped`와 `stop_source`는 그때 null이에요.
- `two_arm_gap` (최상위, 선택): 두 팔의 정확 간격(두 팔 껍질 사이의 정확 거리, 물리 스텝마다, mm). 측정값의 최솟값과 그 스텝 · 틱 · 단계, 셈한 스텝 수와 실패 수, 계획값의 최솟값과 그 스텝, 측정 최솟값 스텝의 계획 간격을 적어요. 한쪽에 값이 없으면 그쪽 키만 빼요.
- 중첩 `two_arm_gap` 안의 키(최상위 키가 아니에요): `min_mm`, `step`(1부터), `tick`(0부터), `phase`, `steps_measured`, `steps_failed`, `planned_min_mm`, `planned_step_min`, `planned_at_measured_min_mm`. 계획 값은 기록용이고 판정에 쓰지 않아요(판정은 측정 간격 `min_mm`).
- 중첩 `visual_penetration` 안의 추가 키(최상위 아님): `shell_unmeasured_steps`(셸이 셈 못 한 스텝), `particle_unmeasured_steps`(입자 배열이 있을 때만). 입자 배열이 없으면 `unmeasured_steps`는 셸의 셈 못 한 스텝만 세요. 셸에 값이 없으면 `shell_min_mm`을 빼고 셈만 적어요.
- `r3b.complete` (§1.3): 내림이 끝까지 갔는지.
- 중첩 `solver.*` (§1.1 `solver` 안; 최상위 키가 아니에요): `particles_per_axis`, `dt_s`, `n_particles`, `knife_in_link`, `config`, `coupling`, `plate`, `plate_source`, `solver_from_world`. `partial_substeps`는 없어요.

### 7.2 npz에 추가 (각 칸의 원천은 T2_RUN_STATE_ko.md §1.6)
- 스텝별(N): `arm_collision_flag_steps`, `arm_scene_contact_steps`, `knife_background_hits_steps`, `torque_cap_steps`, `vis_shell_min_step_mm`, `vis_particle_min_step_mm`, `vis_part_step`, `bolster_clearance_step_mm`, `mpm_step_wall_ms`.
- 스텝별(N×16, 선택): `q16_step`. 각 물리 스텝 뒤의 관절 명령 16개(왼팔 7, 왼쪽 집게 gear rad, 오른팔 7, 오른쪽 집게 gear rad)이며 루프의 q16과 같아요. 칼 장착 드리프트를 키친 틀 칼과 리그 틀 손목 순운동학에서 다시 계산하려고 남겨요. 판정에는 쓰지 않아요. 관절을 읽지 않은 run은 키를 빼요.
- `bolster_clearance_step_mm`: 받침 · 손잡이 상자와 입자의 최소 거리(mm, 부분별 최솟값). 음수는 정확한 침투 깊이(mm), 양수는 면 검사 기반 보수적 하한으로 정확한 거리보다 작을 수 있어요(부호는 정확).
- 스텝별(N), 두 팔 간격: `two_arm_gap_step_mm` (측정, 셀 수 없는 스텝은 NaN), `two_arm_gap_planned_step_mm` (계획, 모르는 스텝은 NaN). 계획 간격은 물리 스텝마다(틱당 12) 셈한다. 계획 파일 two_arm_both.json의 단계별 최소는 틱당 15 표본 기준이라, 같은 행(코너 64, top, 30 mm/s)에서 R3b는 약 1 µm, P4는 약 8 µm 다르다. 나머지 단계는 같다. 기록용, 판정 아님(판정은 측정 간격). 없으면 배열을 빼요.
- 틱별(T): `knife_drift_tick_mm`, `knife_drift_tick_deg`, `board_pose_tick` (T,7), `edge_sag_z_tick` (T,n), `food_centroid_tick_m` (T,3), `food_axis_tick` (T,3), `camera_bad_tick_flags` (T,3; 열: front, wrist_left, wrist_right).

### 7.3 정의를 정한 것 (T2_RUN_STATE_ko.md §6의 결정)
- 칼 힘 `blade_force_tick_*`: `knife_force_meas_N`(결합의 `force`: 스텝 평균 힘)의 12스텝 평균 · 최대 크기. 칼 운동량 칸은 없어요.
- `blade_force_tick_down_N`: 같은 힘의 −F_z(세계 틀, z 위가 +)의 12스텝 평균. `knife_force_meas_N`은 칼에 걸리는 먹이의 힘(`CouplingStep.force`)이라 내림에 맞서는 힘은 +z예요. 그래서 −F_z는 내려가는 동안 **음수**예요. 기록 전용.
- 판 깊이: `press_top_face_m` − `plate_centre_m`의 z (판 밑면 가운데). 판 바닥 칸은 없어요.
- `visual_penetration`: W4 형식(`shell_min_mm`, `particle_min_mm`). 두 최솟값 가운데 작은 쪽의 스텝에서 `tick`, `phase`를 적어요(같으면 판 쪽). `part`는 셸 최솟값이 작을 때만 적어요: `vis_part_step`은 셸 부분 이름이고, 입자 부분 이름은 RunState에 아직 없어요.
- `after_gate`: `centroid_move_mm` = 창 안에서 첫 틱 질량 중심으로부터 가장 먼 거리(mm), `axis_turn_deg` = 첫 틱 주축에서 가장 큰 각(부호 없이, 0–90°).
- `torque_at_cap`: 가장 긴 연속 구간의 `max_run_steps`, `first_step`, `start_stage` · `end_stage`(그 구간의 첫 · 끝 스텝이 든 틱의 단계 이름); `total_steps_at_cap`은 전체 수.
- 틱 번호는 0부터, 스텝 번호는 1부터. 스텝 s는 틱 (s−1) // 12.
- `solver.particles_per_cell` = `particles_per_axis`의 세제곱(셀당 3차원 입자 수). 기본 2 → 8. 확인은 코드 리드.
