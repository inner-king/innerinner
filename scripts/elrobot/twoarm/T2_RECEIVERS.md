# T2 받는 쪽 표: 각 인자를 받는 함수가 무엇을 하는가

짝: 코더 2의 보내는 쪽 표 `/path/to/simfoundry_logs/twoarm/review_codelead_1114/CALL_TYPES_T2_SEND_e29c983.md` (1절 main의 호출, 2절 make_ports·step_readings, 3절 FinishInputs).

기준: 작업 트리의 `scripts/elrobot/twoarm/episode_t2.py` (e29c983과 같은 줄 번호). 받는 쪽 줄은 각 파일의 줄이다.
형식: `위치` 칸은 `파일:줄`, `확인 문구` 칸은 그 줄에 들어 있어야 하는 글자다. `tests/test_elrobot_t2_receivers.py`가 이 두 칸을 읽어 파일을 확인하고, 모든 인자가 표에 있는지도 확인한다.
몸체는 한 단계 따라갔다. 값과 단위는 받는 쪽 기준이다.

## 1. make_ports (`t2_episode_loop.py:434`)

| 함수 | 인자 | 받는 쪽이 하는 일 | 위치 | 확인 문구 | 보내는 쪽 (초안 줄) | 값·단위 |
|---|---|---|---|---|---|---|
| make_ports | capture | Ports.capture로 넘긴다. _Loop.tick이 `ports.capture(with_convergence=False)`를 불러 세 값을 받는다 (`t2_episode_loop.py:252`) | `t2_episode_loop.py:471` | `capture=capture` | 1568 | 클로저 → (그림 dict, first, conv); 그림 0–255 |
| make_ports | knife_pose | Ports.knife_pose로 넘긴다. _Loop.tick이 `kp, kq = ports.knife_pose()`를 부른다 (256행) | `t2_episode_loop.py:471` | `knife_pose=knife_pose` | 1568 | 클로저 → (pos (3), quat xyzw (4)); 세계(키친) m |
| make_ports | tool_pose | tool_by_side(side)가 `tool_pose(robots[side])`로 로봇을 골라 부른다 | `t2_episode_loop.py:462` | `return tool_pose(robots[side])` | 1568 | 클로저(로봇 객체) → (pos, quat); 세계 m |
| make_ports | apply_targets | make_physics_step에 넘긴다; 그 physics_step이 `apply_targets(target)`를 부른다 | `t2_physics_step.py:78` | `apply_targets(target)` | 1568 | 클로저(tgt (16,) rad) → None |
| make_ports | sim_step | make_physics_step에 넘긴다; 그 physics_step이 `sim_step()`을 부른다 | `t2_physics_step.py:79` | `sim_step()` | 1568 | og.sim.step_physics 메서드, 인자 없음 |
| make_ports | coupler | make_physics_step에 넘긴다; begin_cut을 쓰고 records·steps의 늘어난 수를 세고 마지막 항목을 읽는다 | `t2_physics_step.py:76` | `coupler.begin_cut = bool(begin_cut)` | 1568 | 결합 객체(TwoToolStepCoupler); 속성만 읽는다 |
| make_ports | solver | particle_positions가 `solver.positions()`를 돌려준다 (_Loop._read_particles가 부른다) | `t2_episode_loop.py:469` | `return solver.positions()` | 1568 | MPM 솔버 객체; 솔버 틀 (N,3) m |
| make_ports | board | board_pose가 `board.get_position_orientation()`을 읽는다 | `t2_episode_loop.py:465` | `pos, quat = board.get_position_orientation()` | 1568 | 시뮬레이터 객체(도마); 세계 m |
| make_ports | left | read_joints가 왼팔 관절 7개를 읽는다 (rad); 집게는 453행 | `t2_episode_loop.py:451` | `qL = [float(left.get_joint_positions()` | 1568 | 시뮬레이터 로봇; 448행 `robots = {"left": left, ...}`에 담겨 tool_by_side가 쓴다 |
| make_ports | right | read_joints가 오른팔 관절 7개를 읽는다 (rad); 집게는 454행 | `t2_episode_loop.py:452` | `qR = [float(right.get_joint_positions()` | 1568 | 시뮬레이터 로봇; 448행 `robots` 안 |
| make_ports | joint_map | 튜플을 풀어 dL, dR (관절 이름 → 자유도 번호 dict), arm (7 이름), jaw (집게 이름), gear_m_per_rad를 얻는다 | `t2_episode_loop.py:447` | `dL, dR, arm, jaw, gear_m_per_rad = joint_map` | 1570 | 튜플 (dict, dict, 목록 str, str, float 0.0115 m/rad) |
| make_ports | probe_step | Ports.probe_step이 된다. _Loop._probe가 `self.ports.probe_step(step, result)`를 부르고 (min_m, part, rebuilds[, bolster_m])를 받는다 (324행); None이면 부르지 않는다 (264행) | `t2_episode_loop.py:473` | `probe_step=probe_step` | 1570 | 클로저 → 튜플; 솔버 틀 입자 m |
| make_ports | step_readings | Ports.step_readings가 된다. _Loop._step_read가 `self.ports.step_readings(step, result)`를 부르고 dict가 아니면 TypeError로 기록한다 (297행) | `t2_episode_loop.py:473` | `step_readings=step_readings` | 1570 | 클로저 → dict |

## 2. run_episode_loop (`t2_episode_loop.py:396`) 와 _Loop (`t2_episode_loop.py:205`)

| 함수 | 인자 | 받는 쪽이 하는 일 | 위치 | 확인 문구 | 보내는 쪽 (초안 줄) | 값·단위 |
|---|---|---|---|---|---|---|
| run_episode_loop | phases | 단계를 차례로 돈다: 틱 단계는 `loop.planned_phase`, 프레스(틱 수 None)는 `loop.press_phase` | `t2_episode_loop.py:413` | `for code, name, n_ticks in phases:` | 1583 | 목록 (코드 str, 이름 str, 틱 수 int 또는 None = 프레스) |
| run_episode_loop | rows | `rows = dict(rows)`로 복사하고, 단계 코드로 (clean, exec, dart)를 꺼낸다 | `t2_episode_loop.py:412` | `rows = dict(rows)` | 1583 | dict 코드 → (n, 16) 배열 3개 |
| run_episode_loop | ports | _Loop에 넘긴다; 시작 시 `self.ports = ports` | `t2_episode_loop.py:209` | `self.ports = ports` | 1583 | Ports |
| run_episode_loop | press | _Loop가 `press.driver`를 보고 프레스를 쓸지 정한다 (V1은 None: 프레스 단계는 거부). 420행의 `press.post_rows`는 프레스 단계에서만 읽힌다 | `t2_episode_loop.py:212` | `self.press = press if (press is not None and press.driver is not None) else None` | 1583 | None (V1) 또는 PressBundle |
| run_episode_loop | start_target | 틱 시작 전의 명령을 `self.cur`로 복사한다 | `t2_episode_loop.py:214` | `self.cur = np.asarray(start_target, dtype=float).copy()` | 1583 | ndarray (16,) rad; 집게는 gear rad |
| run_episode_loop | steps_per_tick | 틱당 물리 스텝 수. `self.spt`에 저장되고 `t * self.spt + s`로 스텝 번호를 만든다 | `t2_episode_loop.py:213` | `self.spt = steps_per_tick` | 1583 (기본 STEPS_PER_TICK = 12) | 정수; 속성에 저장 (게이트는 따라가지 못함: 문서화된 UNJUDGED) |

## 3. make_step_readings (`t2_run_readings.py:669`) 와 그 읽기 함수

| 함수 | 인자 | 받는 쪽이 하는 일 | 위치 | 확인 문구 | 보내는 쪽 (초안 줄) | 값·단위 |
|---|---|---|---|---|---|---|
| make_step_readings | left_links | 두 곳: `arm_contacts_of`가 `left_links.items()`로 링크마다 `contact_list()`를 읽는다 (311행, 323행); `arm_scene_contact_at_step`이 양팔 링크를 `arm_scene_contacts_of`에 넘긴다 (600행, 603행) | `t2_run_readings.py:694` | `hits_arm = arm_contacts_of(left_links, phys_dt_s)` | 1558 (`left.links`) | dict 이름 → 링크 (시뮬레이터) |
| make_step_readings | right_links | `arm_scene_contact_at_step(left_links, right_links, ...)`로 오른팔 링크를 `arm_scene_contacts_of(right_links, "right_arm", ...)`에 넘긴다 | `t2_run_readings.py:699` | `arm_scene_contact_at_step(left_links, right_links, phys_dt_s)` | 1558 (`right.links`) | dict 이름 → 링크 (시뮬레이터) |
| make_step_readings | knife_link | `knife_background_contacts_of`가 `knife_link.contact_list()`로 칼의 접촉을 읽는다 | `t2_run_readings.py:700` | `knife_background_contacts_of(knife_link, phys_dt_s, background_names)` | 1558 (`knife.root_link`) | 시뮬레이터 링크 (SCALAR) |
| make_step_readings | knife_pose_fn | 칼 자세 (pos, quat xyzw)를 받아 4×4 `mat`을 만든다 | `t2_run_readings.py:695` | `p, q = knife_pose_fn()` | 1558 (`knife_pose` 클로저) | (3,) m, (4,) xyzw; 세계(키친) 틀 |
| make_step_readings | phys_dt_s | 접촉 임펄스를 힘으로 바꾸는 시간 간격. `time_base.contact_dt(c.dt, phys_dt_s)`로 들어가고 `… / dt`로 힘 [N]이 된다 | `t2_run_readings.py:331` | `f = float(np.linalg.norm([float(v) for v in c.impulse])) / dt` | 1558 (`time_base_rec["physics_dt_s"]`) | float, 초 |
| make_step_readings | background_names | 비어 있으면 거절한다 (574행). 이후 몸체 이름마다 부분 문자열로 찾을 때 **키만** 쓴다 (값 visual_only는 쓰지 않는다) | `t2_run_readings.py:599` | `if not any(name in other for name in background_names)` | 1560 (`background_names_of(edited_scene(...)[0])`) | dict 이름 → visual_only bool (키만 쓴다) |
| make_step_readings | blade_kframe | `KB.lowest_above_board_mm`이 `blade @ T[2,:3] + T[2,3]`로 칼날의 세계 높이를 만든다 | `knife_blade.py:46` | `world_z = np.asarray(blade_kframe, dtype=float) @ T[2, :3] + T[2, 3]` | 1561 (`KNIFE_BLADE_KFRAME`) | (N,3) m, 칼 틀 |
| make_step_readings | board_top_z | 칼날 최저점에서 뺀다 (`knife_blade.py:47`, 세계 m). 기본값이 없다 (필수 인자, d2a057d): `knife_pose_fn`이 세계 틀이므로 board_top_z도 세계(= 키친) 틀이다 | `t2_run_readings.py:687` | `board_top_z: the board's top in the kitchen (world) frame [m]` | 1562 (`t2_runtime.BOARD_TOP_P3_KITCHEN_M`) | float m, 세계(키친) 틀. 리그 값 BOARD_TOP_Z(-0.06)는 더 이상 기본값으로 쓰이지 않는다 |
| read_guarded | (run_setup의 joint_limit과 같은 자리) | 읽기 중 예외는 record_errors[name]에 적고 None을 돌려준다; GuardError는 그대로 올린다 | `t2_run_readings.py:273` | `return fn()` | 1607 (`"joint_limit"`) | 값 또는 None |

## 4. make_physics_step (`t2_physics_step.py:56`) — make_ports가 만든다

| 함수 | 인자 | 받는 쪽이 하는 일 | 위치 | 확인 문구 | 보내는 쪽 (초안 줄) | 값·단위 |
|---|---|---|---|---|---|---|
| make_physics_step | apply_targets | `physics_step`이 한 물리 스텝마다 부른다 (PD·기어·토크) | `t2_physics_step.py:78` | `apply_targets(target)` | 472 (make_ports) → 1568 | 클로저(tgt (16,) rad) |
| make_physics_step | sim_step | `sim_step()`으로 한 물리 스텝을 나아간다 | `t2_physics_step.py:79` | `sim_step()` | 472 → 1568 | og.sim.step_physics |
| make_physics_step | coupler | begin_cut을 쓰고 (76행), 스텝 전후의 records·steps 개수를 세고 (77행), 마지막 항목의 plate_pose를 쓴다 (90–91행) | `t2_physics_step.py:76` | `coupler.begin_cut = bool(begin_cut)` | 472 → 1568 | 결합 객체 (begin_cut 쓰기, records·steps·pose_error 읽기) |
| make_physics_step | read_q16 | 스텝 뒤의 16개 명령 (왼팔 7, 집게 gear rad, 오른팔 7, 집게 gear rad)을 `q16`으로 쓴다 | `t2_physics_step.py:93` | `out.q16 = np.asarray(read_q16(), dtype=float).reshape(16)` | make_ports 내부 (`t2_episode_loop.py:457`) | 클로저 → (16,) rad |
| physics_step (반환된 함수) | target, step, begin_cut | target (16,) rad; step 정수; begin_cut은 coupler.begin_cut에 쓴다 | `t2_physics_step.py:75` | `def physics_step(target, step, begin_cut):` | _Loop.tick 262행 `ports.physics_step(target, t * self.spt + s, flags[s - 1])` | (16,) rad, int, bool |

## 5. t2_run_readings의 다른 함수 (main이 부른다)

| 함수 | 인자 | 받는 쪽이 하는 일 | 위치 | 확인 문구 | 보내는 쪽 (초안 줄) | 값·단위 |
|---|---|---|---|---|---|---|
| apply_then_model | apply_targets | 한 스텝의 목표를 먼저 쓰고 (`apply_targets(target)`), 그다음 drive 모델을 돌린다 | `t2_run_readings.py:178` | `apply_targets(target)` | 1567 | 클로저 (main.apply_targets) |
| apply_then_model | model_step | 같은 스텝의 수요를 모델이 계산한다 | `t2_run_readings.py:179` | `model_step(target)` | 1567 | 클로저 (main.model_step) |
| background_names_of | scene | JSON의 `objects_info.init_info`에서 mesh_background 이름을 고른다. **라이브 Scene을 넘기면 실패한다** (슬롯 2 #1의 TypeError) | `t2_run_readings.py:612` | `init = scene["objects_info"]["init_info"]` | 1560 (`edited_scene(layout_pinned[0])[0]`) | JSON dict |
| torque_cap_cells | demand_rows | 스텝의 드라이브 모델 수요 (목록 (14,) N·m)로 토크 상한 칸을 만든다 | `t2_run_readings.py:184` | `def torque_cap_cells(demand_rows, skipped, tick_names):` | 1612 | 목록 (14,) N·m; skipped 목록 bool; tick_names 목록 str |
| g1_record | errors | 각 (이름, 함수)를 read_guarded로 읽어 dict를 만든다; 오류는 errors에 적는다 | `t2_run_readings.py:261` | `value = read_guarded(errors, "g1 " + name, fn)` | 1456 및 1597 (`g1_record(g1_errors, ...)`) | dict (record_errors 같은 모양) |
| run_setup_values | joint_failed | **dict {"left": bool, "right": bool} 또는 None** (`read_guarded`가 돌려준 값). 보내는 쪽 표의 "bool"은 틀렸다 (초안 1587–1589) | `t2_run_readings.py:242` | `out["joint_limit_failed"] = {side: bool(joint_failed[side]) for side in ("left", "right")}` | 1634 (`joint_limit_failed`, 1607) | dict 또는 None |
| run_setup_values | gap_run | `gap_run["measured_mm"]`과 `planned_mm`을 배열로 적는다 | `t2_run_readings.py:234` | `out["two_arm_gap_step_mm"] = np.asarray(gap_run["measured_mm"], dtype=float)` | 1634 | dict 또는 None |
| board_physx_top_mm | board_root_link | 보드 root 링크의 aabb 위쪽 z를 mm로 (세계 = 키친 틀) | `t2_run_readings.py:667` | `_lo, hi = (np.asarray(v, dtype=float) for v in board_root_link.aabb)` | 1439 (`board_top_start_mm`) | float mm, 세계(키친) |

## 6. FinishInputs (`t2_finish.py:41`) — main이 `t2_finish.finish`에 넘긴다 (1633행)

| 함수 | 인자 | 받는 쪽이 하는 일 | 위치 | 확인 문구 | 보내는 쪽 (초안 줄) | 값·단위 |
|---|---|---|---|---|---|---|
| FinishInputs | loop | LoopResult: 스텝 수 (181행), step_readings 포트 행 (187행), records (162행 카메라), begin_cut_observed_steps (240행), tick_names (312행), records[0]["board"] (342행) | `t2_finish.py:219` | `n = len(inp.loop.steps)` | 1653 (`ticks_result`) | LoopResult |
| FinishInputs | setup | run_setup의 값을 기록에 넣는다 (FINISH_COMPUTED를 뺀다) | `t2_finish.py:255` | `given = {k: v for k, v in dict(inp.setup).items() if k not in FINISH_COMPUTED}` | 1653 (`run_setup`) | dict |
| FinishInputs | coupler_records | 칼 자세 행을 만든다 (149행), 스텝 번호로 색인한다 (310행), 절단면을 읽는다 (244행) | `t2_finish.py:187` | `knife = R.knife_mats_from_records(inp.coupler_records, n)` | 1653 (`coupler.records`) | 목록 of dict |
| FinishInputs | solver | `int(inp.solver.n_cuts)` (202행), `piece_facts` (205행), block_min·block_max (244행) | `t2_finish.py:240` | `int(inp.solver.n_cuts)` | 1653 | MPMCuttingSim |
| FinishInputs | coupling | `wall_region_hits_of(inp.coupling)` (204행) | `t2_finish.py:242` | `R.wall_region_hits_of(inp.coupling)` | 1653 | TwoToolCoupling |
| FinishInputs | board_plane_mpm_mm | 기록의 plane_mpm_mm (197행) 과 m 단위 평면 (346행) | `t2_finish.py:387` | `plane_m = float(inp.board_plane_mpm_mm) / 1e3` | 1653 (`board_plane_mpm_mm()`) | float mm, 키친 |
| FinishInputs | board_top_rig_m | 기록의 top_rig_m (197행) | `t2_finish.py:235` | `board = {"top_rig_m": inp.board_top_rig_m` | 1653 (`board_top_rig_m()`) | float m, 리그 틀 (-0.06) |
| FinishInputs | slice_thickness_mm | 기록의 slice_thickness_mm (203행) | `t2_finish.py:241` | `"slice_thickness_mm": inp.slice_thickness_mm` | 1653 (`run_slice_mm`) | float mm |
| FinishInputs | robot | `R.check_kinematic_robot(inp.robot)`로 확인 (178행); 집게 FK에 쓴다 (150행) | `t2_finish.py:216` | `R.check_kinematic_robot(inp.robot)` | 1653 (`kin_robot`) | elrobot_kin.Robot (키네마틱; 시뮬레이터 아님) |
| FinishInputs | mount | 칼 드리프트 계산의 T_G_knife (152행) | `t2_finish.py:190` | `F.knife_drift_per_tick(knife, gripper, inp.mount` | 1653 (`T_G_KNIFE`) | (4,4) ndarray, 손목 틀 |
| FinishInputs | camera_limits | None이면 거절한다 (161–162행); 카메라 통계에 쓴다 (163행) | `t2_finish.py:199` | `if inp.camera_limits is None:` | 1653 (`t2_finish.camera_limits()`) | dict 4키 float |
| FinishInputs | scene | None이면 배경 충돌 기록을 뺀다 (210행); background_collider·errors를 읽는다 (211–212행) | `t2_finish.py:249` | `if inp.scene is not None:` | 1653 (`scene_reading`) | dict 또는 None |
| FinishInputs | record_errors | 기록의 오류를 복사한다 (179행) | `t2_finish.py:217` | `errors = {name: dict(entry) for name, entry in dict(inp.record_errors or {}).items()}` | 1653 | dict 이름 → {first_error, count} |
| FinishInputs | board_physx_top | 함수를 부른다 (198행); 값이 없으면 기록에서 뺀다 | `t2_finish.py:236` | `guard("board_physx_top_mm", inp.board_physx_top or _not_given(` | 1653 (`lambda: board_top_start_mm`) | () → float mm, 키친 |
| FinishInputs | plan_kitchen | 천 발자국 (`_tofu_footprint_xy`, 341행) | `t2_finish.py:382` | `footprint_tofu = _tofu_footprint_xy(inp.plan_kitchen)` | 1653 (`plan_kitchen`) | dict (centre_kitchen, yaw_deg) |
| FinishInputs | blade_kframe | 칼날 점을 (N,3)으로 바꾼다 (339행) | `t2_finish.py:380` | `blade = np.asarray(inp.blade_kframe, dtype=float).reshape(-1, 3)` | 1653 (`KNIFE_BLADE_KFRAME`) | (N,3) m, 칼 틀 |
| FinishInputs | board_shape | 충돌 점 (`collision_points`, 344행)과 hull | `t2_finish.py:385` | `collider = (Rb @ np.asarray(inp.board_shape["collision_points"]` | 1653 (`load_board_shape()`) | dict (centroid, cov, hull, collision_points) m, 자산 틀 |
| FinishInputs | bracket_boxes | 볼스터·손잡이 상자 (319행) | `t2_finish.py:360` | `lo, hi = inp.bracket_boxes[name]` | 1653 (`bracket_boxes_of(layout_pinned[0])`) | dict 이름 → (lo, hi) m, 칼 틀 |
| FinishInputs | bracket_plan_mm | 계획의 브래킷 여유 (349행); None이면 키를 뺀다 | `t2_finish.py:390` | `bracket_clearance_mm=bracket, bracket_plan_mm=inp.bracket_plan_mm)` | 보내지 않음 (기본 None) | float 또는 None |
| FinishInputs | cut_plan | 절단면 계획 y (251–253행): cp["rig"], cp["robot"], cp["T_knife"], cp["rows"], cp["names"]; 발자국 경로 (340행) | `t2_finish.py:294` | `inp.coupling, cp["rig"], cp["robot"], cp["T_knife"], cp["rows"], cp["names"]` | 1653 (`cut_plan`) | dict (rig, robot, T_knife, rows, names) |
| FinishInputs | rig_kitchen | 키네마틱 손목 (rig 틀)을 키친으로 옮긴다 (_gripper_mats, 칼 드리프트); None이면 거절 | `t2_finish.py:143` | `if rig_kitchen is None:` | 1653 (`rig`, t2_runtime.RigKitchen) | RigKitchen 또는 None |

## 7. 확인한 것 (코더 2의 질문 두 가지와 표의 차이)

- **(a) board_top_z의 틀.** 읽는 쪽은 세계(키친) 틀이다. `knife_pose`(episode_t2.py:1375–1377)가 `knife.root_link.get_position_orientation()`을 돌려주고, `knife_blade.py:46–47`이 그 세계 행렬로 칼날 높이를 만들고, `board_physx_top_mm`의 독스트링(t2_run_readings.py:661)도 "the kitchen (world) frame"이라고 적는다. 그러므로 초안의 키친 값 0.011044 m(episode_t2.py:1562)가 맞다. d2a057d가 `make_step_readings`의 독스트링(670–672행)을 키친 틀로 고쳤고, 기본값 `BOARD_TOP_Z = -0.06`(리그 틀)을 없앴다(654행, 필수 인자). 그래서 기본값으로 리그 값이 조용히 들어가는 일이 막혔다. 고침은 이 표 시험(`tests/test_elrobot_t2_receivers.py`)이 독스트링 줄을 확인하는 것으로 한다.
- **(b) 집게 단위.** 맞다. 쓰기는 `jaws(gear)`가 `GEAR_M_PER_RAD * gear`로 rad를 m로 바꾼다 (episode_t2.py:853). 읽기는 `gL = float(...[dL[jaw]]) / gear_m_per_rad`로 m를 rad로 되돌린다 (t2_episode_loop.py:453). 관절은 직선 관절이다: `scripts/elrobot/elrobot_import.yaml:113`이 finger_joints를 "prismatic, driven directly under B' (no mimic)"이라 적고, 같은 파일의 속도 상한 주석이 "4.71 rad/s x 0.0115 m/rad"이다. 그래서 `[rad]`(t2_episode_loop.py:100)는 프레스의 명령 집게 값에 대해 맞고, 읽은 값도 같은 rad다. 바꿀 것 없다.
- **보내는 쪽 표의 차이 두 개.** (1) 3절 `run_setup`의 `joint_limit_failed`는 "bool"이 아니라 `{"left": bool, "right": bool}` 또는 None이다 (1607–1609행, `read_guarded`의 반환; 240행이 그렇게 읽는다). (2) 4절 "루프 전에 이미 불린 것: knife_pose (2회)"는 살아 있는 호출이 아니다. 두 호출(1380행, 1387행)은 `knife_edge_world`(1379행)와 `knife_blade_low_mm`(1385행) 안에 있고, 두 정의는 main 어디서도 참조되지 않는다 (죽은 코드). 따라서 knife_pose는 루프 전에 한 번도 불리지 않는다.
- **죽은 코드 후보 9개.** `pose_matrix`, `ik_left`, `ik_right`, `lerp_q`, `exec_with_offset`, `all_link_boxes`, `knife_edge_world`, `knife_blade_low_mm`, `pose7` 모두 episode_t2.py 안에서 Name·Attribute 참조가 0개다 (정의 줄 제외). `tests/test_elrobot_t2_receivers.py`가 이것을 확인한다.
- **루프 안에서만 처음 불리는 것 (4절 목록).** `capture`, `probe`(= make_probe_step의 probe_step), `step_readings`(= make_step_readings의 readings), `apply_targets_model`(= apply_then_model의 apply)은 main 안에서 직접 호출되지 않는다 (AST). 이들은 `T2_AFTER_1521.md`의 경로가 `루프 포트 인자`인 행이다.
