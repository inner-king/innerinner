# T2: 슬롯 2 #1이 1521행에서 멈춘 뒤 처음 도달하는 함수·클로저

기준: 초안 `scripts/elrobot/twoarm/episode_t2.py` (지금 작업 트리, 충돌 문장 1559행, 실패 호출 1561행). 슬롯 2 #1의 초안은 커밋 `5f03c6d`(0c12177과 같은 episode_t2.py, 1521행 = `background_names_of(scene)`).
로그: `/path/to/simfoundry_logs/twoarm/logs/T2-V1-v030_5f03c6d.log` (줄 637 = 1521행의 트레이스백 `in main`). 줄 번호 `초안 N행`은 5f03c6d 초안의 줄이고, `처음 도달`은 지금 초안의 줄이다.

규칙 (AST, 실행 없음; 모듈 주석 참고):
- 실행됨(RUN): 5f03c6d 초안에서 실패 호출 앞의 **직선 코드** 호출(if·while(참 아님)·조건식·내포식·람다 안은 제외, 범위 1회 이상인 for는 직선)로 도달했다. 실패 호출 `background_names_of`는 들어가서 첫 줄에서 실패했으므로 RUN이다.
- 실행 안 됨(NOT_RUN): 증거가 없다. 증거가 없으면 실행 안 됨으로 센다.
- 경로: `main 직접 호출` (main이 이름으로 부름), `루프 포트 인자` (make_ports·run_episode_loop·make_step_readings·apply_then_model의 인자로 넘어가 루프가 부름), `호출 체인` (다른 함수 안에서 부름).
- 가정 하나: `FF_ROUTE`는 비었을 때의 `effort`다 (`effort_model.resolve_ff_route(None)`).

## A. 충돌 문장(1559행) 뒤에서 처음 도달 — 엄격 게이트 범위

합계 262: 실행됨 71, 실행 안 됨 191.

| # | 모듈 | 함수·클로저 | 정의 줄 | 처음 도달 (지금 초안) | 경로 | 슬롯 2 #1에서 실행됨 | 증거 또는 이유 |
|---|---|---|---|---|---|---|---|
| 1 | arm_ik | `_check_side` | 53 | 1584 | 루프 포트 인자 | 예 | 로그 620행 (표지 `t2-mem: after front camera search`, 5f03c6d 초안 1019행) · 호출 5f03c6d 초안 1074행 |
| 2 | arm_ik | `_joints` | 58 | 1584 | 루프 포트 인자 | 예 | 로그 620행 (표지 `t2-mem: after front camera search`, 5f03c6d 초안 1019행) · 호출 5f03c6d 초안 1074행 |
| 3 | arm_ik | `_tool` | 45 | 1584 | 루프 포트 인자 | 예 | 로그 620행 (표지 `t2-mem: after front camera search`, 5f03c6d 초안 1019행) · 호출 5f03c6d 초안 1074행 |
| 4 | arm_ik | `hand_pose` | 64 | 1584 | 루프 포트 인자 | 예 | 로그 620행 (표지 `t2-mem: after front camera search`, 5f03c6d 초안 1019행) · 호출 5f03c6d 초안 1074행 |
| 5 | arm_ik | `solve` | 85 | 1584 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 6 | arm_poses | `arm_link_poses` | 19 | 1571 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 7 | effort_model | `drive_target_with_ff` | 143 | 1568 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 8 | effort_model | `finite_difference` | 78 | 1568 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1420행 |
| 9 | effort_model | `modelled_torque` | 60 | 1568 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1420행 |
| 10 | episode_t2 | `main.apply_targets` | 1248 | 1568 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1420행 |
| 11 | episode_t2 | `main.capture` | 1406 | 1569 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 12 | episode_t2 | `main.gravity` | 842 | 1568 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1420행 |
| 13 | episode_t2 | `main.gripper_pose` | 1068 | 1569 | main 직접 호출 | 예 | 로그 621행 (표지 `t2-mem: after plan read`, 5f03c6d 초안 1075행) · 호출 5f03c6d 초안 1077행 |
| 14 | episode_t2 | `main.jaws` | 853 | 1568 | main 직접 호출 | 예 | 로그 616행 (표지 `t2-mem: after knife contacts`, 5f03c6d 초안 783행) · 호출 5f03c6d 초안 928행 |
| 15 | episode_t2 | `main.knife_ff` | 846 | 1568 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1420행 |
| 16 | episode_t2 | `main.knife_pose` | 1375 | 1560 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 17 | episode_t2 | `main.model_step` | 1297 | 1568 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1420행 |
| 18 | episode_t2 | `main.read_all` | 1398 | 1569 | main 직접 호출 | 예 | 로그 629행 (표지 `t2-mem: start settle done`, 5f03c6d 초안 1423행) · 호출 5f03c6d 초안 1469행 |
| 19 | episode_t2 | `main.set_wrist_cameras` | 1391 | 1569 | main 직접 호출 | 예 | 로그 629행 (표지 `t2-mem: start settle done`, 5f03c6d 초안 1423행) · 호출 5f03c6d 초안 1467행 |
| 20 | episode_t2 | `main.tool_pose` | 857 | 1569 | main 직접 호출 | 예 | 로그 619행 (표지 `t2-mem: after park physics (30 steps)`, 5f03c6d 초안 965행) · 호출 5f03c6d 초안 973행 |
| 21 | knife_blade | `lowest_above_board_mm` | 32 | 1559 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 22 | knife_feedforward | `knife_gravity_term` | 33 | 1568 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1420행 |
| 23 | press_gates | `joint_limit_record` | 293 | 1613 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 24 | t2_board_check | `_finite` | 134 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 25 | t2_board_check | `_gap_block` | 138 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 26 | t2_board_check | `board_geometry` | 143 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 27 | t2_board_check | `box_corners` | 116 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 28 | t2_board_check | `convex_distance_mm` | 97 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 29 | t2_board_check | `convex_distance_mm.f` | 104 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 30 | t2_board_check | `footprint` | 25 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 31 | t2_board_check | `gap_stats_mm` | 82 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 32 | t2_board_check | `least_bracket_distance_mm` | 170 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 33 | t2_board_check | `rect_footprint` | 122 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 34 | t2_board_check | `top_margin_mm` | 69 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 35 | t2_early_notes | `merge` | 18 | 1589 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 36 | t2_episode_loop | `make_ports` | 434 | 1569 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 37 | t2_episode_loop | `make_ports.board_pose` | 464 | 1569 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 38 | t2_episode_loop | `make_ports.particle_positions` | 468 | 1569 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 39 | t2_episode_loop | `make_ports.read_joints` | 450 | 1569 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 40 | t2_episode_loop | `make_ports.read_q16` | 457 | 1569 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 41 | t2_episode_loop | `make_ports.tool_by_side` | 461 | 1569 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 42 | t2_episode_loop | `plan_phases` | 487 | 1584 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1225행 |
| 43 | t2_episode_loop | `plan_rows` | 516 | 1584 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1225행 |
| 44 | t2_episode_loop | `run_episode_loop` | 396 | 1584 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 45 | t2_episode_loop | `step_targets` | 476 | 1627 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 46 | t2_episode_loop | `v1_plan` | 545 | 1584 | main 직접 호출 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1225행 |
| 47 | t2_episode_loop | `v1_rows` | 533 | 1584 | main 직접 호출 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1225행 |
| 48 | t2_finish | `_blade_points_kitchen` | 306 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 49 | t2_finish | `_board_geometry` | 367 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 50 | t2_finish | `_board_geometry_field` | 424 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 51 | t2_finish | `_bracket_clearance` | 344 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 52 | t2_finish | `_camera_stats` | 198 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 53 | t2_finish | `_column` | 119 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 54 | t2_finish | `_cut_frame` | 193 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 55 | t2_finish | `_cut_plane_fields` | 277 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 56 | t2_finish | `_gripper_mats` | 135 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 57 | t2_finish | `_json_default` | 467 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 58 | t2_finish | `_knife_drift` | 186 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 59 | t2_finish | `_knife_pose_rows` | 96 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 60 | t2_finish | `_live_six_c` | 415 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 61 | t2_finish | `_loop_extra_facts` | 163 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 62 | t2_finish | `_not_given` | 89 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 63 | t2_finish | `_not_given.fail` | 91 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 64 | t2_finish | `_path_footprint` | 324 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 65 | t2_finish | `_path_xy` | 319 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 66 | t2_finish | `_plan_pose` | 312 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 67 | t2_finish | `_port_rows` | 109 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 68 | t2_finish | `_q16_steps` | 152 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 69 | t2_finish | `_recorded_footprint` | 398 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 70 | t2_finish | `_six_c_window` | 300 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 71 | t2_finish | `_tofu_footprint_xy` | 334 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 72 | t2_finish | `_window_steps` | 269 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 73 | t2_finish | `board_plane_mpm_mm` | 456 | 1660 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 74 | t2_finish | `board_top_rig_m` | 462 | 1660 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 75 | t2_finish | `bracket_boxes_of` | 429 | 1663 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 76 | t2_finish | `bracket_boxes_of.corners` | 431 | 1663 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 77 | t2_finish | `camera_limits` | 448 | 1661 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 78 | t2_finish | `compute_readings` | 204 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 79 | t2_finish | `finish` | 477 | 1658 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 80 | t2_kitchen | `_read_pinned` | 39 | 1561 | 루프 포트 인자 | 예 | 로그 5행 (표지 `t2-phase: omnigibson imported and the cutting rule configured`, 5f03c6d 초안 683행) · 호출 5f03c6d 초안 685행 |
| 81 | t2_kitchen | `board_record` | 58 | 1561 | 루프 포트 인자 | 예 | 로그 5행 (표지 `t2-phase: omnigibson imported and the cutting rule configured`, 5f03c6d 초안 683행) · 호출 5f03c6d 초안 685행 |
| 82 | t2_kitchen | `check_robot_bases` | 137 | 1662 | 호출 체인 | 예 | 로그 579행 (표지 `t2-phase: cameras created`, 5f03c6d 초안 688행) · 호출 5f03c6d 초안 712행 |
| 83 | t2_kitchen | `kitchen_plan` | 67 | 1561 | main 직접 호출 | 예 | 로그 5행 (표지 `t2-phase: omnigibson imported and the cutting rule configured`, 5f03c6d 초안 683행) · 호출 5f03c6d 초안 685행 |
| 84 | t2_kitchen | `scene_init_order` | 47 | 1561 | 루프 포트 인자 | 예 | 로그 5행 (표지 `t2-phase: omnigibson imported and the cutting rule configured`, 5f03c6d 초안 683행) · 호출 5f03c6d 초안 685행 |
| 85 | t2_kitchen | `scene_root_pose` | 52 | 1561 | 루프 포트 인자 | 예 | 로그 5행 (표지 `t2-phase: omnigibson imported and the cutting rule configured`, 5f03c6d 초안 683행) · 호출 5f03c6d 초안 685행 |
| 86 | t2_knife_path | `_edge` | 81 | 1584 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1225행 |
| 87 | t2_knife_path | `_hold` | 179 | 1584 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1225행 |
| 88 | t2_knife_path | `_knife_world` | 302 | 1571 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 89 | t2_knife_path | `_vertical` | 99 | 1584 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1225행 |
| 90 | t2_knife_path | `commanded_begin_step` | 246 | 1584 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 91 | t2_knife_path | `cut_leg` | 112 | 1584 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1225행 |
| 92 | t2_knife_path | `cut_span_m` | 107 | 1584 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1225행 |
| 93 | t2_knife_path | `cut_ticks` | 64 | 1584 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1225행 |
| 94 | t2_knife_path | `knife_link_poses` | 308 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 95 | t2_knife_path | `phase_steps` | 184 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 96 | t2_knife_path | `plan_rows_for_speed` | 340 | 1584 | main 직접 호출 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1225행 |
| 97 | t2_knife_path | `r3b_cut_window` | 267 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 98 | t2_layout | `_sha256` | 47 | 1561 | 루프 포트 인자 | 예 | 로그 637행 (표지 없음: 트레이스백 줄 1521 앞의 직선 코드는 모두 실행됨) · 5f03c6d 초안 633행 호출 |
| 99 | t2_layout | `load_pinned_layout` | 51 | 1561 | main 직접 호출 | 예 | 로그 637행 (표지 없음: 트레이스백 줄 1521 앞의 직선 코드는 모두 실행됨) · 5f03c6d 초안 633행 호출 |
| 100 | t2_layout | `load_plan_rows` | 166 | 1584 | main 직접 호출 | 예 | 로그 4행 (표지 `t2-phase: start guard passed (pinned inputs read, solver provenance checked)`, 5f03c6d 초안 649행) · 호출 5f03c6d 초안 668행 |
| 101 | t2_mem | `mark` | 29 | 1582 | main 직접 호출 | 예 | 로그 581행 (표지 `t2-mem: robots placed`, 5f03c6d 초안 714행) · 호출 5f03c6d 초안 714행 |
| 102 | t2_mem | `rss_mb` | 16 | 1582 | 호출 체인 | 예 | 로그 581행 (표지 `t2-mem: robots placed`, 5f03c6d 초안 714행) · 호출 5f03c6d 초안 714행 |
| 103 | t2_mpm_tofu | `build_coupling` | 103 | 1564 | 호출 체인 | 예 | 로그 629행 (표지 `t2-mem: start settle done`, 5f03c6d 초안 1423행) · 호출 5f03c6d 초안 1431행 |
| 104 | t2_mpm_tofu | `build_run_solver` | 216 | 1564 | main 직접 호출 | 예 | 로그 629행 (표지 `t2-mem: start settle done`, 5f03c6d 초안 1423행) · 호출 5f03c6d 초안 1431행 |
| 105 | t2_mpm_tofu | `make_solver` | 76 | 1564 | 호출 체인 | 예 | 로그 629행 (표지 `t2-mem: start settle done`, 5f03c6d 초안 1423행) · 호출 5f03c6d 초안 1431행 |
| 106 | t2_mpm_tofu | `require_knife_path` | 198 | 1564 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 107 | t2_physics_step | `make_physics_step` | 56 | 1569 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 108 | t2_physics_step | `make_physics_step.physics_step` | 75 | 1569 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 109 | t2_physics_step | `plate_pose_of` | 39 | 1569 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 110 | t2_record | `_after_gate` | 522 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 111 | t2_record | `_arm_longest_run` | 535 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 112 | t2_record | `_blow_block` | 460 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 113 | t2_record | `_board_geometry_record` | 558 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 114 | t2_record | `_board_motion` | 581 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 115 | t2_record | `_check_steps` | 79 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 116 | t2_record | `_edge_sag` | 673 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 117 | t2_record | `_finite_scalar` | 577 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 118 | t2_record | `_flag_any` | 424 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 119 | t2_record | `_flag_count` | 434 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 120 | t2_record | `_given` | 377 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 121 | t2_record | `_nan_reduce` | 384 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 122 | t2_record | `_nanmax` | 399 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 123 | t2_record | `_nanmean` | 391 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 124 | t2_record | `_nanmean_by_axis` | 403 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 125 | t2_record | `_nanmin` | 395 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 126 | t2_record | `_part_name` | 614 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 127 | t2_record | `_press_depth_step_mm` | 665 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 128 | t2_record | `_probe_time_keys` | 600 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 129 | t2_record | `_solver_block` | 442 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 130 | t2_record | `_steps` | 51 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 131 | t2_record | `_tick_of_step` | 413 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 132 | t2_record | `_tick_stats_array` | 418 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 133 | t2_record | `_torque_at_cap` | 499 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 134 | t2_record | `_two_arm_gap` | 476 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 135 | t2_record | `_visual_penetration` | 621 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 136 | t2_record | `build_episode_record` | 701 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 137 | t2_record | `rig_board_vs_kitchen_um` | 694 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 138 | t2_record | `tangential_to_world` | 219 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 139 | t2_record | `tick_stats` | 61 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 140 | t2_record | `whole_episode_max` | 116 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 141 | t2_record | `window_max_force` | 98 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 142 | t2_record | `window_median_force` | 87 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 143 | t2_run_assemble | `assemble_run_state` | 133 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 144 | t2_run_assemble | `board_array` | 128 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 145 | t2_run_assemble | `plate_arrays` | 71 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 146 | t2_run_assemble | `probe_arrays` | 107 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 147 | t2_run_assemble | `run_windows` | 83 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 148 | t2_run_assemble | `step_arrays` | 30 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 149 | t2_run_facts | `_array` | 68 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 150 | t2_run_facts | `_check_background` | 102 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 151 | t2_run_facts | `_check_camera` | 92 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 152 | t2_run_facts | `_exact_keys` | 85 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 153 | t2_run_facts | `_flags` | 77 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 154 | t2_run_facts | `_unmeasured_camera` | 114 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 155 | t2_run_facts | `facts_from_readings` | 121 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 156 | t2_run_facts | `knife_drift_per_tick` | 213 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 157 | t2_run_readings | `_record_pose` | 440 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 158 | t2_run_readings | `apply_then_model` | 170 | 1568 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 159 | t2_run_readings | `apply_then_model.apply` | 177 | 1568 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 160 | t2_run_readings | `arm_contacts_of` | 313 | 1559 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 161 | t2_run_readings | `arm_scene_contact_at_step` | 617 | 1559 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 162 | t2_run_readings | `arm_scene_contacts_of` | 544 | 1559 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 163 | t2_run_readings | `background_collider_of` | 636 | 1662 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 164 | t2_run_readings | `background_guard` | 649 | 1662 | 호출 체인 | 예 | 로그 579행 (표지 `t2-phase: cameras created`, 5f03c6d 초안 688행) · 호출 5f03c6d 초안 712행 |
| 165 | t2_run_readings | `background_names_of` | 608 | 1561 | main 직접 호출 | 예 | 로그 629행 (트레이스백 줄 1521: 첫 줄에서 실패한 호출, 들어가기만 함) · 호출 5f03c6d 초안 1521행 |
| 166 | t2_run_readings | `blade_angle_at_step` | 464 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 167 | t2_run_readings | `blade_angle_deg` | 455 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 168 | t2_run_readings | `board_physx_top_mm` | 662 | 1662 | main 직접 호출 | 예 | 로그 629행 (표지 `t2-mem: start settle done`, 5f03c6d 초안 1423행) · 호출 5f03c6d 초안 1430행 |
| 169 | t2_run_readings | `camera_bad_flags` | 342 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 170 | t2_run_readings | `camera_counts` | 369 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 171 | t2_run_readings | `camera_frames_of` | 337 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 172 | t2_run_readings | `check_kinematic_robot` | 96 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 173 | t2_run_readings | `collision_prims_under` | 624 | 1662 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 174 | t2_run_readings | `cut_plane_at_block` | 407 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 175 | t2_run_readings | `cut_plane_at_step` | 449 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 176 | t2_run_readings | `cut_plane_plan_at_start` | 470 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 177 | t2_run_readings | `first_tick_note` | 707 | 1564 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 178 | t2_run_readings | `first_tick_note.port` | 721 | 1564 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 179 | t2_run_readings | `g1_record` | 251 | 1602 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 180 | t2_run_readings | `gripper_mats_fk` | 386 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 181 | t2_run_readings | `guard` | 103 | 1662 | 호출 체인 | 예 | 로그 579행 (표지 `t2-phase: cameras created`, 5f03c6d 초안 688행) · 호출 5f03c6d 초안 712행 |
| 182 | t2_run_readings | `knife_background_contacts_of` | 579 | 1559 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 183 | t2_run_readings | `knife_mats_from_records` | 290 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 184 | t2_run_readings | `make_step_readings` | 671 | 1559 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 185 | t2_run_readings | `make_step_readings.readings` | 693 | 1559 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 186 | t2_run_readings | `mat` | 282 | 1559 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 187 | t2_run_readings | `piece_facts` | 495 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 188 | t2_run_readings | `read_guarded` | 268 | 1602 | main 직접 호출 | 예 | 로그 579행 (표지 `t2-phase: cameras created`, 5f03c6d 초안 688행) · 호출 5f03c6d 초안 712행 |
| 189 | t2_run_readings | `rig_pose_to_kitchen` | 730 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 190 | t2_run_readings | `run_setup_values` | 224 | 1639 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 191 | t2_run_readings | `step_times_of` | 402 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 192 | t2_run_readings | `torque_cap_cells` | 184 | 1617 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 193 | t2_run_readings | `wall_region_hits_of` | 655 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 194 | t2_run_state | `_as_pair` | 400 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 195 | t2_run_state | `_check_array` | 290 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 196 | t2_run_state | `_check_consistency` | 410 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 197 | t2_run_state | `_check_known` | 386 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 198 | t2_run_state | `_check_scalar` | 306 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 199 | t2_run_state | `_check_steps_pair` | 278 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 200 | t2_run_state | `_check_ticks_pair` | 284 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 201 | t2_run_state | `_is_finite_number` | 382 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 202 | t2_run_state | `_is_int` | 261 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 203 | t2_run_state | `_is_nan_scalar` | 265 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 204 | t2_run_state | `_is_window` | 269 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 205 | t2_run_state | `n_ticks` | 273 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 206 | t2_run_state | `new` | 464 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 207 | t2_run_state | `validate` | 322 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 208 | t2_runtime | `_pose_error_record` | 328 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 209 | t2_runtime | `assemble_facts` | 363 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 210 | t2_runtime | `check_blown_recorded` | 345 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 211 | t2_runtime | `kitchen_boxes` | 119 | 1561 | 루프 포트 인자 | 예 | 로그 5행 (표지 `t2-phase: omnigibson imported and the cutting rule configured`, 5f03c6d 초안 683행) · 호출 5f03c6d 초안 685행 |
| 212 | t2_runtime | `kitchen_boxes.add` | 136 | 1561 | 루프 포트 인자 | 예 | 로그 5행 (표지 `t2-phase: omnigibson imported and the cutting rule configured`, 5f03c6d 초안 683행) · 호출 5f03c6d 초안 685행 |
| 213 | t2_runtime | `layout_get` | 61 | 1561 | 루프 포트 인자 | 예 | 로그 5행 (표지 `t2-phase: omnigibson imported and the cutting rule configured`, 5f03c6d 초안 683행) · 호출 5f03c6d 초안 685행 |
| 214 | t2_runtime | `load_cart` | 80 | 1561 | 루프 포트 인자 | 예 | 로그 5행 (표지 `t2-phase: omnigibson imported and the cutting rule configured`, 5f03c6d 초안 683행) · 호출 5f03c6d 초안 685행 |
| 215 | t2_runtime | `margins` | 301 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 216 | t2_runtime | `solver_frame` | 268 | 1564 | 호출 체인 | 예 | 로그 629행 (표지 `t2-mem: start settle done`, 5f03c6d 초안 1423행) · 호출 5f03c6d 초안 1431행 |
| 217 | t2_scene_apply | `apply_json_calls` | 44 | 1561 | 루프 포트 인자 | 예 | 로그 5행 (표지 `t2-phase: omnigibson imported and the cutting rule configured`, 5f03c6d 초안 683행) · 호출 5f03c6d 초안 685행 |
| 218 | t2_scene_apply | `board_object` | 150 | 1570 | main 직접 호출 | 예 | 로그 581행 (표지 `t2-mem: robots placed`, 5f03c6d 초안 714행) · 호출 5f03c6d 초안 747행 |
| 219 | t2_scene_apply | `check_kept_poses` | 210 | 1687 | main 직접 호출 | 예 | 로그 581행 (표지 `t2-mem: robots placed`, 5f03c6d 초안 714행) · 호출 5f03c6d 초안 745행 |
| 220 | t2_scene_apply | `edited_scene` | 29 | 1561 | main 직접 호출 | 예 | 로그 5행 (표지 `t2-phase: omnigibson imported and the cutting rule configured`, 5f03c6d 초안 683행) · 호출 5f03c6d 초안 685행 |
| 221 | t2_scene_apply | `fixed_bodies` | 170 | 1687 | main 직접 호출 | 예 | 로그 581행 (표지 `t2-mem: robots placed`, 5f03c6d 초안 714행) · 호출 5f03c6d 초안 744행 |
| 222 | t2_scene_apply | `place_robots` | 110 | 1662 | main 직접 호출 | 예 | 로그 579행 (표지 `t2-phase: cameras created`, 5f03c6d 초안 688행) · 호출 5f03c6d 초안 712행 |
| 223 | t2_scene_apply | `pose_error` | 199 | 1687 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 224 | t2_scene_apply | `scene_names_guard` | 86 | 1662 | 호출 체인 | 예 | 로그 579행 (표지 `t2-phase: cameras created`, 5f03c6d 초안 688행) · 호출 5f03c6d 초안 712행 |
| 225 | t2_scene_calls | `_scene_object` | 108 | 1561 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 226 | t2_scene_calls | `level_board_pose` | 59 | 1561 | 루프 포트 인자 | 예 | 로그 5행 (표지 `t2-phase: omnigibson imported and the cutting rule configured`, 5f03c6d 초안 683행) · 호출 5f03c6d 초안 685행 |
| 227 | t2_scene_calls | `load_board_shape` | 38 | 1561 | main 직접 호출 | 예 | 로그 5행 (표지 `t2-phase: omnigibson imported and the cutting rule configured`, 5f03c6d 초안 683행) · 호출 5f03c6d 초안 685행 |
| 228 | t2_scene_calls | `scene_calls` | 121 | 1561 | 루프 포트 인자 | 예 | 로그 5행 (표지 `t2-phase: omnigibson imported and the cutting rule configured`, 5f03c6d 초안 683행) · 호출 5f03c6d 초안 685행 |
| 229 | t2_slice | `plan_corner_thickness_mm` | 26 | 1661 | main 직접 호출 | 예 | 로그 629행 (표지 `t2-mem: start settle done`, 5f03c6d 초안 1423행) · 호출 5f03c6d 초안 1478행 |
| 230 | t2_start_guard | `_md5` | 30 | 1688 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 231 | t2_start_guard | `omnigibson_record` | 102 | 1688 | 호출 체인 | 예 | 로그 579행 (표지 `t2-phase: cameras created`, 5f03c6d 초안 688행) · 호출 5f03c6d 초안 698행 |
| 232 | t2_start_guard | `provenance` | 34 | 1688 | main 직접 호출 | 예 | 로그 637행 (표지 없음: 트레이스백 줄 1521 앞의 직선 코드는 모두 실행됨) · 5f03c6d 초안 628행 호출 |
| 233 | t2_start_guard | `run_record` | 146 | 1688 | main 직접 호출 | 예 | 로그 579행 (표지 `t2-phase: cameras created`, 5f03c6d 초안 688행) · 호출 5f03c6d 초안 698행 |
| 234 | t2_step_loop | `assert_board_plane` | 89 | 1564 | 호출 체인 | 예 | 로그 629행 (표지 `t2-mem: start settle done`, 5f03c6d 초안 1423행) · 호출 5f03c6d 초안 1431행 |
| 235 | t2_step_loop | `board_plane_error_m` | 72 | 1564 | 호출 체인 | 예 | 로그 629행 (표지 `t2-mem: start settle done`, 5f03c6d 초안 1423행) · 호출 5f03c6d 초안 1431행 |
| 236 | t2_two_arm_gap | `measured_gap_of` | 74 | 1627 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 237 | t2_two_arm_gap | `pair_parts_of` | 43 | 1627 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 238 | t2_two_arm_gap | `planned_gap_mm` | 68 | 1627 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 239 | t2_two_arm_gap | `planned_steps16` | 58 | 1627 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 240 | t2_two_arm_gap | `run_gap` | 88 | 1627 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 241 | t2_two_arm_gap | `shell_penetration` | 110 | 1636 | main 직접 호출 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 242 | t2_two_arm_gap | `two_arm_gap_steps` | 27 | 1627 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 243 | t2_visual_probe | `_add` | 151 | 1571 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 244 | t2_visual_probe | `_all_nan` | 114 | 1571 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 245 | t2_visual_probe | `_build_lists` | 155 | 1571 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 246 | t2_visual_probe | `_finish` | 96 | 1571 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 247 | t2_visual_probe | `_motion` | 178 | 1571 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 248 | t2_visual_probe | `_new_cache` | 375 | 1571 | 루프 포트 인자 | 예 | 로그 629행 (표지 `t2-mem: start settle done`, 5f03c6d 초안 1423행) · 호출 5f03c6d 초안 1437행 |
| 249 | t2_visual_probe | `_out` | 380 | 1571 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 250 | t2_visual_probe | `_poses_finite` | 109 | 1571 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 251 | t2_visual_probe | `make_probe_step` | 291 | 1571 | main 직접 호출 | 예 | 로그 629행 (표지 `t2-mem: start settle done`, 5f03c6d 초안 1423행) · 호출 5f03c6d 초안 1437행 |
| 252 | t2_visual_probe | `make_probe_step.probe_step` | 336 | 1571 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 253 | t2_visual_probe | `probe_step_pruned` | 193 | 1571 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 254 | t2_visual_probe | `solver_pose` | 253 | 1571 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 255 | t2_visual_probe | `value_planes` | 65 | 1571 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 256 | time_base | `contact_dt` | 42 | 1559 | 루프 포트 인자 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 257 | tofu_checks | `torque_at_cap_runs` | 268 | 1617 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 258 | tofu_poses | `vertical_leg` | 272 | 1584 | 루프 포트 인자 | 예 | 로그 625행 (표지 `t2-mem: read_surfaces after tris=`, 5f03c6d 초안 1165행) · 호출 5f03c6d 초안 1225행 |
| 259 | tofu_record | `_first_line` | 224 | 1627 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 260 | tofu_record | `camera_frame_stats` | 796 | 1658 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 261 | tofu_record | `pair_gap_by_step` | 230 | 1627 | 호출 체인 | 아니오 | 증거 없음, 실행 안 됨으로 셈 |
| 262 | wrist_mount | `world_pose` | 153 | 1569 | 루프 포트 인자 | 예 | 로그 629행 (표지 `t2-mem: start settle done`, 5f03c6d 초안 1423행) · 호출 5f03c6d 초안 1467행 |

## B. 지금 초안이 충돌 문장 앞에 새로 넣은 코드에서만 도달 — 슬롯 2 #1에 없던 코드

합계 8: 실행됨 0, 실행 안 됨 8.

| # | 모듈 | 함수·클로저 | 정의 줄 | 처음 도달 (지금 초안) | 슬롯 2 #1에서 실행됨 | 증거 또는 이유 |
|---|---|---|---|---|---|---|
| 1 | t2_asset_guard | `knife_usd_sha256` | 96 | 1517 | 아니오 | 슬롯 2 #1에 없던 코드(충돌 앞에 새로 넣음) · 증거 없음, 실행 안 됨으로 셈 |
| 2 | t2_early_notes | `merge` | 18 | 746 | 아니오 | 슬롯 2 #1에 없던 코드(충돌 앞에 새로 넣음) · 증거 없음, 실행 안 됨으로 셈 |
| 3 | t2_knife_start | `fk_residual_mm` | 61 | 1475 | 아니오 | 슬롯 2 #1에 없던 코드(충돌 앞에 새로 넣음) · 증거 없음, 실행 안 됨으로 셈 |
| 4 | t2_knife_start | `joint_error_deg` | 51 | 1474 | 아니오 | 슬롯 2 #1에 없던 코드(충돌 앞에 새로 넣음) · 증거 없음, 실행 안 됨으로 셈 |
| 5 | t2_knife_start | `read_at_start` | 23 | 1125 | 아니오 | 슬롯 2 #1에 없던 코드(충돌 앞에 새로 넣음) · 증거 없음, 실행 안 됨으로 셈 |
| 6 | t2_knife_start | `value_of` | 44 | 1474 | 아니오 | 슬롯 2 #1에 없던 코드(충돌 앞에 새로 넣음) · 증거 없음, 실행 안 됨으로 셈 |
| 7 | t2_mpm_tofu | `run_knife_record` | 169 | 1521 | 아니오 | 슬롯 2 #1에 없던 코드(충돌 앞에 새로 넣음) · 증거 없음, 실행 안 됨으로 셈 |
| 8 | t2_run_readings | `g1_record` | 251 | 1456 | 아니오 | 슬롯 2 #1에 없던 코드(충돌 앞에 새로 넣음) · 증거 없음, 실행 안 됨으로 셈 |
