# T2 episode: the 113 blocks of the T1 copy, one verdict each

Copy: `scripts/elrobot/twoarm/episode_tofu.py`, sha256 `82e5040030a239cbb7d9109d8348b3a425955c5ed2463a67ab9c6bff76d7c49b` (the T1 copy this table is written against).

Verdicts: **C** copy as it is; **B** copy changed; **M** a module call; **I** imported from T1 unchanged; **D** dropped.

Rules the checker (`check_t2_copy.py`) applies: an M must name real symbols (`symbols: module.symbol, ...` at the start of its basis, each
defined at the top level of its module), its body must reference one of them, and it must have at most 15 code lines. An M that fails
counts as B. The C and B blocks together must be at most 60. The lines outside the blocks must be T1's.

Counts: C 18, B 31, M 13, I 1, D 62, L 0. Copy blocks (C + B) = **49**.

Memory markers (`t2-mem: <name> rss_mb=<MB>`, module t2_mem.py; they print the process's VmRSS and change no value): inside the rows named
"O robots placement" (robots placed), "knife contact log" (after scene refresh; after knife contacts), "knife park point" (after left kp,
gear, IK; after park check), "press camera point" (after park physics), "press camera search" (after front camera search), "left camera
pose" (after plan read), "wrist mount right" (after wrist mounts), "press plan and targets" (after left gear start), "camera guard" (read_surfaces,
check_variant, guard json, shutdown), and "first look print" (before shutdown, normal end). The import sits in "tofu look". No row's verdict changes;
the test test_elrobot_t2_mem_markers.py fixes the names and the order.

Cap status: C + B = 59 ≤ 60 (the scene's loop is row 114, a module call now; EPISODE_T2_SCENE_APPLY.md 8). Block 91 (B, missing from the copy) is the one open check; it needs the runner's facts mapped in the copy (facts for t2_run_assemble.assemble_run_state) before it can be an M call. Any further B above the cap stops the work and sends this table back.

`예정` marks a symbol that does not exist yet (coder 1's `t2_record.build_episode_record(run_state)`, the RunState form): those blocks
count as copy B until it lands, then they become M with that symbol. Blocks 56, 70, 71, 76, 77, 82, 83, 87, 91, 111, 112 wait for it.
Block 53 (the press plan's rows) is M: `t2_layout.load_plan_rows` (written, with tests).

| No. | lines | block | verdict | basis |
|---:|---|---|:-:|---|
| 1 | 383-390 | wrist constants | B | wrist pins: the sq34 mount file and its sha (T2 layout) |
| 2 | 391-395 | camera guard imports | C | camera guard imports, unchanged |
| 3 | 396-412 | camera guard env | B | camera guard environment, plus the V1 cut speed (V_CUT_M_S) read and refused before the simulator boots |
| 4 | 420-431 | tofu spec imports | M | symbols: t2_layout.load_t2_layout; the tofu spec of the T2 layout, and the four T1 imports of this span the copy uses (knife_blade 423, elrobot_kin 425, plan_gap 427, tofu_plan 435, press_gates 436 of row 5) |
| 5 | 432-441 | press imports | I | press_poses and press_checks imported from T1, unchanged |
| 6 | 472-478 | tofu box names | D | PhysX tofu box names: the food is MPM particles (design D6) |
| 7 | 489-492 | FF_ROUTE | C | FF route, unchanged |
| 8 | 503-505 | knife blade samples | M | symbols: knife_blade.load_blade_samples; the blade samples of the knife (T1 loader, unchanged) |
| 9 | 512-514 | dart tau | C | dart tau constants, unchanged |
| 10 | 515-519 | layout pin | M | symbols: t2_layout.load_pinned_layout; the pinned layout |
| 11 | 530-534 | press phases | B | phase list: the T2 names of plan_both (R1side, R2a, ..., L5) |
| 12 | 535-542 | left kp switch env | C | left kp switch environment, unchanged |
| 13 | 543-547 | R3b path | D | dropped: the R3b path switch (R3B_PATH) has no T2 counterpart; cut_leg is always vertical (t2_knife_path) |
| 14 | 548-550 | montage | C | montage phases, unchanged |
| 15 | 559-568 | seed refusals | D | seed refusal: T2 draws come from the plan's corners, not seeds |
| 16 | 654-662 | batch reading | M | symbols: t2_layout.load_t2_layout; the batch reading: the T2 layout |
| 17 | 663-675 | tofu look | B | solver imports after Kit: the solver modules (t2_mpm_tofu, and through it mpm and press_plate; the coupling modules) are imported here, after make_env has returned, and t2_start_guard.confirm_after_kit checks each loaded file against the pre-Kit record; then the run's provenance is written at once (write_provenance_record: provenance_<NAME>.json in the output folder for a guard-only run, run_notes.json's provenance part otherwise), so a run that stops later still records what it loaded; then the food look: FoodPoints for the MPM food, not the box asset |
| 18 | 676-681 | layout pin check | M | symbols: t2_layout.load_pinned_layout; the layout pin check, now above the OmniGibson import (a Kit-free pin, read before the boot) |
| 19 | 682-691 | wrist mount pin | B | wrist mount pin: the T2 wrist mounts, wrist_mounts.json (sha256 0819a558…; its status field is the T1 plan's and is not read; its T_G_cam is extra_candidates_sq34_nv.json's real_sq34_nv_lens10mm, tested to 1e-12); then the asset guard (the kept objects, the ElRobot pins and the data root, set before the OmniGibson import) and the dry-run stop (T2_DRY_RUN=1 prints 'dry run ok' and returns before the import); all above the import |
| 20 | 692-695 | episode draws | B | episode draws: from the plan's corner and its row |
| 21 | 697-702 | layout pose | D | dropped: dead code. layout_pose was defined and never called (a grep of the draft and the repo: no call; the scope check finds no use). Was: the layout's right poses through t2_layout.load_t2_layout |
| 22 | 704-719 | slice pose | D | dropped: dead code. slice_poses was assigned and never read (a grep of the draft: the only mention is its assignment; the T1 header comments remain). Was: the slice poses of the T2 layout |
| 23 | 763-773 | tofu box | D | PhysX tofu box: MPM food |
| 24 | 774-777 | tofu box object | D | PhysX tofu box object: MPM food |
| 25 | 778-782 | knife declaration | B | knife body kept (the coupling reads its pose); the knife_wrist asset pinned |
| 26 | 790-792 | tofu box pose | D | PhysX tofu box pose |
| 27 | 793-795 | tofu box mass | D | PhysX tofu box mass |
| 28 | 797-807 | knife edge check | D | dropped: the T1 blade-edge check reads the edge from the PhysX cut rule (episode_tofu.py 796 refresh, 800 edge_fields). OmniGibson's refresh reads a blade only for a cuttable candidate (transition_rules.py 122-149 in the pinned clone); T1's PhysX cucumber is that candidate, T2's food is MPM particles, so the edge stayed {None, None} and every run was refused. The edge is compared on CPU instead: test_elrobot_t2_knife_axis.py (knife_asset.CUTTING_SPEC edge_axis = the solver knife's x in the link frame). Was: knife edge check, unchanged |
| 29 | 808-840 | knife contact log | B | knife contacts: the board and the arms, not the tofu box |
| 30 | 870-881 | left kp switch | C | left kp switch, unchanged |
| 31 | 920-922 | left gear set | C | left gear set, unchanged |
| 32 | 961-963 | sim IK break | C | sim IK break, unchanged |
| 33 | 985-987 | left gear setup | C | left gear setup, unchanged |
| 146 | 991-991 | knife park point | B | knife park point: the park point is the rig frame's (3, 3, 3) in the kitchen, (2.7711, 2.7484, 3.0710). Before the first park, the knife is refused under 0.2 m from every collision body of the scene (scene.objects that are not visual-only, the knife excluded by name, the robots included; the background is visual-only, enforced by place_robots' start guard). The G1 items park_clearance_m and park_checked_objects record it, and background_collision_prims (the background's collision prims: 0 is what the exclusion assumes; nonzero means it may be wrong, and nothing refuses on it); the rig is made here, once |
| 147 | 640-640 | start provenance | B | start provenance: the assert of the T1 copy (the simfoundry package is the run's worktree), then t2_start_guard.provenance (each solver file's path, found by find_spec without an import, with its md5) and check (under the worktree, the pinned md5: SOLVER_PINS mpm, press_plate, two_tool_cosim, og_two_tool_cosim); refused before OmniGibson is imported; no solver module is imported before Kit (an import binds the pip warp, row 17); the record is run_record, written early (row 17) and again at the end (run_notes.json provenance, or provenance_<NAME>.json in the output folder for a guard-only run); the early notes module t2_early_notes (stdlib only) is imported here |
| 148 | 1188-1188 | O knife start | B | the knife's start facts, read when the knife joins the wrist (K_start): the Gripper_Base position (get_position_orientation) and the right arm's joints (t2_knife_start.read_at_start, record only; never raising). Two G1 items read them: knife_start_joint_error_deg and knife_start_fk_residual_mm (the start group) |
| 34 | 1008-1018 | press camera point | B | press camera point: the layout's press point and the board centre are rig constants, moved to the kitchen (the front camera's search and fit are kitchen) |
| 35 | 1032-1035 | tofu box frame | D | tofu box frame: the MPM food has no box corners |
| 36 | 1036-1038 | press camera frame | B | press camera frame: the layout's press point is rig (moved to the kitchen with rig.point); the simulator's tool point stays kitchen; the rig is no longer made here (row 146) |
| 145 | 1039-1068 | press camera search | B | press camera search: the front camera's distance and elevation search and its fit, at the board centre in the kitchen (board_centre_k, the rig constant moved by rig.point) |
| 37 | 1070-1073 | approach | D | comments only: the approach is planned in tofu_plan |
| 38 | 1076-1078 | dart noise L | D | comments only: dart noise L is in the plan |
| 39 | 1079-1080 | dart noise R | D | empty |
| 40 | 1094-1096 | L1 approach | D | comments only: L1 is gone with the grasp |
| 41 | 1098-1100 | L2 approach | D | comments only: L2 is gone with the grasp |
| 42 | 1102-1105 | dart stems R | D | comments only: the right dart stems are decided in the plan |
| 43 | 1107-1109 | left lift | D | comments only: the lift is planned |
| 44 | 1115-1117 | wrist aperture read | C | wrist aperture read, unchanged |
| 45 | 1139-1145 | left camera pose | B | left camera pose: the T2 mount; the tool check compares the simulator's tool point (kitchen) with the plan's left tool, moved to the kitchen with rig.point |
| 46 | 1147-1149 | wrist mount left | B | left wrist mount: the T2 mount |
| 47 | 1167-1169 | wrist mount right | B | right wrist mount: the T2 mount |
| 48 | 1174-1176 | left gear start | C | left gear start, unchanged |
| 49 | 1208-1211 | tofu box docstring | D | docstring of the box at its start pose |
| 50 | 1212-1218 | tofu box place | D | tofu box placement |
| 51 | 1220-1249 | press plan and targets | B | press plan and targets: the T2 plan rows (no module for the plan yet) |
| 52 | 1250-1295 | camera guard | B | camera guard: the T2 mounts and surfaces; the arms' and knife's kinematic poses (rig, BASE_WORLD_M) are moved to the kitchen before the guard, which reads the kitchen's surfaces. A normal run checks only top, at this run's cut speed (the speed rows of plan_rows_for_speed), and refuses on that alone. A CAMERA_GUARD_ONLY run writes provenance_<NAME>.json (run_record) beside the guard JSON; it checks top at both allowed speeds and bound (for information), each named by its speed (top@0.075, top@0.030, bound), writes camera_guard_<NAME>.json with v_cut_m_s, and shuts the simulator down before it returns; the kept-prop record before the guard is merged into run_notes.json at once (t2_early_notes.merge, not in a guard-only run) |
| 53 | 1296-1374 | press plan and targets, the press | M | symbols: t2_layout.load_plan_rows; the press plan's rows of one corner and variant, from plan_both |
| 54 | 1379-1381 | plan gap check | D | comments only: the gap check is in the plan |
| 55 | 1382-1385 | output folder | C | output folder, unchanged |
| 56 | 1388-1390 | press steps init | D | dropped: its record code is built by t2_record.build_episode_record from the RunState (written, coder 1); the copy has no block here |
| 57 | 1404-1407 | right kp target | C | unchanged: copied verbatim; the span widened to the whole statement (the statement rule does not apply to C) |
| 58 | 1409-1412 | left kp target | C | unchanged: copied verbatim; the span widened to the whole statement (the statement rule does not apply to C) |
| 59 | 1450-1455 | arm kp torque | C | arm kp torque, unchanged |
| 60 | 1469-1471 | knife step counted | D | dropped: T1's per-step record of the knife's pre-step event; T2's step record is the coupling's step result (TwoToolStep, t2_physics_step) |
| 61 | 1473-1475 | knife blade step | D | dropped: T1's per-step blade samples (cur["blade_low"]); T2's blade low comes from the step records (blade_min_z_mm, computed from the knife geometry) |
| 62 | 1476-1486 | press step | D | dropped: T1's per-step press record (geom_steps, press_steps); T2's press observation reads the step results (t2_press_loop.tick_observation) |
| 63 | 1518-1521 | settle kp | C | unchanged: copied verbatim; the span widened to the whole statement (the statement rule does not apply to C) |
| 64 | 1524-1526 | settle break | C | settle break, unchanged |
| 65 | 1544-1551 | knife blade low | M | symbols: knife_blade.lowest_above_board_mm; the blade low point with the kitchen plan's board top (BOARD_TOP_P3_KITCHEN_M); the knife's pose is the kitchen's |
| 66 | 1586-1593 | tofu box contact | D | PhysX tofu box contacts: MPM; the function jaw_touch_cuc (its def, out, loop and the return at 1593) goes with it |
| 67 | 1594-1682 | press force | M | symbols: t2_press_loop.tick_observation; the press observation from the coupling's steps |
| 68 | 1684-1686 | tofu box rest | D | tofu box rest: none in T2 |
| 69 | 1689-1695 | box measured again | D | tofu box measured again |
| 70 | 1724-1729 | press keys | D | dropped: its record code is built by t2_record.build_episode_record from the RunState (written, coder 1); the copy has no block here |
| 71 | 1731-1737 | knife tick init | D | dropped: its record code is built by t2_record.build_episode_record from the RunState (written, coder 1); the copy has no block here |
| 72 | 1738-1756 | piece and board pose init | B | piece and board pose init: the board moved, the pieces are MPM particles |
| 73 | 1762-1764 | stop source init | C | stop source init, unchanged |
| 85 | 1886-1893 | joint limits | B | joint limits record: the per-arm failure (press_gates.joint_limit_record) through read_guarded, named as joint_limit; it is the run setup's joint_limit_failed (RunState), not a bare flag. Also the torque cap (8b): t2_run_readings.torque_cap_cells on the drive model's demand per step, against 2.94 N·m with T1's 12-step rule, into run_setup's torque_cap_steps, torque_cap_arm and torque_cap_joint. The torque is a model value (the drive demand from the command target, q, qdot, gravity and the knife feedforward), not a force the simulator measured (T1 did not read the drive output either: j2_sweep), so 8b is target-based model saturation. A raise, or demand rows that are not one per step, is named as torque_at_cap; the G1 items read after the tick loop (gpu_wall_s, gpu_wall_steps) are merged into run_notes.json here, at once |
| 86 | 1894-1941 | actual gap record | B | actual gap record: T2's two-arm gap per physics step (t2_two_arm_gap.run_gap: the run's joints and the plan's rows, one exact distance) |
| 87 | 1942-2017 | knife and board records | D | dropped: its record code is built by t2_record.build_episode_record from the RunState (written, coder 1); the copy has no block here |
| 88 | 2018-2058 | visual penetration record | B | visual penetration record, V1's shell part: the arms' stl shells from the first P2b tick (t2_two_arm_gap.shell_penetration); the particle part is V2's |
| 89 | 2059-2107 | bolster path record | B | bolster path record: the T2 knife and handle |
| 90 | 2108-2189 | cut face picture | B | cut face picture: the MPM particles |
| 91 | 2190-2252 | episode record | M | symbols: t2_finish.finish, t2_finish.FinishInputs, t2_finish.board_plane_mpm_mm, t2_finish.board_top_rig_m, t2_finish.camera_limits; the readings, the facts, the RunState and the two episode files in one call (coder 2's t2_finish; the record is coder 1's build_episode_record). Named gaps: the cut plane and the PhysX top are None, run_setup and run_slice_mm are not computed yet; the T1 savez and DIAG lines (2253–2255) are row 122 (dropped) |
| 122 | 2253-2255 | episode npz and diag npz | D | dropped: the episode npz (and the diag npz) are written by t2_finish, the call of row 91; the copy has no lines here |
| 123 | 2357-2362 | run note entries of the meta | D | dropped from the meta: grasp_check, stopped, cut_log, rule_last_decisions, pieces_in_scene_at_end, arm_collision_events; run_notes.json (row 113) keeps the first four and the loop's record errors; pieces, failure and arm events are not written (open) |
| 143 | 2265-2374 | meta dictionary (the literal) | D | dropped: the meta dictionary is no longer written; each of its entries is a row above, or its key is in the T2 record or run_notes.json; this row covers the whole statement (its blocks keep their rows) |
| 144 | 2375-2376 | meta line 2375-2376 | D | dropped: the meta's runner identity lines (no longer written) |
| 124 | 1020-1020 | right arm to the h30 pose (T1 teleport) | D | dropped: the T2 approach is the plan's rows (R2 passes 30 mm); no teleport to the T1 slice pose |
| 125 | 1151-1151 | right arm to the h0 camera pose (T1 teleport) | D | dropped: the T2 right camera is the wrist mount on the plan; no teleport to the T1 pose |
| 126 | 1688-1688 | O coupling | B | B since the kept-prop pose check and the start-settle marker (17 code lines; the M limit is 15). Was M: symbols: t2_mpm_tofu.build_run_solver, t2_kitchen.kitchen_plan, t2_visual_probe.part_planes_from_hulls, t2_visual_probe.make_probe_step; the particle probe (record only) is built here too, its parts from collider_hulls.npz; the run's solver, coupling and step coupler on the pinned plan; replaces the T1 place_cuc call (the board is placed by row 121); the kept-prop record after the start settle and the G1 start items (read after the cut plan) are merged into run_notes.json at once (t2_early_notes.merge) |
| 127 | 1730-1730 | run setup | B | the run's setup fields (RunState, SETUP_FIELDS): the solver record's fields, the pins, the seed, the material; V1's values: the cut speed V_CUT_M_S (0.075 or 0.030 m/s, refused otherwise; the plan's rows and the report's steps follow it), cut force basis coupler_wrench, press_off, empty controller, the judge's THRESHOLDS_T2 copy; the input record is the asset guard's record taken before the import (ASSET_GUARD) with the python version and the data path (value and realpath). The batch hash is left out (V1 has no batch; batch_sha256 is optional in RunState, coder 1's 4ba01ce) |
| 128 | 2294-2302 | effort over time entry | D | dropped: the T1 effort record (effort_model over the T1 record); the T2 record has no effort keys (open: the T2 torque record) |
| 92 | 2256-2262 | five ticks png | B | five ticks picture: the T2 montage (the first tick of S0, P1, P2a, R3, L5 in the plan; T1's PRESS is P2a), the pictures from the loop's captures |
| 93 | 2267-2270 | slice key | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: slice key: the T2 slice choices |
| 94 | 2272-2274 | force range label | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: force range label: the T2 range |
| 95 | 2288-2290 | torque record gains | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: torque record gains, unchanged |
| 96 | 2306-2309 | tofu box json | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: tofu box json: the MPM food's record |
| 97 | 2313-2316 | gear json | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: gear json, unchanged |
| 98 | 2319-2327 | wrist json left | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: merged: wrist json left pose; one B block (the outside line between the two entries is inside the span) |
| 100 | 2328-2334 | wrist json right | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: wrist json right: the T2 mount |
| 101 | 2340-2344 | dart and residual json | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: dart and residual json: the right residual entry (dart_stems) is dropped, the dart dict's entries stay; the meta is no longer written |
| 102 | 2346-2348 | phases json | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: dropped: the meta is no longer written; the phase names are the record's tick_names and phases_run |
| 103 | 2349-2356 | phase and left path json | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: dropped: the meta is no longer written; left_path and phase_deviations are not in the T2 record (open: left path) |
| 104 | 2363-2365 | success from the outcome | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: dropped: the meta is no longer written; the record's t2_success is the outcome's |
| 105 | 2370-2372 | cutting rule edge | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: dropped: the meta is no longer written; the cut rule's edge fields are not in the T2 record (open) |
| 106 | 2377-2383 | wrist mount record | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: wrist mount record: the T2 source |
| 107 | 2384-2386 | camera guard meta | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: camera guard meta, unchanged |
| 108 | 2389-2397 | arm gains json | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: arm gains json, unchanged |
| 109 | 2400-2404 | batch record | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: batch record: the T2 layout's sha |
| 110 | 2406-2435 | episode draws json | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: episode draws json: the T2 draws |
| 111 | 2436-2447 | R3b record | D | dropped: its record code is built by t2_record.build_episode_record from the RunState (written, coder 1); the copy has no block here |
| 112 | 2448-2567 | press record | D | dropped: its record code is built by t2_record.build_episode_record from the RunState (written, coder 1); the copy has no block here |
| 113 | 2568-2571 | first look print | B | first look print: run_notes.json (cut_log, rule_last_decisions, grasp_check, stopped, record_errors, and g1 with g1_errors: the G1 items, each read or None and named when it raised; a failed write is named, not a stop) provenance (run_record: the solver files, omnigibson and its deps HEAD, LD_LIBRARY_PATH and PYTHONPATH as seen, the md5 of gpu_run.sh in the tree, the wrist mount's path and sha256 with its status field not read; the solver files are checked before the boot in row 147), and the print from ticks_result; the G1 items are not read here any more: the start items are read and merged in O coupling (row 126), the items after the tick loop in joint limits (row 85), and the notes here use those values |
| 114 | 783-784 | O scene loop | M | symbols: t2_scene_apply.scene_objects; the cart and the pedestals of the plan are made (the board is the scene's own object); the loop adds them with the knife (EPISODE_T2_SCENE_APPLY.md, 8) |
| 115 | 726-734 | O environment | M | symbols: t2_scene_apply.make_env; the asset guard first, then the edited kitchen scene JSON and the two ElRobots; the cameras read and the reset without a physics step (get_obs=False), so the guards run before any step |
| 116 | 752-756 | O robots placement | M | symbols: t2_scene_apply.place_robots; the robots on the plan's bases, then the start guards (the scene's objects, the background, the bases) and the background's reading; before the clock check (T1 738-751), so no physics step runs before the guards |
| 120 | 759-762 | O stand-ins | D | the white scene's table, pedestals and board: the kitchen plan's boxes and the scene's own board replace them |
| 121 | 786-789 | O scene placement | M | symbols: t2_scene_apply.place_boxes, t2_scene_apply.board_object, t2_early_notes.merge; the cart and the pedestals on the plan's centres, after the first physics step; the board is looked up for the ports; the kept-prop record after the first physics step is merged into run_notes.json at once |
| 117 | 2275-2275 | O json stand-in key | D | dropped: the meta dictionary is no longer written; its keys are in the T2 record or run_notes.json, or are not kept (open where noted). Was: outside line: the json's stand_in key, from the dropped box record |
| 118 | 1766-1766 | O ports | B | B since the first-tick note joined the readings port (16 code lines; the M limit is 15). Was M: symbols: t2_episode_loop.make_ports, t2_episode_loop.v1_plan, t2_run_readings.apply_then_model; the tick loop's ports built from the T1 closures, with the apply targets wrapped by the drive model (T1's order: apply, model, step) and cur's per-tick lists reset; the per-step readings take the kitchen board top (BOARD_TOP_P3_KITCHEN_M) |
| 119 | 1767-1883 | O tick loop | B | B since the subscription marker and the stop in a finally around the loop (17 code lines; the M limit is 15). Was M: symbols: t2_episode_loop.run_episode_loop; merged: tick iterator; merged: tick command; merged: knife tick reset; merged: press tick reset; merged: tofu box alive; merged: piece and board pose tick; merged: tick command moved; merged: dart offset tick; merged: knife tick record; merged: press tick; merged: press phase end; merged: O stand-in record; merged: O jaw touch record; the tick loop (T1 1767-1883) moves to a T2 module function, one call in the copy (coordinator, 12:xx); the run's wall clock around the call (g1 gpu_wall_s and gpu_wall_steps; not a judge input) |
| 140 | 2387-2388 | meta line 2387-2388 | D | dropped: a line of the meta dictionary (no longer written); its keys are in the T2 record or run_notes.json |
| 141 | 2398-2399 | meta line 2398-2399 | D | dropped: a line of the meta dictionary (no longer written); its keys are in the T2 record or run_notes.json |
| 142 | 2405-2405 | meta line 2405-2405 | D | dropped: a line of the meta dictionary (no longer written); its keys are in the T2 record or run_notes.json |
