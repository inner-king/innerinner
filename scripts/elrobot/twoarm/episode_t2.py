# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# --- T1 copy header (coder 2, 2026-11-14) ---
# A copy of episode_1b.py @ 9de3eb6 (K3 on top of K0, K1, K2, the press patches and C11). From C6 on, the left arm presses the 두부 상자
# with the closed-loop press (tofu_plan, press_poses, press_control) instead of grasping the cylinder, and the approach and the right arm's
# rows are the planned ones of tofu_plan. The module docstring below is still episode_1b.py's text and describes the cylinder's timeline;
# the timeline of this copy is in tofu_plan.py's docstring and in the comments of the blocks named "press ..." (the docstring is not changed
# here: the drift test keeps every blank line of episode_1b.py, and a block cannot give one up).
# The table of the rows where this copy differs from episode_1b.py (tests/test_elrobot_tofu_copy.py checks that the copy differs in these
# rows and nothing else, so a change to episode_1b.py that is not carried over fails that test):
#   row 1: this header block (the base commit above)
#   row 2: the two json identity lines before the armature record: meta["runner"] and meta["runner_sha256"]
#   rows of the form "두부 전용 <name> | <line>" give a line of episode_1b.py that the copy replaces, written exactly after the separator;
#   the copy's replacement is wrapped in "# --- 두부 전용 begin: <name> ---" and "# --- 두부 전용 end: <name> ---" markers
#   the table is made again by scripts/elrobot/twoarm/copy_table.py (it rewrites the rows; --check verifies them; C6 fix)
#   known limit (the code lead's item 6): the target route's feedforward divides by the left kp 80 (effort_model.py :112-119), so a change of
#   the left arm's kp must change that division too. The first episode's kp 20 rule (P2b over 50 ticks, then the first episode again) is not in
#   the runner.
#   두부 전용 wrist constants | (none)
#   두부 전용 camera guard imports | (none)
#   두부 전용 camera guard env | (none)
#   두부 전용 tofu spec imports | (none)
#   두부 전용 press imports | (none)
#   두부 전용 tofu box names | CUC_CENTRE = np.array([0.0, 0.16, -0.04])
#   두부 전용 tofu box names | CUC_QUAT = Rot.from_matrix(np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])).as_quat()  # axis z -> y
#   두부 전용 tofu box names | CUC_USD = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/cut_once/assets/cucumber/cucumber.usda')
#   두부 전용 tofu box names | STAND_IN = "원기둥 대역(Ø40 × 200 mm, 0.24 kg)"  # not a cucumber mesh; every record names it so
#   두부 전용 FF_ROUTE |     FF_ROUTE = effort_model.resolve_ff_route(os.environ.get("FF_ROUTE"))
#   두부 전용 knife blade samples | (none)
#   두부 전용 dart tau | DART_TAU_S, DART_CLIP_M, DART_DT = 0.3, 0.025, 0.1  # tofu_dart's knot spacing and cut; the tick time
#   두부 전용 layout pin | (none)
#   두부 전용 press phases | PHASES = [(0, "S0", 3), (1, "L1", 15), (2, "L2", 12), (3, "L3", 5), (4, "L4", 3), (5, "R1", 15), (6, "R2", 10),
#   두부 전용 press phases |           (7, "R3", 15), (8, "R3b", 10), (9, "R4", 10), (10, "L5a", 5), (11, "L5b", 10)]
#   두부 전용 press phases | MONTAGE_TICKS = [0, 26, 53, 79, 105]
#   두부 전용 left kp switch env | (none)
#   두부 전용 R3b path | (none)
#   두부 전용 montage | (none)
#   두부 전용 seed refusals | (none)
#   두부 전용 batch reading |     force_per_mm_n = (float(FORCE_PER_MM_OVERRIDE) if FORCE_PER_MM_OVERRIDE
#   두부 전용 batch reading |                       else float(np.random.default_rng([SEED, 0x6D6D]).uniform(*THRESHOLD_RANGE_N_MM)))
#   두부 전용 batch reading |     lay = json.load(open(LAYOUT))
#   두부 전용 batch reading |     q_left_research = lay["q_left_grasp"]
#   두부 전용 tofu look | (none)
#   두부 전용 layout pin check | (none)
#   두부 전용 wrist mount pin | (none)
#   두부 전용 episode draws | (none)
#   두부 전용 layout pose |     def layout_pose(height, cut):
#   두부 전용 layout pose |         return next(p for p in lay["right_poses"] if p["cut_from_grip_mm"] == cut and p["height_above_board_mm"] == height)["q_right"]
#   두부 전용 slice pose |     # milestone 2 draws the cut position (80, 95 or 110 mm from the grip) per seed; the path follows the layout's poses for it
#   두부 전용 slice pose |     cut_mm = int(CUT_MM_OVERRIDE) if CUT_MM_OVERRIDE else int(np.random.default_rng([SEED, 0xC07]).choice([80, 95, 110]))
#   두부 전용 slice pose |     q_h60, q_h30, q_h0 = layout_pose(60, cut_mm), layout_pose(30, cut_mm), layout_pose(0, cut_mm)
#   두부 전용 slice pose |     # the right camera's mount is chosen at the 80 mm bottom pose for every episode (one fixed mount)
#   두부 전용 slice pose |     q_h0_rep = layout_pose(0, 80)
#   두부 전용 tofu box |     cuc = USDObject(name="cucumber", usd_path=CUC_USD, fixed_base=False,
#   두부 전용 tofu box object | (none)
#   두부 전용 knife declaration |     knife = USDObject(name="knife", usd_path=KNIFE_USD, fixed_base=False, cutting={"role": "knife", "blade": "blade"})
#   두부 전용 tofu box pose |     cuc.set_position_orientation(position=th.tensor(CUC_CENTRE, dtype=th.float), orientation=th.tensor(CUC_QUAT, dtype=th.float))
#   두부 전용 tofu box pose |     cuc.root_link.mass = 0.24
#   두부 전용 tofu box mass | (none)
#   두부 전용 knife edge check | (none)
#   두부 전용 knife contact log | (none)
#   두부 전용 left kp switch | (none)
#   두부 전용 left gear set |         set_arm_q(left, idxL, q, 0.0)
#   두부 전용 sim IK break |                 break
#   두부 전용 left gear setup |     teleport(left, idxL, [*ZERO, *jaws(0.0)])
#   두부 전용 press camera point |     # the grasp point: the tool frame at research 1's grasp configuration
#   두부 전용 press camera point |     set_left_q(q_left_research)
#   두부 전용 press camera point |     p_grasp, quat_grasp = tool_pose(left)
#   두부 전용 press camera point |     R_grasp = Rot.from_quat(quat_grasp).as_matrix()
#   두부 전용 tofu box frame |                             + [CUC_CENTRE + np.array([dx, dy, dz]) for dx in (-0.02, 0.02) for dy in (-0.10, 0.10)
#   두부 전용 tofu box frame |                                for dz in (-0.02, 0.02)]
#   두부 전용 tofu box frame |                             + [p_grasp, p_right_h30])
#   두부 전용 press camera frame | (none)
#   두부 전용 approach |     # the approach. The clean plans are the joint lines that converged in the earlier runs: L1 from zero to the pre-grasp
#   두부 전용 approach |     # point, L2 the IK descent to the grasp point, R1 and R2 from zero to the layout's 60 and 30 mm poses. An approach tick's
#   두부 전용 approach |     # command is IK( hand pose of the clean plan + DART offset ), warm-started at the clean command: the label stays the
#   두부 전용 approach |     # clean plan, and the command follows the offset (tofu_dart.py, copied unchanged). Offsets fall to zero at the contact.
#   두부 전용 approach |     p_pre = p_grasp + np.array([0.0, 0.0, PRE_GRASP_LIFT_M])
#   두부 전용 approach |     q_pre, res_pre = ik_left(q_left_research, p_pre, R_grasp)
#   두부 전용 approach |     q_h30_ik = np.asarray(q_h30, dtype=np.float64)
#   두부 전용 dart noise L |     noise_L = tofu_dart.DartNoise(dart_seed[0], SIGMA_MM * 1e-3, DART_TAU_S, DART_CLIP_M) if SIGMA_MM > 0 else None
#   두부 전용 dart noise L |     noise_R = tofu_dart.DartNoise(dart_seed[1], SIGMA_MM * 1e-3, DART_TAU_S, DART_CLIP_M) if SIGMA_MM > 0 else None
#   두부 전용 dart noise R | (none)
#   두부 전용 L1 approach |     # L1: the joint line from zero to the pre-grasp point; the offset (weight 1)
#   두부 전용 L1 approach |     L1_clean = lerp_q(ZERO, q_pre, 15)
#   두부 전용 L1 approach |     L1_off, L1_exec, res_L1 = [], [], []
#   두부 전용 L1 approach |     for k, q_c in enumerate(L1_clean):
#   두부 전용 L1 approach |         off = tofu_dart.step_offset(noise_L, 1.0, k * DART_DT)
#   두부 전용 L1 approach |         q_e, r_e = exec_with_offset(left, idxL, dL, LOW, HIGH, q_c, off, 0.0)
#   두부 전용 L1 approach |         L1_off.append(off); L1_exec.append(q_e); res_L1.append(r_e)
#   두부 전용 L2 approach |     # L2: the IK descent to the grasp point (clean), the offset falling to zero at the grasp
#   두부 전용 L2 approach |     L2_clean, res_path = [], []
#   두부 전용 L2 approach |     q_run = q_pre
#   두부 전용 L2 approach |     for j in range(12):
#   두부 전용 L2 approach |         p_j = p_pre + (j + 1) / 12.0 * (p_grasp - p_pre)
#   두부 전용 L2 approach |         q_c, r_c = ik_left(q_run, p_j, R_grasp)
#   두부 전용 L2 approach |         L2_clean.append(q_c); res_path.append(r_c)
#   두부 전용 L2 approach |         q_run = q_c
#   두부 전용 L2 approach |     q_hold = L2_clean[-1].copy()
#   두부 전용 L2 approach |     L2_off, L2_exec, res_L2 = [], [], []
#   두부 전용 L2 approach |     for j, q_c in enumerate(L2_clean):
#   두부 전용 L2 approach |         w = 1.0 - tofu_dart.min_jerk((j + 1) / 12.0)
#   두부 전용 L2 approach |         off = tofu_dart.step_offset(noise_L, w, (15 + j) * DART_DT)
#   두부 전용 L2 approach |         q_e, r_e = exec_with_offset(left, idxL, dL, LOW, HIGH, q_c, off, 0.0)
#   두부 전용 L2 approach |         L2_off.append(off); L2_exec.append(q_e); res_L2.append(r_e)
#   두부 전용 dart stems R |     # R1 and R2: the joint lines from zero to the layout's 60 mm pose and from there to the 30 mm pose; the offset on R1
#   두부 전용 dart stems R |     # (weight 1) and on R2 (falling to zero at the 30 mm pose, where the knife meets the cut)
#   두부 전용 dart stems R |     R1_clean = lerp_q(ZERO, q_h60, 15)
#   두부 전용 dart stems R |     R1_off, R1_exec, res_R1 = [], [], []
#   두부 전용 dart stems R |     for k, q_c in enumerate(R1_clean):
#   두부 전용 dart stems R |         off = tofu_dart.step_offset(noise_R, 1.0, k * DART_DT)
#   두부 전용 dart stems R |         q_e, r_e = exec_with_offset(right, idxR, dR, LOW_R, HIGH_R, q_c, off, GEAR_CLOSED)
#   두부 전용 dart stems R |         R1_off.append(off); R1_exec.append(q_e); res_R1.append(r_e)
#   두부 전용 dart stems R |     R2_clean = lerp_q(q_h60, q_h30, 10)
#   두부 전용 dart stems R |     R2_off, R2_exec, res_R2 = [], [], []
#   두부 전용 dart stems R |     for j, q_c in enumerate(R2_clean):
#   두부 전용 dart stems R |         w = 1.0 - tofu_dart.min_jerk((j + 1) / 10.0)
#   두부 전용 dart stems R |         off = tofu_dart.step_offset(noise_R, w, (15 + j) * DART_DT)
#   두부 전용 dart stems R |         q_e, r_e = exec_with_offset(right, idxR, dR, LOW_R, HIGH_R, q_c, off, GEAR_CLOSED)
#   두부 전용 dart stems R |         R2_off.append(off); R2_exec.append(q_e); res_R2.append(r_e)
#   두부 전용 left lift |     # the left arm's lift (L5b): clean, no DART
#   두부 전용 left lift |     q_lift, res_lift = [], []
#   두부 전용 left lift |     q_run = q_hold
#   두부 전용 left lift |     p_lift = p_grasp + np.array([0.0, 0.0, PRE_GRASP_LIFT_M])
#   두부 전용 left lift |     for k in range(1, 11):
#   두부 전용 left lift |         p_k = p_grasp + (k / 10.0) * (p_lift - p_grasp)
#   두부 전용 left lift |         q_run, r_k = ik_left(q_run, p_k, R_grasp)
#   두부 전용 left lift |         q_lift.append(q_run.copy())
#   두부 전용 left lift |         res_lift.append(r_k)
#   두부 전용 wrist aperture read | (none)
#   두부 전용 left camera pose |     # the left camera: at the grasp (the L2 end), aimed at the stand-in
#   두부 전용 left camera pose |     set_left_q(q_hold)
#   두부 전용 wrist mount left |     LEFT_MOUNT = wm.choose_mount(G_l, R_l, CUC_CENTRE, occlusion_boxes=link_boxes(left, GRIPPER_LINKS),
#   두부 전용 wrist mount left |                                  body_boxes=all_link_boxes(left), focal_px=focal_wrist, width=IMG, height=IMG)
#   두부 전용 wrist mount right |     RIGHT_MOUNT = wm.choose_mount(G_r, R_r, cut_world, occlusion_boxes=link_boxes(right, GRIPPER_LINKS),
#   두부 전용 wrist mount right |                                   body_boxes=all_link_boxes(right) + knife_box, focal_px=focal_wrist, width=IMG, height=IMG,
#   두부 전용 wrist mount right |                                   extra_points=[CUC_CENTRE])
#   두부 전용 left gear start |     teleport(left, idxL, [*ZERO, *jaws(0.0)])
#   두부 전용 tofu box docstring |         """The cucumber at its start pose, at rest."""
#   두부 전용 tofu box docstring |         cuc.set_position_orientation(position=th.tensor(CUC_CENTRE, dtype=th.float), orientation=th.tensor(CUC_QUAT, dtype=th.float))
#   두부 전용 tofu box place | (none)
#   두부 전용 press plan and targets |     # ---- the expert's targets, per tick: the clean plan (the labels) and the executed command (with the DART offset) ----
#   두부 전용 press plan and targets |     hold0 = pack(ZERO, 0.0, ZERO, GEAR_CLOSED)
#   두부 전용 press plan and targets |     grip_from = pack(q_hold, 0.0, ZERO, GEAR_CLOSED)
#   두부 전용 press plan and targets |     grip16 = pack(q_hold, GEAR_GRIP, ZERO, GEAR_CLOSED)
#   두부 전용 press plan and targets |     NO_DART = np.zeros((2, 2))
#   두부 전용 press plan and targets |     clean, exe, dart = {}, {}, {}
#   두부 전용 camera guard | (none)
#   두부 전용 press plan and targets, the press |     def linear(a, b, n):
#   두부 전용 press plan and targets, the press |         return [a + (k + 1) / n * (b - a) for k in range(n)]
#   두부 전용 press plan and targets, the press |     def both(code, seq):
#   두부 전용 press plan and targets, the press |         clean[code], exe[code], dart[code] = seq, seq, [NO_DART] * len(seq)
#   두부 전용 press plan and targets, the press |     both(0, [hold0] * 3)
#   두부 전용 press plan and targets, the press |     clean[1] = [pack(q, 0.0, ZERO, GEAR_CLOSED) for q in L1_clean]
#   두부 전용 press plan and targets, the press |     exe[1] = [pack(q, 0.0, ZERO, GEAR_CLOSED) for q in L1_exec]
#   두부 전용 press plan and targets, the press |     dart[1] = [np.array([o, [0.0, 0.0]]) for o in L1_off]
#   두부 전용 press plan and targets, the press |     clean[2] = [pack(q, 0.0, ZERO, GEAR_CLOSED) for q in L2_clean]
#   두부 전용 press plan and targets, the press |     exe[2] = [pack(q, 0.0, ZERO, GEAR_CLOSED) for q in L2_exec]
#   두부 전용 press plan and targets, the press |     dart[2] = [np.array([o, [0.0, 0.0]]) for o in L2_off]
#   두부 전용 press plan and targets, the press |     both(3, linear(grip_from, grip16, 5))
#   두부 전용 press plan and targets, the press |     both(4, [grip16] * 3)
#   두부 전용 press plan and targets, the press |     clean[5] = [pack(q_hold, GEAR_GRIP, qR, GEAR_CLOSED) for qR in R1_clean]
#   두부 전용 press plan and targets, the press |     exe[5] = [pack(q_hold, GEAR_GRIP, qR, GEAR_CLOSED) for qR in R1_exec]
#   두부 전용 press plan and targets, the press |     dart[5] = [np.array([[0.0, 0.0], o]) for o in R1_off]
#   두부 전용 press plan and targets, the press |     clean[6] = [pack(q_hold, GEAR_GRIP, qR, GEAR_CLOSED) for qR in R2_clean]
#   두부 전용 press plan and targets, the press |     exe[6] = [pack(q_hold, GEAR_GRIP, qR, GEAR_CLOSED) for qR in R2_exec]
#   두부 전용 press plan and targets, the press |     dart[6] = [np.array([[0.0, 0.0], o]) for o in R2_off]
#   두부 전용 press plan and targets, the press |     both(7, [pack(q_hold, GEAR_GRIP, q_h30_ik, GEAR_CLOSED)] * 15)
#   두부 전용 press plan and targets, the press |     both(8, linear(pack(q_hold, GEAR_GRIP, q_h30_ik, GEAR_CLOSED), pack(q_hold, GEAR_GRIP, q_h0, GEAR_CLOSED), 10))
#   두부 전용 press plan and targets, the press |     both(9, linear(clean[8][-1], pack(q_hold, GEAR_GRIP, q_h60, GEAR_CLOSED), 10))
#   두부 전용 press plan and targets, the press |     both(10, linear(clean[9][-1], pack(q_hold, 0.0, q_h60, GEAR_CLOSED), 5))
#   두부 전용 press plan and targets, the press |     both(11, [pack(q, 0.0, q_h60, GEAR_CLOSED) for q in q_lift])
#   두부 전용 press plan and targets, the press |     assert all(len(clean[c]) == n == len(exe[c]) == len(dart[c]) for c, _, n in PHASES), "a phase's targets do not match its ticks"
#   두부 전용 plan gap check | (none)
#   두부 전용 output folder |     OUT.mkdir(parents=True, exist_ok=True)
#   두부 전용 press steps init | (none)
#   두부 전용 right kp target |             right.set_joint_positions(th.tensor([[*effort_model.drive_target_with_ff(qRt, g_right), jr, jrr]], dtype=th.float),
#   두부 전용 left kp target |             left.set_joint_positions(th.tensor([[*effort_model.drive_target_with_ff(qLt, g_left), jl, jlr]], dtype=th.float),
#   두부 전용 arm kp torque |         outL, demL = effort_model.modelled_torque(tgt[:7], qL, qdL, cur["grav_left"], clamp_covers_ff=(FF_ROUTE == "target"))
#   두부 전용 arm kp torque |         outR, demR = effort_model.modelled_torque(tgt[8:15], qR, qdR, cur["grav_right"], clamp_covers_ff=(FF_ROUTE == "target"))
#   두부 전용 knife step counted | (none)
#   두부 전용 knife blade step | (none)
#   두부 전용 press step | (none)
#   두부 전용 settle kp |             conv = effort_model.settle_check(np.array(hist), settle_target_deg, phys_dt_settle, rec[-1][1],
#   두부 전용 settle break |                 break
#   두부 전용 knife blade low | (none)
#   두부 전용 tofu box contact |             out.append(any("cucumber" in str(c.body0) or "cucumber" in str(c.body1) for c in left.links[jn].contact_list()))
#   두부 전용 press force | (none)
#   두부 전용 tofu box rest |     # the start settle (P0-7), then the cucumber back at its start pose, at rest
#   두부 전용 box measured again | (none)
#   두부 전용 press keys |     keys = ("front", "wrist_left", "wrist_right", "state", "action", "action_exec", "ee_left", "ee_right", "knife",
#   두부 전용 press keys |             "ff_gravity_torque", "torque_model_clipped_mean", "torque_demand_absmax", "phase", "blade_force_N", "stand_in", "jaw_touch", "dart_offset")
#   두부 전용 knife tick init | (none)
#   두부 전용 piece and board pose init | (none)
#   두부 전용 stop source init | (none)
#   두부 전용 tick iterator |         if name == "L3":  # the grip: the jaws' effort capped at 42.6 N, the drive beyond their limits (cut_once.py)
#   두부 전용 tick iterator |             for jn in (JAW_1, JAW_2):
#   두부 전용 tick iterator |                 left.joints[jn].max_effort = GRIP_N
#   두부 전용 tick iterator |         for i in range(n_ticks):
#   두부 전용 tick command | (none)
#   두부 전용 knife tick reset | (none)
#   두부 전용 press tick reset | (none)
#   두부 전용 tofu box alive |             alive = scene.object_registry("name", "cucumber") is not None
#   두부 전용 piece and board pose tick | (none)
#   두부 전용 tick command moved |             tgt_clean = plan_clean[code][i]
#   두부 전용 tick command moved |             tgt = plan_exec[code][i]
#   두부 전용 dart offset tick |             rec["dart_offset"].append(plan_dart[code][i].copy())
#   두부 전용 knife tick record | (none)
#   두부 전용 press tick | (none)
#   두부 전용 press phase end |         if name == "L4":
#   두부 전용 press phase end |             # the gate (D 4.1, L4): both jaws touch the stand-in, the gear is not at its closed limit, and the stand-in moves
#   두부 전용 press phase end |             # less than 1 mm over the window. Only then does the right arm start R1.
#   두부 전용 press phase end |             l4 = np.array([p == 4 for p in rec["phase"]])
#   두부 전용 press phase end |             touch = np.array(rec["jaw_touch"])[l4]
#   두부 전용 press phase end |             sic = np.array(rec["stand_in"])[l4]
#   두부 전용 press phase end |             moved = float(np.nanmax(np.linalg.norm(sic[:, :3] - sic[0, :3], axis=1)) * 1000) if np.isfinite(sic[:, 0]).all() else np.inf
#   두부 전용 press phase end |             gear_end = float(left.get_joint_positions().float()[dL[JAW_2]]) / GEAR_M_PER_RAD
#   두부 전용 press phase end |             gate = {"jaw_1_touch": bool(touch[:, 0].any()), "jaw_2_touch": bool(touch[:, 1].any()),
#   두부 전용 press phase end |                     "gear_end_rad": round(gear_end, 3), "gear_limit_rad": GEAR_CLOSED,
#   두부 전용 press phase end |                     "stand_in_moved_mm": round(moved, 3)}
#   두부 전용 press phase end |             gate["passed"] = bool(gate["jaw_1_touch"] and gate["jaw_2_touch"] and gear_end < GEAR_CLOSED - 0.05 and moved < 1.0)
#   두부 전용 press phase end |             gate_result = gate
#   두부 전용 press phase end |             if not gate["passed"]:
#   두부 전용 press phase end |                 stopped = "grasp_failed"
#   두부 전용 press phase end |                 break
#   두부 전용 joint limits |     arrays = {
#   두부 전용 joint limits |         "images_front": np.stack(rec["front"]),
#   두부 전용 joint limits |         "images_wrist_left": np.stack(rec["wrist_left"]),
#   두부 전용 joint limits |         "images_wrist_right": np.stack(rec["wrist_right"]),
#   두부 전용 joint limits |         "state": np.stack(rec["state"]).astype(np.float32),
#   두부 전용 joint limits |         "action": np.stack(rec["action"]).astype(np.float32),
#   두부 전용 joint limits |         "action_exec": np.stack(rec["action_exec"]).astype(np.float32),
#   두부 전용 joint limits |         "ee_left": np.stack(rec["ee_left"]).astype(np.float32),
#   두부 전용 joint limits |         "ee_right": np.stack(rec["ee_right"]).astype(np.float32),
#   두부 전용 joint limits |         "knife": np.stack(rec["knife"]).astype(np.float32),
#   두부 전용 joint limits |         "ff_gravity_torque": np.stack(rec["ff_gravity_torque"]).astype(np.float32),
#   두부 전용 joint limits |         "torque_model_clipped_mean": np.stack(rec["torque_model_clipped_mean"]).astype(np.float32),
#   두부 전용 joint limits |         "torque_demand_absmax": np.stack(rec["torque_demand_absmax"]).astype(np.float32),
#   두부 전용 joint limits |         "torque_demand_steps": np.array(steps_demand_all, dtype=np.float32),
#   두부 전용 joint limits |         "torque_clipped_steps": np.array(steps_clipped_all, dtype=np.float32),
#   두부 전용 joint limits |         "settle_torque_demand_steps": settle_demand,
#   두부 전용 joint limits |         "phase": np.array(rec["phase"], dtype=np.int16),
#   두부 전용 joint limits |         "blade_force_N": np.array(rec["blade_force_N"], dtype=np.float32),
#   두부 전용 joint limits |         "stand_in": np.stack(rec["stand_in"]).astype(np.float32),
#   두부 전용 joint limits |         "jaw_touch": np.array(rec["jaw_touch"], dtype=bool),
#   두부 전용 joint limits |         "dart_offset": np.concatenate([np.stack(rec["dart_offset"]), np.zeros((len(rec["dart_offset"]), 2, 1))], axis=2)
#   두부 전용 joint limits |                        .astype(np.float32),  # (T, arm, x y z) on the world; z is zero
#   두부 전용 actual gap record | (none)
#   두부 전용 knife and board records |     else:
#   두부 전용 visual penetration record | (none)
#   두부 전용 bolster path record | (none)
#   두부 전용 cut face picture | (none)
#   두부 전용 episode record |     cut_records = list(cut_rule.cut_log)
#   두부 전용 episode record |     cut_occurred = any("refused" not in r for r in cut_records)
#   두부 전용 episode record |     pieces_alive = [n for r in cut_records for n in r.get("pieces", []) if scene.object_registry("name", n) is not None]
#   두부 전용 episode record |     arm_collision = len(arm_hits) > 0
#   두부 전용 five ticks png |     # the five ticks the coordinator reviews, side by side: rows are the cameras, columns the ticks
#   두부 전용 five ticks png |     from PIL import Image
#   두부 전용 five ticks png |     ticks = [min(t, T - 1) for t in MONTAGE_TICKS]
#   두부 전용 five ticks png |     rows = [np.concatenate([arrays[f"images_{c}"][t] for t in ticks], axis=1) for c in ("front", "wrist_left", "wrist_right")]
#   두부 전용 five ticks png |     Image.fromarray(np.concatenate(rows, axis=0)).save(OUT / "five_ticks.png")
#   두부 전용 five ticks png |     # the torque record (modelled, not measured): seconds per arm joint and demand level in two columns, the raw count and the
#   두부 전용 five ticks png |     # count without single-step spikes (P0-8), for the whole episode and for each stage; and the time the clipped output sat
#   두부 전용 five ticks png |     # at the stall limit. Computed from the stored physics steps; each step belongs to its tick's stage (12 per tick).
#   두부 전용 five ticks png |     phys_dt_rec = time_base_rec["physics_dt_s"]
#   두부 전용 five ticks png |     levels = effort_model.TORQUE_LEVELS_NM
#   두부 전용 five ticks png |     dem_steps = np.array(steps_demand_all)
#   두부 전용 five ticks png |     step_stage = np.repeat(np.array(rec["phase"], dtype=np.int16), steps_per_tick)
#   두부 전용 five ticks png |     assert len(step_stage) == len(dem_steps), "the physics steps do not match the ticks"
#   두부 전용 five ticks png |     ot_raw = effort_model.over_time_s(dem_steps, phys_dt_rec, levels, min_run_steps=1)
#   두부 전용 five ticks png |     ot_run = effort_model.over_time_s(dem_steps, phys_dt_rec, levels, min_run_steps=effort_model.SPIKE_MIN_RUN_STEPS)
#   두부 전용 five ticks png |     st_raw = effort_model.over_time_by_stage(dem_steps, step_stage, phys_dt_rec, levels, min_run_steps=1)
#   두부 전용 five ticks png |     st_run = effort_model.over_time_by_stage(dem_steps, step_stage, phys_dt_rec, levels,
#   두부 전용 five ticks png |                                              min_run_steps=effort_model.SPIKE_MIN_RUN_STEPS)
#   두부 전용 five ticks png |     ot_lim = effort_model.at_limit_s(np.array(steps_clipped_all), phys_dt_rec)
#   두부 전용 five ticks png |     def two_columns(raw, run, offset, j):
#   두부 전용 five ticks png |         cols = {}
#   두부 전용 five ticks png |         for lv in levels:
#   두부 전용 five ticks png |             cols[f"demand_over_{lv}_N_m_s"] = round(float(raw[lv][offset + j]), 4)
#   두부 전용 five ticks png |             cols[f"demand_over_{lv}_N_m_s_without_single_step_spikes"] = round(float(run[lv][offset + j]), 4)
#   두부 전용 five ticks png |         return cols
#   두부 전용 five ticks png |     effort_over_time = {}
#   두부 전용 five ticks png |     for side, offset in (("left", 0), ("right", 7)):
#   두부 전용 five ticks png |         effort_over_time[side] = {ARM[j]: {**two_columns(ot_raw, ot_run, offset, j),
#   두부 전용 five ticks png |                                            "output_at_limit_s": round(float(ot_lim[offset + j]), 4)} for j in range(7)}
#   두부 전용 five ticks png |     effort_by_stage = {}
#   두부 전용 five ticks png |     for code, name, _ in PHASES:
#   두부 전용 five ticks png |         if code in st_raw:
#   두부 전용 five ticks png |             effort_by_stage[name] = {side: {ARM[j]: two_columns(st_raw[code], st_run[code], offset, j) for j in range(7)}
#   두부 전용 five ticks png |                                      for side, offset in (("left", 0), ("right", 7))}
#   두부 전용 five ticks png |     if stopped == "grasp_failed":
#   두부 전용 five ticks png |         failure = "grasp_failed"
#   두부 전용 five ticks png |     elif arm_collision:
#   두부 전용 five ticks png |         failure = "arm_collision"
#   두부 전용 five ticks png |     elif not cut_occurred:
#   두부 전용 five ticks png |         failure = "force_below_threshold"
#   두부 전용 five ticks png |         failure = None
#   두부 전용 slice key |         "name": NAME, "seed": SEED, "sigma_mm": SIGMA_MM, "force_per_mm_n": force_per_mm_n, "cut_from_grip_mm": cut_mm,
#   두부 전용 slice key |         "cut_seed_choices_mm": [80, 95, 110],
#   두부 전용 force range label |         "threshold_range_n_per_mm": list(THRESHOLD_RANGE_N_MM),
#   두부 전용 torque record gains |                           "kp_N_m_per_rad": effort_model.ARM_KP_NM_PER_RAD, "kd_N_m_s_per_rad": effort_model.ARM_KD_NM_S_PER_RAD,
#   두부 전용 tofu box json |         "layout": LAYOUT, "usd_no_knife": USD3, "knife_usd": KNIFE_USD, "cucumber_usd": CUC_USD,
#   두부 전용 gear json |         "gear": {"m_per_rad": GEAR_M_PER_RAD, "closed_rad": GEAR_CLOSED, "grip_rad": GEAR_GRIP, "grip_force_N": GRIP_N},
#   두부 전용 wrist json left |             "wrist_left": {"camera_pose": "provisional", "frame": "Gripper_Base_v1_1", "rigid": True,
#   두부 전용 wrist json left pose |                            "representative_pose": "grasp (end of L2)", "target": "stand-in centre",
#   두부 전용 wrist json right |             "wrist_right": {"camera_pose": "provisional", "frame": "Gripper_Base_v1_1", "rigid": True,
#   두부 전용 dart and residual json |                  "applied": "left L1 (weight 1), L2 (falling to 0 at the grasp); right R1 (weight 1), R2 (falling to 0 at the 30 mm pose)",
#   두부 전용 dart and residual json |                  "labels": "action = the clean IK plan; action_exec = the IK of the plan plus the offset"},
#   두부 전용 dart and residual json |         "right_path_ik_residual_mm_rad": {"R1": [[round(a, 4), round(b, 5)] for a, b in res_R1],
#   두부 전용 dart and residual json |                                           "R2": [[round(a, 4), round(b, 5)] for a, b in res_R2]},
#   두부 전용 phases json |         "phases": [{"code": c, "name": n, "ticks": k, "start_tick": phase_start.get(n)} for c, n, k in PHASES],
#   두부 전용 phases json |         "phase_deviations": ["R0 (knife pick) skipped: the knife is fixed to the right Gripper_Base at runtime",
#   두부 전용 phases json |                              "the right arm's joint targets are the layout's, not IK (research 1 solved them)",
#   두부 전용 phases json |                              "L5 opens and then lifts 6 cm straight up (IK, the jaws open)"],
#   두부 전용 phases json |         "left_path": {"pre_grasp_ik_residual_mm_rad": [round(res_pre[0], 4), round(res_pre[1], 5)],
#   두부 전용 phases json |                       "descent_ik_residual_mm_rad": [[round(a, 4), round(b, 5)] for a, b in res_path],
#   두부 전용 phases json |                       "lift_ik_residual_mm_rad": [[round(a, 4), round(b, 5)] for a, b in res_lift]},
#   두부 전용 phase and left path json | (none)
#   두부 전용 success from the outcome |         "success": bool(cut_occurred and len(pieces_alive) == 2 and failure is None),
#   두부 전용 cutting rule edge | (none)
#   두부 전용 wrist mount record | (none)
#   두부 전용 camera guard meta | (none)
#   두부 전용 arm gains json | (none)
#   두부 전용 batch record | (none)
#   두부 전용 episode draws json | (none)
#   두부 전용 R3b record | (none)
#   두부 전용 press record | (none)
#   두부 전용 first look print |     print(NAME, "ticks", T, "stopped", stopped, "cut", meta["cut_occurred"], "stand_in", STAND_IN, flush=True)
# --- end of the T1 copy header ---
"""One two-arm episode of milestone 1b (coder 2, 2026-11-13): the R1 runner with a scripted R2 expert, in D 9's format.

Scene (temporary until research 1's numbers come, as the design says): two no-knife v3 ElRobot arms on their pedestals, the
board (top -0.06 m), the cutting stand-in 원기둥 대역(Ø40 × 200 mm, 0.24 kg) on the board, and the wrist knife attached at runtime
to the right Gripper_Base (as cut_once.py). The cutting rule is on: the knife cuts what it presses.

Timeline (10 Hz ticks, 12 physics steps per tick at 120 Hz; tick 0 is the episode's first observation):
  S0   3 ticks   both arms hold their start poses (left at zero, right at zero with the knife's jaws closed)
  L1  15 ticks   left arm: zero -> pre-grasp (6 cm above the grasp point), joint-space line
  L2  12 ticks   left arm: pre-grasp -> grasp point, a straight line at about 0.05 m/s, joint targets from IK
  L3   5 ticks   the left jaws close beyond their limits, grip force capped at 42.6 N (as cut_once.py)
  L4   3 ticks   grip check (the gate): both jaws touch the stand-in, the gear is not at its closed limit, and the stand-in
                 moves less than 1 mm over the window. If it fails, the episode ends here with grasp_failed.
  R1  15 ticks   right arm: zero pose -> layout pose h60 (6 cm above the cut line), joint-space line
  R2  10 ticks   right arm: h60 -> h30
  R3  15 ticks   right arm presses at h30 (the cut happens here, if it does)
  R3b 10 ticks   right arm: h30 -> h0 (the board), whether or not it cut: the path goes on
  R4  10 ticks   right arm: h0 -> h60 (retreat)
  L5a  5 ticks   left jaws open at the grasp point
  L5b 10 ticks   left arm lifts 6 cm straight up (IK), jaws open
The right arm's joint targets are research 1's layout (robot/figs/layout_recommend_v4_cuts80.json). The left arm's approach,
descent and lift use IK on the Gripper_Base Jacobian (the tool frame's offset) in the simulator's own kinematics.

Records (D 9): images_front, images_wrist_left, images_wrist_right (T, 224, 224, 3) uint8; state (T, 16), action (T, 16),
action_exec (T, 16), ee_left, ee_right (T, 7), knife (T, 7), ff_gravity_torque (T, 16), torque_model_clipped_mean (T, 16), torque_demand_absmax (T, 16) (the drive model: modelled, not measured), phase (T), blade_force_N (T). The 16 entries
are [L q1..q7, L gear, R q1..q7, R gear]; gear = the rev_motor_08_2 position / 0.0115 m per rad. blade_force_N is the largest
blade force of the tick, over every piece the knife touches. Analysis only: stand_in (T, 7) and jaw_touch (T, 2).

Cameras: the front camera is aimed at the board centre from between the arms, at 24 mm focal length, and its distance is fitted
so the board, the stand-in and both tool points fill 70 % of the frame. The right wrist camera stands one stroke above its
tool frame along the tool's up axis and looks at the knife edge midpoint. The left wrist camera stands 10 cm behind and 10 cm
above its tool frame and looks at the stand-in. All three poses are provisional (camera_pose: provisional in the json).
Each tick renders RENDERS_PER_TICK times (default 6) and records the read after the last render: a wrist camera's new pose
shows from the 5th render (coder 1, 11-13). The earlier episodes used 2 and do not record the key. A warm-up render before tick 0
keeps the first frames from stale views.

The runner refuses to start when tracked files differ from HEAD, so generator_commit matches the code that ran.

argv: no-knife usd, knife usd, layout json, output dir, name.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wrist_mount as wm  # noqa: E402  (the fixed wrist mounts, CPU-tested)
# --- 두부 전용 begin: wrist constants ---
# the T2 modules this copy calls (the copy's import lines are in the blocks: the outside lines are T1's)
import press_control_mpm
import t2_asset_guard
import t2_knife_path
import t2_layout
import t2_particles
import t2_press_loop
import t2_step_loop
import tofu_outcome_t2
# Fixed wrist-camera mounts: the real 34 mm mounts (research 1's sq34 file, 2026-11-15). The T2 kitchen uses the real mount from the start
# (the user's decision, 11-14 16:07). Each mount is the camera's pose in its arm's Gripper_Base_v1_1 frame, as wrist_mount.choose_mount returns it.
# The runner reads the file after the layout pin check (the block "wrist mount pin") and refuses a file whose sha256 is not WRIST_MOUNT_SHA256.
# The path and the hash are constants: the hardware choice is pinned in the commit, not set by the environment.
# The status field of this file ("FAILS ACCEPTANCE … on the T1 plan") is about the T1 plan and the v3 simulation stand, not T2; the loader does
# not read status. Its left and right T_G_cam are extra_candidates_sq34_nv.json's real_sq34_nv_lens10mm (the test checks them to 1e-12).
WRIST_MOUNT_PATH = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/wrist_mounts_real_sq34_20261114/wrist_mounts.json')
WRIST_MOUNT_SHA256 = "0819a558d362ef0d655a5ac92199af1444ac64ce224d2d76f22cfbd3441dd4ef"
# --- 두부 전용 end: wrist constants ---
# --- 두부 전용 begin: camera guard imports ---
import camera_clearance  # noqa: E402  (the camera guard's points, clearance and step check, pure; coder 1's C)
import scene_surfaces  # noqa: E402  (the static surfaces read from the USD stage; pxr is imported inside read_surfaces; coder 1's D)
import camera_guard_arms  # noqa: E402  (the guard's arm side and its variant check, pure; coder 2's B5 and B6)
# --- 두부 전용 end: camera guard imports ---
# --- 두부 전용 begin: camera guard env ---
# The guard's two diagnostic variables (B6), read before the simulator boots. CAMERA_GUARD_ONLY, when non-empty, builds the scene, plans and
# guards, writes camera_guard_<NAME>.json and ends with exit 0, also when the guard refuses (its record says so); a guard that raises writes its
# record with the error and ends non-zero. WRIST_MOUNTS_JSON replaces the constant wrist mounts with the file's left and right, and is accepted
# only with CAMERA_GUARD_ONLY: a run that makes data uses the constants. A refusal here stops the run before the simulator boots.
try:
    GUARD_ENV = camera_guard_arms.guard_settings(os.environ)
except ValueError as _guard_env_err:
    raise SystemExit(str(_guard_env_err))
CAMERA_GUARD_ONLY = GUARD_ENV["guard_only"]
WRIST_MOUNTS_FILE = None  # the file's mounts as wrist_mount.load_fixed_mounts gives them; None: the constants above are used
if GUARD_ENV["wrist_mounts_json"] is not None:
    try:
        WRIST_MOUNTS_FILE = wm.load_fixed_mounts(GUARD_ENV["wrist_mounts_json"])
    except (OSError, ValueError) as _mounts_err:
        raise SystemExit(f"refused: WRIST_MOUNTS_JSON {GUARD_ENV['wrist_mounts_json']!r} is not a usable mount file ({_mounts_err})")
# the V1 cut speed (V_CUT_M_S: 0.075 or 0.030 m/s, no default): read and refused before the simulator boots, like the guard's settings above
import t2_cut_speed
import t2_finish  # the finish: readings, facts, RunState and the episode files (one module, no local import in main)
import t2_run_readings  # the readings (the per-step port, the board's PhysX top): one module, no local import in main
import t2_kitchen  # the kitchen plan and the cart (the rig frame's offset); top level, no local import in main
import t2_runtime  # the rig frame (RigKitchen) and the solver's board plane; top level, no local import in main
try:
    V_CUT_M_S = t2_cut_speed.from_env(os.environ)
except t2_cut_speed.CutSpeedError as _speed_err:
    raise SystemExit(str(_speed_err))
# --- 두부 전용 end: camera guard env ---
import tofu_dart  # noqa: E402  (the DART noise, copied unchanged from 5b05fe3)
import time_base  # noqa: E402  (the tick and the physics steps, read from the simulator)
import effort_model  # noqa: E402  (the drive model of the arm torque: modelled, not measured)
import knife_feedforward  # noqa: E402  (the knife's weight in the feedforward; the same function the knife test checks)
import drive_settings  # noqa: E402  (the arm armature and the solver's position iterations, from the environment; 2026-11-14)
import knife_mount  # noqa: E402  (the wrist knife's mount, made orthonormal; review K0; pure)
import press_control  # noqa: E402  (the solver record for the json; pure)
# --- 두부 전용 begin: tofu spec imports ---
import knife_blade  # noqa: E402  (T1 line 423: the blade samples and the R3b verdict; the copy uses it at the knife's lowest point)
import elrobot_kin  # noqa: E402  (T1 line 425: the kinematics the episode's poses are solved on)
import plan_gap  # noqa: E402  (T1 line 427: the planned two-arm gap and the arm poses at the knife's gate)
import tofu_plan  # noqa: E402  (T1 line 435: the planned timeline; the copy's left camera pose reads it)
import press_gates  # noqa: E402  (T1 line 436: the press gate's joint-limit record)
T2_LAYOUT = t2_layout.load_t2_layout()  # the T2 layout's tofu and its spec (derive_spec)
# --- 두부 전용 end: tofu spec imports ---

WORKTREE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKTREE))
os.environ.setdefault("OMNIGIBSON_HEADLESS", "true")
USD3, KNIFE_USD, LAYOUT, OUT_DIR, NAME = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
OUT = Path(OUT_DIR) / NAME
DIAG = os.environ.get("DIAG", "0") == "1"
RENDERS_PER_TICK = int(os.environ.get("RENDERS_PER_TICK", "6"))  # renders before each tick's read (the wrist pose shows from the 5th)
if RENDERS_PER_TICK < 1:
    raise SystemExit("RENDERS_PER_TICK must be at least 1")
ARM = [f"rev_motor_0{i}" for i in range(1, 8)]
JAW_1, JAW_2 = "rev_motor_08_1", "rev_motor_08_2"  # JAW_1 closes toward negative, JAW_2 toward positive
ATTACH_FILTER_LINKS = ["Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1", "Gripper_Base_v1_1", "ST3215_8_v1_1"]
JAW_LINKS = ("Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1")
RIGHT = np.array([0.10, 0.0, 0.0])
LEFT = np.array([-0.10, 0.0, 0.0])
# The mount made orthonormal (review K0): the file's rotation is not orthonormal (det 0.99943), and the runner's products with the raw
# matrix were off by 1.91 mm at the blade tip (cut_world, the camera aim). The simulator takes the nearest rotation anyway, so its
# physics does not change. The record goes into the json as meta["knife_mount"].
KNIFE_MOUNT = knife_mount.load_knife_mount(
    (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json'))
T_G_KNIFE = KNIFE_MOUNT["T"]
TICK_HZ = 10
IMG = 224
GEAR_M_PER_RAD = 0.0115  # rev_motor_08_2 metres per gear radian (D 2)
GEAR_CLOSED = 2.2028  # the gear's closed limit (the jaws at +-0.0255 m)
GEAR_GRIP = 3.04  # the grip command: the jaws driven to +-0.035 m, beyond their limits, with the effort capped below
GRIP_N = 42.6
BOARD_TOP_Z = -0.06
BOARD_CENTRE = np.array([0.0, 0.18, -0.06])  # the board's top-face centre (the board is at z -0.07, 2 cm thick)
# the knife's weight in the feedforward is knife_feedforward.knife_gravity_term (its mass and centre of mass are the module's),
# times this factor: 1.0 for every episode; the knife-scale test (settle only) sets other values, and the json records it
KNIFE_FF_SCALE = float(os.environ.get("KNIFE_FF_SCALE", "1.0"))
if not np.isfinite(KNIFE_FF_SCALE) or KNIFE_FF_SCALE < 0.0:
    raise SystemExit("KNIFE_FF_SCALE must be a finite number, zero or more")
# The feedforward route (2026-11-14): "effort", the default, sends the gravity and knife feedforward as the arm joints' efforts, so
# the drive's clamp covers the PD term alone; "target" folds it into the drive target (variant 4), so the clamp covers PD + FF. The
# json records the route and what the clamp covers (effort_model.FF_ROUTE_FACTS). Route switch only; the settle and render code is
# the same on both routes.
try:
# --- 두부 전용 begin: FF_ROUTE ---
    # The tofu runner's route defaults to target (review, p0g): an unset or empty FF_ROUTE gives target. The cylinder runner keeps effort.
    FF_ROUTE = effort_model.resolve_ff_route(os.environ.get("FF_ROUTE") or "target")
# --- 두부 전용 end: FF_ROUTE ---
except ValueError as e:
    raise SystemExit(str(e))
# the arm armature and the solver's position iterations (2026-11-14; p6 chose 0.01 kg·m² and 32, the coordinator accepted it; the
# default adoption is confirmed by the cylinder regression, _smoke_p0f). An invalid value refuses the run.
try:
    ARM_ARMATURE = drive_settings.resolve_armature(os.environ.get("ARM_ARMATURE"))
    SOLVER_POS_ITER = drive_settings.resolve_pos_iter(os.environ.get("SOLVER_POS_ITER"))
except ValueError as e:
    raise SystemExit(str(e))
KNIFE_EDGE_X = 0.050  # research 1: the straight edge midpoint along the blade (knife frame)
# --- 두부 전용 begin: knife blade samples ---
KNIFE_BLADE_KFRAME = knife_blade.load_blade_samples(Path(__file__).resolve().parent / "clearance_points.npz")  # the blade samples (C2)
# --- 두부 전용 end: knife blade samples ---
FRONT_HORIZONTAL = np.array([0.0, -1.0, 0.0])  # from the board centre, toward the viewer (between the arms)
FRONT_FOCAL_MM = 24.0
FRONT_FILL_MAX = 0.75  # the larger of the frame fills: the search keeps the smaller one as large as it can
GRIPPER_LINKS = ["Gripper_Base_v1_1", "Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1", "ST3215_8_v1_1"]  # the occluders
ZERO = [0.0] * 7
ARM_CONTACT_N = 0.5  # a left-arm contact with the right arm or the knife above this force is an arm collision (N)
# --- 두부 전용 begin: dart tau ---
DART_TAU_S, DART_CLIP_M, DART_DT = 0.5, 0.025, 0.1  # the knot spacing is 0.5 s (design 4; 0.3 before C4c), the cut 25 mm, the tick time
# --- 두부 전용 end: dart tau ---
# --- 두부 전용 begin: layout pin ---
LAYOUT_PIN = t2_layout.load_pinned_layout()  # the pinned T2 layout (its sha256 pin is in t2_layout)
# --- 두부 전용 end: layout pin ---
SEED = int(os.environ.get("SEED", "0"))
SIGMA_MM = float(os.environ.get("SIGMA_MM", "0"))
# boundary tests only: fix the cut position or the threshold instead of drawing them from the seed (the json says so)
CUT_MM_OVERRIDE = os.environ.get("CUT_MM")
FORCE_PER_MM_OVERRIDE = os.environ.get("FORCE_PER_MM_N")
THRESHOLD_RANGE_N_MM = (0.35, 0.645)  # milestone 2 draws each episode's force_per_mm_n from this range, per seed
PRE_GRASP_LIFT_M = 0.06
# P0-7 (revised): the start settle, in physics steps (120 Hz). The first check is at SETTLE_MIN_STEPS, then every
# effort_model.SETTLE_CHECK_STEPS; a start that has not converged by SETTLE_MAX_STEPS refuses the episode (see settle_start).
SETTLE_MIN_STEPS, SETTLE_MAX_STEPS = 60, 300
# --- 두부 전용 begin: press phases ---
# the T2 phases: the plan_both names; the press's ticks are the controller's (None), the R ticks are the plan's (the counts are the plan's)
PHASES = ((0, "S0", 3), (1, "P1", 15), (2, "P2a", None), (3, "P2s", 3), (4, "P2b", None), (5, "P4", None), (6, "R1", 15), (7, "R2", 10),
          (8, "R3", 3), (9, "R3b", 13), (10, "R4", 15), (11, "L5", 15))
PRESS_TICKS_CAP_OVERRIDE = None  # T2: the controller's own tick caps (press_control_mpm.Plan); no override
PRESS_K_NMM = None  # T2: the controller's own stiffness; the batch's measured value is not used
# --- 두부 전용 end: press phases ---
# --- 두부 전용 begin: left kp switch env ---
# the left arm's drive stiffness for this episode (the code lead's kp 20 switch, design 1.4 and 5.9): unset is the default 80 for both arms, the
# switch is off and nothing is set in the simulator; TOFU_LEFT_KP=20 is the batch's kp 20. Refused here, before the simulator boots, when not positive.
try:
    ARM_GAINS = effort_model.arm_gains(os.environ.get("TOFU_LEFT_KP"))
except ValueError as _gains_err:
    raise SystemExit(f"refused: TOFU_LEFT_KP {os.environ.get('TOFU_LEFT_KP')!r} is not a positive number ({_gains_err})")
# --- 두부 전용 end: left kp switch env ---
# --- 두부 전용 begin: montage ---
MONTAGE_PHASES = ("S0", "P1", "PRESS", "R3", "L5")  # the five ticks the coordinator reviews: the first tick of each of these phases (C6)
# --- 두부 전용 end: montage ---


def cart_path(p0, R0, p1, R1, n):
    """n poses from (p0, R0) to (p1, R1), the first after one step: positions lerp, rotations slerp about the relative rotation."""
    rv = Rot.from_matrix(R0.T @ R1).as_rotvec()
    return [(p0 + (k / n) * (p1 - p0), R0 @ Rot.from_rotvec((k / n) * rv).as_matrix()) for k in range(1, n + 1)]


def mat(pos, quat_xyzw):
    M = np.eye(4)
    M[:3, :3] = Rot.from_quat(quat_xyzw).as_matrix()
    M[:3, 3] = pos
    return M


def look_at_quat(eye, target, up=(0.0, 0.0, 1.0)):
    """Orientation (xyzw) of a camera at ``eye`` looking at ``target``; a camera looks down its local -z."""
    z = -(np.asarray(target, float) - np.asarray(eye, float))
    z = z / np.linalg.norm(z)
    x = np.cross(np.asarray(up, float), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return Rot.from_matrix(np.column_stack([x, y, z])).as_quat()


def pack(qL, gL, qR, gR):
    """The 16-entry command: [L q1..q7, L gear, R q1..q7, R gear]."""
    return np.array([*qL, gL, *qR, gR], dtype=np.float64)


def repo_state():
    """The commit and a hash of the diff. Refuses when a tracked file differs from HEAD: the record must match the code."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(WORKTREE), *args], text=True)

    dirty = git("status", "--porcelain", "--untracked-files=no").strip()
    if dirty:
        raise SystemExit("refused: tracked files differ from HEAD (commit or stash them first):\n" + dirty)
    diff = git("diff", "HEAD")
    return {"commit": git("rev-parse", "HEAD").strip(), "describe": git("describe", "--always", "--dirty").strip(),
            "diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest()}


def project_fill(points, eye, R_cam, focal_px, cx, cy):
    """The fraction of the frame the points' projected box fills: (width, height)."""
    pc = (np.asarray(points) - eye) @ R_cam  # camera coordinates, looking down -z
    depth = -pc[:, 2]
    u = cx + focal_px * pc[:, 0] / depth
    v = cy - focal_px * pc[:, 1] / depth
    return (u.max() - u.min()) / (2 * cx), (v.max() - v.min()) / (2 * cy)


def _read_armature(robot, idx):
    """The armature (kg·m²) of the joints at the DOF indices idx, read back from the articulation view."""
    v = robot._articulation_view.get_armatures(joint_indices=idx)
    v = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
    return [round(float(x), 9) for x in np.asarray(v, dtype=float).reshape(-1)]


def _read_solver(robot):
    """The solver's position and velocity iteration counts, read back from the articulation."""
    pos = int(float(np.asarray(robot.solver_position_iteration_count).reshape(-1)[0]))
    vel = int(float(np.asarray(robot.solver_velocity_iteration_count).reshape(-1)[0]))
    return pos, vel


def _self_collision_flag(robot):
    """The self-collision switch as the articulation's USD attribute carries it, or None when the simulator does not give it."""
    try:
        import omnigibson.lazy as lazy
        v = lazy.isaacsim.core.utils.prims.get_prim_property(robot.articulation_root_path,
                                                             "physxArticulation:enabledSelfCollisions")
        return None if v is None else bool(v)
    except Exception:  # noqa: BLE001 - recorded as unreadable, not raised
        return None


def main():
    import simfoundry
# --- 두부 전용 begin: start provenance ---
    assert WORKTREE in Path(simfoundry.__file__).resolve().parents
    import t2_start_guard  # the solver files this run loads: each path and md5 is checked against its pin before OmniGibson is imported
    PROVENANCE = t2_start_guard.provenance(WORKTREE)
    t2_start_guard.check(PROVENANCE, t2_start_guard.SOLVER_PINS, WORKTREE)
    import t2_early_notes  # the run's early notes (run_notes.json): merged as each kept-prop record and G1 group is read
# --- 두부 전용 end: start provenance ---
    state = repo_state()  # before anything is built: a dirty tree is refused here
# --- 두부 전용 begin: layout pin check ---
    layout_pinned = t2_layout.load_pinned_layout()  # the pin is checked before anything is built
# --- 두부 전용 end: layout pin check ---
# --- 두부 전용 begin: wrist mount pin ---
    # the wrist mounts come from their pinned file after the layout pin check and before the simulator is made (B7): a file that is not the
    # pinned one, or a missing file, refuses the episode before anything is built. The T2 mount is the real 34 mm mount; the driver reads
    # this exit as a crash and stops the batch.
    try:
        wrist_pinned = wm.load_pinned_fixed_mounts(WRIST_MOUNT_PATH, WRIST_MOUNT_SHA256)
    except (OSError, ValueError) as err:
        raise SystemExit(f"refused: the T2 wrist mount file {WRIST_MOUNT_PATH} cannot be used ({err})")
    wrist_in_use = WRIST_MOUNTS_FILE if WRIST_MOUNTS_FILE is not None else wrist_pinned  # a guard-only override replaces the mounts in use
    ASSET_GUARD = t2_asset_guard.guard()  # the kept objects, the pins and the data root: set before the import below, so OmniGibson reads
    #   the kitchen's assets (the run used to set it after the scene was built)
    if os.environ.get("T2_DRY_RUN") == "1":  # a dry run stops here, before OmniGibson is imported; the pinned inputs above were read
        print("dry run ok: the pinned inputs were read; omnigibson in sys.modules: " + str("omnigibson" in sys.modules), flush=True)
        return
    print("t2-phase: start guard passed (pinned inputs read, solver provenance checked)", flush=True)
# --- 두부 전용 end: wrist mount pin ---
    import omnigibson as og
    import omnigibson.lazy as lazy
    import simfoundry.robots  # noqa: F401
    import torch as th
    from omnigibson.macros import gm
    from omnigibson.objects.primitive_object import PrimitiveObject
    from omnigibson.objects.usd_object import USDObject

    from simfoundry.cutting import rule

    gm.ENABLE_TRANSITION_RULES = True  # before the scene loads: the rule is a transition rule
    rule.configure(pieces_dir=str(OUT / "pieces"))
# --- 두부 전용 begin: batch reading ---
    import t2_episode_loop  # the loop's helpers: the plan's phases and the press-plan locals (block press plan and targets)
    lay = t2_layout.load_t2_layout()  # the batch reading: the T2 layout, checked on load
    layout_sha256 = lay["layout_sha256"]  # the pinned layout file's sha256, as the json names it
    CORNER = 64  # the pinned plan's corner (the default of t2_episode_loop.v1_plan)
    LEFT_GEAR = t2_layout.left_gear_of_rows(t2_layout.load_plan_rows(CORNER, "top")[0])  # the left jaws' closed gear: one value on every tick
# --- 두부 전용 end: batch reading ---
# --- 두부 전용 begin: episode draws ---
    episode_draws = {"corner": CORNER, "source": "plan_both"}  # T2: the pinned plan's corner is the input; no seed draw
    force_per_mm_n = float(FORCE_PER_MM_OVERRIDE) if FORCE_PER_MM_OVERRIDE else None  # T2: the press band, not a per-mm force
# --- 두부 전용 end: episode draws ---



    cams_cfg = []
    for n in ("front", "wrist_left", "wrist_right"):
        cams_cfg.append({"sensor_type": "VisionSensor", "name": n, "modalities": ["rgb"],
                         "sensor_kwargs": {"image_height": IMG, "image_width": IMG, "clipping_range": [0.01, 20.0]},
                         "position": [0.0, 0.0, 0.5], "orientation": [0.0, 0.0, 0.0, 1.0]})
# --- 두부 전용 begin: O environment ---
    print("t2-phase: omnigibson imported and the cutting rule configured", flush=True)
    import t2_scene_apply  # the kitchen scene (EPISODE_T2_SCENE_APPLY.md): the asset guard, the edited scene JSON, the two ElRobots
    env = t2_scene_apply.make_env(og, cams_cfg, USD3, layout_pinned[0])
    print("t2-phase: environment created", flush=True)
    cams = {n: env.external_sensors[n] for n in ("front", "wrist_left", "wrist_right")}
    print("t2-phase: cameras created", flush=True)
    env.reset(get_obs=False)  # no physics step here (reset's default steps once): the robots go on the plan's bases after it, then the guards
# --- 두부 전용 end: O environment ---
# --- 두부 전용 begin: tofu look ---
    # the solver modules are imported here, after the simulator is up (make_env has returned: Kit's own warp is bound from here on). Their
    # pre-Kit record (t2_start_guard.provenance: find_spec and the md5) is confirmed against the file each import loaded (confirm_after_kit).
    # An import before Kit binds the pip warp and shadows Kit's (the slot 1 failure, 4656d5e), so this is the only place they are imported.
    import t2_mpm_tofu
    t2_start_guard.confirm_after_kit(PROVENANCE)
    # the provenance is written now, before the run can stop: the solver files it loaded are on record even when a later step refuses
    t2_start_guard.write_provenance_record(CAMERA_GUARD_ONLY, OUT_DIR, OUT, NAME, t2_start_guard.run_record(
        PROVENANCE, WORKTREE, WRIST_MOUNT_PATH, WRIST_MOUNT_SHA256, os.environ, sys.modules.get("omnigibson")))
    import t2_mem  # the memory markers: the RSS at marked points, printed only (t2_mem.py; never a result)
    # the food's look (T2): the MPM food is drawn as FoodPoints, one sphere per particle, in the cut-face colour of the render module
    from simfoundry.cutting.render import CUT_RGB
    FOOD_CUT_RGB = [float(v) for v in CUT_RGB]
    TOFU_MATERIAL = {"food": "mpm", "material": "FIRM_TOFU", "dx_m": t2_mpm_tofu.DX_M, "interior_color": FOOD_CUT_RGB}
# --- 두부 전용 end: tofu look ---
    scene = env.scene
    cut_rule = rule.get_cutting_rule(scene)
    assert cut_rule is not None, "the cutting rule is not registered"
# --- 두부 전용 begin: O robots placement ---
    robots = {r.name: r for r in env.robots}
    right, left = robots["right_arm"], robots["left_arm"]
    scene_reading = t2_scene_apply.place_robots(scene, right, left, layout_pinned[0])  # the plan's bases, the start guards, the background's reading
    print("t2-phase: robots placed on their bases", flush=True)
    t2_mem.mark("robots placed")
# --- 두부 전용 end: O robots placement ---
    try:
        time_base_rec = time_base.check_time_base(float(og.sim.get_physics_dt()), float(og.sim.get_sim_step_dt()))
    except ValueError as e:
        raise SystemExit(f"refused: {e}")
    steps_per_tick = time_base_rec["steps_per_tick"]
    # the re-arm clock counts og.sim.current_time: one physics step must advance it by one physics step, or the knife would
    # re-arm at the wrong time (or never). Checked once here, and recorded.
    t_before = float(og.sim.current_time)
    og.sim.step_physics()
    clock_step = float(og.sim.current_time) - t_before
    if abs(clock_step - time_base_rec["physics_dt_s"]) > 1e-6:
        raise SystemExit(f"refused: og.sim.current_time advances {clock_step:.9f} s per physics step, not "
                         f"{time_base_rec['physics_dt_s']:.9f} s; the knife re-arm clock would be wrong")
    time_base_rec["sim_clock_step_s"] = clock_step
    for r in (right, left):
        r.control_enabled = False
# --- 두부 전용 begin: knife declaration ---
    from simfoundry.cutting import knife_asset  # the knife's cutting entry, which declares the blade's straight edge (coder 1's 6cfb6a2)
    knife = USDObject(name="knife", usd_path=t2_asset_guard.ROBOT_PINS["knife_usd"][0], fixed_base=False,
                      cutting=dict(knife_asset.CUTTING_SPEC))  # a copy: the rule measures each cut along edge_axis, not the longest vertex axis
# --- 두부 전용 end: knife declaration ---
# --- 두부 전용 begin: O scene loop ---
    scene_boxes = t2_scene_apply.scene_objects(layout_pinned[0])  # the cart and the pedestals of the plan (the board is the scene's own object)
    for o in (*scene_boxes, knife):
        scene.add_object(o)
# --- 두부 전용 end: O scene loop ---
    og.sim.step()
# --- 두부 전용 begin: O scene placement ---
    FIXED_PLAN = t2_scene_apply.fixed_bodies(layout_pinned[0])  # the kept props, fixed in memory: their planned poses (the checks compare to them)
    t2_early_notes.merge(OUT, {"fixed_bodies": FIXED_PLAN}, "fixed_bodies", guard_only=CAMERA_GUARD_ONLY)  # written as soon as it is planned
    KEPT_POSE_RECORD = {"after the first physics step": t2_scene_apply.check_kept_poses(scene, FIXED_PLAN, "after the first physics step")}
    t2_early_notes.merge(OUT, {"kept_poses": KEPT_POSE_RECORD}, "kept_poses after the first physics step", guard_only=CAMERA_GUARD_ONLY)
    t2_scene_apply.place_boxes(scene_boxes, layout_pinned[0])
    board = t2_scene_apply.board_object(scene)  # the cutting board, the scene's own object (its pose came from the JSON); the ports read it
# --- 두부 전용 end: O scene placement ---
    scene.transition_rule_api.refresh_all_rules()
# --- 두부 전용 begin: knife contact log ---
    t2_mem.mark("after scene refresh")
    # the knife's contacts at the collider level (the code lead's (a2) review); in T2 with the board and the arms, the MPM food having no PhysX piece.
    # tell the blade from the bolster and the handle, so the PhysX contact report is read as the cutting rule's BladeContactMonitor reads it: a
    # pre-step event counts the physics step, and each contact keeps the step it came from. The subscriptions are dropped at the episode's end
    # (knife_log.closed); a failure to subscribe is named in record_errors and leaves the knife's contacts unchecked.
    from knife_contacts import KnifeContactLog  # the pure log of those contacts (coder 2, 2026-11-14)
    knife_colliders = {}  # collider path id -> prim path, for the knife's collision meshes (blade, bolster, handle)
    for knife_link in knife.links.values():
        for knife_mesh in knife_link.collision_meshes.values():
            knife_colliders[int(lazy.pxr.PhysicsSchemaTools.sdfPathToInt(knife_mesh.prim_path))] = str(knife_mesh.prim_path)
    knife_log = KnifeContactLog(knife_colliders, time_base_rec["physics_dt_s"],
                                lost_type=lazy.omni.physx.bindings._physx.ContactEventType.CONTACT_LOST)
    knife_log_state = {"step": -1, "recording": False}  # the episode's physics step the contacts being reported belong to (recording: set by physics_step)

    def pose_matrix(obj):
        """An object's world pose as a 4x4 matrix, from its position and its xyzw quaternion as the simulator gives them."""
        p, q = obj.get_position_orientation()
        return mat(np.asarray([float(v) for v in p]), np.asarray([float(v) for v in q]))

    def on_knife_pre_step(dt):
        if knife_log_state["recording"]:  # only the episode's own steps are counted: the counter is then the step's index in geom_steps
            knife_log_state["step"] += 1

    def on_knife_contacts(headers, data):
        knife_log.on_events(headers, data, knife_log_state["step"])

    knife_subs = []
    try:
        knife_subs = [lazy.omni.physx.get_physx_interface().subscribe_physics_on_step_events(fn=on_knife_pre_step, pre_step=True, order=0),
                      lazy.omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_knife_contacts)]
    except Exception as err:  # noqa: BLE001 - the knife's contacts are then unchecked, and the record names why
        knife_log.note_error("knife_contact_subscription", err)
    t2_mem.mark("after knife contacts")
# --- 두부 전용 end: knife contact log ---

    dR = {n: int(right.joints[n].dof_indices[0]) for n in right.joints.keys()}
    dL = {n: int(left.joints[n].dof_indices[0]) for n in left.joints.keys()}
    idxR = th.tensor([dR[n] for n in ARM + [JAW_1, JAW_2]], dtype=th.long)
    idxL = th.tensor([dL[n] for n in ARM + [JAW_1, JAW_2]], dtype=th.long)
    # the arm joints' armature and the solver's position iterations, set now that the robots exist, and read back into the json.
    # The jaws keep armature 0 (drive_settings.JAWS_NOTE); ARM_ARMATURE 0 reproduces the coupled conditioning of the earlier episodes.
    arm_read, jaws_read = {}, {}
    for side, robot_, dd in (("right", right, dR), ("left", left, dL)):
        arm_idx = th.tensor([dd[n] for n in ARM], dtype=th.long)
        jaw_idx = th.tensor([dd[JAW_1], dd[JAW_2]], dtype=th.long)
        robot_._articulation_view.set_armatures(th.tensor([[ARM_ARMATURE] * 7], dtype=th.float), joint_indices=arm_idx)
        robot_.solver_position_iteration_count = SOLVER_POS_ITER
        arm_read[side] = _read_armature(robot_, arm_idx)
        jaws_read[side] = _read_armature(robot_, jaw_idx)
    solver_pos, solver_vel = _read_solver(right)
    self_flag = _self_collision_flag(right)
    solver_info = press_control.solver_record(solver_pos, solver_vel, float(og.sim.get_physics_dt()), self_flag)
    solver_info["self_collisions_read"] = self_flag
    solver_info["position_iterations_set"] = SOLVER_POS_ITER
    solver_info["left_arm_read_back_position_velocity"] = list(_read_solver(left))

    def drive_readback():
        """The stiffness, damping and max_effort of the arm joints and the jaws, both arms, as the simulator reports them (K3). Read
        only: the physics does not change."""
        return {side: {jn: {"stiffness": float(robot_.joints[jn].stiffness), "damping": float(robot_.joints[jn].damping),
                            "max_effort": float(robot_.joints[jn].max_effort)} for jn in ARM + [JAW_1, JAW_2]}
                for side, robot_ in (("left", left), ("right", right))}

# --- 두부 전용 begin: left kp switch ---
    # the arms' gains in force for this episode: with the switch off (the default) nothing is set, and every feedforward split, torque model and
    # settle check below uses the same 80 and 5 as before. With TOFU_LEFT_KP the left arm's joints get the stiffness and the damping (5·sqrt(kp/80))
    # here, before the start readback, so the readback's "unchanged" check compares the gains in force. The right arm keeps 80 and 5 in both cases.
    LEFT_KP, LEFT_KD = ARM_GAINS["left"]["kp"], ARM_GAINS["left"]["kd"]
    RIGHT_KP, RIGHT_KD = ARM_GAINS["right"]["kp"], ARM_GAINS["right"]["kd"]
    if LEFT_KP != effort_model.ARM_KP_NM_PER_RAD:
        for jn in ARM:
            left.joints[jn].stiffness = LEFT_KP
            left.joints[jn].damping = LEFT_KD
    KP_VECTOR = np.array([LEFT_KP] * 7 + [RIGHT_KP] * 7)  # the settle check's kp per joint: the left seven, then the right seven
# --- 두부 전용 end: left kp switch ---
    DRIVE_START = drive_readback()  # after the armature and solver settings, before the episode
    LOW = np.array([float(left.joints[n].lower_limit) for n in ARM])
    HIGH = np.array([float(left.joints[n].upper_limit) for n in ARM])
    LOW_R = np.array([float(right.joints[n].lower_limit) for n in ARM])
    HIGH_R = np.array([float(right.joints[n].upper_limit) for n in ARM])

    def teleport(robot, index, vals):
        t = th.tensor([[*vals]], dtype=th.float)
        robot.set_joint_positions(t, indices=index, drive=True)
        robot.set_joint_positions(t, indices=index, drive=False)
        # a teleport keeps the joints' velocities, and the IK probes leave one that carries into the start (P0-7)
        robot.set_joint_velocities(th.zeros_like(t), indices=index, drive=False)

    def gravity(robot, dd):
        g = robot._articulation_view.get_generalized_gravity_forces()[0]
        return [float(g[dd[n]]) for n in ARM]

    def knife_ff(robot, dd):
        """The knife's weight as the arm's feedforward: knife_feedforward.knife_gravity_term, times KNIFE_FF_SCALE."""
        _, q_G = robot.links["Gripper_Base_v1_1"].get_position_orientation()
        term = knife_feedforward.knife_gravity_term(robot._articulation_view, [dd[n] for n in ARM],
                                                    gripper_base_quat_xyzw=[float(v) for v in q_G])
        return [KNIFE_FF_SCALE * v for v in term]

    def jaws(gear):
        j = GEAR_M_PER_RAD * float(gear)
        return -j, j

    def tool_pose(robot):
        p, q = robot.links["tool_frame"].get_position_orientation()
        return np.array([float(v) for v in p]), np.array([float(v) for v in q])

    def set_arm_q(robot, index, q, gear):
        """Put an arm's joints at q (gripper at ``gear``) and let one physics step update the poses: forward kinematics."""
        teleport(robot, index, [*q, *jaws(gear)])
        og.sim.step_physics()

    def set_left_q(q):
# --- 두부 전용 begin: left gear set ---
        set_arm_q(left, idxL, q, LEFT_GEAR)  # the left jaws stay closed at the layout's gear (C6): no open-gear pose
# --- 두부 전용 end: left gear set ---

    def control_pose(robot):
        """The controlled point and its rotation: the left tool frame, or the right knife's edge midpoint (the knife is rigid
        to the right Gripper_Base, so the point is fixed in that frame)."""
        if robot is left:
            p, qq = tool_pose(left)
            return p, Rot.from_quat(qq).as_matrix()
        # The knife is a separate body that lags the wrist for a step after a teleport: the IK reads the wrist link and the mount (K1).
        gp, gq = robot.links["Gripper_Base_v1_1"].get_position_orientation()
        K = mat([float(v) for v in gp], [float(v) for v in gq]) @ T_G_KNIFE
        return (K @ np.array([KNIFE_EDGE_X, 0.0, 0.0, 1.0]))[:3], K[:3, :3]

    def arm_jacobian(robot, dd):
        """The 6 x 7 Jacobian of the controlled point, from the Gripper_Base body's Jacobian."""
        view = robot._articulation_view
        gi = list(view._body_names).index("Gripper_Base_v1_1")
        J = view.get_jacobians()[0][gi].cpu().numpy()
        Jv, Jw = J[:3, :], J[3:, :]
        pG, _ = robot.links["Gripper_Base_v1_1"].get_position_orientation()
        pC, _ = control_pose(robot)
        r = pC - np.array([float(v) for v in pG])
        Sr = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
        return np.vstack([Jv - Sr @ Jw, Jw])[:, [dd[n] for n in ARM]]

    def solve_ik(robot, index, dd, lo, hi, q0, p_goal, R_goal, gear, iters=80, lam=0.02, q_ref=None):
        """Damped least squares on the controlled point's pose, warm-started at q0 and kept inside the joint limits.

        q_ref (optional): the clean command. A null-space pull keeps the solution on its branch, so a small offset moves
        the command a little rather than jumping to another joint configuration with the same hand pose; each step is
        capped at 0.1 rad per joint.
        """
        q = np.clip(np.asarray(q0, dtype=np.float64), lo, hi)
        for _ in range(iters):
            set_arm_q(robot, index, q, gear)
            p, R = control_pose(robot)
            e_p = p_goal - p
            e_r = Rot.from_matrix(R_goal @ R.T).as_rotvec()
            if np.linalg.norm(e_p) < 1e-4 and np.linalg.norm(e_r) < 2e-3:
# --- 두부 전용 begin: sim IK break ---
                break
# --- 두부 전용 end: sim IK break ---
            J = arm_jacobian(robot, dd)
            e = np.concatenate([e_p, e_r])
            Jp = J.T @ np.linalg.inv(J @ J.T + lam ** 2 * np.eye(6))
            dq = Jp @ e
            if q_ref is not None:
                dq = dq + (np.eye(7) - Jp @ J) @ (0.5 * (np.asarray(q_ref, dtype=np.float64) - q))
            q = np.clip(q + np.clip(dq, -0.1, 0.1), lo, hi)
        set_arm_q(robot, index, q, gear)
        p, R = control_pose(robot)
        resid = (float(np.linalg.norm(p_goal - p)) * 1000,
                 float(np.linalg.norm(Rot.from_matrix(R_goal @ R.T).as_rotvec())))
        return q, resid

    def ik_left(q0, p, R):
        return solve_ik(left, idxL, dL, LOW, HIGH, q0, p, R, 0.0)

    def ik_right(q0, p, R):
        return solve_ik(right, idxR, dR, LOW_R, HIGH_R, q0, p, R, GEAR_CLOSED)

    # ---- the set-up, before any tick: the grasp point, the layout's cut point, the front camera, the left arm's path -----
    teleport(right, idxR, [*ZERO, *jaws(GEAR_CLOSED)])
# --- 두부 전용 begin: left gear setup ---
    teleport(left, idxL, [*ZERO, *jaws(LEFT_GEAR)])  # the jaws closed from the first tick (C6)
# --- 두부 전용 end: left gear setup ---
    # The knife is parked far away through the planning and the set-up (review K2): the IK, the camera framing and the left arm's
    # path never see it, and it joins the wrist once, in the attach block before the start settle. The collision filter against the
    # wrist links is set up here, before the knife is parked, as before.
# --- 두부 전용 begin: knife park point ---
    t2_mem.mark("after left kp, gear, IK")
    PARK_CLEARANCE_MIN_M = 0.2  # m: the least distance of the park point from every collision body (the G1 item park_clearance_m)
    rig = t2_runtime.RigKitchen.from_cart(json.loads(t2_kitchen.CART_FILE.read_bytes()))  # the rig frame of the constants to the kitchen
    PARK_POS = rig.point(np.array([3.0, 3.0, 3.0]))  # m, kitchen: the rig frame's (3, 3, 3) = (2.7711, 2.7484, 3.0710), far from every body; the knife
    # rests here, gravity off, until the attach block
    park_names, park_boxes = t2_run_readings.park_check_bodies(list(scene.objects) + [left, right], str(knife.name))  # every collision body of the scene
    park_clearance_m = t2_run_readings.nearest_aabb_distance_m(PARK_POS, park_boxes)
    park_refusal = t2_run_readings.park_refusal(park_names, park_boxes, PARK_POS, PARK_CLEARANCE_MIN_M)  # the knife would rest inside a body
    if park_refusal is not None:  # refused before the first park
        raise SystemExit(park_refusal)
    t2_mem.mark("after park check")
# --- 두부 전용 end: knife park point ---

    def park_knife():
        """The knife at rest far away, gravity off (review K2)."""
        knife.set_position_orientation(position=th.tensor(PARK_POS, dtype=th.float),
                                       orientation=th.tensor([0.0, 0.0, 0.0, 1.0], dtype=th.float))
        knife.set_linear_velocity(th.zeros(3, dtype=th.float))
        knife.set_angular_velocity(th.zeros(3, dtype=th.float))
        knife.root_link.disable_gravity()

    frel = lazy.pxr.UsdPhysics.FilteredPairsAPI.Apply(og.sim.stage.GetPrimAtPath(knife.root_link.prim_path)).GetFilteredPairsRel()
    for jn in ATTACH_FILTER_LINKS:
        frel.AddTarget(lazy.pxr.Sdf.Path(right.links[jn].prim_path))
    park_knife()
    for _ in range(30):
        og.sim.step_physics()

# --- 두부 전용 begin: press camera point ---
    t2_mem.mark("after park physics (30 steps)")
    # the press (C6, T2): the layout's left press pose: the press point and the joints the layout pins (t2_layout), no CPU plan of its own
    kin_robot = elrobot_kin.Robot()
    p_press_cam = np.asarray(lay["layout"]["left_press"]["press_point_world_m"], dtype=float)  # the reader's left_press sits under "layout"
    q_press_plan = np.asarray(lay["layout"]["left_press"]["q_left_press"], dtype=float)
# --- 두부 전용 end: press camera point ---
    # the right tool at the cut's first pose, for the front camera's framing
    og.sim.step_physics()
    p_right_h30, _ = tool_pose(right)
    teleport(right, idxR, [*ZERO, *jaws(GEAR_CLOSED)])

    # the front camera: aimed at the board's centre from between the arms, the distance fitted to a 70 % frame fill
    cam_front = cams["front"]
    cam_front.focal_length = FRONT_FOCAL_MM
    ap_h = float(cam_front.horizontal_aperture)
    focal_px = IMG * FRONT_FOCAL_MM / ap_h  # square pixels at 224 × 224
    cx = cy = IMG / 2.0
    frame_points = np.array([[x, y, z] for x in (-0.15, 0.15) for y in (0.05, 0.31) for z in (BOARD_TOP_Z,)]
# --- 두부 전용 begin: press camera frame ---
                            + [p_press_cam, p_right_h30])
    frame_points = np.vstack([rig.point(frame_points[:5]), frame_points[5:]])  # the simulator's tool point (index 5) is kitchen already
    board_centre_k = rig.point(BOARD_CENTRE)  # the board's centre in the kitchen: the search below and the front camera's fit use it
# --- 두부 전용 end: press camera frame ---
# --- 두부 전용 begin: press camera search ---
    # the search: for each elevation, the distance at which the larger fill reaches FRONT_FILL_MAX; keep the elevation whose
    # smaller fill is largest, so the board, the stand-in and both tools fill the frame as evenly as this lens allows
    best = None
    for elev_deg in range(20, 81, 2):
        el = np.radians(elev_deg)
        direction = np.array([FRONT_HORIZONTAL[0] * np.cos(el), FRONT_HORIZONTAL[1] * np.cos(el), np.sin(el)])
        lo, hi = 0.05, 3.0
        for _ in range(50):
            d = 0.5 * (lo + hi)
            eye = board_centre_k + d * direction
            R_cam = Rot.from_quat(look_at_quat(eye, board_centre_k)).as_matrix()
            fw, fh = project_fill(frame_points, eye, R_cam, focal_px, cx, cy)
            if max(fw, fh) > FRONT_FILL_MAX:
                lo = d
            else:
                hi = d
        eye = board_centre_k + hi * direction
        R_cam = Rot.from_quat(look_at_quat(eye, board_centre_k)).as_matrix()
        fw, fh = project_fill(frame_points, eye, R_cam, focal_px, cx, cy)
        if best is None or min(fw, fh) > best["min_fill"]:
            best = {"elevation_deg": elev_deg, "eye": eye, "fill_width": fw, "fill_height": fh, "min_fill": min(fw, fh)}
    front_eye = best["eye"]
    front_quat = look_at_quat(front_eye, board_centre_k)
    cam_front.set_position_orientation(position=th.tensor(front_eye, dtype=th.float),
                                       orientation=th.tensor(front_quat, dtype=th.float))
    front_fit = {"eye_m": front_eye.tolist(), "target_m": board_centre_k.tolist(), "focal_length_mm": FRONT_FOCAL_MM,
                 "horizontal_aperture_mm": ap_h, "elevation_deg": best["elevation_deg"],
                 "fill_width": round(best["fill_width"], 3), "fill_height": round(best["fill_height"], 3),
                 "fill_rule": "the larger fill at %.2f, the elevation that balances the two fills best" % FRONT_FILL_MAX,
                 "points": "board top corners, the stand-in's ends and sides, both tool points"}
    t2_mem.mark("after front camera search")
# --- 두부 전용 end: press camera search ---

    # one integer per arm, from SeedSequence([seed, 0xDA27, arm]) (left arm 0, right arm 1): distinct across seeds and arms
    dart_seed = {arm: int(np.random.SeedSequence([SEED, tofu_dart.RNG_TAG, arm]).generate_state(1)[0]) for arm in (0, 1)}

    def lerp_q(a_q, b_q, n):
        a_q, b_q = np.asarray(a_q, dtype=np.float64), np.asarray(b_q, dtype=np.float64)
        return [a_q + (k / n) * (b_q - a_q) for k in range(1, n + 1)]

    def exec_with_offset(robot, index, dd, lo, hi, q_clean, off, gear):
        """The command of a tick: IK of the clean hand pose moved by the DART offset (x, y), warm-started at the clean command."""
        if not np.any(off):
            return np.asarray(q_clean, dtype=np.float64).copy(), (0.0, 0.0)
        set_arm_q(robot, index, q_clean, gear)
        p, R = control_pose(robot)
        return solve_ik(robot, index, dd, lo, hi, q_clean, p + np.array([off[0], off[1], 0.0]), R, gear, q_ref=q_clean)





    # the wrist cameras: one fixed mount each, in the Gripper_Base frame, chosen at a representative pose and kept
    for cam_name in ("wrist_left", "wrist_right"):
        cams[cam_name].focal_length = FRONT_FOCAL_MM
    focal_wrist = IMG * FRONT_FOCAL_MM / float(cams["wrist_left"].horizontal_aperture)
# --- 두부 전용 begin: wrist aperture read ---
    WRIST_APERTURE_MM = {n: float(cams[n].horizontal_aperture) for n in ("wrist_left", "wrist_right")}  # read, not set
# --- 두부 전용 end: wrist aperture read ---

    def link_boxes(robot, names):
        out = []
        for n in names:
            lo, hi = robot.links[n].aabb
            out.append((np.array([float(v) for v in lo]), np.array([float(v) for v in hi])))
        return out

    def all_link_boxes(robot):
        out = []
        for n in robot.links:
            try:
                out += link_boxes(robot, [n])
            except Exception:  # noqa: BLE001 - a link without collision geometry has no box
                continue
        return out

    def gripper_pose(robot):
        p, q = robot.links["Gripper_Base_v1_1"].get_position_orientation()
        return np.array([float(v) for v in p]), Rot.from_quat([float(v) for v in q]).as_matrix()

# --- 두부 전용 begin: left camera pose ---
    # the left camera: at the press pose (the layout's, T2, C6), aimed at the food's press point
    set_left_q(q_press_plan)
    # the CPU kinematics' tool point at the press pose against the simulator's tool frame (C6): the same frame, or the press's contact-face
    # offset (from the CPU kinematics) is not the simulator's
    tool_check_mm = float(np.linalg.norm(np.asarray(tool_pose(left)[0], dtype=float) - rig.point(tofu_plan.left_tool(kin_robot, q_press_plan)[0])) * 1000.0)
    t2_mem.mark("after plan read")
# --- 두부 전용 end: left camera pose ---
    G_l, R_l = gripper_pose(left)
# --- 두부 전용 begin: wrist mount left ---
    LEFT_MOUNT = wrist_in_use["left"]  # the T2 fixed mount (the real 34 mm mount, pinned at the layout check, block "wrist mount pin")
# --- 두부 전용 end: wrist mount left ---
    # the right camera: at the 80 mm bottom pose (h0), aimed at the cut point (the knife edge midpoint), the stand-in in view
    og.sim.step_physics()
    G_r, R_r = gripper_pose(right)
    # the knife is rigid to the right Gripper_Base, so the cut point is fixed in that frame (the knife edge midpoint)
    cut_world = (mat(G_r, Rot.from_matrix(R_r).as_quat()) @ T_G_KNIFE @ np.array([KNIFE_EDGE_X, 0.0, 0.0, 1.0]))[:3]
    # the knife's box is the box of the knife on the wrist: the knife is placed there at rest for one physics step, read, and parked
    # again (review K2; the knife is parked until the attach block)
    K_r = mat(G_r, Rot.from_matrix(R_r).as_quat()) @ T_G_KNIFE
    knife.set_position_orientation(position=th.tensor(K_r[:3, 3], dtype=th.float),
                                   orientation=th.tensor(Rot.from_matrix(K_r[:3, :3]).as_quat(), dtype=th.float))
    knife.set_linear_velocity(th.zeros(3, dtype=th.float))
    knife.set_angular_velocity(th.zeros(3, dtype=th.float))
    og.sim.step_physics()
    knife_lo, knife_hi = knife.root_link.aabb
    knife_box = [(np.array([float(v) for v in knife_lo]), np.array([float(v) for v in knife_hi]))]
    park_knife()
# --- 두부 전용 begin: wrist mount right ---
    RIGHT_MOUNT = wrist_in_use["right"]  # the T2 fixed mount (the real 34 mm mount, pinned at the layout check, block "wrist mount pin")
    t2_mem.mark("after wrist mounts")
# --- 두부 전용 end: wrist mount right ---
    if LEFT_MOUNT is None or RIGHT_MOUNT is None:
        raise SystemExit("refused: no fixed wrist mount meets the rule (outside the bodies, cut point in the central 40 %)")

    # back to the episode's start: the left arm at zero (the start settle runs once the tick functions exist, below)
# --- 두부 전용 begin: left gear start ---
    teleport(left, idxL, [*ZERO, *jaws(LEFT_GEAR)])  # the start pose's jaws: closed, as the press holds them (C6)
# --- 두부 전용 end: left gear start ---
    teleport(right, idxR, [*ZERO, *jaws(GEAR_CLOSED)])
    # the knife joins the wrist here, once, before the start settle (review K2): it was parked far away through the planning, so no
    # teleport during the planning dragged it through a joint. The arms are at zero with the knife free (gravity off); the knife goes
    # to Gripper_Base x T_G_KNIFE with zero velocity, gravity comes back on, and the joint is made (2026-11-14: the start-pose attach).
    knife_joint_path = "/World/knife_wrist_fixed_joint"
    knife_before = np.array([float(v) for v in knife.get_position_orientation()[0]])  # the parking place: not attached before
    if og.sim.stage.GetPrimAtPath(knife_joint_path).IsValid():  # no joint exists before this attach (review K2)
        og.sim.stage.RemovePrim(lazy.pxr.Sdf.Path(knife_joint_path))
    knife.root_link.disable_gravity()
    for _ in range(30):
        og.sim.step_physics()
# --- 두부 전용 begin: O knife start ---
    gp_s, gq_s = right.links["Gripper_Base_v1_1"].get_position_orientation()
    import t2_knife_start  # the two record-only G1 facts of this moment (t2_knife_start.py); read now, never raising
    knife_start_facts = t2_knife_start.read_at_start(right, dR, ARM, gp_s)
# --- 두부 전용 end: O knife start ---
    K_start = mat([float(v) for v in gp_s], [float(v) for v in gq_s]) @ T_G_KNIFE
    kq_s = Rot.from_matrix(K_start[:3, :3]).as_quat()
    knife.set_position_orientation(position=th.tensor(K_start[:3, 3], dtype=th.float), orientation=th.tensor(kq_s, dtype=th.float))
    knife.set_linear_velocity(th.zeros(3, dtype=th.float))
    knife.set_angular_velocity(th.zeros(3, dtype=th.float))
    og.sim.step_physics()
    knife.root_link.enable_gravity()
    fj_s = lazy.pxr.UsdPhysics.FixedJoint.Define(og.sim.stage, knife_joint_path)
    fj_s.CreateBody0Rel().SetTargets([lazy.pxr.Sdf.Path(right.links["Gripper_Base_v1_1"].prim_path)])
    fj_s.CreateBody1Rel().SetTargets([lazy.pxr.Sdf.Path(knife.root_link.prim_path)])
    fj_s.CreateLocalPos0Attr().Set(lazy.pxr.Gf.Vec3f(*[float(v) for v in T_G_KNIFE[:3, 3]]))
    qT_s = Rot.from_matrix(T_G_KNIFE[:3, :3]).as_quat()
    fj_s.CreateLocalRot0Attr().Set(lazy.pxr.Gf.Quatf(float(qT_s[3]), float(qT_s[0]), float(qT_s[1]), float(qT_s[2])))
    fj_s.CreateLocalPos1Attr().Set(lazy.pxr.Gf.Vec3f(0, 0, 0))
    fj_s.CreateLocalRot1Attr().Set(lazy.pxr.Gf.Quatf(1, 0, 0, 0))
    og.sim.step_physics()
    knife_attach = {"joint": knife_joint_path, "free_steps": 30, "parked_at_m": PARK_POS.tolist(),
                    "knife_moved_mm": round(float(np.linalg.norm(K_start[:3, 3] - knife_before)) * 1000.0, 3)}


# --- 두부 전용 begin: press plan and targets ---
    t2_mem.mark("after left gear start")
    # the press's plan (T2): the controller's Plan, and the plan_both rows of this corner (t2_layout.load_plan_rows), top and bound
    press_plan_obj = press_control_mpm.Plan()
    press_rows_top, press_names_top = t2_layout.load_plan_rows(CORNER, "top")
    press_rows_bound, press_names_bound = t2_layout.load_plan_rows(CORNER, "bound")
    t2_layout.plan_order_check()  # the order rule on every corner of the pinned plan, before the episode starts
# --- 두부 전용 end: press plan and targets ---
# --- 두부 전용 begin: camera guard ---
    KEPT_POSE_RECORD["before the camera guard"] = t2_scene_apply.check_kept_poses(scene, FIXED_PLAN, "before the camera guard")
    t2_early_notes.merge(OUT, {"kept_poses": KEPT_POSE_RECORD}, "kept_poses before the camera guard", guard_only=CAMERA_GUARD_ONLY)
    # The pre-start camera guard (B5; the coordinator's rule of 11-14). Before this seed's folder is made, the planned points of the front camera
    # and of both wrist cameras, at every physics step of the variants checked, keep CAMERA_CLEARANCE_MM from the scene's static surfaces and from
    # both arms and the knife, except that each camera leaves out its own mount body (camera_guard_arms.OWN_MOUNT_PARTS). A camera that does not
    # keep it refuses the seed (camera_clearance); a guard that raises stops the run, so no black stream is recorded. A normal run checks only the
    # variant it cuts with (top, at V_CUT_M_S, the speed rows of plan_rows_for_speed) and refuses on that alone. In a CAMERA_GUARD_ONLY run (B6)
    # top is checked at both allowed speeds and bound for information, the record is written, and the run ends with exit 0 instead of refusing.
    guard_results, guard_surfaces, guard_error = [], None, None
    guard_mounts = {camera_guard_arms.WRIST_LEFT: LEFT_MOUNT, camera_guard_arms.WRIST_RIGHT: RIGHT_MOUNT}
    guard_focal = {camera_guard_arms.WRIST_LEFT: IMG * FRONT_FOCAL_MM / WRIST_APERTURE_MM["wrist_left"],
                   camera_guard_arms.WRIST_RIGHT: IMG * FRONT_FOCAL_MM / WRIST_APERTURE_MM["wrist_right"]}
    try:
        t2_mem.mark("read_surfaces before")
        # the static surfaces: every visible gprim under /World, except the two robots and the knife, which the arms' clearance measures
        guard_soups, guard_surfaces = scene_surfaces.read_surfaces(og.sim.stage, root_path="/World",
                                                                   exclude_prefixes=(left.prim_path, right.prim_path, knife.prim_path))
        t2_mem.mark(f"read_surfaces after tris={t2_mem.triangles(guard_soups)}")
        guard_static = camera_clearance.StaticSurfaces(guard_soups)
        import exact_clearance  # T1 line 1235: the arms' and the knife's clearance on the collider hulls (the probe reads the same file)
        clearance = exact_clearance.ExactClearance(str(Path(__file__).resolve().parent / "collider_hulls.npz"), T_G_knife=T_G_KNIFE)
        guard_front = (np.asarray(front_eye, dtype=float), Rot.from_quat(front_quat).as_matrix(), focal_px)
        # the variants checked: the run's own cut (top at V_CUT_M_S, from the speed rows); a guard-only run checks top at each allowed speed and
        # bound, each result named by its speed so the record keeps both
        guard_cases = [("top", V_CUT_M_S)] if not CAMERA_GUARD_ONLY else [("top", v) for v in t2_cut_speed.ALLOWED_M_S] + [("bound", None)]
        for guard_name, guard_speed in guard_cases:
            guard_key = guard_name if guard_speed is None else f"{guard_name}@{guard_speed:.3f}"
            if guard_speed is None:
                guard_rows, guard_names = press_rows_bound, press_names_bound
            else:
                guard_rows, guard_names = t2_knife_path.plan_rows_for_speed(press_rows_top, press_names_top, guard_speed, robot=kin_robot,
                                                                            T_knife=T_G_KNIFE)
            guard_steps = plan_gap.two_arm_steps(np.asarray(guard_rows, dtype=float))
            shift_k = np.eye(4)
            shift_k[:3, 3] = rig.t  # the kinematics' base (BASE_WORLD_M) is in the rig frame; the surfaces and the cameras are the kitchen's
            guard_poses = [({n: shift_k @ M for n, M in PL.items()}, {n: shift_k @ M for n, M in PR.items()}, shift_k @ K)
                           for PL, PR, K in (plan_gap.arm_poses_and_knife(kin_robot, row, T_G_KNIFE) for row in guard_steps)]
            t2_mem.mark(f"check_variant {guard_key} before steps={len(guard_poses)}")
            guard_result = camera_guard_arms.check_variant(guard_key, guard_poses, front=guard_front, mounts=guard_mounts,
                                                           wrist_focal_px=guard_focal, phases=guard_names, static=guard_static,
                                                           clearance=clearance, width=IMG, height=IMG)
            guard_results.append(guard_result)
            t2_mem.mark(f"check_variant {guard_key} after")
            if not guard_result["check"]["ok"] and not CAMERA_GUARD_ONLY:
                raise SystemExit("refused: camera clearance: " + str(camera_guard_arms.refusal_detail(guard_result)))  # T2: no seed to refuse; the run stops
    except Exception as guard_exc:  # noqa: BLE001 - a guard that raises stops the run (B5 item 6); a guard-only run records the text first
        guard_error = f"{type(guard_exc).__name__}: {guard_exc}"
        if not CAMERA_GUARD_ONLY:
            raise SystemExit(f"refused: the camera guard failed: {guard_error}") from guard_exc
    guard_src = wrist_in_use  # the file in use: its path and sha256 go into the guard record
    camera_guard_out = camera_guard_arms.guard_record(
        NAME, guard_results, surfaces=guard_surfaces,
        mounts=camera_guard_arms.mount_record(LEFT_MOUNT, RIGHT_MOUNT, source=guard_src["path"], sha256=guard_src["sha256"],
                                              file_override=WRIST_MOUNTS_FILE is not None),
        guard_only=GUARD_ENV["guard_only_value"] or None, error=guard_error)
    if CAMERA_GUARD_ONLY:  # B6: the record is the run's result; the run ends here with exit 0, unless the guard raised
        guard_json = Path(OUT_DIR) / f"camera_guard_{NAME}.json"
        Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
        camera_guard_out["v_cut_m_s"] = float(V_CUT_M_S)  # the speed of this run's own cut; the variants carry every allowed speed
        camera_guard_out["fixed_bodies"] = FIXED_PLAN  # the kept props fixed in memory, with their planned poses (the run notes carry the same list)
        camera_guard_out["kept_poses"] = KEPT_POSE_RECORD  # each check's props: distance (mm) and turn (deg) against the plan, by label
        guard_json.write_text(json.dumps(camera_guard_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        t2_mem.mark("guard json written")
        # a guard-only run writes no run_notes.json: its provenance is provenance_<NAME>.json in the output folder, written early (after the
        # imports are confirmed) and replaced here
        t2_start_guard.write_provenance_record(True, OUT_DIR, OUT, NAME, t2_start_guard.run_record(
            PROVENANCE, WORKTREE, WRIST_MOUNT_PATH, WRIST_MOUNT_SHA256, os.environ, sys.modules.get("omnigibson")))
        print(NAME, "camera guard only:", "ok" if camera_guard_out["ok"] else "not ok", "seconds", camera_guard_out["seconds"],
              "record", str(guard_json), flush=True)
        t2_mem.mark("before shutdown (guard only)")
        og.shutdown()  # this path returns before the run's own shutdown at the bottom
        if guard_error is not None:
            raise SystemExit(f"refused: the camera guard failed: {guard_error} (the record is in {guard_json})")
        return
# --- 두부 전용 end: camera guard ---
# --- 두부 전용 begin: press plan and targets, the press ---
    press_rows_top, press_names_top = t2_layout.load_plan_rows(CORNER, "top")  # the press plan's rows of this corner (plan_both)
    PLAN_PHASES, PLAN_ROWS = t2_episode_loop.v1_plan(kin_robot, T_G_KNIFE, v_cut_m_s=V_CUT_M_S)  # the planned phases and rows, no press (V1)
    hold0, clean, exe, dart = t2_episode_loop.press_locals_from_plan(PLAN_PHASES, PLAN_ROWS)  # T1's press-plan locals, from the plan
# --- 두부 전용 end: press plan and targets, the press ---



    plan_clean, plan_exec, plan_dart = clean, exe, dart
# --- 두부 전용 begin: output folder ---
    # the episode's folder is made after every refusal above (the code lead's review, 2026-11-14): a refused seed leaves only its record
    OUT.mkdir(parents=True, exist_ok=True)
# --- 두부 전용 end: output folder ---

    cur = {"target": hold0.copy(), "blade": [], "grav_left": np.zeros(7), "grav_right": np.zeros(7), "tick": 0, "phase": 0}
    arm_hits = []

    def apply_targets(tgt):
        """The tick's drive targets and the gravity and knife feedforward, by FF_ROUTE. The effort route (the default) sends the
        clean targets and the feedforward as the arm joints' efforts: the drive's clamp covers the PD term alone and the feedforward
        adds on top. The target route folds the feedforward into the drive target, q_target + ff / kp, with no arm effort, so the
        clamp covers PD + FF together (variant 4, probe_drive_semantics 2026-11-13). The modelled demand is the same on both."""
        qLt, gLt, qRt, gRt = tgt[:7], tgt[7], tgt[8:15], tgt[15]
        jl, jlr = jaws(gLt)
        jr, jrr = jaws(gRt)
        if FF_ROUTE == "target":
            g_right = np.array([a + b for a, b in zip(gravity(right, dR), knife_ff(right, dR))])
            g_left = np.array(gravity(left, dL))
# --- 두부 전용 begin: right kp target ---
            right.set_joint_positions(th.tensor([[*effort_model.drive_target_with_ff(qRt, g_right, kp=RIGHT_KP), jr, jrr]], dtype=th.float),
                                      indices=idxR, drive=True)
# --- 두부 전용 end: right kp target ---
            right.set_joint_efforts(th.zeros((1, 2), dtype=th.float), indices=idxR[7:])  # the jaws only: no effort on the arm joints
# --- 두부 전용 begin: left kp target ---
            left.set_joint_positions(th.tensor([[*effort_model.drive_target_with_ff(qLt, g_left, kp=LEFT_KP), jl, jlr]], dtype=th.float),
                                     indices=idxL, drive=True)
# --- 두부 전용 end: left kp target ---
            left.set_joint_efforts(th.zeros((1, 2), dtype=th.float), indices=idxL[7:])  # the jaws only: no effort on the arm joints
        else:
            right.set_joint_positions(th.tensor([[*qRt, jr, jrr]], dtype=th.float), indices=idxR, drive=True)
            g_right = [a + b for a, b in zip(gravity(right, dR), knife_ff(right, dR))]
            right.set_joint_efforts(th.tensor([[*g_right, 0.0, 0.0]], dtype=th.float), indices=idxR)
            left.set_joint_positions(th.tensor([[*qLt, jl, jlr]], dtype=th.float), indices=idxL, drive=True)
            g_left = gravity(left, dL)
            left.set_joint_efforts(th.tensor([[*g_left, 0.0, 0.0]], dtype=th.float), indices=idxL)
        cur["grav_left"], cur["grav_right"] = np.array(g_left), np.array(g_right)

    def arm_contacts():
        """The left arm's contacts with the right arm or the knife (the knife is rigid to the right gripper), in this step."""
        hits = []
        for lname, link in left.links.items():
            for c in link.contact_list():
                s0, s1 = str(c.body0), str(c.body1)
                other = s1 if "left_arm" in s0 else s0
                if "right_arm" in other or "knife" in other:
                    dt = time_base.contact_dt(float(c.dt), time_base_rec["physics_dt_s"])
                    f = float(np.linalg.norm([float(v) for v in c.impulse])) / dt
                    if f > ARM_CONTACT_N:
                        hits.append(("L:" + lname, other.split("/")[-1], f))
        return hits

    arm_idx_L = [dL[n] for n in ARM]
    arm_idx_R = [dR[n] for n in ARM]
    model_prev = {"L": None, "R": None}
    steps_demand_all, steps_clipped_all = [], []

    def model_step(tgt, sink=None):
        """The drive model of this physics step, from the positions before it: the demand and the clipped output of each
        arm joint (modelled, not measured; see effort_model.py)."""
        dt_phys = time_base_rec["physics_dt_s"]
        qL = left.get_joint_positions().float().cpu().numpy()[arm_idx_L]
        qR = right.get_joint_positions().float().cpu().numpy()[arm_idx_R]
        qdL = effort_model.finite_difference(qL, model_prev["L"], dt_phys)
        qdR = effort_model.finite_difference(qR, model_prev["R"], dt_phys)
# --- 두부 전용 begin: arm kp torque ---
        outL, demL = effort_model.modelled_torque(tgt[:7], qL, qdL, cur["grav_left"], kp=LEFT_KP, kd=LEFT_KD,
                                                  clamp_covers_ff=(FF_ROUTE == "target"))
        outR, demR = effort_model.modelled_torque(tgt[8:15], qR, qdR, cur["grav_right"], kp=RIGHT_KP, kd=RIGHT_KD,
                                                  clamp_covers_ff=(FF_ROUTE == "target"))
# --- 두부 전용 end: arm kp torque ---
        model_prev["L"], model_prev["R"] = qL.copy(), qR.copy()
        out, dem = np.concatenate([outL, outR]), np.concatenate([demL, demR])
        if sink is not None:  # the start settle: its own record, not the ticks'
            sink.append((out, dem))
            return
        cur["clipped"].append(out)
        cur["demand"].append(dem)
        steps_clipped_all.append(out)
        steps_demand_all.append(dem)

    def physics_step(tgt, sink=None):
        apply_targets(tgt)
        model_step(tgt, sink)
        og.sim.step_physics()
        scene.transition_rule_api.step()  # the rule's step (it runs once per physics step here, see rule.py)
        for pair_l, pair_r, f in arm_contacts():
            arm_hits.append({"tick": cur["tick"], "phase": cur["phase"], "pair": [pair_l, pair_r], "force_N": round(f, 3)})
        for (k, _c), run in cut_rule.monitor._runs.current.items():
            if k is knife and run["last"] == cut_rule.monitor._step:
                cur["blade"].append(float(run["steps"][-1][0]))

    # P0-7 (revised): the start settle. The arms hold their start poses through the tick's own physics step (the feedforward on,
    # the drive model, the rule's step); those steps go to their own record, so the tick arrays keep 12 steps per tick. The start
    # is checked after SETTLE_MIN_STEPS and then every effort_model.SETTLE_CHECK_STEPS; it has converged when settle_check says
    # so (the joints have stopped moving; the residual is what the feedforward leaves). A start not converged by SETTLE_MAX_STEPS,
    # or converged with a residual above effort_model.SETTLE_RESIDUAL_BOUND_DEG, refuses the episode. With strict=False (the
    # settle-only runs) nothing is refused: the state is returned as it stands.
    settle_target = np.concatenate([hold0[:7], hold0[8:15]])
    settle_target_deg = np.degrees(settle_target)
    phys_dt_settle = time_base_rec["physics_dt_s"]

    def settle_positions_deg():
        """The arm joints' positions in degrees (left 7 then right 7)."""
        qL = left.get_joint_positions().float().cpu().numpy()[arm_idx_L]
        qR = right.get_joint_positions().float().cpu().numpy()[arm_idx_R]
        return np.degrees(np.concatenate([qL, qR]))

    def settle_start(strict=True):
        rec, hist, checks = [], [settle_positions_deg()], []
        n = 0
        while True:
            for _ in range(SETTLE_MIN_STEPS if n == 0 else effort_model.SETTLE_CHECK_STEPS):
                physics_step(hold0, sink=rec)
                hist.append(settle_positions_deg())
                n += 1
# --- 두부 전용 begin: settle kp ---
            conv = effort_model.settle_check(np.array(hist), settle_target_deg, phys_dt_settle, rec[-1][1], kp=KP_VECTOR,
                                             first_check=SETTLE_MIN_STEPS)
# --- 두부 전용 end: settle kp ---
            checks.append([n, conv["residual_max_deg"]])
            if conv["converged"] or n >= SETTLE_MAX_STEPS:
# --- 두부 전용 begin: settle break ---
                break
# --- 두부 전용 end: settle break ---
        if strict and not conv["converged"]:
            raise SystemExit(f"refused: the start did not converge in {n} physics steps ({conv['reason']}); the residual (deg, "
                             f"left 7 then right 7) {conv['residual_deg']}, the last demand (N·m) "
                             f"{np.round(rec[-1][1], 3).tolist()}, the largest residual at each check {checks}")
        if strict and conv["residual_max_deg"] > effort_model.SETTLE_RESIDUAL_BOUND_DEG:
            raise SystemExit(f"refused: the start converged with a residual of {conv['residual_max_deg']} deg, above the bound of "
                             f"{effort_model.SETTLE_RESIDUAL_BOUND_DEG} deg; the residual (deg) {conv['residual_deg']}, the "
                             f"feedforward error estimate (N·m) {conv['residual_pd_nm']}")
        return n, conv, rec, checks

    def knife_pose():
        p, q = knife.root_link.get_position_orientation()
        return np.array([float(v) for v in p]), np.array([float(v) for v in q])

    def knife_edge_world():
        p, q = knife_pose()
        return (mat(p, q) @ np.array([KNIFE_EDGE_X, 0.0, 0.0, 1.0]))[:3]
# --- 두부 전용 begin: knife blade low ---
    cur["blade_low"] = []

    def knife_blade_low_mm():
        """The lowest blade sample above the board top at this physics step, in mm: the knife's pose times the blade samples (C2)."""
        p, q = knife_pose()
        return knife_blade.lowest_above_board_mm(KNIFE_BLADE_KFRAME, mat(p, q), t2_runtime.BOARD_TOP_P3_KITCHEN_M)
# --- 두부 전용 end: knife blade low ---

    def set_wrist_cameras():
        """Each wrist camera is rigidly fixed to its Gripper_Base, through the mount chosen at setup."""
        for name, robot, mount in (("wrist_left", left, LEFT_MOUNT), ("wrist_right", right, RIGHT_MOUNT)):
            G, R = gripper_pose(robot)
            pos, quat = wm.world_pose(G, R, mount)
            cams[name].set_position_orientation(position=th.tensor(pos, dtype=th.float), orientation=th.tensor(quat, dtype=th.float))

    def read_all():
        out = {}
        for n in ("front", "wrist_left", "wrist_right"):
            obs = cams[n].get_obs()
            rgb = obs[0]["rgb"] if isinstance(obs, tuple) else obs["rgb"]
            out[n] = np.asarray(rgb)[..., :3].astype(np.uint8)
        return out

    def capture(with_convergence=False):
        """Observe the tick: pose the wrist cameras, render RENDERS_PER_TICK times, and read after the last render; that read is
        the observation. The first read is kept for DIAG. With with_convergence, eight more renders (no physics) show whether
        the observation has converged: the mean absolute difference (0-255) of each camera from the converged read."""
        set_wrist_cameras()
        first = None
        for k in range(RENDERS_PER_TICK):
            og.sim.render()
            if DIAG and k == 0:  # the first read is for the DIAG record only
                first = read_all()
        obs = read_all()
        conv = None
        if with_convergence:
            for _ in range(8):
                og.sim.render()
            after = read_all()
            conv = {n: float(np.abs(obs[n].astype(np.float32) - after[n].astype(np.float32)).mean()) for n in obs}
        return obs, first, conv
# --- 두부 전용 begin: press force ---
    press_obs = t2_press_loop.tick_observation  # the press observation from the coupling's steps (T2: no PhysX contact reports)
# --- 두부 전용 end: press force ---

    settle_steps, conv, settle_rec, settle_checks = settle_start(strict=True)
# --- 두부 전용 begin: O coupling ---
    print("t2-phase: start settle done", flush=True)
    t2_mem.mark("start settle done")
    # the run's solver, coupling and step coupler on the pinned plan (T2, t2_mpm_tofu.build_run_solver): the frame is the plan's tofu, and the live
    # board top (the scene's, after placement and the first step) must match the solver's board plane, or the run does not start
    import t2_visual_probe
    DEVICE = "cuda:0"  # the solver's device (the T2 runs' GPU)
    plan_kitchen = t2_kitchen.kitchen_plan(layout_pinned[0])
    KEPT_POSE_RECORD["after the start settle"] = t2_scene_apply.check_kept_poses(scene, FIXED_PLAN, "after the start settle")
    t2_early_notes.merge(OUT, {"kept_poses": KEPT_POSE_RECORD}, "kept_poses after the start settle", guard_only=CAMERA_GUARD_ONLY)
    board_top_start_mm = t2_run_readings.board_physx_top_mm(board.root_link)  # the board's PhysX top at the start (placed and settled, before physics)
    # the knife body is its prim path, a str: the step coupler subscribes to PhysX's step by that path (og_cosim.py 322-328); the root link
    # object would give an ill-formed path (the slot 2 log, 638)
    solver, coupling, coupler, sim_from_world = t2_mpm_tofu.build_run_solver(plan_kitchen, knife.root_link.prim_path, DEVICE, board_top_start_mm / 1e3)
    # the particle probe (record only): the parts from collider_hulls.npz (the STL points; the knife's collider), the solver's particles in the rig frame
    planes, probe_links, probe_knives = t2_visual_probe.part_planes_from_hulls(Path(__file__).resolve().parent / "collider_hulls.npz")
    rig_from_solver = np.eye(4)
    rig_from_solver[:3, 3] = -rig.t
    rig_from_solver = rig_from_solver @ np.linalg.inv(sim_from_world)
    probe = t2_visual_probe.make_probe_step(parts_planes=planes, link_names=probe_links, knife_names=probe_knives, robot=kin_robot,
                                            T_knife=T_G_KNIFE, read_positions=solver.positions, rig_from_solver=rig_from_solver,
                                            cache=t2_visual_probe.Cache(), bolster_names=["knife_bolster", "knife_handle"])
    cut_rows, cut_names = t2_knife_path.plan_rows_for_speed(press_rows_top, press_names_top, V_CUT_M_S, robot=kin_robot, T_knife=T_G_KNIFE)
    cut_plan = {"rig": rig, "robot": kin_robot, "T_knife": T_G_KNIFE, "rows": cut_rows, "names": cut_names}  # the plan's rows at this run's speed
    # the G1 items read at the start (run_notes.json "g1"), merged at once: a stop later in the run keeps them. An item that raises is absorbed
    # and named, never a stop
    g1_errors = {}
    g1 = t2_run_readings.g1_record(g1_errors, (
        ("knife_start_minus_plan_mm", lambda: 1e3 * float(np.linalg.norm(
            K_start[:3, 3] - rig.point(plan_gap.arm_poses_and_knife(kin_robot, plan_gap.two_arm_steps(np.asarray(cut_rows, dtype=float))[0],
                                                                    T_G_KNIFE)[2][:3, 3])))),
        ("tool_check_mm", lambda: float(tool_check_mm)),
        ("base_offset_right_mm", lambda: 1e3 * float(scene_reading["base_offsets"]["right"]["pos_error_m"])),
        ("base_offset_left_mm", lambda: 1e3 * float(scene_reading["base_offsets"]["left"]["pos_error_m"])),
        ("board_top_start_minus_11040_mm", lambda: board_top_start_mm - 1e3 * float(plan_kitchen["board_top_kitchen_m"])),
        ("board_top_start_minus_11044_mm", lambda: board_top_start_mm - 1e3 * float(t2_runtime.BOARD_TOP_P3_KITCHEN_M)),
        ("robots_in_scene", lambda: int(len(env.robots))),
        ("park_clearance_m", lambda: float(park_clearance_m)),
        ("park_checked_objects", lambda: list(park_names)),
        # 0 is what the park check assumes: the background is visual-only, so it holds no collider and is left out of the list above. A nonzero
        # count (the same value as the record's background_collider.collision_prims) means the background is not purely visual, and that leaving
        # it out may be wrong. Nothing refuses on it: the kitchen background's definition (5d) includes collision.
        ("background_collision_prims", lambda: int(scene_reading["background_collider"]["collision_prims"])),
        # record only (no line judges them): the right arm's distance from zero at the knife's start, and the simulator's Gripper_Base against the
        # kinematic model's at the same joints, both read at the start (t2_knife_start.py): the sag and the model mismatch are told apart by them
        ("knife_start_joint_error_deg", lambda: t2_knife_start.joint_error_deg(t2_knife_start.value_of(knife_start_facts, "q_right"))),
        ("knife_start_fk_residual_mm", lambda: t2_knife_start.fk_residual_mm(t2_knife_start.value_of(knife_start_facts, "q_right"),
                                                                             t2_knife_start.value_of(knife_start_facts, "gripper_base"), kin_robot, rig)),
    ))
    t2_early_notes.merge(OUT, {"g1": g1, "g1_errors": g1_errors}, "g1 start items", guard_only=CAMERA_GUARD_ONLY)
# --- 두부 전용 end: O coupling ---
    settle_demand = np.array([d for _, d in settle_rec], dtype=np.float32)
    res = np.array(conv["residual_deg"])
    settle_info = {"settle_physics_steps": settle_steps, "settle_converged": conv["converged"],
                   "settle_criterion": ("converged: the largest joint error changes by less than 0.02 deg between the last three "
                                        "checks (every 30 physics steps from step 60); the last step's joint speed (finite "
                                        "difference) under 0.05 deg/s on every joint; the last demand under the 2.94 N·m stall "
                                        "limit; refused if not converged by step 300, or if the residual is above 1.0 deg"),
                   "settle_residual_bound_note": "1.0 deg is an arbitrary guard, about three times the 0.35 deg of right joint 3 "
                                                 "in _smoke_p0b; it is not a physical bound",
                   "settle_residual_deg": conv["residual_deg"], "settle_residual_pd_nm": conv["residual_pd_nm"],
                   "settle_residual_max_deg": conv["residual_max_deg"],
                   "settle_residual_max_left_deg": round(float(np.abs(res[:7]).max()), 5),
                   "settle_residual_max_right_deg": round(float(np.abs(res[7:]).max()), 5),
                   "settle_checks_residual_max_deg": settle_checks,
                   "settle_change_last_deg": conv.get("last_change_deg"),
                   "settle_velocity_last_deg_s": conv.get("velocity_last_deg_s"),
                   "settle_demand_last_max_N_m": conv["demand_last_max_N_m"],
                   "settle_min_steps": SETTLE_MIN_STEPS, "settle_check_steps": effort_model.SETTLE_CHECK_STEPS,
                   "settle_max_steps": SETTLE_MAX_STEPS,
                   "settle_demand_absmax_N_m": [round(float(v), 4) for v in np.abs(settle_demand).max(axis=0)],
                   "settle_demand_order": "per arm joint, left 7 then right 7; the steps are in episode.npz as settle_torque_demand_steps"}

    # warm-up: the renderer's first frames show old views (the tick-0 images of the first run); render until they settle
    for _ in range(3):
        set_wrist_cameras()
        og.sim.render()
        read_all()

# --- 두부 전용 begin: run setup ---
    # the run's setup fields (RunState, t2_run_facts.SETUP_FIELDS). The batch hash is left out: V1 is no batch, and RunState's batch_sha256 is optional
    # (coder 1's 4ba01ce), so episode.json has no such key. The input record is the asset guard's record with the python version and the data path
    # (its value and what it points to); V1's press is off; its controller has no parameters.
    import tofu_thresholds_t2
    input_record = t2_finish.input_record_of(ASSET_GUARD)  # the guard's record (taken before the import: the kept objects, the pins, the data root)
    import t2_slice
    run_slice_mm = t2_slice.plan_corner_thickness_mm(t2_slice.load_plan_json(), CORNER)  # the plan corner's slice thickness, mm (args[3] x 1000)
    sr = t2_mpm_tofu.solver_record(solver, coupling)  # the solver's settings: knife, config, coupling, plate, plate source, material
    knife_usd_sha256 = t2_asset_guard.knife_usd_sha256(ASSET_GUARD)  # the knife file's hash as the guard checked it against the pin
    run_setup = {"episode_id": NAME, "seed": SEED, "material": TOFU_MATERIAL, "layout_sha256": layout_sha256,
                 "cart_sha256": t2_kitchen.CART_SHA256, "v_cut_m_s": V_CUT_M_S, "solver_commit": state["commit"],
                 "solver_device": DEVICE, "solver_dt_s": float(solver.dt), "solver_n_particles": int(len(solver.positions())),
                 "solver_from_world": sim_from_world, "solver_knife": t2_mpm_tofu.run_knife_record(solver, coupling, knife_usd_sha256), "solver_config": sr["config"],
                 "solver_coupling": sr["coupling"], "solver_plate": sr["plate"], "solver_plate_source": sr["plate_source"],
                 "solver_material": sr["material"], "input_record": input_record,
                 "controller_params": {}, "thresholds_judge": dict(tofu_thresholds_t2.THRESHOLDS_T2),
                 "press_stage_reached": "press_off", "cut_force_basis": "coupler_wrench"}
# --- 두부 전용 end: run setup ---
# --- 두부 전용 begin: piece and board pose init ---
    def pose7(obj):
        """A scene object's world pose as position and quaternion (xyzw); NaN when the object is not in the scene."""
        if obj is None:
            return np.full(7, np.nan)
        pos, quat = obj.get_position_orientation()
        return np.concatenate([np.asarray(pos, dtype=float).reshape(3), np.asarray(quat, dtype=float).reshape(4)])
# --- 두부 전용 end: piece and board pose init ---
    diag = {"first_read_front": [], "first_read_wrist_left": [], "first_read_wrist_right": [],
            "render_convergence_mean_abs_0_255": []}  # per tick: front, wrist_left, wrist_right (DIAG only)
    phase_start = {}
    phases_run = []
    stopped = None
# --- 두부 전용 begin: stop source init ---
    stop_source = None  # where the stop came from (the code lead's spec, 3): controller, runner_ik, guard or gate; None when nothing stopped
# --- 두부 전용 end: stop source init ---
    gate_result = None
# --- 두부 전용 begin: O ports ---
    tick = 0
    import t2_episode_loop  # the loop's module, before its ports (the tick loop below imports it too)
    press = None  # the first GPU run (V1) has no press: its phase list has no press phase (DESIGN_T2_episode_loop_ko.md)
    PHASES, rows = t2_episode_loop.v1_plan(kin_robot, T_G_KNIFE, v_cut_m_s=V_CUT_M_S)  # V1: the plan's phases and rows, at this run's cut speed
    # Two paths (2026-11-15): a reading that raises is absorbed into record_errors (INCONCLUSIVE), a guard stops the run before it starts; pose_error stays sim_blown.
    # V1 REQUIRES the particle probe port here (Ports.probe_step = t2_visual_probe.make_probe_step(..., bolster_names=["knife_bolster",
    # "knife_handle"])): V1 7a (bolster_risk) reads its bolster value, and without the port 7a is INCONCLUSIVE. Not wired yet: its parts
    # and the particle read come from the simulator (the GPU run). make_ports below takes it as probe_step=.
    # 6a (mpm_step_ms) is the solver's own step time (RunState mpm_step_wall_ms = TwoToolStep.wall_s, timed in two_tool_cosim.py around
    # the MPM advance only). The probe runs after the physics step returns (t2_episode_loop, _probe), outside that clock, so 6a does not
    # include the probe. When 6a is above 72 ms, the probe's share is shown beside it: the record's vis_particle_probe_median_ms.
    record_errors = {}  # the copy's own named errors (blocks not written in T2 yet): t2_finish keeps them in the record (block 91)
    # the background's names come from the scene's fixed file and the plan (edited_scene), never from the live Scene: env.scene is OmniGibson's
    # object and has no JSON subscript (the slot 2 run stopped here: TypeError 'Scene' object is not subscriptable)
    step_readings = t2_run_readings.make_step_readings(left_links=left.links, right_links=right.links, knife_link=knife.root_link,
                                                       knife_pose_fn=knife_pose, phys_dt_s=time_base_rec["physics_dt_s"],
                                                       background_names=t2_run_readings.background_names_of(t2_scene_apply.edited_scene(layout_pinned[0])[0]),
                                                       blade_kframe=KNIFE_BLADE_KFRAME,
                                                       board_top_z=t2_runtime.BOARD_TOP_P3_KITCHEN_M)
    step_readings = t2_run_readings.first_tick_note(step_readings, coupler, t2_episode_loop.STEPS_PER_TICK)  # one line after the first tick
    # the drive model (T1's model_step) runs after each step's targets are applied, as in T1's physics_step; its per-tick lists are reset here (T2
    # reads its per-step demand from steps_demand_all, the same list model_step appends to)
    cur.update(clipped=[], demand=[])
    apply_targets_model = t2_run_readings.apply_then_model(apply_targets, model_step)
    ports = t2_episode_loop.make_ports(capture=capture, knife_pose=knife_pose, tool_pose=tool_pose, apply_targets=apply_targets_model,
                                       sim_step=og.sim.step_physics, coupler=coupler, solver=solver, board=board, left=left, right=right,
                                       joint_map=(dL, dR, ARM, JAW_2, GEAR_M_PER_RAD), probe_step=probe, step_readings=step_readings)  # the loop's ports (DESIGN_T2_episode_loop_ko.md)
# --- 두부 전용 end: O ports ---
# --- 두부 전용 begin: O tick loop ---
    import t2_episode_loop  # the tick loop is one call into the T2 module (DESIGN_T2_episode_loop_ko.md)
    import time as wall_clock  # the run's own clock (g1 gpu_wall_s): from the first step to the last, no judge input
    wall_t0 = wall_clock.perf_counter()
    # the coupler's step callbacks (its records, steps and pose error) subscribe here, before the first physics step (og_cosim.py 322-328);
    # the reference runners start theirs the same way (tofu_og_cut.py 820)
    coupler.start()
    print(f"t2-phase: coupler started (subscriptions={len(getattr(coupler, '_subs', []))})", flush=True)
    print("t2-phase: tick loop starting (first tick)", flush=True)
    t2_mem.mark("tick loop starting")
    try:
        ticks_result = t2_episode_loop.run_episode_loop(PHASES, rows, ports, press, start_target=cur["target"])
    finally:
        coupler.stop()  # the pair of start(): on the normal end and when the loop raises (the reference runners stop theirs too)
        # the coupling's first blow and the solver's messages are written whether the loop ended or raised: a run that stopped on a blow-up
        # must say why (guard_only writes nothing)
        t2_early_notes.merge(OUT, {"coupling_blown_first": coupling.blown_first, "solver_warnings": list(solver.warnings)},
                             "coupling and solver after the loop", guard_only=CAMERA_GUARD_ONLY)
    gpu_wall_s = wall_clock.perf_counter() - wall_t0
    print(f"t2-phase: tick loop ended after {len(ticks_result.steps)} physics steps", flush=True)
    t2_mem.mark("tick loop ended")
    geom_steps = [{"q": np.concatenate([np.asarray(s.q16)[:7], np.asarray(s.q16)[8:15]])} for s in ticks_result.steps if getattr(s, "q16", None) is not None]  # the arms' 14 joints per step (T1 geom_steps)
    tick, stopped, stop_source, phases_run = ticks_result.ticks, ticks_result.stopped, ticks_result.stop_source, ticks_result.phases_run
    gate_result = ticks_result.gate
# --- 두부 전용 end: O tick loop ---

    T = tick
# --- 두부 전용 begin: joint limits ---
    # the G1 items read after the tick loop (the wall time and the step count), added to the same record and merged at once
    g1 = {**g1, **t2_run_readings.g1_record(g1_errors, (
        # the run's wall time from its first step to its last (the tick loop, the settle excluded), with its step count: not a judge input
        ("gpu_wall_s", lambda: float(gpu_wall_s)),
        ("gpu_wall_steps", lambda: int(len(ticks_result.steps))),
    ))}
    t2_early_notes.merge(OUT, {"g1": g1, "g1_errors": g1_errors}, "g1 after the tick loop", guard_only=CAMERA_GUARD_ONLY)
    # the arms' joints against their limits over the run (C8): a run of more than 12 physics steps within 0.001 rad of a limit is joint_limit;
    # the episode is labelled with it, not discarded
    q_run = np.array([g["q"] for g in geom_steps], dtype=float).reshape(-1, 14) if geom_steps else np.zeros((0, 14))
    # the per-arm failure is the record's joint_limit (RunState joint_limit_failed); a raise leaves it out and names it in record_errors
    joint_limit_failed = t2_run_readings.read_guarded(record_errors, "joint_limit", lambda: {
        "left": bool(press_gates.joint_limit_record(q_run[:, :7], LOW, HIGH)["failed"]),
        "right": bool(press_gates.joint_limit_record(q_run[:, 7:], LOW_R, HIGH_R)["failed"])})
    # the torque cap (8b): the drive model's demand per step against the cap (t2_run_readings.torque_cap_cells; the rule is T1's); a raise, or rows
    # that do not give one per step, is named in record_errors and leaves the cells out
    torque_cells = t2_run_readings.read_guarded(record_errors, "torque_at_cap", lambda: t2_run_readings.torque_cap_cells(
        steps_demand_all, [getattr(s, "skipped", False) for s in ticks_result.steps], ticks_result.tick_names))
# --- 두부 전용 end: joint limits ---
# --- 두부 전용 begin: actual gap record ---
    # the actual two-arm gap, V1's judgement, per physics step: the run's gap from each step's joints (q16) and the plan's gap from the plan's
    # rows, both by t2_two_arm_gap.run_gap with the same exact distance. The arrays go to RunState (two_arm_gap_step_mm and
    # two_arm_gap_planned_step_mm, given to run_setup after the visual reading below). The rows are the run's own speed (at 0.075 the 0.030 rows
    # give the wrong step count). A failure leaves the values out and names it in record_errors["two_arm_gap"].
    import t2_two_arm_gap
    gap_rows, gap_names = t2_episode_loop.v1_rows(kin_robot, T_G_KNIFE, v_cut_m_s=V_CUT_M_S)
    gap_run = t2_run_readings.read_guarded(record_errors, "two_arm_gap", lambda: t2_two_arm_gap.run_gap(
        ticks_result.steps, gap_rows, gap_names, kin_robot, T_G_KNIFE))
    motion_out = None  # the step motion (T1) is not in the V1 judgement; not wired
    pieces_out = None  # T2: the pieces of the MPM food come from the particle log (t2_particles); not wired yet
# --- 두부 전용 end: actual gap record ---
# --- 두부 전용 begin: visual penetration record ---
    # the visual penetration, V1's shell part (t2_two_arm_gap.shell_penetration): the two arms' stl shells, the knife left out, from the press's
    # first P2b tick to the end, after the run. The particle part is V2's and is not written yet (its cost is open). A failure leaves the record
    # values are left out and the failure is named in record_errors["visual_penetration"].
    visual_run = t2_run_readings.read_guarded(record_errors, "visual_penetration", lambda: t2_two_arm_gap.shell_penetration(
        ticks_result.steps, gap_rows, gap_names, kin_robot, T_G_KNIFE))
    # the run's own RunState cells (the gap, the visual shell, the joint limit): into run_setup, which finish takes; a value that is not there is left out
    run_setup.update(t2_run_readings.run_setup_values(gap_run, visual_run, joint_limit_failed, torque_cells))
# --- 두부 전용 end: visual penetration record ---
# --- 두부 전용 begin: bolster path record ---
    # the bolster path (T2): the knife's bolster and handle against the food's particles (t2_particles) is not wired yet; the record is null
    # and the reason goes into record_errors. The planned side is not computed either.
    bolster_path_out = None
    record_errors["bolster_path"] = {"first_error": "not in T2 yet: the particle-based bolster path is not written", "count": 0}
# --- 두부 전용 end: bolster path record ---
# --- 두부 전용 begin: cut face picture ---
    # the cut face picture (T2): the cut face of the MPM food is drawn from the particle log (t2_particles), which is not wired yet; the record
    # is null and the reason goes into record_errors. No picture is written by this copy.
    cut_face_out = None
    record_errors["cut_face_view"] = {"first_error": "not in T2 yet: the cut-face picture of the MPM food is not written", "count": 0}
# --- 두부 전용 end: cut face picture ---
# --- 두부 전용 begin: episode record ---
    # T2: the readings, the facts, the RunState and the two episode files in one call (t2_finish, coder 2's module; the record's keys are
    # build_episode_record's, coder 1's). Named gaps, not yet measured by this copy: the cut plane and the PhysX top of the board (None), the
    # setup (run_setup) and the slice thickness (run_slice_mm).
    import t2_scene_calls
    t2_finish.finish(t2_finish.FinishInputs(
        loop=ticks_result, setup=run_setup, coupler_records=coupler.records, solver=solver,
        coupling=coupler.coupling, board_plane_mpm_mm=t2_finish.board_plane_mpm_mm(), board_top_rig_m=t2_finish.board_top_rig_m(),
        slice_thickness_mm=run_slice_mm, robot=kin_robot, mount=T_G_KNIFE, camera_limits=t2_finish.camera_limits(),
        scene=scene_reading, record_errors=record_errors, board_physx_top=lambda: board_top_start_mm, plan_kitchen=plan_kitchen, blade_kframe=KNIFE_BLADE_KFRAME,
        board_shape=t2_scene_calls.load_board_shape(), bracket_boxes=t2_finish.bracket_boxes_of(layout_pinned[0]), cut_plan=cut_plan, rig_kitchen=rig), OUT)
    print("t2-phase: finish done (episode record written)", flush=True)
    t2_mem.mark("finish done")
# --- 두부 전용 end: episode record ---
# --- 두부 전용 begin: five ticks png ---
    # the five ticks the coordinator reviews, side by side: rows are the cameras, columns the ticks (none when the episode ran no tick). T2's
    # montage is the first tick of S0, P1, P2a (the press: T1's PRESS), R3 and L5 in the plan; the pictures are the loop's captures.
    T2_MONTAGE = ("S0", "P1", "P2a", "R3", "L5")
    arrays = {f"images_{cam}": np.stack([rec["capture"][cam] for rec in ticks_result.records])
              for cam in ("front", "wrist_left", "wrist_right")} if ticks_result.records else {}
    ticks = [ticks_result.tick_names.index(p) for p in T2_MONTAGE if p in ticks_result.tick_names]
    if T:
        from PIL import Image
        rows = [np.concatenate([arrays[f"images_{c}"][t] for t in ticks], axis=1) for c in ("front", "wrist_left", "wrist_right")]
        Image.fromarray(np.concatenate(rows, axis=0)).save(OUT / "five_ticks.png")
# --- 두부 전용 end: five ticks png ---


# --- 두부 전용 begin: first look print ---
    # the run's notes, beside the episode record (t2_finish writes that): the cut rule's log and decisions, the grasp check, the stop and the
    # loop's record errors. A failed write is absorbed and its name is printed; the run's result does not depend on the file.
    notes = {"cut_log": list(cut_rule.cut_log), "rule_last_decisions": {str(k): v for k, v in cut_rule.last_decisions.items()},
             "grasp_check": gate_result, "stopped": ticks_result.stopped, "record_errors": ticks_result.record_errors,
             "g1": g1, "g1_errors": g1_errors,
             "fixed_bodies": FIXED_PLAN, "kept_poses": KEPT_POSE_RECORD,
             "provenance": t2_start_guard.run_record(PROVENANCE, WORKTREE, WRIST_MOUNT_PATH, WRIST_MOUNT_SHA256, os.environ, sys.modules.get("omnigibson"))}
    try:
        (OUT / "run_notes.json").write_text(json.dumps(notes, indent=1, default=str), encoding="utf-8")
    except OSError as err:
        print(NAME, "run_notes.json not written:", f"{type(err).__name__}: {err}", flush=True)
    print(NAME, "folder", str(OUT), "run log", os.environ.get("RUN_LOG", "not given"), "ticks", ticks_result.ticks,
          "stopped", ticks_result.stopped, "cut", bool(ticks_result.begin_cut_observed_steps),
          "written", sorted(p.name for p in OUT.iterdir()), flush=True)
    t2_mem.mark("before shutdown (normal end)")
# --- 두부 전용 end: first look print ---
    og.shutdown()


if __name__ == "__main__":
    try:
        main()
        status = 0
    except BaseException:
        import traceback
        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
