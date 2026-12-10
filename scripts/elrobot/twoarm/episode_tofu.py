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
# Fixed wrist-camera mounts: research 1's wrist_mounts_v3_20261114 file (the simulation mounts of the T1 v3 run, 2026-11-14; the left mount changed,
# the right one did not). Each mount is the camera's pose in its arm's Gripper_Base_v1_1 frame, as wrist_mount.choose_mount returns it. The file is
# the source: the runner reads it after the layout pin check (the block "wrist mount pin") and refuses a file whose sha256 is not WRIST_MOUNT_SHA256.
# The path and the hash are constants, as the layout's pin is: the hardware choice is pinned in the commit, not set by the environment (B7).
WRIST_MOUNT_PATH = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/wrist_mounts_v3_20261114/wrist_mounts.json')
WRIST_MOUNT_SHA256 = "13927cf68fe77dee6c89f65c9fd8ebdfb4f05b6ad9e1a9bebe8362eba7954cab"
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
# --- 두부 전용 end: camera guard env ---
import tofu_dart  # noqa: E402  (the DART noise, copied unchanged from 5b05fe3)
import time_base  # noqa: E402  (the tick and the physics steps, read from the simulator)
import effort_model  # noqa: E402  (the drive model of the arm torque: modelled, not measured)
import knife_feedforward  # noqa: E402  (the knife's weight in the feedforward; the same function the knife test checks)
import drive_settings  # noqa: E402  (the arm armature and the solver's position iterations, from the environment; 2026-11-14)
import knife_mount  # noqa: E402  (the wrist knife's mount, made orthonormal; review K0; pure)
import press_control  # noqa: E402  (the solver record for the json; pure)
# --- 두부 전용 begin: tofu spec imports ---
import tofu_layout  # noqa: E402  (the layout reader: checked on load; C1)
import tofu_spec  # noqa: E402  (the tofu spec, from the layout's values and its sha256; C1)
import knife_blade  # noqa: E402  (the knife's blade samples and the R3b verdict, pure; C2)
import tofu_random  # noqa: E402  (the seed's randomisation draws, pure; C4)
import elrobot_kin  # noqa: E402  (research 1's kinematics, copied verbatim: the episode's poses are solved on it; C4d)
import tofu_poses  # noqa: E402  (the episode's five right poses, solved for the knife's motion; C4d)
import plan_gap  # noqa: E402  (the two arms' planned gap before a seed is made, and the skipped-seed record; C4d)
from exact_clearance import ExactClearance  # noqa: E402  (the two arms' exact clearance on their hulls, design 5.20; C14c-1)
import dart_plan  # noqa: E402  (the decided DART stems, pure; C4c)
import dart_stream  # noqa: E402  (the stems' checks and DartInfeasible, pure; C4c)
# --- 두부 전용 end: tofu spec imports ---
# --- 두부 전용 begin: press imports ---
import press_checks  # noqa: E402  (the press force's normal-force sum, pure; C6)
import press_poses  # noqa: E402  (the left press on the CPU kinematics, pure; C5, C6)
import tofu_plan  # noqa: E402  (the planned timeline of the episode, pure; C6)
import press_gates  # noqa: E402  (the press gate's six conditions and the joint-limit record, pure; C7, C8)
import tofu_record  # noqa: E402  (the end-of-run records and the outcome labels, pure; a stopped episode writes its json)
import press_contact  # noqa: E402  (a contact is a box report with a positive impulse; the contact record's rows; pure; 2026-11-14)
import tofu_outcome  # noqa: E402  (the outcome's 22 kinds and their one evaluator, OUTCOME spec; coder 2, 2026-11-14)
import tofu_thresholds  # noqa: E402  (the camera record's limits, the table the outcome reads too; coder 2, 2026-11-14)
# --- 두부 전용 end: press imports ---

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
# --- 두부 전용 begin: tofu box names ---
TOFU_LOOK = os.environ.get("TOFU_LOOK", tofu_spec.DEFAULT_LOOK)  # the box's look: flat (the default) or texture (the code lead, 2026-11-14)
TOFU_USD = tofu_spec.asset_usd(TOFU_LOOK)  # the 두부 상자 asset of that look (tofu_spec); its 96.3 mm side is local x, turned +90 deg about z in the scene
if not Path(TOFU_USD).exists():  # refused before anything boots: build_tofu_box.py makes the flat asset
    raise SystemExit(f"refused: the box asset of look {TOFU_LOOK!r} is missing: {TOFU_USD}")
STAND_IN = "두부 상자(96.3 × 91.8 × 30 mm, 강체)"  # T1's box is rigid, not a cucumber or a cylinder; every record names it so
# --- 두부 전용 end: tofu box names ---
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
# the batch's pinned layout sha256 (the coordinator's GO names it; the batch command sets LAYOUT_SHA256). Unset, the batch runs and the json
# says layout_pinned false; set and equal to the file's sha256, layout_pinned true; set and different, the batch does not start.
LAYOUT_SHA256_PIN = os.environ.get("LAYOUT_SHA256")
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
PHASES = tofu_plan.PHASES  # S0, P1, P2a, the closed-loop PRESS (code 12: its tick count is the controller's), R1 to L5b (C6; R3b has its hold, C2)
PRESS_TICKS_CAP_OVERRIDE = os.environ.get("PRESS_TICKS_CAP")  # a crash check may stop the press early on purpose (for example 5); unset: the controller's maximum plus two (C6, item 7)
PRESS_K_NMM = os.environ.get("PRESS_K_NMM")  # the later episodes' measured stiffness (N/mm) from the batch; unset: the first episode's plan (C6 fix)
# --- 두부 전용 end: press phases ---
# --- 두부 전용 begin: left kp switch env ---
# the left arm's drive stiffness for this episode (the code lead's kp 20 switch, design 1.4 and 5.9): unset is the default 80 for both arms, the
# switch is off and nothing is set in the simulator; TOFU_LEFT_KP=20 is the batch's kp 20. Refused here, before the simulator boots, when not positive.
try:
    ARM_GAINS = effort_model.arm_gains(os.environ.get("TOFU_LEFT_KP"))
except ValueError as _gains_err:
    raise SystemExit(f"refused: TOFU_LEFT_KP {os.environ.get('TOFU_LEFT_KP')!r} is not a positive number ({_gains_err})")
# --- 두부 전용 end: left kp switch env ---
# --- 두부 전용 begin: R3b path ---
R3B_PATH = "vertical"  # the R3b and R4a legs: "vertical", the coordinator's decision (C13), or "joint", the earlier joint line (the fallback)
if R3B_PATH not in tofu_plan.R3B_PATHS:
    raise SystemExit(f"refused: R3B_PATH must be one of {tofu_plan.R3B_PATHS}, not {R3B_PATH!r}")
# --- 두부 전용 end: R3b path ---
# --- 두부 전용 begin: montage ---
MONTAGE_PHASES = ("S0", "P1", "PRESS", "R3", "L5")  # the five ticks the coordinator reviews: the first tick of each of these phases (C6)
# --- 두부 전용 end: montage ---


def cart_path(p0, R0, p1, R1, n):
    """n poses from (p0, R0) to (p1, R1), the first after one step: positions lerp, rotations slerp about the relative rotation."""
    rv = Rot.from_matrix(R0.T @ R1).as_rotvec()
    return [(p0 + (k / n) * (p1 - p0), R0 @ Rot.from_rotvec((k / n) * rv).as_matrix()) for k in range(1, n + 1)]


# --- 두부 전용 begin: seed refusals ---
def refuse_seed(reason, detail, draws):
    """Records a seed this batch does not make, with every value drawn for it, in the batch folder's skipped_seeds.json (written by
    plan_gap.record_refusal, which keeps the file's summary), and stops the run with the reason. The episode's folder is made after the
    last check, so a refused seed makes no folder."""
    path = plan_gap.record_refusal(OUT_DIR, SEED, draws, reason, detail)
    raise SystemExit(f"refused: seed {SEED} is not made ({reason}); the record is in {path}")


# --- 두부 전용 end: seed refusals ---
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
    assert WORKTREE in Path(simfoundry.__file__).resolve().parents
    state = repo_state()  # before anything is built: a dirty tree is refused here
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
    lay, layout_sha256 = tofu_layout.load_layout(LAYOUT)  # C1: checked on load; the file's sha256 goes into the json
    randomisation_bands = tofu_random.bands_from_layout(lay)  # C4a: the draws' bands are the layout's validated bands and its slices
    tofu = tofu_spec.from_layout(lay, layout_sha256)
    missing = tofu_spec.check_derived(tofu)
    if missing:
        raise SystemExit("refused: " + "; ".join(missing))
    LEFT_GEAR = tofu_plan.left_gear(lay)  # the left jaws' closed gear: the layout's press gear, from the first tick (C6)
# --- 두부 전용 end: batch reading ---
# --- 두부 전용 begin: tofu look ---
    # the box's look and its cut faces (the code lead, 2026-11-14): the cut faces take render.CUT_RGB through the rule's interior_color.
    # rule.setting reads the cuttable's own cutting entry first, and the box's entry sets no interior_color, so this global setting is the
    # one the cut faces get. The material record is taken after the configure, so it names the colour the rule uses.
    from simfoundry.cutting import box_asset
    from simfoundry.cutting.render import CUT_RGB

    rule.configure(interior_color=tuple(float(v) for v in CUT_RGB))
    TOFU_MATERIAL = {**box_asset.look_material(TOFU_LOOK), "interior_color": [float(v) for v in rule.SETTINGS.interior_color],
                     "asset_sha256": hashlib.sha256(Path(TOFU_USD).read_bytes()).hexdigest(),
                     "texture_sha256": (hashlib.sha256((Path(TOFU_USD).parent / box_asset.TOFU_TEXTURE_NAME).read_bytes()).hexdigest()
                                        if TOFU_LOOK == "texture" else None)}
# --- 두부 전용 end: tofu look ---
# --- 두부 전용 begin: layout pin check ---
    try:  # the pin is checked before anything is built: a file other than the pinned one does not start the batch
        layout_pinned = tofu_layout.pin_record(LAYOUT_SHA256_PIN, layout_sha256)
    except tofu_layout.LayoutError as err:
        raise SystemExit(f"refused: {err}")
# --- 두부 전용 end: layout pin check ---
# --- 두부 전용 begin: wrist mount pin ---
    # the wrist mounts come from their pinned file after the layout pin check and before the simulator is made (B7): a file that is not the pinned
    # one, or a missing file, refuses the episode before anything is built. The text does not open like a seed refusal (the smoke script and the
    # batch driver read that opening as one); the driver reads this exit, with no record and no skipped row, as a crash and stops the batch.
    try:
        wrist_pinned = wm.load_pinned_fixed_mounts(WRIST_MOUNT_PATH, WRIST_MOUNT_SHA256)
    except (OSError, ValueError) as err:
        raise SystemExit(f"refused: the wrist mount file {WRIST_MOUNT_PATH} cannot be used ({err})")
    wrist_in_use = WRIST_MOUNTS_FILE if WRIST_MOUNTS_FILE is not None else wrist_pinned  # a guard-only override replaces the mounts in use; the pinned file is checked either way (B6)
# --- 두부 전용 end: wrist mount pin ---
# --- 두부 전용 begin: episode draws ---
    episode_draws = tofu_random.draw_episode(SEED, randomisation_bands)  # C4: the seed's draws (design section 4); the press point is recorded for C5 and C6
    force_per_mm_n = float(FORCE_PER_MM_OVERRIDE) if FORCE_PER_MM_OVERRIDE else episode_draws["force_per_mm_n"]
# --- 두부 전용 end: episode draws ---

# --- 두부 전용 begin: layout pose ---
    def layout_pose(step, slice_mm):
        """The right arm's joints at one of the layout's own slices, with no interpolation; step is the file's name (h60, h30, h0, h30_up,
        h60_up). The episode interpolates (tofu_poses), so nothing calls this; a whole-millimetre slice is matched within 1e-9."""
        return next(q for s, t, q in tofu_layout.right_pose_list(lay) if s == step and t is not None and abs(float(t) - float(slice_mm)) < 1e-9)
# --- 두부 전용 end: layout pose ---

# --- 두부 전용 begin: slice pose ---
    # the seed's slice thickness (C4): continuous, between the two outer slices of the layout's slice band (the code lead's rule, 2026-11-14)
    slice_mm = episode_draws["slice_mm"]
    # the five right-arm poses at that thickness, interpolated between the band's two ends and solved for this episode's knife motion (C4d):
    # the knife turns with the tofu's yaw and moves dv along its normal, and does not follow du; a pose the arm cannot reach refuses the seed
    nominal_by_slice = tofu_layout.right_poses_by_slice(lay)
    try:  # one call from the whole draws gives the box's centre, the poses and their record (the code lead's review of C4d)
        tofu_centre, episode_poses, pose_record = tofu_poses.episode_geometry(elrobot_kin.Robot(), nominal_by_slice, T_G_KNIFE,
                                                                              tofu_layout.tofu_pose(lay)["centre_m"], episode_draws,
                                                                              randomisation_bands["slice_t_mm"])
    except tofu_poses.PoseSolveError as err:
        refuse_seed("pose_solve", {"message": str(err)}, episode_draws)
    q_h30 = episode_poses["h30"]  # the cut pose at 30 mm: the front camera frames it and the right arm passes it (C6)
    # the right camera's mount is the bottom pose of the same slice, for every episode (one fixed mount)
    q_h0_rep = episode_poses["h0"]
# --- 두부 전용 end: slice pose ---

    cams_cfg = []
    for n in ("front", "wrist_left", "wrist_right"):
        cams_cfg.append({"sensor_type": "VisionSensor", "name": n, "modalities": ["rgb"],
                         "sensor_kwargs": {"image_height": IMG, "image_width": IMG, "clipping_range": [0.01, 20.0]},
                         "position": [0.0, 0.0, 0.5], "orientation": [0.0, 0.0, 0.0, 1.0]})
    env = og.Environment(configs={"env": {"external_sensors": cams_cfg},
                                  "scene": {"type": "Scene", "use_floor_plane": False},
                                  "robots": [
                                      {"type": "ElRobot", "name": "right_arm", "usd_path": USD3, "obs_modalities": ["proprio"],
                                       "action_type": "continuous", "action_normalize": False, "self_collisions": True},
                                      {"type": "ElRobot", "name": "left_arm", "usd_path": USD3, "obs_modalities": ["proprio"],
                                       "action_type": "continuous", "action_normalize": False, "self_collisions": True}]})
    cams = {n: env.external_sensors[n] for n in ("front", "wrist_left", "wrist_right")}
    env.reset()
    scene = env.scene
    cut_rule = rule.get_cutting_rule(scene)
    assert cut_rule is not None, "the cutting rule is not registered"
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
    robots = {r.name: r for r in env.robots}
    right, left = robots["right_arm"], robots["left_arm"]
    ident = th.tensor([0.0, 0.0, 0.0, 1.0], dtype=th.float)
    right.set_position_orientation(position=th.tensor(RIGHT, dtype=th.float), orientation=ident)
    left.set_position_orientation(position=th.tensor(LEFT, dtype=th.float), orientation=ident)
    for r in (right, left):
        r.control_enabled = False
    table = PrimitiveObject(name="table", primitive_type="Cube", scale=[1.2, 1.0, 0.16], fixed_base=True)
    ped_r = PrimitiveObject(name="pedestal_right", primitive_type="Cube", scale=[0.10, 0.068, 0.08], fixed_base=True)
    ped_l = PrimitiveObject(name="pedestal_left", primitive_type="Cube", scale=[0.10, 0.068, 0.08], fixed_base=True)
    board = PrimitiveObject(name="board", primitive_type="Cube", scale=[0.30, 0.26, 0.02], fixed_base=True)
# --- 두부 전용 begin: tofu box ---
    # the 두부 상자 (C3): the box's world pose from the layout (its centre, and the asset turned +90 deg about z), its mass from the spec,
    # and its world half extents: the asset's local x is the 96.3 mm side (world y), its local y the 91.8 mm side (world x)
    tofu_pose_m = tofu_layout.tofu_pose(lay, yaw_deg=episode_draws["yaw_deg"])  # C4: the seed's yaw, about the box's centre
    tofu_yaw = np.radians(episode_draws["yaw_deg"])
    tofu_rot = np.array([[np.cos(tofu_yaw), -np.sin(tofu_yaw), 0.0], [np.sin(tofu_yaw), np.cos(tofu_yaw), 0.0], [0.0, 0.0, 1.0]])
    tofu_quat = np.asarray(tofu_pose_m["asset_quat_xyzw"], dtype=float)
    tofu_size_x, tofu_size_y, tofu_size_z = tofu_layout.asset_size_m(lay)
    tofu_half_x, tofu_half_y, tofu_half_z = tofu_size_y / 2.0, tofu_size_x / 2.0, tofu_size_z / 2.0
    tofu_mass = float(tofu["mass_kg"])
# --- 두부 전용 end: tofu box ---
# --- 두부 전용 begin: tofu box object ---
    cuc = USDObject(name="tofu_box", usd_path=TOFU_USD, fixed_base=False,  # the variable keeps the stand-in's name from the cylinder runner
# --- 두부 전용 end: tofu box object ---
                    cutting={"role": "cuttable", "force_per_mm_n": force_per_mm_n})
# --- 두부 전용 begin: knife declaration ---
    from simfoundry.cutting import knife_asset  # the knife's cutting entry, which declares the blade's straight edge (coder 1's 6cfb6a2)
    knife = USDObject(name="knife", usd_path=KNIFE_USD, fixed_base=False,
                      cutting=dict(knife_asset.CUTTING_SPEC))  # a copy: the rule measures each cut along edge_axis, not the longest vertex axis
# --- 두부 전용 end: knife declaration ---
    for o in (table, ped_r, ped_l, board, cuc, knife):
        scene.add_object(o)
    og.sim.step()
    table.set_position_orientation(position=th.tensor([0.0, 0.2, -0.16], dtype=th.float), orientation=ident)
    ped_r.set_position_orientation(position=th.tensor([0.10, 0.023, -0.04], dtype=th.float), orientation=ident)
    ped_l.set_position_orientation(position=th.tensor([-0.10, 0.023, -0.04], dtype=th.float), orientation=ident)
    board.set_position_orientation(position=th.tensor([0.0, 0.18, -0.07], dtype=th.float), orientation=ident)
# --- 두부 전용 begin: tofu box pose ---
    cuc.set_position_orientation(position=th.tensor(tofu_centre, dtype=th.float), orientation=th.tensor(tofu_quat, dtype=th.float))
# --- 두부 전용 end: tofu box pose ---
# --- 두부 전용 begin: tofu box mass ---
    cuc.root_link.mass = tofu_mass  # the spec's mass: density 1060 kg/m³ times the box volume
# --- 두부 전용 end: tofu box mass ---
    scene.transition_rule_api.refresh_all_rules()
# --- 두부 전용 begin: knife edge check ---
    # the rule reads the blade at this refresh, after the first physics step above. A knife whose edge is not declared would be cut along its
    # longest vertex axis, which tilts 6.9 deg off the straight edge (the code lead's check, 2026-11-14), so the episode stops here, before any step
    edge_fields = cut_rule.edge_fields(knife)
    if edge_fields["edge_axis_source"] != "declared":
        # both values go in the reason: a cutting entry without edge_axis means the spec lacks the declaration; edge_fields still None with the
        # declaration present means the rule has not read the blade yet
        raise SystemExit(f"refused: the knife's blade edge came from {edge_fields['edge_axis_source']!r}, not from its declared edge_axis "
                         f"(edge_fields {edge_fields}, the knife's cutting entry {rule.cutting_spec(knife)}); the cuts would be measured "
                         f"along the longest vertex axis")
# --- 두부 전용 end: knife edge check ---
# --- 두부 전용 begin: knife contact log ---
    # the knife's contacts at the collider level (the code lead's (a2) review). The body-level contact list gives the knife as one body, which cannot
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
    PARK_POS = np.array([3.0, 3.0, 3.0])  # m, far from every body; the knife rests here, gravity off, until the attach block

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
    # the press (C6): the planned left press of this draw on the CPU kinematics (press_poses.episode_press). The front camera frames the
    # press point on the top face; the left wrist camera looks from the press pose.
    kin_robot = elrobot_kin.Robot()
    try:
        press_planned = press_poses.episode_press(kin_robot, lay, episode_draws)
    except tofu_poses.PoseSolveError as err:
        refuse_seed("pose_solve", {"message": str(err)}, episode_draws)
    p_press_cam = np.asarray(press_planned["pp"], dtype=float)
    q_press_plan = np.asarray(press_planned["q"]["press"], dtype=float)
# --- 두부 전용 end: press camera point ---
    # the right tool at the cut's first pose, for the front camera's framing
    teleport(right, idxR, [*q_h30, *jaws(GEAR_CLOSED)])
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
# --- 두부 전용 begin: tofu box frame ---
                            + [tofu_centre + tofu_rot @ np.array([sx * tofu_half_x, sy * tofu_half_y, sz * tofu_half_z])
                               for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]
# --- 두부 전용 end: tofu box frame ---
# --- 두부 전용 begin: press camera frame ---
                            + [p_press_cam, p_right_h30])
# --- 두부 전용 end: press camera frame ---
    # the search: for each elevation, the distance at which the larger fill reaches FRONT_FILL_MAX; keep the elevation whose
    # smaller fill is largest, so the board, the stand-in and both tools fill the frame as evenly as this lens allows
    best = None
    for elev_deg in range(20, 81, 2):
        el = np.radians(elev_deg)
        direction = np.array([FRONT_HORIZONTAL[0] * np.cos(el), FRONT_HORIZONTAL[1] * np.cos(el), np.sin(el)])
        lo, hi = 0.05, 3.0
        for _ in range(50):
            d = 0.5 * (lo + hi)
            eye = BOARD_CENTRE + d * direction
            R_cam = Rot.from_quat(look_at_quat(eye, BOARD_CENTRE)).as_matrix()
            fw, fh = project_fill(frame_points, eye, R_cam, focal_px, cx, cy)
            if max(fw, fh) > FRONT_FILL_MAX:
                lo = d
            else:
                hi = d
        eye = BOARD_CENTRE + hi * direction
        R_cam = Rot.from_quat(look_at_quat(eye, BOARD_CENTRE)).as_matrix()
        fw, fh = project_fill(frame_points, eye, R_cam, focal_px, cx, cy)
        if best is None or min(fw, fh) > best["min_fill"]:
            best = {"elevation_deg": elev_deg, "eye": eye, "fill_width": fw, "fill_height": fh, "min_fill": min(fw, fh)}
    front_eye = best["eye"]
    front_quat = look_at_quat(front_eye, BOARD_CENTRE)
    cam_front.set_position_orientation(position=th.tensor(front_eye, dtype=th.float),
                                       orientation=th.tensor(front_quat, dtype=th.float))
    front_fit = {"eye_m": front_eye.tolist(), "target_m": BOARD_CENTRE.tolist(), "focal_length_mm": FRONT_FOCAL_MM,
                 "horizontal_aperture_mm": ap_h, "elevation_deg": best["elevation_deg"],
                 "fill_width": round(best["fill_width"], 3), "fill_height": round(best["fill_height"], 3),
                 "fill_rule": "the larger fill at %.2f, the elevation that balances the two fills best" % FRONT_FILL_MAX,
                 "points": "board top corners, the stand-in's ends and sides, both tool points"}

# --- 두부 전용 begin: approach ---
    # the approach is planned in tofu_plan.plan_episode (C6): the left arm's joint line and descent (P1 and P2a), the press's closed loop and
    # the right arm's stems. The cylinder's clean plans (the grasp's pre-grasp and descent, L1 and L2) and their lift are gone with the grasp.
# --- 두부 전용 end: approach ---
    # one integer per arm, from SeedSequence([seed, 0xDA27, arm]) (left arm 0, right arm 1): distinct across seeds and arms
    dart_seed = {arm: int(np.random.SeedSequence([SEED, tofu_dart.RNG_TAG, arm]).generate_state(1)[0]) for arm in (0, 1)}
# --- 두부 전용 begin: dart noise L ---
    # the left arm's DART offsets are the stem's, decided before the episode (tofu_plan; C6): no runtime noise draw for L1 and L2
# --- 두부 전용 end: dart noise L ---
# --- 두부 전용 begin: dart noise R ---
# --- 두부 전용 end: dart noise R ---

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

# --- 두부 전용 begin: L1 approach ---
    # L1 (the cylinder's joint line to the pre-grasp point) is gone with the grasp (C6): the left arm's P1 is tofu_plan's joint line
# --- 두부 전용 end: L1 approach ---

# --- 두부 전용 begin: L2 approach ---
    # L2 (the cylinder's IK descent to the grasp point) is gone with the grasp (C6): the left arm's P2a is tofu_plan's descent, the press
# --- 두부 전용 end: L2 approach ---

# --- 두부 전용 begin: dart stems R ---
    # the right arm's DART stem (R1 and R2) is decided in tofu_plan.plan_episode before the episode, with the left arm at its press pose
    # (C4c, C6); its rows are made from the press's last command once the press has ended (the press-end block)
# --- 두부 전용 end: dart stems R ---

# --- 두부 전용 begin: left lift ---
    # the left lift (L5b) is planned from the held press pose by tofu_plan.timeline_rows (lift_rows); it is made once the press has ended (C6)
# --- 두부 전용 end: left lift ---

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
    # the left camera: at the press pose (the planned one, C6), aimed at the stand-in
    set_left_q(q_press_plan)
    # the CPU kinematics' tool point at the press pose against the simulator's tool frame (C6): the same frame, or the press's contact-face
    # offset (from the CPU kinematics) is not the simulator's
    tool_check_mm = float(np.linalg.norm(np.asarray(tool_pose(left)[0], dtype=float) - tofu_plan.left_tool(kin_robot, q_press_plan)[0]) * 1000.0)
# --- 두부 전용 end: left camera pose ---
    G_l, R_l = gripper_pose(left)
    # --- 두부 전용 begin: wrist mount left ---
    LEFT_MOUNT = wrist_in_use["left"]  # research 1's fixed mount, pinned and read at the layout check (the block "wrist mount pin"); a guard-only run may replace it (B6)
    # --- 두부 전용 end: wrist mount left ---
    # the right camera: at the 80 mm bottom pose (h0), aimed at the cut point (the knife edge midpoint), the stand-in in view
    teleport(right, idxR, [*q_h0_rep, *jaws(GEAR_CLOSED)])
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
    RIGHT_MOUNT = wrist_in_use["right"]  # research 1's fixed mount, pinned and read at the layout check (the block "wrist mount pin"); a guard-only run may replace it (B6)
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
    gp_s, gq_s = right.links["Gripper_Base_v1_1"].get_position_orientation()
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

    def place_cuc():
# --- 두부 전용 begin: tofu box docstring ---
        """The 두부 상자 at its start pose, at rest."""
# --- 두부 전용 end: tofu box docstring ---
# --- 두부 전용 begin: tofu box place ---
        cuc.set_position_orientation(position=th.tensor(tofu_centre, dtype=th.float), orientation=th.tensor(tofu_quat, dtype=th.float))
# --- 두부 전용 end: tofu box place ---
        cuc.set_linear_velocity(th.zeros(3, dtype=th.float))
        cuc.set_angular_velocity(th.zeros(3, dtype=th.float))

    place_cuc()

# --- 두부 전용 begin: press plan and targets ---
    # the box as the simulator reads it after its first placement, before any physics step (C6): the press is planned on it
    box_meas_1 = {"centre_m": [float(v) for v in cuc.get_position_orientation()[0]],
                  "quat_xyzw": [float(v) for v in cuc.get_position_orientation()[1]]}
    # the press's plan (C6 fix): the first episode's stiffnesses, or the measured stiffness of a later episode (PRESS_K_NMM, from the batch)
    try:
        press_k = float(PRESS_K_NMM) if PRESS_K_NMM else None
        # the two-speed press (design 5.30 (A)): with the batch's stiffness, v2(K); without one, the first episode measures its own K, so the
        # first episode's two-speed plan (v2_first_episode) is used
        press_plan_obj = press_control.PressPlan.v2(press_k) if press_k is not None else press_control.PressPlan.v2_first_episode()
    except ValueError as err:
        raise SystemExit(f"refused: the press stiffness {PRESS_K_NMM!r} gives no press plan ({err})")
    # the episode's planned timeline (tofu_plan.plan_episode) in the design's order: the draws, the right poses, the left press on the measured
    # box, the stems, and the planned gap of both arms on both variants (the press's top and its deepest bound). A pose that does not solve, a
    # stem that cannot be drawn, a plan that breaks the order rule, or a planned gap that fails refuses the seed before its folder is made.
    clearance = ExactClearance(str(Path(__file__).resolve().parent / "collider_hulls.npz"), T_G_knife=T_G_KNIFE)
    try:
        press_plan = tofu_plan.plan_episode(kin_robot, lay, episode_draws, episode_poses, seed=SEED, sigma_m=SIGMA_MM * 1e-3,
                                            tau_s=DART_TAU_S, clip_m=DART_CLIP_M, dt_s=DART_DT, T_knife=T_G_KNIFE,
                                            clearance=clearance, box_meas=box_meas_1, plan=press_plan_obj, r3b_path=R3B_PATH)
    except tofu_poses.PoseSolveError as err:
        refuse_seed("pose_solve", {"message": str(err)}, episode_draws)
    except dart_stream.DartInfeasible as err:
        refuse_seed(err.reason, {"message": str(err)}, episode_draws)
    except ValueError as err:  # the order rule and the phase counts (tofu_plan.check_order, check_retreat, assemble)
        raise SystemExit(f"refused: {err}")
    for name in ("top", "bound"):  # a planned gap that fails names its variant, phase, tick, step and bodies
        if not press_plan["variants"][name]["gap"]["ok"]:
            refuse_seed("plan_gap", dict(press_plan["variants"][name]["gap"]["first_bad"], variant=name), episode_draws)
# --- 두부 전용 end: press plan and targets ---
# --- 두부 전용 begin: camera guard ---
    # The pre-start camera guard (B5; the coordinator's rule of 11-14). Before this seed's folder is made, the planned points of the front camera
    # and of both wrist cameras, at every physics step of both variants, keep CAMERA_CLEARANCE_MM from the scene's static surfaces and from both
    # arms and the knife, except that each camera leaves out its own mount body (camera_guard_arms.OWN_MOUNT_PARTS). A camera that does not keep
    # it refuses the seed (camera_clearance); a guard that raises stops the run, so no black stream is recorded. In a CAMERA_GUARD_ONLY run (B6)
    # both variants are checked, the record is written, and the run ends with exit 0 instead of refusing.
    guard_results, guard_surfaces, guard_error = [], None, None
    guard_mounts = {camera_guard_arms.WRIST_LEFT: LEFT_MOUNT, camera_guard_arms.WRIST_RIGHT: RIGHT_MOUNT}
    guard_focal = {camera_guard_arms.WRIST_LEFT: IMG * FRONT_FOCAL_MM / WRIST_APERTURE_MM["wrist_left"],
                   camera_guard_arms.WRIST_RIGHT: IMG * FRONT_FOCAL_MM / WRIST_APERTURE_MM["wrist_right"]}
    try:
        # the static surfaces: every visible gprim under /World, except the two robots and the knife, which the arms' clearance measures
        guard_soups, guard_surfaces = scene_surfaces.read_surfaces(og.sim.stage, root_path="/World",
                                                                   exclude_prefixes=(left.prim_path, right.prim_path, knife.prim_path))
        guard_static = camera_clearance.StaticSurfaces(guard_soups)
        guard_front = (np.asarray(front_eye, dtype=float), Rot.from_quat(front_quat).as_matrix(), focal_px)
        for guard_name in ("top", "bound"):
            guard_var = press_plan["variants"][guard_name]
            guard_steps = plan_gap.two_arm_steps(np.asarray(guard_var["rows"], dtype=float))
            guard_poses = [plan_gap.arm_poses_and_knife(kin_robot, row, T_G_KNIFE) for row in guard_steps]
            guard_result = camera_guard_arms.check_variant(guard_name, guard_poses, front=guard_front, mounts=guard_mounts,
                                                           wrist_focal_px=guard_focal, phases=guard_var["names"], static=guard_static,
                                                           clearance=clearance, width=IMG, height=IMG)
            guard_results.append(guard_result)
            if not guard_result["check"]["ok"] and not CAMERA_GUARD_ONLY:
                refuse_seed("camera_clearance", camera_guard_arms.refusal_detail(guard_result), episode_draws)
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
        guard_json.write_text(json.dumps(camera_guard_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(NAME, "camera guard only:", "ok" if camera_guard_out["ok"] else "not ok", "seconds", camera_guard_out["seconds"],
              "record", str(guard_json), flush=True)
        if guard_error is not None:
            raise SystemExit(f"refused: the camera guard failed: {guard_error} (the record is in {guard_json})")
        return
# --- 두부 전용 end: camera guard ---
# --- 두부 전용 begin: press plan and targets, the press ---
    press_top_plan_q = np.asarray(press_plan["variants"]["top"]["q_hold"], dtype=float)
    dart_stems = {"left": dart_plan.stem_record(press_plan["stems"]["left"], "left", SEED, SIGMA_MM * 1e-3, DART_TAU_S, DART_CLIP_M, DART_DT),
                  "right": dict(dart_plan.stem_record(press_plan["stems"]["right"], "right", SEED, SIGMA_MM * 1e-3, DART_TAU_S, DART_CLIP_M,
                                                      DART_DT),
                                left_static_q_rad=[float(v) for v in press_top_plan_q],
                                left_static="the left press pose on the top face, the pose the right stem was decided with (C5 order)")}
    # the press (C6): the controller's state and its command for the next tick, the press point and the press pose's goals on the measured box,
    # the contact face's offset, and the joints of the last command (the left arm's hold for the right arm's phases once the press has ended)
    press = {"state": press_control.PressState(), "plan": press_plan_obj,
             "pp": np.asarray(press_plan["press"]["pp"], dtype=float),
             "goal": np.asarray(press_plan["press"]["goal_tool"]["press"], dtype=float),
             "R": np.asarray(press_plan["press"]["R_goal"]["press"], dtype=float),
             "offset": press_poses.patch_offset_tool(kin_robot, lay), "q": None, "ticks": 0, "stop": None, "ik_max_mm": 0.0, "ik_max_rad": 0.0}
    press["cmd"] = press_control.command_of(press["state"])
    press["span0"], press["gate"] = 0, None  # the press's physics steps start at P1 (C7); the gate is set at the press's end
    geom_steps = []  # every physics step of the episode, after the settle: the press record (C7, C8)
    record_errors = {}  # the record-only computations that failed (tofu_record.guarded_record): name -> {first_error, count}; {} when none did
    p4_orient = []  # the left hand's orientation error against its plan at each P4 tick, in the tofu's frame [deg] (2026-11-14)
    GATE4_FOOTPRINTS, GATE4_FILE_SHA256, GATE4_SOURCE = press_gates.load_footprints()  # gate 4's jaw footprints (design 5.15) and their file's sha256
    press_contact_rows = []  # every box report of the episode's steps, zero impulse included: the contact record (press_contacts)
    press_counterparts = set()  # the box's body names over those reports; the json lists the set once
    # the expert's targets per tick: S0, P1 and P2a are the planned rows (tofu_plan.timeline_rows, at the top variant's pose; the right arm's rows
    # after the press are made from the press's last command, in the press-end block of the loop); the press's commands are made per tick
    hold0 = pack(ZERO, LEFT_GEAR, ZERO, GEAR_CLOSED)
    NO_DART = np.zeros((2, 2))
    clean, exe, dart = {}, {}, {}
    planned_codes = tofu_plan.timeline_rows(kin_robot, episode_poses, press_plan["approach"], press_plan["stems"], press_top_plan_q, LEFT_GEAR,
                                                 press_plan["legs"])
    for code in (0, 1, 2):
        clean[code], exe[code], dart[code] = planned_codes[code]["clean"], planned_codes[code]["exec"], planned_codes[code]["dart"]

    def press_guard_ticks():
        """The runner's guard on the press's ticks (C6, the code lead's item 7): press_control.guard_ticks, the controller's own longest press at
        the current hover plus two ticks, so the controller ends first. PRESS_TICKS_CAP in the environment replaces it for a crash check."""
        return press_control.guard_ticks(press["plan"], press["state"].hover_mm, PRESS_TICKS_CAP_OVERRIDE)

    def press_command():
        """The left arm's command for this press tick (C6): the press pose's tool goal moved by the controller's side correction and raised to
        its height, solved on the CPU kinematics from the last command with the press's own tolerances. A command the solve misses by more
        than press_poses' check stops the episode before its tick (press_ik_residual). The largest residuals of the press are recorded for the
        json (the code lead's review of crash check 2, 2026-11-14)."""
        cmd = press["cmd"]
        q, r_mm, r_rad = press_poses.command_joints(kin_robot, press["q"], press["goal"], press["R"], cmd.h_mm, cmd.side_xy_mm)
        press["ik_max_mm"], press["ik_max_rad"] = max(press["ik_max_mm"], r_mm), max(press["ik_max_rad"], r_rad)
        if press_poses.command_missed(r_mm, r_rad):
            press["stop"] = press_control.FAIL_IK_RESIDUAL
        press["q"] = q
        tgt = pack(q, LEFT_GEAR, ZERO, GEAR_CLOSED)
        return tgt, tgt, NO_DART

    def press_after_tick(code):
        """The press record of this tick and, on P1, P2a and the press, the controller's next command (C6, C7; the code lead's item 9). Every
        tick records the force (the mean of its last three physics steps, press_checks.normal_force_N), the contact flag (a jaw's box report with
        a positive impulse, in any of its steps), the report flag (any box report, zero impulse included: the diagnostic), the contact face after
        the tick's physics, and the 1b measure (the mean of its last three steps of |impulse| / dt). The other ticks record an empty stage and
        no height."""
        steps = cur["press_steps"]
        forces = [f for f, _c, _b, _r in steps]
        fields = {"press_stage": "", "press_force_N": float(np.mean(forces[-3:])) if forces else float("nan"),
                  "press_contact": bool(any(c for _f, c, _b, _r in steps)),
                  "press_contact_report": bool(any(r for _f, _c, _b, r in steps)),
                  "press_h_mm": float("nan"), "press_side_xy_mm": [float("nan")] * 2,
                  "press_force_1b_N": float(np.mean([b for _f, _c, b, _r in steps][-3:])) if steps else float("nan")}
        p_t, q_t = tool_pose(left)
        face = press_poses.face_from_tool(p_t, Rot.from_quat(q_t).as_matrix(), press["offset"])
        fields["press_face_m"] = [float(v) for v in face]
        if code not in (1, 2, tofu_plan.PRESS_CODE) or press["cmd"].done:
            return fields, None
        cmd = press["cmd"]
        obs = press_poses.observe(face, press["pp"], cmd.h_mm, cmd.side_xy_mm, forces, fields["press_contact"])
        press["state"], press["cmd"] = press_control.step(press["state"], press_control.Observation(**obs), press["plan"])
        if code == tofu_plan.PRESS_CODE:
            press["ticks"] += 1
        fields.update({"press_stage": cmd.stage, "press_h_mm": float(cmd.h_mm), "press_side_xy_mm": [float(v) for v in cmd.side_xy_mm]})
        if cmd.stage == "P4":  # this tick's hand orientation against its plan, in the tofu's frame (the code lead's request, 2026-11-14)
            p4_orient.append(press_gates.orientation_error_deg(Rot.from_quat(q_t).as_matrix(), press["R"], episode_draws["yaw_deg"]))
        return fields, press["cmd"].failure
# --- 두부 전용 end: press plan and targets, the press ---



    plan_clean, plan_exec, plan_dart = clean, exe, dart
# --- 두부 전용 begin: plan gap check ---
    # the planned gap is checked in the press plan and targets block above, on both variants (C6)
# --- 두부 전용 end: plan gap check ---
# --- 두부 전용 begin: output folder ---
    # the episode's folder is made after every refusal above (the code lead's review, 2026-11-14): a refused seed leaves only its record
    OUT.mkdir(parents=True, exist_ok=True)
# --- 두부 전용 end: output folder ---

    cur = {"target": hold0.copy(), "blade": [], "grav_left": np.zeros(7), "grav_right": np.zeros(7), "tick": 0, "phase": 0}
# --- 두부 전용 begin: press steps init ---
    cur["press_steps"] = []  # the press force of each physics step of the tick (C6); the settle's steps are cleared at the first tick
# --- 두부 전용 end: press steps init ---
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
# --- 두부 전용 end: right kp target ---
                                      indices=idxR, drive=True)
            right.set_joint_efforts(th.zeros((1, 2), dtype=th.float), indices=idxR[7:])  # the jaws only: no effort on the arm joints
# --- 두부 전용 begin: left kp target ---
            left.set_joint_positions(th.tensor([[*effort_model.drive_target_with_ff(qLt, g_left, kp=LEFT_KP), jl, jlr]], dtype=th.float),
# --- 두부 전용 end: left kp target ---
                                     indices=idxL, drive=True)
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
# --- 두부 전용 begin: knife step counted ---
        knife_log_state["recording"] = sink is None  # the pre-step event counts this step only when geom_steps keeps it (the settle's steps are not)
# --- 두부 전용 end: knife step counted ---
        og.sim.step_physics()
# --- 두부 전용 begin: knife blade step ---
        cur["blade_low"].append(knife_blade_low_mm())  # the lowest blade sample above the board, this physics step (C2)
# --- 두부 전용 end: knife blade step ---
# --- 두부 전용 begin: press step ---
        geom = press_step_geom()  # this physics step's press record: the force, the jaw contacts, the other-link touch, the joints (C6, C7, C8)
        knife_log_state["recording"] = False  # this step is done; the next physics step sets the flag again
        cur["press_steps"].append((geom["force"], geom["contact"], geom["force_1b"], geom["contact_report"]))
        if sink is None:  # the settle's steps are not the episode's
            geom_steps.append(geom)
            # every box report of the episode's steps, zero impulse included: the contact record (the code lead's request, 2026-11-14); the
            # step's index in its tick is its place in cur["press_steps"], which the tick resets at its start
            press_contact_rows.extend(press_contact.report_rows(geom["reports"], LEFT_LINK_INDEX, cur["tick"], len(cur["press_steps"]) - 1))
            press_counterparts.update(press_contact.counterparts(geom["reports"]))
# --- 두부 전용 end: press step ---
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
# --- 두부 전용 end: settle kp ---
                                             first_check=SETTLE_MIN_STEPS)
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
        return knife_blade.lowest_above_board_mm(KNIFE_BLADE_KFRAME, mat(p, q), BOARD_TOP_Z)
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

    def jaw_touch_cuc():
        out = []
        for jn in JAW_LINKS:
# --- 두부 전용 begin: tofu box contact ---
            out.append(press_contact.step_contacts(contact_reports(jn), JAW_LINKS)["contact"])  # a box report with a positive impulse on this jaw
# --- 두부 전용 end: tofu box contact ---
        return np.array(out)
# --- 두부 전용 begin: press force ---
    LEFT_LINK_INDEX = {name: i for i, name in enumerate(left.links)}  # the contact record's link index: the json lists these names in this order

    def contact_reports(lname):
        """The box's reports of one left link, with the fields press_contact reads; the link's other contacts are not read. The dt is the report's
        own, or the physics step's when it has none (time_base.contact_dt)."""
        out = []
        for c in left.links[lname].contact_list():
            if "tofu_box" not in str(c.body0) and "tofu_box" not in str(c.body1):
                continue
            out.append({"link": lname, "body0": str(c.body0), "body1": str(c.body1), "normal": [float(v) for v in c.normal],
                        "impulse": [float(v) for v in c.impulse], "position": [float(v) for v in c.position],
                        "dt": time_base.contact_dt(float(c.dt), time_base_rec["physics_dt_s"])})
        return out

    def tofu_state_now():
        """The tofu's bodies at this physics step, for the visual penetration (the code lead's (b)): the box's pose until a cut, then the poses of
        the latest cut's pieces, with the number of accepted cuts so far (a cut after the first is counted, not measured). A pose the simulator
        cannot give raises, and the caller's guard names it."""
        accepted = [r for r in cut_rule.cut_log if "refused" not in r]
        if not accepted:
            return {"box": pose_matrix(cuc)}
        names = [str(n) for n in accepted[-1].get("pieces", [])]
        return {"pieces": names, "mats": [pose_matrix(scene.object_registry("name", n)) for n in names], "cut_count": len(accepted)}

    def press_step_geom():
        """This physics step's press record (C6, C7, C8): the press force (press_checks.normal_force_N over the jaw-to-box contacts with a positive
        impulse, sign-free), whether a jaw touches the box, the jaws' contact normals and points, whether another left link touches the box, the
        box reports themselves (zero impulse included: the contact record), and the joints of both arms. press_contact.step_contacts decides which
        reports are contacts; the left links' contacts are read once per step."""
        reports = []
        for lname in left.links:
            reports.extend(contact_reports(lname))
        hits = press_contact.step_contacts(reports, JAW_LINKS)
        jl = left.get_joint_positions().float()
        jr = right.get_joint_positions().float()
        qL = jl.cpu().numpy()[arm_idx_L]
        qR = jr.cpu().numpy()[arm_idx_R]
        # the measured gripper angles [rad], as the tick's state holds them (the jaw joint over GEAR_M_PER_RAD): the actual gap needs them
        gears = [float(jl[dL[JAW_2]]) / GEAR_M_PER_RAD, float(jr[dR[JAW_2]]) / GEAR_M_PER_RAD]
        # the board's contacts and the knife's and the right Gripper_Base's poses at this step (the code lead's (a2)); each read is guarded, so a failed
        # one leaves an empty list or a null pose and is named in record_errors. The knife's contacts come from the contact-report log, by phys_step.
        board_reports = tofu_record.guarded_record(record_errors, "board_contacts",
                                                   lambda: tofu_record.contact_dicts(board.contact_list()), default=[])
        knife_mat = tofu_record.guarded_record(record_errors, "knife_pose_step", lambda: pose_matrix(knife.root_link), default=None)
        gripper_mat = tofu_record.guarded_record(record_errors, "gripper_pose_step",
                                                 lambda: pose_matrix(right.links["Gripper_Base_v1_1"]), default=None)
        # the tofu's bodies at this step, for the visual penetration (the code lead's (b)); read in the episode's own steps only, since the settle's
        # steps are not in geom_steps; a failed read is named in record_errors and the step is then unmeasured
        tofu_state = (tofu_record.guarded_record(record_errors, "tofu_state_step", tofu_state_now, default=None)
                      if knife_log_state["recording"] else None)
        return {"force": hits["force"], "force_1b": hits["force_1b"], "contact": hits["contact"], "contact_report": hits["report_seen"],
                "normals": hits["normals"], "points": hits["points"], "links": hits["links"], "contact_forces": hits["forces"],
                "other": hits["other"], "reports": reports,
                "q": np.concatenate([qL, qR]).astype(float), "gears": gears,
                "phys_step": knife_log_state["step"], "board_reports": board_reports, "knife_mat": knife_mat, "gripper_mat": gripper_mat,
                "tofu": tofu_state}

    def evaluate_press_gate():
        """The press gate (C7, design section 2): the window is the last 60 physics steps of the press (P4's last 0.5 s); the tofu's track runs
        from the tick before the first press contact to the end of the press; the contacts and the other links are read over the press's
        physics steps. Returns press_gates.evaluate_gate's verdict, with the 1b measure's window numbers recorded beside it."""
        span = geom_steps[press["span0"]:]
        window = span[-press_gates.GATE_WINDOW_STEPS:]
        contact_ticks = [t for t, c in enumerate(rec["press_contact"]) if c]
        ref = max(contact_ticks[0] - 1, 0) if contact_ticks else 0
        stand = np.array(rec["stand_in"], dtype=float).reshape(-1, 7)
        move_mm, yaw_deg = press_gates.track_extent(stand[:, 0:3], stand[:, 3:7], ref)
        normals = [n for g in span for n in g["normals"]]
        points = [p for g in span for p in g["points"]]
        arm = any(hit["phase"] in (1, 2, tofu_plan.PRESS_CODE) for hit in arm_hits)
        gate = press_gates.evaluate_gate(force_window_N=[g["force"] for g in window], f_lo_N=press["plan"].f_lo_n,
                                         f_hi_N=press["plan"].f_hi_n, move_mm=move_mm, yaw_deg=yaw_deg, contact_normals=normals,
                                         contact_points=points, face_centre=press["pp"], face_yaw_deg=episode_draws["yaw_deg"],
                                         other_link_touch=any(g["other"] for g in span), arm_hit=arm, footprints=GATE4_FOOTPRINTS)
        gate["force_1b_window"] = tofu_record.press_force_1b_window([g["force_1b"] for g in span], press_gates.GATE_WINDOW_STEPS)
        gate["force_1b_definition"] = ("the 1b measure (episode_1b.py 743): per physics step, the sum over the jaws' contacts of |impulse| / dt; "
                                       "recorded beside the normal component, not used by the gate or the controller")
        # gate 4's records (design 5.15; research 2's request, 2026-11-14): the contact points with their window force and their distances, the
        # footprints' record, and the nominal pressure with the largest press force over the press
        links = [l for g in span for l in g["links"]]
        press["gate4_points"] = press_gates.contact_point_table([g["points"] for g in span], [g["links"] for g in span],
                                                              [g["contact_forces"] for g in span], press_gates.GATE_WINDOW_STEPS,
                                                              press["pp"], episode_draws["yaw_deg"], GATE4_FOOTPRINTS)
        press["gate4_footprint"] = press_gates.footprint_record(points, links, press["pp"], episode_draws["yaw_deg"], GATE4_FOOTPRINTS)
        press["gate4_pressure"] = press_gates.pressure_nominal_kpa(float(np.mean([g["force"] for g in window])),
                                                                  press_gates.press_force_max_N([g["force"] for g in span]))
        return gate
# --- 두부 전용 end: press force ---

# --- 두부 전용 begin: tofu box rest ---
    # the start settle (P0-7), then the 두부 상자 back at its start pose, at rest
# --- 두부 전용 end: tofu box rest ---
    settle_steps, conv, settle_rec, settle_checks = settle_start(strict=True)
    place_cuc()
# --- 두부 전용 begin: box measured again ---
    # the box after the start settle's second placement: the same pose as the first (C6); the difference is recorded, not used
    box_meas_2 = {"centre_m": [float(v) for v in cuc.get_position_orientation()[0]],
                  "quat_xyzw": [float(v) for v in cuc.get_position_orientation()[1]]}
    box_second = {"diff_mm": float(np.linalg.norm(np.array(box_meas_2["centre_m"]) - np.array(box_meas_1["centre_m"])) * 1000.0),
                  "quat_abs_dot": float(abs(np.dot(box_meas_2["quat_xyzw"], box_meas_1["quat_xyzw"])))}
# --- 두부 전용 end: box measured again ---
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

# --- 두부 전용 begin: press keys ---
    keys = ("front", "wrist_left", "wrist_right", "state", "action", "action_exec", "ee_left", "ee_right", "knife",
            "ff_gravity_torque", "torque_model_clipped_mean", "torque_demand_absmax", "phase", "blade_force_N", "stand_in", "jaw_touch", "dart_offset",
            "press_stage", "press_force_N", "press_contact", "press_contact_report", "press_face_m", "press_h_mm", "press_side_xy_mm",
            "press_force_1b_N")
# --- 두부 전용 end: press keys ---
    rec = {k: [] for k in keys}
# --- 두부 전용 begin: knife tick init ---
    rec["knife_edge_min_mm"] = []  # the lowest blade sample above the board, per tick (C2)
    rec["knife_edge_step_mm"] = []  # the same samples, one row per tick in physics-step order (tofu_record.knife_edge_step_row)
    if steps_per_tick != tofu_record.KNIFE_STEPS_PER_TICK:  # refused before the run: the step record's width is a tick's physics steps
        raise SystemExit(f"refused: a tick has {steps_per_tick} physics steps, but the knife step record is "
                         f"{tofu_record.KNIFE_STEPS_PER_TICK} wide")
# --- 두부 전용 end: knife tick init ---
# --- 두부 전용 begin: piece and board pose init ---
    def pose7(obj):
        """A scene object's world pose as position and quaternion (xyzw); NaN when the object is not in the scene."""
        if obj is None:
            return np.full(7, np.nan)
        pos, quat = obj.get_position_orientation()
        return np.concatenate([np.asarray(pos, dtype=float).reshape(3), np.asarray(quat, dtype=float).reshape(4)])

    def piece_names_now():
        """The pieces of the last cut, from the cut rule's live log; none before a cut."""
        return [str(n) for n in next((r.get("pieces", []) for r in reversed(cut_rule.cut_log) if "refused" not in r), [])]

    def piece_rows_now():
        names = piece_names_now()
        return tofu_record.piece_pose_rows({n: pose7(scene.object_registry("name", n)) for n in names}, names)

    rec["piece_pose"] = []  # the two pieces of the last cut, per tick: position and quaternion (xyzw); NaN before the cut
    rec["board_pose"] = []  # the board's pose, per tick: a fixed base, so the reading is the check that it did not move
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
    tick = 0
    for code, name, n_ticks in PHASES:
        phase_start[name] = tick
# --- 두부 전용 begin: tick iterator ---
        if code == 1:  # the press's physics steps start with P1 (C7): the gate reads from here on
            press["span0"] = len(geom_steps)
        for i in (range(10 ** 6) if n_ticks is None else range(n_ticks)):  # the press runs until its controller ends or the guard stops it (C6)
# --- 두부 전용 end: tick iterator ---
# --- 두부 전용 begin: tick command ---
            if code == tofu_plan.PRESS_CODE:  # the closed loop: the controller's command for this tick (C6)
                if press["cmd"].done:  # the press ended at GATE, or failed (a failure stops after the tick that made it)
                    break
                if press["ticks"] >= press_guard_ticks():  # the guard (C6, item 7): the controller ends first
                    stopped = "press_tick_cap"
                    stop_source = "guard"
                    break
                tgt_clean, tgt, dart_row = press_command()
                if press["stop"] is not None:  # the arm cannot reach the command: the episode stops before this tick
                    stopped = press["stop"]
                    stop_source = "runner_ik"
                    break
            else:  # the planned rows of S0, P1, P2a and the right arm's phases
                tgt_clean, tgt, dart_row = plan_clean[code][i], plan_exec[code][i], plan_dart[code][i]
# --- 두부 전용 end: tick command ---
            cur["blade"] = []
# --- 두부 전용 begin: knife tick reset ---
            cur["blade_low"] = []
# --- 두부 전용 end: knife tick reset ---
# --- 두부 전용 begin: press tick reset ---
            cur["press_steps"] = []  # the press force of each physics step of this tick (C6)
# --- 두부 전용 end: press tick reset ---
            cur["clipped"], cur["demand"] = [], []
            cur["tick"], cur["phase"] = tick, code
            imgs, first, conv = capture(with_convergence=DIAG)
            qLs = [float(left.get_joint_positions().float()[dL[n]]) for n in ARM]
            qRs = [float(right.get_joint_positions().float()[dR[n]]) for n in ARM]
            gL = float(left.get_joint_positions().float()[dL[JAW_2]]) / GEAR_M_PER_RAD
            gR = float(right.get_joint_positions().float()[dR[JAW_2]]) / GEAR_M_PER_RAD
            pl, ql = tool_pose(left)
            pr, qr = tool_pose(right)
            kp, kq = knife_pose()
# --- 두부 전용 begin: tofu box alive ---
            alive = scene.object_registry("name", "tofu_box") is not None
# --- 두부 전용 end: tofu box alive ---
            cp, cq = cuc.get_position_orientation() if alive else (None, None)
            rec["front"].append(imgs["front"])
            rec["wrist_left"].append(imgs["wrist_left"])
            rec["wrist_right"].append(imgs["wrist_right"])
            rec["state"].append(np.array([*qLs, gL, *qRs, gR]))
            rec["ee_left"].append(np.concatenate([pl, ql]))
            rec["ee_right"].append(np.concatenate([pr, qr]))
            rec["knife"].append(np.concatenate([kp, kq]))
            rec["phase"].append(code)
            rec["stand_in"].append(np.concatenate([[float(v) for v in cp], [float(v) for v in cq]]) if alive
                                   else np.full(7, np.nan))
# --- 두부 전용 begin: piece and board pose tick ---
            rec["board_pose"].append(tofu_record.guarded_record(record_errors, "board_pose", lambda: pose7(board), default=np.full(7, np.nan)))
            rec["piece_pose"].append(tofu_record.guarded_record(record_errors, "piece_pose", piece_rows_now, default=np.full((2, 7), np.nan)))
# --- 두부 전용 end: piece and board pose tick ---
            rec["jaw_touch"].append(jaw_touch_cuc())
            if DIAG:
                diag["first_read_front"].append(first["front"])
                diag["first_read_wrist_left"].append(first["wrist_left"])
                diag["first_read_wrist_right"].append(first["wrist_right"])
                diag["render_convergence_mean_abs_0_255"].append([conv[n] for n in ("front", "wrist_left", "wrist_right")])
# --- 두부 전용 begin: tick command moved ---
            # (the tick's command is set at the tick's start, above)
# --- 두부 전용 end: tick command moved ---
            start = cur["target"].copy()
            for s in range(steps_per_tick):
                physics_step(start + (s + 1) / steps_per_tick * (tgt - start))
            cur["target"] = tgt.copy()
            rec["action"].append(tgt_clean.copy())
            rec["action_exec"].append(tgt.copy())
# --- 두부 전용 begin: dart offset tick ---
            rec["dart_offset"].append(np.array(dart_row, dtype=float).copy())
# --- 두부 전용 end: dart offset tick ---
            rec["ff_gravity_torque"].append(np.array([*cur["grav_left"], 0.0, *cur["grav_right"], 0.0]))
            clip_arr, dem_arr = np.array(cur["clipped"]), np.array(cur["demand"])
            rec["torque_model_clipped_mean"].append(np.concatenate(
                [clip_arr[:, :7].mean(0), [0.0], clip_arr[:, 7:].mean(0), [0.0]]))
            rec["torque_demand_absmax"].append(np.concatenate(
                [np.abs(dem_arr[:, :7]).max(0), [0.0], np.abs(dem_arr[:, 7:]).max(0), [0.0]]))
            rec["blade_force_N"].append(max(cur["blade"], default=0.0))
# --- 두부 전용 begin: knife tick record ---
            rec["knife_edge_min_mm"].append(min(cur["blade_low"], default=float("nan")))  # the lowest blade sample of the tick (C2)
            rec["knife_edge_step_mm"].append(tofu_record.knife_edge_step_row(cur["blade_low"]))  # the same samples by physics step
# --- 두부 전용 end: knife tick record ---
            tick += 1
# --- 두부 전용 begin: press tick ---
            press_fields, press_stop = press_after_tick(code)
            for k, v in press_fields.items():
                rec[k].append(v)
            if press_stop is not None:  # the press's controller failed at this tick: the episode ends here (C6)
                stopped = press_stop
                stop_source = "controller"
                break
# --- 두부 전용 end: press tick ---
        phases_run.append(name)
# --- 두부 전용 begin: press phase end ---
        if code == 2 and stopped is None:  # the left arm's last approach command: the press starts from it (C6)
            press["q"] = np.asarray(exe[2][-1][0:7], dtype=float)
        if code == tofu_plan.PRESS_CODE and stopped is None and not press["cmd"].done:
            stopped = "press_tick_cap"  # the guard (C6, item 7): the controller did not end within the press guard
            stop_source = "guard"
        if code == tofu_plan.PRESS_CODE and stopped is None:  # the gate (C7): a failure ends the episode before the right arm moves
            press["gate"] = evaluate_press_gate()
            if not press["gate"]["passed"]:
                stopped = press["gate"]["failure"]
                stop_source = "gate"
        if code == tofu_plan.PRESS_CODE and stopped is None:  # the right arm's rows, the left arm held at the press's last command (C6)
            rows_rt = tofu_plan.timeline_rows(kin_robot, episode_poses, press_plan["approach"], press_plan["stems"], press["q"], LEFT_GEAR,
                                                press_plan["legs"])
            for c in tofu_plan.POST_PRESS_CODES:  # the phases after the press, from the plan (a literal went stale at the L5 merge)
                clean[c], exe[c], dart[c] = rows_rt[c]["clean"], rows_rt[c]["exec"], rows_rt[c]["dart"]
        if stopped is not None:  # a press failure or a guard: the episode ends here, a failed executed episode (C6)
            break
# --- 두부 전용 end: press phase end ---

    T = tick
# --- 두부 전용 begin: joint limits ---
    # the arms' joints against their limits over the run (C8): a run of more than 12 physics steps within 0.001 rad of a limit is joint_limit;
    # the episode is labelled with it, not discarded
    q_run = np.array([g["q"] for g in geom_steps], dtype=float).reshape(-1, 14) if geom_steps else np.zeros((0, 14))
    joint_limit_rec = {"left": press_gates.joint_limit_record(q_run[:, :7], LOW, HIGH),
                       "right": press_gates.joint_limit_record(q_run[:, 7:], LOW_R, HIGH_R)}
    joint_limit_failed = bool(joint_limit_rec["left"]["failed"] or joint_limit_rec["right"]["failed"])
# --- 두부 전용 end: joint limits ---
# --- 두부 전용 begin: actual gap record ---
    # the actual two-arm gap, the step motion, and the pieces of the last cut, computed after the run (the code lead's requests, 2026-11-14). The
    # distance is exact (ExactClearance on the union hulls, the knife on its mount) and nothing here touches the physics. Each record has its own
    # guard: a failure leaves that record null and names it in record_errors (guarded_record). The link poses are the one shared step.

    def link_poses_by_step():
        """The exact-distance object, each arm's link poses at each physics step (from the joints and the measured gripper angles), the tick of
        each step, and the hulls file's sha256. A step count that does not match the ticks is refused: the step-to-tick map would be wrong."""
        import arm_poses  # the link poses of one arm from its joints and gripper angle (C11)
        from arm_ik import BASE_WORLD_M  # the arms' base frames: translations only (knife_frame_nograv.json)
        from exact_clearance import ExactClearance  # the exact convex distance between the two arms' hulls (coder 1's C14a)
        hulls = Path(__file__).resolve().parent / "collider_hulls.npz"
        T = len(rec["phase"])
        if len(geom_steps) != T * steps_per_tick:
            raise ValueError(f"{len(geom_steps)} physics steps for {T} ticks of {steps_per_tick} steps")
        exact = ExactClearance(hulls, T_G_knife=T_G_KNIFE, shape="union")
        left_by_step = [arm_poses.arm_link_poses(kin_robot, g["q"][:7], g["gears"][0], BASE_WORLD_M["left"]) for g in geom_steps]
        right_by_step = [arm_poses.arm_link_poses(kin_robot, g["q"][7:], g["gears"][1], BASE_WORLD_M["right"]) for g in geom_steps]
        return {"exact": exact, "left": left_by_step, "right": right_by_step,
                "ticks": [i // steps_per_tick for i in range(len(geom_steps))], "hulls_sha256": exact.hulls_sha256}

    def actual_gap_of(poses):
        import time as wall_time  # the record's own cost, reported in the json: the one place the wall clock is wanted
        t0 = wall_time.perf_counter()
        gaps, failed, first = tofu_record.pair_gap_by_step(poses["exact"], poses["left"], poses["right"])
        return tofu_record.actual_gap_record(gaps, poses["ticks"], wall_time.perf_counter() - t0, fallbacks=poses["exact"].fallbacks,
                                             steps_failed=failed, first_error=first, hulls_sha256=poses["hulls_sha256"],
                                             shape=poses["exact"].shape)

    def step_motion_of(poses):
        motion = tofu_record.step_motion_by_step(poses["exact"], poses["left"], poses["right"])
        return tofu_record.step_motion_record(motion, poses["ticks"])

    def pieces_of_last_cut():
        """The pieces of the last cut (names and volumes), the pressing piece, and the piece the left hand grips: the jaws' box reports with a
        positive impulse, counted over the run per piece."""
        cut = next((r for r in reversed(cut_rule.cut_log) if "refused" not in r), None)
        names = [str(n) for n in cut.get("pieces", [])] if cut else []
        volumes = [float(v) for v in cut.get("piece_volumes_m3", [])] if cut else []
        grip = tofu_record.grip_piece_record([g["reports"] for g in geom_steps], JAW_LINKS, names)
        return {"names": names, "volumes_m3": volumes, "pressing_piece": tofu_record.pressing_piece(names, volumes),
                "left_grip_piece": grip["left_grip_piece"], "left_grip_reports": grip["reports_by_piece"]}

    gap_poses = tofu_record.guarded_record(record_errors, "link_poses", link_poses_by_step, default=None)
    gap_out = None if gap_poses is None else tofu_record.guarded_record(record_errors, "actual_gap", lambda: actual_gap_of(gap_poses), default=None)
    motion_out = None if gap_poses is None else tofu_record.guarded_record(record_errors, "step_motion", lambda: step_motion_of(gap_poses), default=None)
    pieces_out = tofu_record.guarded_record(record_errors, "pieces", pieces_of_last_cut, default=None)
# --- 두부 전용 end: actual gap record ---
# --- 두부 전용 begin: knife and board records ---
    # the board's reaction, the knife's first push on the tofu and the bolster record there, and the knife's drift from its mount (the code lead's
    # (a2)), read after the run. Each record has its own guard: a failure leaves it null and names it in record_errors.
    knife_log.closed = True  # the episode is over: the subscriptions are dropped, and a late callback is ignored
    knife_subs.clear()
    record_errors.update(knife_log.errors)  # the callbacks' own failures, in record_errors' form
    phase_name_of_code = {code: name for code, name, _n in tofu_plan.PHASES}
    step_ticks = [i // steps_per_tick for i in range(len(geom_steps))]
    reports_total = int(sum(len(g["board_reports"]) for g in geom_steps))
    misaligned = sum(1 for i, g in enumerate(geom_steps) if g["phys_step"] != i)
    if misaligned:  # first_touch_step // steps_per_tick is the tick only when the contact steps are the geom_steps indices (the code lead's (a2) note)
        record_errors["knife_step_alignment"] = {"first_error": "the contact-report step counter differs from the geom_steps index", "count": misaligned}

    def resolved_bodies():
        """The body path of every other side a knife contact names, decoded from its path id after the run (the inverse of sdfPathToInt): the tofu
        box, the board and the pieces alike, whether or not each still exists. An id that will not decode is counted in record_errors, not guessed."""
        resolve, undecoded = {}, 0
        for actor in sorted(knife_log.other_actor_ids()):
            try:
                resolve[actor] = str(lazy.pxr.PhysicsSchemaTools.intToSdfPath(actor))
            except Exception:  # noqa: BLE001 - an id that does not decode is counted below, not guessed
                undecoded += 1
        if undecoded:
            record_errors["knife_body_ids_undecoded"] = {"first_error": "intToSdfPath could not decode a body id", "count": undecoded}
        return resolve

    resolve = tofu_record.guarded_record(record_errors, "knife_bodies_resolved", resolved_bodies, default={})

    def board_records():
        forces = tofu_record.board_forces_by_step([g["board_reports"] for g in geom_steps])
        active_codes = {code for code, name, _n in tofu_plan.PHASES if name in ("R3b", "R4")}
        return tofu_record.board_reaction_record(forces, steps_per_tick, [code in active_codes for code in rec["phase"]])

    board_out = tofu_record.guarded_record(record_errors, "board_reaction", board_records, default=None)
    if board_out is None:
        rec["board_force_step_N"] = [np.full((steps_per_tick, 3), np.nan) for _ in rec["phase"]]
        rec["board_reaction_N"] = [np.full(2, np.nan) for _ in rec["phase"]]
    else:
        rec["board_force_step_N"] = list(board_out[0])
        rec["board_reaction_N"] = list(board_out[1])

    def board_other_bodies():
        return sorted({str(r["body1"] if tofu_record.BOARD_MARK in str(r["body0"]) else r["body0"])
                       for g in geom_steps for r in g["board_reports"]})[:40]

    board_others = tofu_record.guarded_record(record_errors, "board_bodies", board_other_bodies, default=[])

    def pose7_of(M):
        """A 4x4 pose as position and quaternion (xyzw), the form the bolster record takes."""
        return np.concatenate([np.asarray(M[:3, 3], dtype=float), Rot.from_matrix(np.asarray(M[:3, :3], dtype=float)).as_quat()])

    def knife_and_bolster():
        rows = knife_log.rows(resolve)
        reports = [rows.get(g["phys_step"], []) for g in geom_steps]
        touch = tofu_record.knife_touch_record(reports)
        first = touch["first_step"]
        knife_at, tofu_at = None, None
        if first is not None:
            knife_mat = geom_steps[first]["knife_mat"]
            knife_at = None if knife_mat is None else pose7_of(knife_mat)
            tick = first // steps_per_tick
            tofu_at = rec["stand_in"][tick] if tick < len(rec["stand_in"]) else None
        bolster = tofu_record.bolster_record(first, steps_per_tick, knife_at, tofu_at, (tofu_size_x, tofu_size_y, tofu_size_z),
                                             tofu_layout.bolster_face_knife_x_m(lay), tofu_layout.cut_point_knife_x_m(lay),
                                             sorted(knife_colliders.values()), touch["touch_bodies"])
        return touch, bolster

    knife_out = tofu_record.guarded_record(record_errors, "knife_touch", knife_and_bolster, default=None)

    def mount_drift():
        names = [phase_name_of_code.get(rec["phase"][t], "") if t < len(rec["phase"]) else "" for t in step_ticks]
        return tofu_record.knife_mount_drift_record([g["knife_mat"] for g in geom_steps], [g["gripper_mat"] for g in geom_steps],
                                                   T_G_KNIFE, step_ticks, names)

    drift_out = tofu_record.guarded_record(record_errors, "knife_mount_drift", mount_drift, default=None)
# --- 두부 전용 end: knife and board records ---
# --- 두부 전용 begin: visual penetration record ---
    # the visual penetration (the code lead's (b), design 5.24 and 5.25), read after the run: the arms' STL shells, the knife left out, against the
    # tofu's bodies at every physics step from the press's first P2b tick to the end. The arms are the measured joints' forward kinematics, the
    # actual gap's own poses. The planned minimum is the same measure on the top variant's planned steps from its P2b row, against the box as
    # planned (uncut): recorded only, not judged. A failure leaves the record null and names it in record_errors.
    def visual_block():
        if gap_poses is None:
            raise ValueError("the arms' link poses were not recorded (link_poses)")
        visual = ExactClearance(Path(__file__).resolve().parent / "collider_hulls.npz", T_G_knife=T_G_KNIFE, shape="stl")
        size = (tofu_size_x, tofu_size_y, tofu_size_z)
        labels = [rec["press_stage"][t] or phase_name_of_code[rec["phase"][t]] for t in range(len(rec["phase"]))]
        p2b = next((t for t, lab in enumerate(labels) if lab == "P2b"), None)  # the press's descent to the bound starts here (design 5.25)
        window = [] if p2b is None else [s for s in range(len(geom_steps)) if s // steps_per_tick >= p2b]
        window, window_ended_by, not_reached = tofu_record.visual_window_end([g["tofu"] for g in geom_steps], window, steps_per_tick)  # the end event (OUTCOME spec 2)
        cut0 = next((r for r in cut_rule.cut_log if "refused" not in r), None)
        bodies = tofu_record.visual_bodies_by_step([g["tofu"] for g in geom_steps], cut0, size)
        gaps, parts, unmeasured, failed, first = tofu_record.visual_gap_by_step(visual, gap_poses["left"], gap_poses["right"], bodies, window)
        planned_min, planned_failed = None, 0
        top = press_plan["variants"]["top"]
        steps_p = plan_gap.two_arm_steps(np.asarray(top["rows"], dtype=float))
        r0 = next((r for r, nm in enumerate(top["names"]) if nm == "P2b"), None)
        if r0 is not None:
            wp = list(range(r0 * steps_per_tick, len(steps_p)))
            box_p = tofu_record.box_points_world(mat(np.asarray(tofu_centre, dtype=float), np.asarray(tofu_quat, dtype=float)), size)  # the start pose
            left_p, right_p, bodies_p = [None] * len(steps_p), [None] * len(steps_p), [None] * len(steps_p)
            for s in wp:
                PL, PR, _knife_p = plan_gap.arm_poses_and_knife(kin_robot, steps_p[s], T_G_KNIFE)
                left_p[s], right_p[s], bodies_p[s] = PL, PR, [("tofu box (planned)", box_p)]
            gp, _parts_p, _unm_p, planned_failed, _first_p = tofu_record.visual_gap_by_step(visual, left_p, right_p, bodies_p, wp)
            finite = gp[np.isfinite(gp)]
            planned_min = float(finite.min()) * 1000.0 if finite.size else None
        rec_out, per_tick_mm, per_tick_link = tofu_record.visual_penetration_record(
            gaps, parts, window, step_ticks, labels, unmeasured, failed, first, planned_min_mm=planned_min, planned_failed=planned_failed,
            window_ended_by=window_ended_by, steps_not_reached=not_reached)
        return rec_out, per_tick_mm, per_tick_link, visual.hulls_sha256

    visual_out = tofu_record.guarded_record(record_errors, "visual_penetration", visual_block, default=None)
    if visual_out is not None:
        rec["visual_gap_mm"] = list(visual_out[1])  # the npz's per-tick visual_gap_mm
        rec["visual_gap_link"] = list(visual_out[2])  # the npz's per-tick visual_gap_link
# --- 두부 전용 end: visual penetration record ---
# --- 두부 전용 begin: bolster path record ---
    # the bolster path (the code lead's (c), records row 8), read after the run: the tofu's bodies against the layout's bolster and handle boxes in
    # the knife frame at every R3b and R4 tick. Actual: the knife's pose and the tofu's bodies at the tick's first physics step (the box before the
    # cut, the pieces after). Planned: the top variant's planned rows of the same two phases, the knife on the planned arm, the box as planned (uncut).
    # The pairs are the k-th actual tick and the k-th planned row of those phases. The planned clearance is taken at the pair of the actual first
    # touch, or of the least planned distance when nothing touches on R3b and R4. Recorded, not judged; a failure leaves the record null.
    def bolster_path_block():
        boxes = {"bolster": lay["knife"]["bolster_box_knife_m"], "handle": lay["knife"]["handle_box_knife_m"]}
        face_x = tofu_layout.bolster_face_knife_x_m(lay)
        size = (tofu_size_x, tofu_size_y, tofu_size_z)
        cut0 = next((r for r in cut_rule.cut_log if "refused" not in r), None)
        bodies_steps = tofu_record.visual_bodies_by_step([g["tofu"] for g in geom_steps], cut0, size)
        path_ticks = [t for t in range(len(rec["phase"]))
                      if phase_name_of_code.get(rec["phase"][t]) in ("R3b", "R4") and t * steps_per_tick < len(geom_steps)]
        top = press_plan["variants"]["top"]
        plan_rows = [r for r, nm in enumerate(top["names"]) if nm in ("R3b", "R4")]
        n = min(len(path_ticks), len(plan_rows))
        ticks = path_ticks[:n]
        phases = [phase_name_of_code[rec["phase"][t]] for t in ticks]
        a_mats = [geom_steps[t * steps_per_tick]["knife_mat"] for t in ticks]
        a_bodies = [bodies_steps[t * steps_per_tick] for t in ticks]
        p_mats = [plan_gap.arm_poses_and_knife(kin_robot, np.asarray(top["rows"][r], dtype=float), T_G_KNIFE)[2] for r in plan_rows[:n]]
        box_p = tofu_record.box_points_world(mat(np.asarray(tofu_centre, dtype=float), np.asarray(tofu_quat, dtype=float)), size)
        p_bodies = [[("tofu box (planned)", box_p)] for _ in range(n)]
        a_series = tofu_record.bolster_path_series(a_mats, a_bodies, boxes)
        p_series = tofu_record.bolster_path_series(p_mats, p_bodies, boxes)
        touch_tick = None if knife_out is None else knife_out[1]["first_touch_tick"]
        if touch_tick is not None and touch_tick in ticks:
            k_clear, clear_basis = ticks.index(touch_tick), "the planned knife of the pair of the actual first touch"
        else:
            measured = [(v[0], k) for k, v in enumerate(p_series) if v is not None]
            k_clear = min(measured)[1] if measured else None
            clear_basis = "the planned knife of the least planned distance (no touch on R3b and R4)"
        planned_clearance = None if k_clear is None else tofu_record.bolster_clearance_at(box_p, p_mats[k_clear], face_x)
        edge = cut_rule.edge_fields(knife)["edge_axis"]  # the blade's declared edge in the link frame (the rule's cuts run along it)
        axis = None
        if edge is not None and a_mats and a_mats[0] is not None:
            v = np.asarray(a_mats[0], dtype=float)[:3, :3] @ np.asarray(edge, dtype=float)
            axis = v / np.linalg.norm(v)
        return {"pairs": n, "boxes": "layout knife.bolster_box_knife_m and knife.handle_box_knife_m, in the knife frame",
                "actual": tofu_record.bolster_path_record(a_series, ticks, phases),
                "planned": tofu_record.bolster_path_record(p_series, ticks, phases),
                "planned_clearance_mm": planned_clearance,
                "planned_clearance_basis": None if k_clear is None else clear_basis,
                "actual_clearance_mm": None if knife_out is None else knife_out[1]["clearance_mm"],
                "blade_axis_deviation": None if axis is None else tofu_record.blade_axis_record(p_mats, a_mats, axis, ticks, phases)}

    bolster_path_out = tofu_record.guarded_record(record_errors, "bolster_path", bolster_path_block, default=None)
# --- 두부 전용 end: bolster path record ---
# --- 두부 전용 begin: cut face picture ---
    # the cut face as a check picture (the code lead's GO 11): a picture for a person to check the cut, not data, so it is not in the npz. Read after
    # the run, with no physics step: the two pieces at their final poses; the environment that can stand in the view (the board, the table and the
    # pedestals as their world boxes, the knife and the arms' visible shells at the last physics step as boxes of their placed points); the camera
    # and the hidden piece chosen together (cut_view.choose_pair: no piece hidden, or one, whichever reads the cut face best above the board); the
    # hidden piece is hidden in the render only, and the front camera (whose per-tick images were read during the run) takes CUT_FACE_RENDERS
    # renders of that pose, the last read saved. A failure leaves the record null, named as cut_face_view. An expected absence (no cut, or two or more
    # cuts) is {"file": null, "reason": ...} and writes no picture: the batch does not stop on it, since it is not a record error.
    def cut_face_block():
        import cut_view  # noqa: E402  (the picture's camera, pure; coder 2, 2026-11-14)
        from PIL import Image
        CUT_FACE_RENDERS = 20  # renders of the chosen pose before the read: the new pose shows from the fifth render on (the camera's latency)
        absent = cut_view.picture_absence(cut_rule.cut_log)  # an expected absence (no cut, or two or more cuts) is a reason in the record, not an error
        if absent is not None:
            return {"file": None, "reason": absent}
        cut0 = next(r for r in cut_rule.cut_log if "refused" not in r)  # the one accepted cut: picture_absence made sure there is exactly one
        last = geom_steps[-1]["tofu"] if geom_steps else None
        if not last or "mats" not in last or last.get("cut_count") != 1:  # one cut was made, so its last physics step must carry it
            raise ValueError("the pieces' poses at the last physics step were not read for the one cut")
        if gap_poses is None:
            raise ValueError("the arms' link poses were not recorded (link_poses)")
        size = (tofu_size_x, tofu_size_y, tofu_size_z)
        geo = cut_view.cut_face_samples(cut0, size, last["mats"])
        piece_objs = {str(n): scene.object_registry("name", str(n)) for n in geo["labels"]}
        if any(o is None for o in piece_objs.values()):
            raise ValueError("a cut piece is not in the scene at the end")
        env_points, env_labels, env_top_z = [], [], None
        for label, obj in (("board", board), ("table", table), ("pedestal_right", ped_r), ("pedestal_left", ped_l)):
            lo, hi = (np.asarray(v, dtype=float) for v in obj.aabb)
            env_points.append(cut_view.box_points(lo, hi))
            env_labels.append(label)
            if label == "board":
                env_top_z = float(hi[2])
        shells = ExactClearance(Path(__file__).resolve().parent / "collider_hulls.npz", T_G_knife=T_G_KNIFE, shape="stl")
        for side in ("left", "right"):
            poses = gap_poses[side][-1]
            for lname, part in shells.links.items():
                if lname in poses:
                    lo, hi = cut_view.aabb_of(cut_view.placed_points(part.points, poses[lname]))
                    env_points.append(cut_view.box_points(lo, hi))
                    env_labels.append(f"{side} arm {lname}")
        knife_T = geom_steps[-1]["knife_mat"]
        if knife_T is not None:
            for kname, part in shells.knife.items():
                lo, hi = cut_view.aabb_of(cut_view.placed_points(part.points, knife_T))
                env_points.append(cut_view.box_points(lo, hi))
                env_labels.append(kname)
        pair = cut_view.choose_pair(geo["hull_points"], geo["cap_samples"], geo["cap_normals"], geo["labels"], env_points, env_labels,
                                    env_top_z=env_top_z)
        view, hidden = pair["view"], pair["hidden_piece"]
        cam = cams["front"]
        cam.set_position_orientation(position=th.tensor(view["eye_m"], dtype=th.float), orientation=th.tensor(view["quat_xyzw"], dtype=th.float))
        hidden_obj = None if hidden is None else piece_objs[hidden]
        if hidden_obj is not None:
            hidden_obj.visible = False  # the render only: no physics step, and a visibility flag does not change any collider
        try:
            for _ in range(CUT_FACE_RENDERS):
                og.sim.render()  # a render with no physics step, as capture() does; get_obs renders nothing, it reads the annotators' last frame
            obs = cam.get_obs()  # the one read after the last render: the new pose and the hidden piece show from the fifth render on
        finally:
            if hidden_obj is not None:
                hidden_obj.visible = True
        rgb = np.asarray(obs[0]["rgb"] if isinstance(obs, tuple) else obs["rgb"])[..., :3].astype(np.uint8)
        Image.fromarray(rgb).save(OUT / "cut_face.png")
        return {"file": "cut_face.png", "renders": CUT_FACE_RENDERS, "hidden_piece": hidden, "chosen_scenario": pair["chosen"],
                "hidden_piece_note": ("the hidden piece is hidden in the render only: its USD visibility is off for the renders, so no collider or "
                                      "physics step changes; the picture shows the other cut face" if hidden is not None
                                      else "no piece is hidden: the picture shows both cut faces"),
                "eye_m": view["eye_m"], "target_m": view["target_m"], "camera_orientation_xyzw": view["quat_xyzw"],
                "visible_fraction": view["visible_fraction"], "visible_fraction_any_angle": view["visible_fraction_any_angle"],
                "mean_cos_of_visible": view["mean_cos_of_visible"], "grazing_only": view["grazing_only"],
                "readable_cos_min": view["readable_cos_min"], "blocked_samples_by_occluder": view["blocked_samples_by_occluder"],
                "unhidden_best": {"visible_fraction": pair["unhidden"]["visible_fraction"], "mean_cos_of_visible": pair["unhidden"]["mean_cos_of_visible"]},
                "scenarios": {name: {"visible_fraction": s["visible_fraction"], "mean_cos_of_visible": s["mean_cos_of_visible"], "eye_m": s["eye_m"]}
                              for name, s in pair["scenarios"].items()},
                "samples": view["samples"], "candidates": view["candidates"], "ring": view["ring"], "board_top_z_m": env_top_z,
                "occluders": len(env_labels) + 2, "camera": "the front camera, moved after the run; its per-tick images were read before",
                "resolution": [int(rgb.shape[1]), int(rgb.shape[0])], "cut_rgb": [float(v) for v in CUT_RGB], "physics_steps": 0,
                "piece_poses": "the last physics step's, moved to the cut moment's frame by each piece's rigid motion"}

    cut_face_out = tofu_record.guarded_record(record_errors, "cut_face_view", cut_face_block, default=None)
# --- 두부 전용 end: cut face picture ---
# --- 두부 전용 begin: episode record ---
    # the end-of-run records as one pure function (tofu_record; the code lead's item 2): the arrays, the montage, the effort and the phases
    # exist for an episode that stopped at any tick, and a phase it did not reach is null with the reason; the labels are the outcome evaluator's (below)
    rec_out = tofu_record.episode_record(rec, steps_demand_all, steps_clipped_all, settle_demand, steps_per_tick,
                                         time_base_rec["physics_dt_s"], PHASES, phase_start, phases_run, stopped, ARM, IMG, 8, 10, 3,
                                         "the R3b end pose h0", MONTAGE_PHASES)
    ticks = rec_out["montage_ticks"]
    effort_over_time, effort_by_stage = rec_out["effort_over_time"], rec_out["effort_by_stage"]
    cut_records = list(cut_rule.cut_log)
    cut_occurred = any("refused" not in r for r in cut_records)
    pieces_alive = [n for r in cut_records for n in r.get("pieces", []) if scene.object_registry("name", n) is not None]
    arm_collision = len(arm_hits) > 0
    # the outcome (the code lead's GO 12; OUTCOME spec 4 and 8): the evaluator reads one facts dict, from the records above and the four made here.
    # Each fact is guarded on its own, so a record that failed is None and its kind is unchecked (record_errors names it). A stopped episode gets
    # the facts of the physics steps it ran, so the kinds it did not reach are not_reached, never unchecked.
    post_press = next(name for code, name, _n in tofu_plan.PHASES if code in tofu_plan.POST_PRESS_CODES)  # R1: the first phase after the press

    def after_gate_block():
        first = phase_start.get(post_press)
        if first is None:  # the press stopped the episode: no push after the gate was reached
            return None
        return tofu_record.after_gate_record(rec["ee_left"], rec["stand_in"], first)

    def torque_block():
        tick_stage = [rec["press_stage"][t] or phase_name_of_code[rec["phase"][t]] for t in range(len(rec["phase"]))]
        return tofu_record.torque_at_cap_record(steps_demand_all, [tick_stage[t] for t in step_ticks], first_step=0)

    after_gate_out = tofu_record.guarded_record(record_errors, "after_gate", after_gate_block, default=None)
    torque_out = tofu_record.guarded_record(record_errors, "torque_at_cap", torque_block, default=None)
    board_facts = tofu_record.guarded_record(record_errors, "board", lambda: tofu_record.board_record(rec["board_pose"]), default=None)
    blade_min = tofu_record.guarded_record(record_errors, "blade_edge_min_mm",
                                           lambda: tofu_record.lowest_blade_sample_mm(rec["knife_edge_step_mm"]), default=None)
    # the camera frames (coder 2, 2026-11-14; the coordinator's camera rule, research 3's condition 9): each camera's frames up to the episode's end,
    # read after the run with the limits of tofu_thresholds. A frame is bad when it is black, nearly one colour, or mostly nearly black, and the
    # outcome's 22nd kind reads the counts. An episode with no tick has no frame: an empty array, so the counts are zero
    cam_limits = {"black_mean": tofu_thresholds.THRESHOLDS["camera_black_mean"], "flat_std": tofu_thresholds.THRESHOLDS["camera_flat_std"],
                  "occluded_channel_max": tofu_thresholds.THRESHOLDS["camera_occluded_channel_max"],
                  "occluded_fraction": tofu_thresholds.THRESHOLDS["camera_occluded_fraction"]}

    def camera_frames_block():
        def frames_of(name):
            return np.stack(rec[name]) if rec[name] else np.zeros((0, IMG, IMG, 3), dtype=np.uint8)
        return tofu_record.camera_frame_stats({"front": frames_of("front"), "wrist_left": frames_of("wrist_left"),
                                               "wrist_right": frames_of("wrist_right")}, **cam_limits)

    camera_frames_out = tofu_record.guarded_record(record_errors, "camera_frames", camera_frames_block, default=None)
    facts = tofu_record.outcome_facts(
        stopped=stopped, stop_source=stop_source, press_stage_reached=press["state"].stage, phases_run=phases_run,
        gate=press.get("gate"), after_gate=after_gate_out, arm_collision=arm_collision,
        visual_penetration=None if visual_out is None else visual_out[0], knife_mount_drift=drift_out,
        bolster=None if knife_out is None else knife_out[1], torque_at_cap=torque_out, joint_limit=joint_limit_rec,
        cut_log=cut_records, pieces_in_scene_at_end=pieces_alive, tofu_size_m=[tofu_size_x, tofu_size_y, tofu_size_z],
        slice_thickness_mm=slice_mm, knife_not_down=rec_out["knife_not_down"], blade_edge_min_mm=blade_min, board=board_facts,
        record_errors=record_errors, camera_frames=camera_frames_out)
    outcome = tofu_outcome.evaluate_outcome(facts)
    failure, failures = outcome["failure"], outcome["failures"]  # the labels the json names: the evaluator's (spec 1)
    # the episode arrays: tofu_record.episode_arrays, merged into the literal below; the contact record's array and its json entry (press_contacts)
    contact_arr, contact_info = press_contact.contact_array(press_contact_rows)
    arrays = {
        **rec_out["arrays"],
        "press_contacts": contact_arr,
# --- 두부 전용 end: episode record ---
    }
    np.savez_compressed(OUT / "episode.npz", **arrays)
    if DIAG:
        np.savez_compressed(OUT / "diag_first_reads.npz", **{k: np.stack(v) for k, v in diag.items()})
# --- 두부 전용 begin: five ticks png ---
    # the five ticks the coordinator reviews, side by side: rows are the cameras, columns the ticks (none when the episode ran no tick)
    if T:
        from PIL import Image
        rows = [np.concatenate([arrays[f"images_{c}"][t] for t in ticks], axis=1) for c in ("front", "wrist_left", "wrist_right")]
        Image.fromarray(np.concatenate(rows, axis=0)).save(OUT / "five_ticks.png")
# --- 두부 전용 end: five ticks png ---


    meta = {
        **settle_info,
# --- 두부 전용 begin: slice key ---
        "name": NAME, "seed": SEED, "sigma_mm": SIGMA_MM, "force_per_mm_n": force_per_mm_n, "slice_thickness_mm": slice_mm,
        "slice_choices_mm": [22, 26, 30],
# --- 두부 전용 end: slice key ---
        "overrides": {"cut_mm": CUT_MM_OVERRIDE, "force_per_mm_n": FORCE_PER_MM_OVERRIDE},
# --- 두부 전용 begin: force range label ---
        "force_per_mm_range_N_mm": list(tofu["force_per_mm_range_N_mm"]),  # the T1 range the spec sets (the cucumber label was stale)
# --- 두부 전용 end: force range label ---
        "stand_in": STAND_IN, "ticks": T, "tick_hz": TICK_HZ, "renders_per_tick": RENDERS_PER_TICK,
        "diag": DIAG, "diag_note": "DIAG=1 adds eight renders per tick after the observation (no physics), for the convergence "
                                   "numbers; those runs are not data episodes, which are made with DIAG=0 (the extra renders may "
                                   "change the renderer's state for later ticks)",
        "ff_route_name": FF_ROUTE, "ff_route": effort_model.FF_ROUTE_FACTS[FF_ROUTE]["ff_route"],
        "knife_ff_scale": KNIFE_FF_SCALE,
        "torque_limit_enforced_on": effort_model.FF_ROUTE_FACTS[FF_ROUTE]["torque_limit_enforced_on"], "time_base": time_base_rec,
        "joint_effort_basis": effort_model.FF_ROUTE_FACTS[FF_ROUTE]["joint_effort_basis"],
        "knife_assumption": "chef knife, 0.18 kg, its centre of mass in the Gripper_Base frame (knife_feedforward); the knife is a "
                            "runtime fixed joint outside the arm's PhysX gravity, so its weight is in the feedforward times knife_ff_scale; "
                            "stall limit 2.94 N·m from research 2's table (TABLE_knife_limit_ko.md, column 나) and the user's decision 11-12",
        "torque_record": {"label": effort_model.MODEL_LABEL,
                          "formula": effort_model.FF_ROUTE_FACTS[FF_ROUTE]["torque_formula"], "clamp_covers_ff": FF_ROUTE == "target", "recorded_effort_note": drive_settings.TORQUE_NOTE,
# --- 두부 전용 begin: torque record gains ---
                          **effort_model.gain_fields(ARM_GAINS),  # the drive gains in force, per arm: with the kp 20 switch on, the left arm reads 20 and 2.5
# --- 두부 전용 end: torque record gains ---
                          "limit_N_m": effort_model.TORQUE_LIMIT_NM,
                          "measured_efforts_not_used": "the simulator's measured joint efforts do not show the drive output: elrobot_test1/twoarm/j2_sweep.json (cases sweep_j3_tau-0.4_cap2.94 and sweep_j3_tau0.7_cap2.94)",
                          "steps_saved": "torque_demand_steps, torque_clipped_steps: one row per physics step, 7 left then 7 right arm joints"},
        "effort_over_time_s": {"basis": "modelled demand, per physics step; output_at_limit_s is the clipped output at the stall limit "
                                        "(the clamped PD term on the effort route)",
                               "columns": {
                                   "demand_over_X_N_m_s": "raw: seconds in which the modelled demand |kp (q_target - q) - kd qdot + ff| is above X N·m, every physics step counted",
                                   "demand_over_X_N_m_s_without_single_step_spikes": "the same, counting only runs of at least 2 consecutive physics steps; a one-step spike (a finite-difference velocity jump, say) is left out",
                                   "by_stage": "the same two columns for each stage's physics steps; a run is cut at the stage's ends",
                                   "transients": "a peak in S0 (the start settle; the settle_* keys above) or in R4 (the retreat after the cut) is a transient, not a steady load: read it apart from the holds and the moves"},
                               "left": effort_over_time["left"], "right": effort_over_time["right"],
                               "by_stage": effort_by_stage},
        "tick0": "the episode's first observation (before S0's first action)",
        "generator_commit": state["commit"], "generator_describe": state["describe"],
        "generator_diff_sha256": state["diff_sha256"],
# --- 두부 전용 begin: tofu box json ---
        "layout": LAYOUT, "usd_no_knife": USD3, "knife_usd": KNIFE_USD, "tofu_usd": TOFU_USD,
        "tofu_look": TOFU_LOOK, "tofu_material": TOFU_MATERIAL,
# --- 두부 전용 end: tofu box json ---
        "scene_placement": "temporary: research 1's numbers are not in yet",
        "state_layout": [f"L_q{i}" for i in range(1, 8)] + ["L_gear"] + [f"R_q{i}" for i in range(1, 8)] + ["R_gear"],
        "action_layout": "same as state_layout: the clean joint targets for the next tick",
# --- 두부 전용 begin: gear json ---
        "gear": {"m_per_rad": GEAR_M_PER_RAD, "closed_rad": GEAR_CLOSED, "left_closed_rad": LEFT_GEAR,
                 "left_closed_source": "the layout's left_press gear (C6); the cylinder's grip command is gone with the press"},
# --- 두부 전용 end: gear json ---
        "cameras": {
            "front": {"camera_pose": "provisional", "frame": "world", "fixed": True, "fit": front_fit},
    # --- 두부 전용 begin: wrist json left ---
            "wrist_left": {"camera_pose": "fixed mount (wrist_mounts.json)", "frame": "Gripper_Base_v1_1", "rigid": True,
    # --- 두부 전용 end: wrist json left ---
                           "T_G_cam": {"position_m": LEFT_MOUNT["t_G_cam"], "rotation_matrix": LEFT_MOUNT["R_G_cam"]},
# --- 두부 전용 begin: wrist json left pose ---
                           "representative_pose": "press pose (the planned top, C6)", "target": "stand-in centre",
# --- 두부 전용 end: wrist json left pose ---
                           "clearance_m": LEFT_MOUNT["clearance_m"], "target_uv": LEFT_MOUNT["target_uv"],
                           "focal_length_mm": FRONT_FOCAL_MM},
    # --- 두부 전용 begin: wrist json right ---
            "wrist_right": {"camera_pose": "fixed mount (wrist_mounts.json)", "frame": "Gripper_Base_v1_1", "rigid": True,
    # --- 두부 전용 end: wrist json right ---
                            "T_G_cam": {"position_m": RIGHT_MOUNT["t_G_cam"], "rotation_matrix": RIGHT_MOUNT["R_G_cam"]},
                            "representative_pose": "80 mm bottom (h0)", "target": "knife edge midpoint (the cut point)",
                            "clearance_m": RIGHT_MOUNT["clearance_m"], "target_uv": RIGHT_MOUNT["target_uv"],
                            "extra_uv_stand_in": RIGHT_MOUNT["extra_uv"], "focal_length_mm": FRONT_FOCAL_MM},
            "size": [IMG, IMG], "render": "two renders per tick, the second read is recorded"},
        "dart": {"sigma_mm": SIGMA_MM, "tau_s": DART_TAU_S, "clip_mm": DART_CLIP_M * 1000,
                 "source": "scripts/cutting/tofu_dart.py at commit 5b05fe3", "blob_sha1": "620a8e820605d093a263e2f78fc092b6f525a096",
                 "streams": "SeedSequence([seed, tofu_dart.RNG_TAG, arm]).generate_state(1)[0]; arm 0 left, arm 1 right",
                 "stream_integers": {"left": dart_seed[0], "right": dart_seed[1]},
# --- 두부 전용 begin: dart and residual json ---
                 "applied": "left P1 (weight 1) and P2a (falling to 0 at the hover) of the stem; right R1 (weight 1) and R2 (falling to 0 at the 30 mm pose) of the stem (C6)",
                 "labels": "action = the clean plan (the approach's joint line and descent, the right poses, the press's command); action_exec = the commanded joints (the stems' with their DART offsets, the press's closed-loop command)"},
        "right_path_ik_residual_mm_rad": dart_stems["right"]["ik_residual"],
# --- 두부 전용 end: dart and residual json ---
        "phases_run": phases_run,
# --- 두부 전용 begin: phases json ---
        "phases": rec_out["phases"],
# --- 두부 전용 end: phases json ---
# --- 두부 전용 begin: phase and left path json ---
        "phase_deviations": ["R0 (knife pick) skipped: the knife is fixed to the right Gripper_Base at runtime",
                             "the right arm's joint targets are the layout's poses, interpolated and solved for the knife's motion (tofu_poses)",
                             "the left press is planned on the CPU kinematics and closed loop on the force (press_control); its tick count is the controller's (C6)",
                             "L5 lifts 6 cm straight up in 15 ticks (IK from the held press pose); the left jaws stay closed (C6 fix)"],
        "left_path": {"descent_ik_residual_mm": press_plan["descent_residual_mm"], "descent_ik_residual_rad": press_plan["descent_residual_rad"],
                      "press_poses": press_plan["press"]["record"]},
# --- 두부 전용 end: phase and left path json ---
        "grasp_check": gate_result,
        "stopped": stopped,
        "cut_log": cut_records, "cut_occurred": cut_occurred,
        "rule_last_decisions": {str(k): v for k, v in cut_rule.last_decisions.items()},
        "pieces_in_scene_at_end": pieces_alive, "failure": failure,
        "arm_collision": arm_collision, "arm_collision_hits": len(arm_hits), "arm_collision_events": arm_hits[:50],
# --- 두부 전용 begin: success from the outcome ---
        "success": outcome["success"],  # the evaluator's verdict (OUTCOME spec 1): no failure, no unchecked and no not_reached
# --- 두부 전용 end: success from the outcome ---
        "knife_edge_above_board_mm_end": round((float(knife_edge_world()[2]) - BOARD_TOP_Z) * 1000, 3),
        "knife_fixed_joint": "/World/knife_wrist_fixed_joint (runtime), filters on the four attachment links",
        "feedforward": "on: PhysX gravity of each articulation, plus the knife's weight term on the right arm",
        "cutting_rule": {"threshold": "force_per_mm_n x section width (drawn per seed, see force_per_mm_n)",
# --- 두부 전용 begin: cutting rule edge ---
                         **cut_rule.edge_fields(knife),  # the blade's edge direction and its source ("declared": the cutting entry's edge_axis)
# --- 두부 전용 end: cutting rule edge ---
                         "sustain_s": rule.SETTINGS.sustain_s},
    }
    meta["runner"] = Path(__file__).name  # the copy's own identity (T1 copy header, row 2)
    meta["runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # --- 두부 전용 begin: wrist mount record ---
    meta["wrist_mounts"] = {"source": wrist_in_use["path"], "sha256": wrist_in_use["sha256"], "pinned_sha256": WRIST_MOUNT_SHA256,
                            "file_override": WRIST_MOUNTS_FILE is not None,
                            "left_T_G_cam": {"position_m": wrist_in_use["left"]["t_G_cam"].tolist(), "rotation_matrix": wrist_in_use["left"]["R_G_cam"].tolist()},
                            "right_T_G_cam": {"position_m": wrist_in_use["right"]["t_G_cam"].tolist(), "rotation_matrix": wrist_in_use["right"]["R_G_cam"].tolist()},
                            "horizontal_aperture_mm_read": WRIST_APERTURE_MM, "focal_length_mm": FRONT_FOCAL_MM}
    # --- 두부 전용 end: wrist mount record ---
# --- 두부 전용 begin: camera guard meta ---
    meta["camera_guard"] = camera_guard_out  # the guard's record of this episode: both variants, the surfaces read, the mounts, the seconds (B5)
# --- 두부 전용 end: camera guard meta ---
    meta["armature"] = drive_settings.armature_record(ARM_ARMATURE, arm_read, jaws_read)
    meta["drive_readback"] = drive_settings.readback_record(DRIVE_START, drive_readback(), arm_joints=ARM)  # K3: recorded, not refused
# --- 두부 전용 begin: arm gains json ---
    # the arms' gains in force (the code lead's kp 20 switch, design 1.4 and 5.9): the left and right stiffness and damping, and the feedforward
    # division of the target route (q_target + ff / kp, per arm); with the switch off these are the defaults 80 and 5 on both arms
    meta["arm_gains"] = {"switch_env": os.environ.get("TOFU_LEFT_KP"), "switch_on": LEFT_KP != effort_model.ARM_KP_NM_PER_RAD,
                         "left": {"kp_N_m_per_rad": LEFT_KP, "kd_N_m_s_per_rad": LEFT_KD},
                         "right": {"kp_N_m_per_rad": RIGHT_KP, "kd_N_m_s_per_rad": RIGHT_KD},
                         "ff_division": {"left": LEFT_KP, "right": RIGHT_KP, "basis": "target route: the executed target is q_target + ff / kp"},
                         "damping_basis": "kd = 5 * sqrt(kp / 80): the damping ratio of the default drive, 2.5 for kp 20"}
# --- 두부 전용 end: arm gains json ---
    meta["knife_mount"] = knife_mount.record(KNIFE_MOUNT)  # the mount's file and matrix hashes and the size of its correction (K0)
    meta["solver"] = solver_info
# --- 두부 전용 begin: batch record ---
    meta["layout_sha256"] = layout_sha256  # C1: the layout file's sha256, in every episode
    meta["layout_pinned"] = layout_pinned  # true: LAYOUT_SHA256 was set and matched the file; false: no pin was set (the batch ran unpinned)
    meta["tofu_spec"] = tofu  # C1: the spec with the layout's values (placement, section width, press force range)
# --- 두부 전용 end: batch record ---
    meta["knife_attach_after_planning"] = knife_attach
# --- 두부 전용 begin: episode draws json ---
    # C4: the seed's draws in every json, and what each one does in this copy
    meta["episode_draws"] = episode_draws
    meta["randomisation_bands"] = randomisation_bands  # C4a: the bands the draws used, read from the layout (the json records what was used)
    meta["draws_applied"] = {"slice_mm": "applied: the five right poses at this thickness, interpolated between the two outer slices of the layout's band and solved for the knife's motion (episode_poses, slice_interpolation)",
                             "yaw_deg": "applied: the box turns about its centre, the knife turns with it, and the press pose turns with the box (C6)",
                             "place_axis_mm": "applied: the box moves along the blade axis; the knife does not follow (C4d); the press pose moves with the box (C6)",
                             "place_normal_mm": "applied: the box and the knife both move along the blade normal (C4d); the press pose moves with the box (C6)",
                             "press_d_mm": "applied: the press point on the box, and the left press pose solved from it (press_poses.episode_press, C6)",
                             "press_lateral_mm": "applied: the press point's u on the box, and the left press pose solved from it (C6)",
                             "force_per_mm_n": "applied: the cutting threshold"}
    meta["episode_poses"] = {"poses": {s: [float(v) for v in episode_poses[s]] for s in tofu_poses.STEPS}, "record": pose_record}
    ends_mm = tofu_layout.interpolation_slices(nominal_by_slice, randomisation_bands["slice_t_mm"])  # the code lead's rule (2026-11-14)
    meta["slice_interpolation"] = {"ends_mm": [float(ends_mm[0]), float(ends_mm[1])], "slice_mm": float(slice_mm),
                                   "beta": float(pose_record[tofu_poses.STEPS[0]]["beta"]),
                                   "layout_family_check": tofu_poses.layout_family_check(nominal_by_slice, ends_mm)}
    meta["dart_stems"] = dart_stems  # C4c: the right arm's decided stem (the attempt, the refused draws and why, the largest change, the residuals)
    gaps = press_plan["variants"]
    meta["plan_gap"] = {"threshold_mm": float(dart_stream.THRESHOLD_MM),
                        "hulls": {"file": clearance.hulls_file, "sha256": clearance.hulls_sha256, "shape": clearance.shape},
                        "ok": all(bool(v["gap"]["ok"]) for v in gaps.values()),
                        "variants": {name: {"ok": bool(v["gap"]["ok"]),
                                            "min_gap_mm": (float(v["gap"]["min_gap_mm"]) if np.isfinite(v["gap"]["min_gap_mm"]) else None),
                                            "steps": int(v["gap"]["steps"]), "steps_below_threshold": int(v["gap"]["steps_below_threshold"]),
                                            "argmin": v["gap"]["argmin"], "first_bad": v["gap"]["first_bad"],
                                            "step_motion": v["gap"]["step_motion"], "substep": v["gap"]["substep"],
                                            "planned_rows": int(len(v["rows"])),
                                            "held_left_q_rad": v["q_hold"], "seconds": round(float(v["gap_seconds"]), 3)}
                                     for name, v in gaps.items()}}
# --- 두부 전용 end: episode draws json ---
# --- 두부 전용 begin: R3b record ---
    # the R3b window (C2): its 10 motion ticks and the 3-tick hold at the board; knife_not_down is the lowest blade sample over it
    meta["knife_not_down"] = rec_out["knife_not_down"]  # null when R3b did not run
    meta["knife_not_down_reason"] = rec_out["knife_not_down_reason"]
    meta["r3b_hold"] = {"ticks": 3, "first_tick": rec_out["r3b_hold"]["first_tick"], "not_reached_reason": rec_out["r3b_hold"]["reason"], "held_target": "the R3b end pose h0",
                        "reason": "first-order lag kd/kp = 62.5 ms; predicted residual about 0.7 mm, mostly the 0.68 mm static offset",
                        "predicted_residual_mm": 0.7, "hold_is_a_count": "a fixed 3 ticks, not a wait until the arm arrives"}
    meta["right_path"] = {"R1": "zero to h60", "R2": "h60 to h30", "R3": "h30, the press", "R3b": "h30 to h0 on the vertical leg (10 ticks; the joint line on the joint path), then the hold (3 ticks)",
                          "R4": "h0 to h30_up on the vertical leg (10 ticks), then to h60_up on the joint line (5 ticks): the lift passes the 30 mm pose (right_path_note)"}
    meta["order_left_first"] = True  # enforced before any tick by tofu_plan.check_order (C6)
    meta["r3b_path"] = {"path": R3B_PATH, "legs": press_plan["legs"]["records"]}  # C13: the R3b and R4a legs and their solve records
# --- 두부 전용 end: R3b record ---
# --- 두부 전용 begin: press record ---
    # the press (C6): the controller's summary (the stiffnesses, the hover, the P2b and P3 counts, the samples), the box as planned and as read
    # after its first placement, the second placement's difference, the planning's seconds, the montage ticks, and the tick the episode stopped
    # at. The gate's decision is not made yet (C7 and C8)
    # C10 (the code lead's 5.16): the episode's own stiffness, fitted from its samples; the planning stiffness of the batch (PRESS_K_NMM) is
    # recorded beside it; the flat stretches' slope is the second column, recorded, not judged. The kp rule is retired (design 5.30): the left kp
    # this run used is recorded instead, the switch's value (80 when it is off)
    press_summary = press_control.summary(press["state"], press["plan"], k_planning_nmm=press_k)
    press_summary["flat_slope"] = press_control.flat_slope_record(list(rec["press_stage"]), list(rec["press_h_mm"]), list(rec["press_force_N"]),
                                                                  press["plan"].f_lo_n)
    press_summary["left_kp_N_m_per_rad"] = LEFT_KP
    meta["press"] = {"summary": press_summary,
                     "plan_source": ("measured_v2" if press_k is not None else "first_episode_v2"), "left_closed_rad": LEFT_GEAR,
                     "left_closed_source": "the layout's left_press gear", "press_ticks_run": press["ticks"],
                     "press_ticks_guard": (int(PRESS_TICKS_CAP_OVERRIDE) if PRESS_TICKS_CAP_OVERRIDE else "the controller's maximum plus two"), "box_planned_vs_first_read": press_plan["box"],
                     "box_first_vs_second_placement": box_second, "stopped": stopped, "tool_cpu_vs_sim_mm": tool_check_mm,
                     "force_1b_definition": ("the 1b measure (episode_1b.py 743): per physics step, the sum over the jaws' contacts of "
                                             "|impulse| / dt; the tick value (press_force_1b_N) is the mean of the last three steps; "
                                             "the gate and the controller use the normal component only"),
                     "gear_open_state": {"left_read_tick0_rad": (float(rec["state"][0][7]) if T else None),
                                         "right_read_tick0_rad": (float(rec["state"][0][15]) if T else None),
                                         "left_closed_rad": LEFT_GEAR,
                                         "left_gap_rad": (abs(float(rec["state"][0][7]) - LEFT_GEAR) if T else None)},
                     "gate": press["gate"],
                     "force_definition": "press_checks.normal_force_N per physics step (the sum over the jaw-to-box contacts with a positive impulse of |normal . impulse| / dt); the observation's force is the mean of the tick's last three steps",
                     "contact_definition": "a jaw's box report with a positive impulse (a zero-impulse report is not a contact); press_contact_report counts every box report as a diagnostic",
                     "montage_phases": {n: int(t) for n, t in zip(MONTAGE_PHASES, ticks)},
                     "seconds_plan": round(float(press_plan["seconds"]["plan"]), 3), "seconds_stems": round(float(press_plan["seconds"]["stems"]), 3)}
    meta["press"]["ik_tolerance"] = {"pos_tol_m": press_poses.PRESS_POS_TOL_M, "rot_tol_rad": press_poses.PRESS_ROT_TOL_RAD,
                                     "check_mm": press_poses.PRESS_CHECK_POS_MM, "check_rad": press_poses.PRESS_CHECK_ROT_RAD,
                                     "reason": ("arm_ik's 0.1 mm stop made the left command a dead band; at about 7.2 N/mm, 1 µm is 0.007 N "
                                                "and 0.1 mm would be 0.73 N")}
    meta["press"]["ik_residual_max"] = {"mm": press["ik_max_mm"], "rad": press["ik_max_rad"]}  # over the press ticks' solves
    # gate 4's records (design 5.15, 2026-11-14): the footprints with the planned press point and the yaw, the contact points as one table (the
    # window force and the distances), the nominal pressure, and the footprint file's sha256; the P4 orientation error per tick
    gate4 = dict(press.get("gate4_footprint") or {})
    gate4.pop("contacts", None)  # the per-point record is press_contact_points: the same points, with their forces
    meta["press"]["gate4"] = {"footprint_file": {"path": str(press_gates.FOOTPRINT_FILE), "sha256": GATE4_FILE_SHA256, "source": GATE4_SOURCE},
                              **gate4, "press_contact_points": press.get("gate4_points"),
                              "press_pressure_nominal_kpa": press.get("gate4_pressure")}
    orient = np.asarray(p4_orient, dtype=float).reshape(-1, 3)
    meta["press"]["p4_orientation_error_deg"] = {"components": ["about the tofu's u axis", "about its v axis", "about the vertical"],
                                                "ticks": int(len(orient)), "per_tick": [[round(float(v), 4) for v in r] for r in orient],
                                                "max_abs": ([round(float(v), 4) for v in np.abs(orient).max(axis=0)] if len(orient) else None)}
    # the first run's numbers, printed on the run's last line (the code lead's C6 request): the simulator's and the CPU's tool point at the
    # press pose, the box as planned and as read, the second placement, the press's ticks by stage, the first contact tick and its force, the
    # last depth (mm above the top face; negative is below it), the planning's seconds, and the planned gap's minimum on each variant
    rec_stage = np.array(rec["press_stage"], dtype=str)
    contact_ticks = [t for t, c in enumerate(rec["press_contact"]) if c]
    report_ticks = [t for t, c in enumerate(rec["press_contact_report"]) if c]  # any box report, zero impulse included (diagnostic)
    press_ticks_idx = [t for t, ph in enumerate(rec["phase"]) if ph == tofu_plan.PRESS_CODE]
    first_look = {"tool_cpu_vs_sim_mm": round(float(tool_check_mm), 4),
                  "box_planned_vs_first_read_mm": press_plan["box"]["diff_mm"], "box_angle_deg": press_plan["box"]["angle_deg"],
                  "box_first_vs_second_mm": round(float(box_second["diff_mm"]), 6),
                  "press_ticks": press["ticks"],
                  "press_stage_ticks": {st: int(np.sum(rec_stage == st)) for st in ("P1", "P2a", "P2s", "P2b", "P3", "P4")},
                  "contact_first_tick": (contact_ticks[0] if contact_ticks else None),
                  "contact_force_N": (round(float(rec["press_force_N"][contact_ticks[0]]), 4) if contact_ticks else None),
                  "contact_report_first_tick": (report_ticks[0] if report_ticks else None), "contact_report_ticks": len(report_ticks),
                  "last_press_h_mm": (round(float(rec["press_h_mm"][press_ticks_idx[-1]]), 4) if press_ticks_idx else None),
                  "seconds_plan": round(float(press_plan["seconds"]["plan"]), 3),
                  "gap_min_mm": {name: (round(float(v["gap"]["min_gap_mm"]), 3) if np.isfinite(v["gap"]["min_gap_mm"]) else None)
                                 for name, v in press_plan["variants"].items()},
                  "plan_source": ("measured_v2" if press_k is not None else "first_episode_v2"), "k_planning_N_mm": press_k,
                  "k_measured_N_mm": press_summary["k_measured_N_mm"], "stopped": stopped,
                  "gate_passed": (press["gate"] or {}).get("passed"), "gate_failure": (press["gate"] or {}).get("failure"),
                  "joint_limit_failed": joint_limit_failed}
    meta["failures"] = failures  # every label the episode carries: an episode is named, not discarded (design section 3)
    meta["joint_limit"] = joint_limit_rec  # C8: each arm joint's longest run and total steps within 0.001 rad of a limit
    meta["actual_gap"] = gap_out  # the actual two-arm gap over the run (the code lead's request, 2026-11-14); null when its record failed
    meta["step_motion"] = motion_out  # the largest step motion and its tick, half of it, and half_below_2mm; null when its record failed
    meta["pieces"] = pieces_out  # the pieces of the last cut, the pressing piece, and the piece the left hand grips (2026-11-14)
    meta["knife_colliders"] = sorted(knife_colliders.values())  # the knife's collision meshes by prim path (blade, bolster, handle): the names its contacts carry
    meta["stop_source"] = stop_source  # where the press stop came from: controller, runner_ik, guard or gate; null when nothing stopped
    meta["board_reaction"] = {"reports": reports_total, "other_bodies": board_others, "active_phases": ["R3b", "R4"]}  # per-step forces: the npz
    # one physics step per accepted cut is not in geom_steps (the rule's swap steps the physics once with the parent parked): a contact reported in
    # that step is attributed to the cut step's index, and that step has no tofu to touch, so the first push and the touch are not changed by it
    swap_steps_not_recorded = sum(1 for r in cut_rule.cut_log if "refused" not in r)
    meta["swap_steps_not_recorded"] = swap_steps_not_recorded  # the physics steps the simulator ran that geom_steps does not hold: one per accepted cut
    meta["knife_contacts"] = None if knife_out is None else knife_out[0]  # the first push of a knife body on the tofu, the bodies that touched it, every knife body seen
    meta["bolster"] = None if knife_out is None else knife_out[1]  # the first touch: the clearance to the bolster face and the axis offset (recorded only)
    meta["bolster_path"] = bolster_path_out  # the bolster path at R3b and R4, planned and actual, the planned clearance and the blade-axis deviation (recorded only); null when its record failed
    meta["cut_face_view"] = cut_face_out  # the check picture of the cut face: the file, the camera pose, the hidden piece, the scores and the render count; null when it failed; {"file": null, "reason": ...} when no picture is expected (no cut, or two or more cuts)
    meta["knife_mount_drift"] = drift_out  # the knife's pose against the right Gripper_Base's, against the mount, per physics step
    meta["visual_penetration"] = (None if visual_out is None else
                                  {k: (round(v, 4) if isinstance(v, float) else v) for k, v in visual_out[0].items()})  # the arms' STL shells against the tofu from P2b (the code lead's (b)); null when its record failed
    meta["visual_basis"] = {"shape": "stl", "knife": "left out", "window": "from the first P2b tick to the end, or to the second accepted cut (window_ended_by) when there is one",
                            "tofu": "the box before the cut; after it, the two pieces, each the box clipped by the cut plane and moved by its own rigid motion",
                            "planned": "the top variant's planned steps from P2b, the box as planned (uncut); recorded only",
                            "swap_steps_not_recorded": swap_steps_not_recorded,
                            "swap_step_note": "one physics step per accepted cut is not in geom_steps: the rule's swap steps the physics "
                                              "once while the parent is parked at the graveyard, before the pieces exist; the arms keep "
                                              "their last targets for that 1/120 s and its joint angles are not recorded",
                            "hulls_sha256": None if visual_out is None else visual_out[3]}
    # research 3's conditions 2 to 4 (design 5.30), per physics step from the finger contacts (tofu_record.press_step_record). The contact record
    # keeps its first ROW_CAP rows only: when it was cut, the window at the end is missing, so the step record is not made, and the error says why
    def press_step_block():
        if contact_info["truncated"]:
            raise ValueError(f"the contact record kept {contact_info['kept']} of {contact_info['rows']} rows (cap {contact_info['cap']}), "
                             "so its window at the end is cut off: the press step record is not made")
        return tofu_record.press_step_record(list(rec["press_stage"]), contact_arr.reshape(-1, len(contact_info["columns"])),
                                             contact_info["columns"], LEFT_LINK_INDEX)

    meta["press"]["step_record"] = tofu_record.guarded_record(record_errors, "press_step_record", press_step_block, default=None)
    meta["record_errors"] = record_errors  # the record-only computations that failed: name -> first error line and count; {} when none did
    meta["camera_frames"] = camera_frames_out  # each camera's frame record (tofu_record.camera_frame_stats): the counts the 22nd kind reads; null when it failed
    meta["outcome"] = outcome  # the evaluator's whole verdict (OUTCOME spec 1), written for every episode, stopped or not: the 22 kinds in their states
    meta["failure_where"] = outcome["failure_where"]  # where each failed kind fired (spec 3)
    meta["press_slip_stage"] = outcome["press_slip_stage"]  # 'gate' or 'after_gate' when press_slip fired, else null
    meta["thresholds"] = outcome["thresholds"]  # the thresholds the verdict used (tofu_thresholds)
    meta["outcome_incomplete"] = outcome["outcome_incomplete"]  # some kind is unchecked; record_errors names the records that failed
    meta["failure_kinds"] = list(tofu_outcome.KINDS)  # the 22 kinds in the evaluator's judging order (spec 2)
    meta["sizes"] = {"tofu_mm": [tofu_size_x * 1000.0, tofu_size_y * 1000.0, tofu_size_z * 1000.0], "tofu_mass_kg": tofu_mass,
                     "cylinder_1b_mm": {"diameter": 40.0, "length": 200.0}, "cylinder_1b_mass_kg": 0.24,
                     "note": "the 1b stand-in's size beside the tofu's, for comparison"}
    meta["press_contacts"] = {**contact_info, "link_index": LEFT_LINK_INDEX, "counterparts": sorted(press_counterparts),
                              "rows_are": ("every box report of every physics step of the episode (the start settle excluded), zero impulse "
                                           "included; tick and step_in_tick locate the step; impulse_normal_Ns is n . J with its sign")}
# --- 두부 전용 end: press record ---
    (OUT / "episode.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
# --- 두부 전용 begin: first look print ---
    print(NAME, "folder", str(OUT), "run log", os.environ.get("RUN_LOG", "not given"), "ticks", T, "stopped", stopped, "cut", meta["cut_occurred"],
          "stand_in", STAND_IN, "first look", json.dumps(first_look), flush=True)  # the folder and the run log name the crash check (C7 request)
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
