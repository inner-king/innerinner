# SPDX-License-Identifier: Apache-2.0
"""Generates scripts/elrobot/twoarm/episode_t2.py from the T1 copy, the block table, and the T2 edits below."""
import sys
from pathlib import Path
sys.path.insert(0, "scripts/elrobot/twoarm")
import check_t2_copy as CK

ROOT = Path(".")
T1_LINES = CK.T1_COPY.read_text(encoding="utf-8").splitlines()
ROWS, _SHA = CK.parse_table(CK.TABLE.read_text(encoding="utf-8"))
VERDICT = {name: v for _no, name, v, _b in ROWS}

def begin(name): return f"# --- 두부 전용 begin: {name} ---"
def end(name): return f"# --- 두부 전용 end: {name} ---"

SPANS = CK.table_spans(CK.TABLE.read_text(encoding='utf-8'))  # the table's spans own the lines (markers and outside edits)
T1_BODY = CK.t1_blocks(T1_LINES, SPANS)

def edit(name, edits):
    """Apply line edits to T1's body: each edit is (prefix, new_lines); prefix matches one stripped line; new lines keep its indentation."""
    body = list(T1_BODY[name])
    for prefix, new in edits:
        hits = [i for i, l in enumerate(body) if l.strip().startswith(prefix)]
        assert len(hits) == 1, (name, prefix, len(hits))
        i = hits[0]
        indent = body[i][: len(body[i]) - len(body[i].lstrip())]
        body[i:i + 1] = [indent + x if x else x for x in new] if new else []
    return body

B_EDITS = {}
FULL = {}

FULL[1] = [
"# the T2 modules this copy calls (the copy's import lines are in the blocks: the outside lines are T1's)",
"import press_control_mpm",
"import t2_asset_guard",
"import t2_knife_path",
"import t2_layout",
"import t2_mpm_tofu",
"import t2_particles",
"import t2_press_loop",
"import t2_step_loop",
"import tofu_outcome_t2",
"# Fixed wrist-camera mounts: the real 34 mm mounts (research 1's sq34 file, 2026-11-15). The T2 kitchen uses the real mount from the start",
"# (the user's decision, 11-14 16:07). Each mount is the camera's pose in its arm's Gripper_Base_v1_1 frame, as wrist_mount.choose_mount returns it.",
"# The runner reads the file after the layout pin check (the block \"wrist mount pin\") and refuses a file whose sha256 is not WRIST_MOUNT_SHA256.",
"# The path and the hash are constants: the hardware choice is pinned in the commit, not set by the environment.",
'WRIST_MOUNT_PATH = "/path/to/simfoundry_logs/twoarm/tofu/layout/wrist_mounts_real_sq34_20261114/mount_sq34_nv_G.json"',
'WRIST_MOUNT_SHA256 = "8060f7fbedfc18d8e5024f9542a2f62d62cfac38d44fb9eb890db2ce76eb5953"',
]
B_EDITS[11] = [
 ("PHASES = tofu_plan.PHASES", [
   "# the T2 phases: the plan_both names; the press's ticks are the controller's (None), the R ticks are the plan's (the counts are the plan's)",
   'PHASES = ((0, "S0", 3), (1, "P1", 15), (2, "P2a", None), (3, "P2s", 3), (4, "P2b", None), (5, "P4", None), (6, "R1", 15), (7, "R2", 10),',
   '          (8, "R3", 3), (9, "R3b", 13), (10, "R4", 15), (11, "L5", 15))']),
 ("PRESS_TICKS_CAP_OVERRIDE = ", ["PRESS_TICKS_CAP_OVERRIDE = None  # T2: the controller's own tick caps (press_control_mpm.Plan); no override"]),
 ("PRESS_K_NMM = ", ["PRESS_K_NMM = None  # T2: the controller's own stiffness; the batch's measured value is not used"]),
]
FULL[17] = [
"    # the food's look (T2): the MPM food is drawn as FoodPoints, one sphere per particle, in the cut-face colour of the render module",
"    from simfoundry.cutting.render import CUT_RGB",
"    FOOD_CUT_RGB = [float(v) for v in CUT_RGB]",
'    TOFU_MATERIAL = {"food": "mpm", "material": "FIRM_TOFU", "dx_m": t2_mpm_tofu.DX_M, "interior_color": FOOD_CUT_RGB}',
]
FULL[19] = [
"    # the wrist mounts come from their pinned file after the layout pin check and before the simulator is made (B7): a file that is not the",
"    # pinned one, or a missing file, refuses the episode before anything is built. The T2 mount is the real 34 mm mount; the driver reads",
"    # this exit as a crash and stops the batch.",
"    try:",
"        wrist_pinned = wm.load_pinned_fixed_mounts(WRIST_MOUNT_PATH, WRIST_MOUNT_SHA256)",
"    except (OSError, ValueError) as err:",
'        raise SystemExit(f"refused: the T2 wrist mount file {WRIST_MOUNT_PATH} cannot be used ({err})")',
"    wrist_in_use = WRIST_MOUNTS_FILE if WRIST_MOUNTS_FILE is not None else wrist_pinned  # a guard-only override replaces the mounts in use",
]
B_EDITS[20] = [
 ("episode_draws = tofu_random.draw_episode", ['episode_draws = {"corner": CORNER, "source": "plan_both"}  # T2: the pinned plan\'s corner is the input; no seed draw']),
 ("force_per_mm_n = float(FORCE_PER_MM_OVERRIDE)", ["force_per_mm_n = float(FORCE_PER_MM_OVERRIDE) if FORCE_PER_MM_OVERRIDE else None  # T2: the press band, not a per-mm force"]),
]
B_EDITS[25] = [
 ('knife = USDObject(name="knife", usd_path=KNIFE_USD', ['knife = USDObject(name="knife", usd_path=t2_asset_guard.ROBOT_PINS["knife_usd"][0], fixed_base=False,']),
]
B_EDITS[29] = [
 ("# the knife's contacts at the collider level", ["# the knife's contacts at the collider level (the code lead's (a2) review); in T2 with the board and the arms, the MPM food having no PhysX piece."]),
]
FULL[34] = [
"    # the press (C6, T2): the layout's left press pose: the press point and the joints the layout pins (t2_layout), no CPU plan of its own",
"    kin_robot = elrobot_kin.Robot()",
'    p_press_cam = np.asarray(lay["left_press"]["press_point_world_m"], dtype=float)',
'    q_press_plan = np.asarray(lay["left_press"]["q_left_press"], dtype=float)',
]
B_EDITS[45] = [
 ("# the left camera: at the press pose (the planned one, C6)", ["# the left camera: at the press pose (the layout's, T2, C6), aimed at the food's press point"]),
]
B_EDITS[46] = [
 ('LEFT_MOUNT = wrist_in_use["left"]', ['LEFT_MOUNT = wrist_in_use["left"]  # the T2 fixed mount (the real 34 mm mount, pinned at the layout check, block "wrist mount pin")']),
]
B_EDITS[47] = [
 ('RIGHT_MOUNT = wrist_in_use["right"]', ['RIGHT_MOUNT = wrist_in_use["right"]  # the T2 fixed mount (the real 34 mm mount, pinned at the layout check, block "wrist mount pin")']),
]
FULL[51] = [
"    # the press's plan (T2): the controller's Plan, and the plan_both rows of this corner (t2_layout.load_plan_rows), top and bound",
"    press_plan_obj = press_control_mpm.Plan()",
"    press_rows_top, press_names_top = t2_layout.load_plan_rows(CORNER, \"top\")",
"    press_rows_bound, press_names_bound = t2_layout.load_plan_rows(CORNER, \"bound\")",
'    press_plan = {"variants": {"top": {"rows": press_rows_top, "names": press_names_top},',
'                               "bound": {"rows": press_rows_bound, "names": press_names_bound}}}',
"    t2_layout.plan_order_check()  # the order rule on every corner of the pinned plan, before the episode starts",
]
B_EDITS[52] = [
 ('refuse_seed("camera_clearance", camera_guard_arms.refusal_detail(guard_result), episode_draws)',
  ['raise SystemExit("refused: camera clearance: " + str(camera_guard_arms.refusal_detail(guard_result)))  # T2: no seed to refuse; the run stops']),
]
FULL[72] = [
"    def pose7(obj):",
'        """A scene object\'s world pose as position and quaternion (xyzw); NaN when the object is not in the scene."""',
"        if obj is None:",
"            return np.full(7, np.nan)",
"        pos, quat = obj.get_position_orientation()",
"        return np.concatenate([np.asarray(pos, dtype=float).reshape(3), np.asarray(quat, dtype=float).reshape(4)])",
'    rec["board_pose"] = []  # the board\'s pose, per tick: the board moved 80 mm, so the reading is the check that it did not move after the move',
]
FULL[86] = [
"    # the actual two-arm gap, V1's judgement, per physics step: the run's gap from each step's joints (q16) and the plan's gap from the plan's",
"    # rows, both by t2_two_arm_gap.run_gap with the same exact distance. The arrays go to RunState (two_arm_gap_step_mm and",
"    # two_arm_gap_planned_step_mm). A failure leaves the record null, and its text goes to gap_error (RunState's record_errors, once W6c lands).",
"    import t2_two_arm_gap",
"    gap_rows, gap_names = t2_episode_loop.v1_rows(kin_robot, T_G_KNIFE)",
"    try:",
"        gap_run = t2_two_arm_gap.run_gap(ticks_result.steps, gap_rows, gap_names, kin_robot, T_G_KNIFE)",
"        gap_error = None",
"    except Exception as err:  # noqa: BLE001 - the record's guard: one failure is named, the run's data stays",
"        gap_run, gap_error = None, f\"{type(err).__name__}: {err}\"",
"    two_arm_gap_step_mm = None if gap_run is None else gap_run[\"measured_mm\"]  # RunState cell (the record takes the summary)",
"    two_arm_gap_planned_step_mm = None if gap_run is None else gap_run[\"planned_mm\"]  # RunState cell",
"    motion_out = None  # the step motion (T1) is not in the V1 judgement; not wired",
"    pieces_out = None  # T2: the pieces of the MPM food come from the particle log (t2_particles); not wired yet",
]
FULL[88] = [
"    # the visual penetration, V1's shell part (t2_two_arm_gap.shell_penetration): the two arms' stl shells, the knife left out, from the press's",
"    # first P2b tick to the end, after the run. The particle part is V2's and is not written yet (its cost is open). A failure leaves the record",
"    # null and its text goes to visual_error (RunState's record_errors, once W6c lands).",
"    try:",
"        visual_run = t2_two_arm_gap.shell_penetration(ticks_result.steps, gap_rows, gap_names, kin_robot, T_G_KNIFE)",
"        visual_error = None",
"    except Exception as err:  # noqa: BLE001 - the record's guard: one failure is named, the run's data stays",
"        visual_run, visual_error = None, f\"{type(err).__name__}: {err}\"",
"    vis_shell_min_step_mm = None if visual_run is None else visual_run[\"vis_shell_min_step_mm\"]  # RunState cell",
"    visual_window = None if visual_run is None else visual_run[\"visual_window\"]  # RunState cell (1 from the start, both ends)",
]
FULL[89] = [
"    # the bolster path (T2): the knife's bolster and handle against the food's particles (t2_particles) is not wired yet; the record is null",
"    # and the reason goes into record_errors. The planned side is not computed either.",
"    bolster_path_out = None",
'    record_errors["bolster_path"] = {"first_error": "not in T2 yet: the particle-based bolster path is not written", "count": 0}',
]
FULL[90] = [
"    # the cut face picture (T2): the cut face of the MPM food is drawn from the particle log (t2_particles), which is not wired yet; the record",
"    # is null and the reason goes into record_errors. No picture is written by this copy.",
"    cut_face_out = None",
'    record_errors["cut_face_view"] = {"first_error": "not in T2 yet: the cut-face picture of the MPM food is not written", "count": 0}',
]
B_EDITS[93] = [
 ("\"slice_choices_mm\": [22, 26, 30],", ['"slice_choices_mm": [22, 24, 26],  # T2: the layout\'s three cut thicknesses (22, 24, 26 mm)']),
]
B_EDITS[94] = [
 ('"force_per_mm_range_N_mm": list(tofu["force_per_mm_range_N_mm"]),', ['"press_f_lo_n": press_control_mpm.Plan().f_lo_n,  # T2: the press band\'s F_lo (the controller\'s plan), in place of the cutting range']),
]
B_EDITS[96] = [
 ('"layout": LAYOUT, "usd_no_knife": USD3, "knife_usd": KNIFE_USD, "tofu_usd": TOFU_USD,', ['"layout": LAYOUT, "usd_no_knife": USD3, "knife_usd": t2_asset_guard.ROBOT_PINS["knife_usd"][0],']),
 ('"tofu_look": TOFU_LOOK, "tofu_material": TOFU_MATERIAL,', ['"food": "mpm FIRM_TOFU", "food_dx_m": t2_mpm_tofu.DX_M, "tofu_material": TOFU_MATERIAL,']),
]
B_EDITS[98] = [('"wrist_left": {"camera_pose"', ['"wrist_left": {"camera_pose": "real 34 mm mount (sq34, pinned)", "frame": "Gripper_Base_v1_1", "rigid": True,'])]
B_EDITS[99] = [('"representative_pose": "press pose', ['"representative_pose": "press pose (the layout\'s, T2)", "target": "food press point",'])]
B_EDITS[100] = [('"wrist_right": {"camera_pose"', ['"wrist_right": {"camera_pose": "real 34 mm mount (sq34, pinned)", "frame": "Gripper_Base_v1_1", "rigid": True,'])]
B_EDITS[103] = [
 ('"the left press is planned on the CPU kinematics', ['"the left press is the layout\'s pose, closed loop on the coupling\'s force (press_control_mpm); its tick count is the controller\'s",']),
 ('"left_path": {"descent_ik_residual_mm"', [f'"left_path": {{"press_plan": "plan_both corner"}},']),
 ('"press_poses": press_plan["press"]["record"]},', []),
]
B_EDITS[106] = [('meta["wrist_mounts"] = {"source": wrist_in_use["path"],', ['meta["wrist_mounts"] = {"source": "real 34 mm mount (sq34)", "path": wrist_in_use["path"],'])]
B_EDITS[109] = [('meta["tofu_spec"] = tofu', ['meta["tofu_spec"] = t2_layout.derive_spec(t2_layout.load_t2_layout()["layout"])  # T2: the spec from the T2 layout'])]
FULL[110] = [
"    # C4: the T2 draws: the corner of the pinned plan and its pin; no seed draws. Each recorded fact is named here.",
'    meta["episode_draws"] = episode_draws',
'    meta["draws_applied"] = {"corner": "the pinned plan\'s corner: its rows are the plan, no draw"}',
'    meta["episode_poses"] = {"poses": "the layout\'s right poses (t2_layout)"}',
'    meta["plan_gap"] = t2_layout.two_arm_evidence()  # the two-arm check of the pinned plan (press legs included)',
]
B_EDITS[113] = [
 ('print(NAME, "folder", str(OUT), "run log"', ['print(NAME, "folder", str(OUT), "run log", os.environ.get("RUN_LOG", "not given"), "ticks", T, "stopped", stopped,',
   '      "cut", meta["cut_occurred"], "first look", json.dumps(first_look), flush=True)  # T2: no stand-in in this copy']),
 ('"stand_in", STAND_IN, "first look"', []),  # the print's continuation line: the stand-in is gone with the box
]
# the next line of T1's print (the stand-in and first look) is removed by the edit above
M_BODY = {
 4: ["    T2_LAYOUT = t2_layout.load_t2_layout()  # the T2 layout's tofu and its spec (derive_spec)"],
 10: ["    LAYOUT_PIN = t2_layout.load_pinned_layout()  # the pinned T2 layout (its sha256 pin is in t2_layout)"],
 13: ["R3B_LEG = t2_knife_path.cut_leg  # the R3b leg is always vertical in T2 (cut_leg); no path switch"],
 16: ["lay = t2_layout.load_t2_layout()  # the batch reading: the T2 layout, checked on load"],
 18: ["layout_pinned = t2_layout.load_pinned_layout()  # the pin is checked before anything is built"],
 21: ["    def layout_pose(step, slice_mm):", "        return t2_layout.load_t2_layout()[\"right_poses\"]  # the layout's right poses"],
 22: ["    slice_poses = t2_layout.load_t2_layout()[\"right_poses\"]  # the slice poses of the T2 layout (the five right poses)"],
 53: ["    press_rows_top, press_names_top = t2_layout.load_plan_rows(CORNER, \"top\")  # the press plan's rows of this corner (plan_both)"],
 60: ["    KNIFE_TICK = t2_step_loop.run_tick  # the knife's steps of a tick: run_tick counts them"],
 61: ["            cur[\"blade_low\"].append(knife_blade.lowest_above_board_mm(KNIFE_BLADE_KFRAME, knife_mat_now(), BOARD_TOP_Z))"],
 62: ["    press_step = t2_press_loop.press_command  # the press step: the controller's command per tick", "    tick_step = t2_step_loop.run_tick"],
 67: ["    press_obs = t2_press_loop.tick_observation  # the press observation from the coupling's steps (T2: no PhysX contact reports)"],
 74: ["    TICK_RUN = t2_step_loop.run_tick  # the tick loop: one call per tick"],
 75: ["    press_cmd = t2_press_loop.press_command  # the tick's press command"],
 79: ["        rec[\"board_pose\"].append(t2_particles.board_row(read_board, record_errors))  # the board's pose per tick (guarded)"],
 84: ["        press_end = t2_press_loop.press_end(press_state, press_q_last, cap_hit=press_cap_hit)  # the press's end: gate, failure, guard, hold pose"],
 104: ["        \"success\": tofu_outcome_t2.evaluate_outcome_t2(facts_t2)[\"success\"],  # the outcome's verdict (T1 module, unchanged)"],
}
M_KEEP_T1 = {8, 65}  # module calls whose T1 body already names the T1 module symbol (unchanged)

def body_for(no, name, verdict):
    if verdict == "C":
        return None  # byte-equal T1 block, copied as is
    if verdict == "B":
        if no in FULL:
            return FULL[no]
        if no == 98:  # the merged wrist block: both entries' edits
            return edit(name, B_EDITS[98] + B_EDITS[99])
        if no in B_EDITS:
            return edit(name, B_EDITS[no])
        raise SystemExit(f"no T2 body for B block {no} {name}")
    if verdict == "M":
        if no in M_KEEP_T1:
            return None
        first_code = next(l for l in T1_BODY[name] if l.strip())
        base = len(first_code) - len(first_code.lstrip())
        m = M_BODY[no]
        f = len(m[0]) - len(m[0].lstrip())
        return [' ' * base + (' ' * max(len(l) - len(l.lstrip()) - f, 0)) + l.lstrip() for l in m]
    return "absent"  # I, D and the record blocks

BASIS = {name: b for _no, name, _v, b in ROWS}
NUMBER = {name: no for no, name, _v, _b in ROWS}
O_M_BODIES = {"O tick loop": [
    "    import t2_episode_loop  # the tick loop is one call into the T2 module (DESIGN_T2_episode_loop_ko.md)",
    "    ticks_result = t2_episode_loop.run_episode_loop(PHASES, rows, ports, press, start_target=cur[\"target\"])",
    "    tick, stopped, stop_source, phases_run = ticks_result.ticks, ticks_result.stopped, ticks_result.stop_source, ticks_result.phases_run",
    "    gate_result = ticks_result.gate",
], "O ports": [
    "    tick = 0",  # T1's line, kept: the tick counter the loop's result is read into
    "    import t2_episode_loop  # the loop's module, before its ports (the tick loop below imports it too)",
    "    press = None  # the first GPU run (V1) has no press: its phase list has no press phase (DESIGN_T2_episode_loop_ko.md)",
    "    PHASES, rows = t2_episode_loop.v1_plan(kin_robot, T_G_KNIFE)  # V1: the plan's phases and rows, at the cut speed (30 mm/s)",
    "    ports = t2_episode_loop.make_ports(capture=capture, knife_pose=knife_pose, tool_pose=tool_pose, apply_targets=apply_targets,",
    "                                       sim_step=og.sim.step_physics, coupler=coupler, solver=solver, board=board, left=left, right=right,",
    "                                       joint_map=(dL, dR, ARM, JAW_2, GEAR_M_PER_RAD))  # the loop's ports (DESIGN_T2_episode_loop_ko.md)",
]}
O_B_EDITS = {"O scene loop": lambda line: line.replace("cuc, ", "", 1)}  # outside line 783: the loop drops the dropped box

out = []
owner = {}
for name, (s_, e_) in sorted(SPANS.items(), key=lambda kv: (kv[1][0], -kv[1][1])):
    for k in range(s_, e_ + 1):
        owner.setdefault(k, name)  # the outermost span owns a line (the tick loop owns the blocks inside it)
i = 1
while i <= len(T1_LINES):
    name = owner.get(i)
    if name is None:
        out.append(T1_LINES[i - 1])
        i += 1
        continue
    s_, e_ = SPANS[name]
    assert i == s_, (name, i, s_)  # a span is reached at its first line
    if name not in SPANS or SPANS[name][0] != s_:
        raise SystemExit(f"span of {name} does not start its owner")
    v = VERDICT[name]
    if v == "B" and "예정" in BASIS[name]:
        v = "record"  # waits for build_episode_record: no body, no marker
    no = NUMBER[name]
    if name.startswith("O "):
        if v == "B":
            out += [begin(name), O_B_EDITS[name](T1_LINES[s_ - 1]), end(name)]
        elif v == "M":
            out += [begin(name)] + O_M_BODIES[name] + [end(name)]
        # a D outside line is dropped with its span
    elif v == "C":
        out += [begin(name)] + T1_BODY[name] + [end(name)]  # verbatim: the body is T1's, lines of its span
    elif v == "M" and no in M_KEEP_T1:
        out += T1_LINES[s_ - 1:e_]
    else:
        body = body_for(no, name, v)
        if body != "absent":
            out += [begin(name)] + body + [end(name)]
    i = e_ + 1
Path("scripts/elrobot/twoarm/episode_t2.py").write_text("\n".join(out) + "\n", encoding="utf-8")
print("episode_t2.py lines", len(out))
