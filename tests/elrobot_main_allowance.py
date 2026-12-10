# SPDX-License-Identifier: Apache-2.0
"""The ElRobot's changes to the generator's main(), listed one by one, so that the comparisons with the base runners can take them out.

The comparisons (test_tofu_policy_probe.py, test_tofu_policy_visual_background.py) assert that main() equals the base runner's main() once
the statements of the change under test are removed. This module lists the ElRobot's own statements and rewrites: each rule removes or
rewrites one exact node of main(), and counts it. ``normalise_main`` returns the tree and the counts; the tests assert the counts equal
``EXPECTED``, so a node that is not listed here, or a listed one that goes missing, fails the comparison.

What the rules do, in short. A branch ``if EO is not None:`` is an ElRobot addition and is removed. A branch ``if EO is None:`` keeps its
body (the Franka path, which is the base's statements) and drops the ElRobot's else. A conditional expression ``X if EO is None else Y``
becomes X. The Franka's scene keyword ``include_robots=(EO is None)`` reads as the base's ``True``. The ElRobot's staging variables (``configs``,
``setup_doc``) are inlined into their one use, and the episode's array write, ``write_episode_npz(...)``, becomes the base's
``np.savez_compressed(...)`` statement (the function's body is the same call; test_onearm_record.py checks its layout).

The --top-camera statements (top_camera.py, the top sensor) are listed the same way under their own names: its two options, the two checks
of its arguments, the ``topcam`` staging assignments, the ``if topcam is not None:`` blocks (the sensor, the read-back gate, setup.json's
record, the episode's record) and the tick's ``run.top_cam``. None of them is in the Franka's or the ElRobot's path without the flag.
"""

import ast
import copy

#: the options that exist only for the ElRobot (the visual and probe tests take their own options out); --robot-base-rule names the
#: placement rule's file of a base file with the dice's knife height cap (elrobot_zcap)
ELROBOT_ARG_FLAGS = ("--robot", "--robot-base-json", "--robot-base-rule", "--tofu-yaw-file", "--tofu-yaw-rule", "--self-eye-gate",
                     "--joint-state-meta", "--plan-budget-s", "--dice-board-gap-mm", "--knife", "--knife-material", "--robot-material",
                     "--floor-plane-visible", "--skybox",
                     "--dice-saw-cycles", "--dice-saw-push-m", "--dice-saw-pull-m", "--dice-saw-pitch-deg", "--dice-saw-speed",
                     "--food-footprint-mm", "--wrist-mount-json", "--wrist-focal-mm", "--render-16-9-resize", "--dice-home-saw", "--wrist-render-16-9-resize",
                     "--food-albedo")
# --self-eye-gate: whether a unit under the dice's knife-self or eye bar is run (elrobot_self_eye.py)
# --joint-state-meta: the joint policy's state columns (elrobot_joint_policy.py)
# --tofu-yaw-file and --tofu-yaw-rule: the dice's nominal tofu yaw from placement rule v9b addendum 3 (tofu_yaw.py)

#: the two options of --top-camera (top_camera.py), which only the top camera's runs use
TOP_ARG_FLAGS = ("--top-camera", "--top-size")

#: the option of --cameras (the cameras made and recorded)
CAMERA_ARG_FLAGS = ("--cameras",)

#: the option of --background (the scene by name, backgrounds.py) and a replaced background's placement file
BACKGROUND_ARG_FLAGS = ("--background", "--background-placement")

#: the background's staging assignment in main(), exact unparse text -> count
BACKGROUND_ASSIGNS = {
    "background_run = background_static_for_run(args, visual_bg)": 1,
}

#: the top camera's staging assignments in main(), exact unparse text -> count
TOP_ASSIGNS = {
    "topcam = None": 1,
    "top_readback = None": 1,
}

#: top-level assignments that exist only for the ElRobot, exact unparse text -> count
REMOVED_ASSIGNS = {
    "EO, robot_base, robot_files, mount_T, T_G_knife = (None, None, None, None, None)": 1,
    "home0_nominal, home_check = (None, None)": 1,
    "info['robot'] = args.robot": 1,
    "setup_doc['robot'] = args.robot": 1,
    # the dice's knife height cap and tofu spot (elrobot_zcap, tofu_spot): their staging names, set only in ElRobot blocks
    "zcap_rule, tofu_spot = (None, None)": 1,
    "spot_d, spot_rec, zcap, zcap_top = (None, None, None, None)": 1,
    "robot_side_names = set()": 1,  # the objects the runner adds for the robot, left out of the dice's obstacles
    "tofu_yaw = None": 1,  # the checked yaw file (rule v9b addendum 3), set only in the ElRobot block
}

#: the setup.json runner record's statement in main(), exact unparse text -> count (it is written for the Franka too)
RUNNER_ASSIGNS = {
    "setup_doc['runner'] = RR.runner_record(Path(__file__))": 1,
}

#: how many nodes of each kind the change has, in main(); the tests assert these exact counts
EXPECTED = {
    # 25: six for the ElRobot's time split and gate: boot_s, the episode's timing, the dice plan's start, an episode refused before its
    # first recorded step, and the start and end of the writes (elrobot_timing, elrobot_self_eye)
    "if EO is not None (removed)": 28,  # 27, then --render-16-9-resize wrist sensor size override.  # 26, then each episode json's knife key.  # 25, then the dice's kinematic obstacles' names.  # 19, then the six above.  # 17, then the per-step record (StepLog) and the plan's obstacle names  # 10, then 7 for the dice: the cap and spot checks, the shift, home0, home, the guard twice, and
    # the pedestal left out of the dice's obstacles
    "if args.robot == 'elrobot' (removed)": 1,
    # 8: the Franka's policy loop sits under it, and the ElRobot's else runs the joint policy
    "if EO is None (kept: its body)": 9,  # 8, then the obstacles' velocity reset (the ElRobot's else skips kinematic ones).  # 7, then the policy loop.  # 5, then the two moves to home (the ElRobot's else catches the gate's refusal)  # 4, then the dice call (the ElRobot's else passes the cap and its lift)
    "dice_place's deadline keyword (removed)": 1,  # the ElRobot's plan budget (elrobot_timing), None for the Franka
    "try PlanBudgetExceeded (unwrapped: its body)": 1,  # around the place search; only the ElRobot's budget raises it
    "dice_place's first_deg keyword (removed)": 2,  # the base file's forced first direction, None for the Franka
    "dice_place's second_deg keyword (removed)": 2,  # the base file's forced second direction, None for the Franka
    "dice_place's second_offset_deg keyword (removed)": 3,  # base file dice.second_offset_deg in dice_place (2) and dice_outcome (1) (default 90.0)
    "dice_outcome's yaw0 keyword (removed)": 1,  # explicit first-direction yaw0=knife_yaw for expected_dice_pieces
    "X if EO is None else Y (kept: X)": 7,  # 6, then the knife plan's obstacles (the pedestal kept for the ElRobot's plan)  # 5, then the expert's end lift from the ElRobot's last command (elrobot_path.start_pose)
    "include_robots=(EO is None) (True)": 1,
    "run.edge_knife (CHEF_KNIFE, the EpisodeRun default)": 1,
    "configs staged in a name (inlined)": 1,
    "setup_doc staged in a name (inlined)": 1,
    "write_episode_npz(...) (the base's np.savez_compressed statement)": 1,
    "ElRobot-only top-level assignments (removed)": 8,  # 7, then the yaw file's staging name
    "--action-mode's joint choice (removed)": 1,  # the ElRobot policy's choice on the base's option
    "ElRobot options (removed)": 26,  # 25, then --food-albedo (12-10).  # 24, then --wrist-render-16-9-resize (12-10).  # 23, then --dice-home-saw (12-10).  # 22, then --render-16-9-resize (Item 7).  # 14, then 8 real-align P2 options (--dice-saw-{cycles,push-m,pull-m,pitch-deg,speed}, --food-footprint-mm, --wrist-mount-json, --wrist-focal-mm).  # 13, then --robot-material.  # 12, then --knife-material.  # 11, then --skybox.  # 10, then --floor-plane-visible.  # 9, then --knife.  # 6, then --joint-state-meta.  # 3, then the yaw file and its rule's file, then --self-eye-gate
    "if args.food_albedo == 'material' (removed)": 2,  # its argument's check in main() and the material's colours over the tofu look
    "if args.food_footprint_mm is not None (removed)": 1,  # opt-in real-aligned tofu footprint override in main()
    "floor_plane_visible(args, visual_bg) (the base's expression)": 1,  # the scene's floor flag: the base's conditional (the Franka's draw)
    "if EO is not None and args.skybox == 'neutral' (removed)": 1,  # the dome's neutral texture, after the environment is made
    "if tofu_yaw is not None (removed)": 2,  # the turn of across (stage14) and the built food's yaw check
    "--top-camera options (removed)": 2,
    "--top-camera checks of its arguments (removed)": 2,
    "--top-camera staging assignments (removed)": 2,
    "if topcam is not None (removed)": 4,
    "--cameras option (removed)": 1,
    "--cameras sets (removed)": 1,
    "--background option (removed)": 2,  # --background, then --background-placement
    "--background staging (removed)": 1,
    "if background_run is not None (removed)": 4,  # 3, then a replaced background's edit of the scene dict
    "--cameras filter of the sensors (removed)": 1,
    "run.cam_names (removed)": 1,
    "policy message via policy_act_message (base's literal)": 1,
    "runner record (removed)": 1,
    "cam_names read as the base's tuple": 2,
}


def _text(node):
    return ast.unparse(node)


def _is_test(node, text):
    return ast.unparse(node) == text


def _prune(stmts, counts):
    """The statements without the ElRobot's branches, assignments and options; the Franka bodies of ``if EO is None:`` are kept in place."""
    out = []
    for s in stmts:
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute) \
                and s.value.func.attr == "add_argument" and s.value.args and isinstance(s.value.args[0], ast.Constant) \
                and s.value.args[0].value in ELROBOT_ARG_FLAGS:
            counts["ElRobot options (removed)"] += 1
            continue
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute) \
                and s.value.func.attr == "add_argument" and s.value.args and isinstance(s.value.args[0], ast.Constant) \
                and s.value.args[0].value == "--action-mode":
            for kw in s.value.keywords:
                if kw.arg == "choices":
                    kept = [c for c in kw.value.elts if _text(c) != "'joint'"]
                    counts["--action-mode's joint choice (removed)"] += len(kw.value.elts) - len(kept)
                    kw.value.elts = kept
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute) \
                and s.value.func.attr == "add_argument" and s.value.args and isinstance(s.value.args[0], ast.Constant) \
                and s.value.args[0].value in TOP_ARG_FLAGS:
            counts["--top-camera options (removed)"] += 1
            continue
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute) \
                and s.value.func.attr == "add_argument" and s.value.args and isinstance(s.value.args[0], ast.Constant) \
                and s.value.args[0].value in CAMERA_ARG_FLAGS:
            counts["--cameras option (removed)"] += 1
            continue
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute) \
                and s.value.func.attr == "add_argument" and s.value.args and isinstance(s.value.args[0], ast.Constant) \
                and s.value.args[0].value in BACKGROUND_ARG_FLAGS:
            counts["--background option (removed)"] += 1
            continue
        if isinstance(s, ast.Assign) and _text(s) in RUNNER_ASSIGNS:
            counts["runner record (removed)"] += 1
            continue
        if isinstance(s, ast.Assign) and _text(s) in BACKGROUND_ASSIGNS:
            counts["--background staging (removed)"] += 1
            continue
        if isinstance(s, ast.If) and _is_test(s.test, "background_run is not None"):
            counts["if background_run is not None (removed)"] += 1
            continue
        if isinstance(s, ast.If) and _is_test(s.test, "args.food_albedo == 'material'"):
            counts["if args.food_albedo == 'material' (removed)"] += 1
            continue
        if isinstance(s, ast.If) and _is_test(s.test, "args.food_footprint_mm is not None"):
            counts["if args.food_footprint_mm is not None (removed)"] += 1
            continue
        if isinstance(s, ast.Try) and "camera_sets(" in _text(s):
            counts["--cameras sets (removed)"] += 1  # the camera sets (camera_sets): the cam_names reads below are the base's tuple
            continue
        if isinstance(s, ast.If) and (_is_test(s.test, "args.top_size is not None and args.top_camera is None")
                                      or _is_test(s.test, "args.top_camera is not None")):
            counts["--top-camera checks of its arguments (removed)"] += 1
            continue
        if isinstance(s, ast.If) and _is_test(s.test, "topcam is not None"):
            counts["if topcam is not None (removed)"] += 1
            continue
        if isinstance(s, ast.Assign) and _text(s) in TOP_ASSIGNS:
            counts["--top-camera staging assignments (removed)"] += 1
            continue
        if isinstance(s, ast.Assign) and _text(s.targets[0]) == "run.cam_names":
            counts["run.cam_names (removed)"] += 1
            continue
        if isinstance(s, ast.If) and _is_test(s.test, "args.robot == 'elrobot'"):
            counts["if args.robot == 'elrobot' (removed)"] += 1
            continue
        if isinstance(s, ast.If) and _is_test(s.test, "EO is not None"):
            counts["if EO is not None (removed)"] += 1
            continue
        if isinstance(s, ast.If) and _is_test(s.test, "tofu_yaw is not None"):
            counts["if tofu_yaw is not None (removed)"] += 1
            continue
        if isinstance(s, ast.If) and _is_test(s.test, "EO is not None and args.skybox == 'neutral'"):
            counts["if EO is not None and args.skybox == 'neutral' (removed)"] += 1  # the neutral sky's texture (2026-12-03), the ElRobot's
            continue
        if isinstance(s, ast.Try) and s.handlers and all(h.type is not None and _text(h.type) == "PlanBudgetExceeded" for h in s.handlers):
            counts["try PlanBudgetExceeded (unwrapped: its body)"] += 1
            out.extend(_prune(s.body, counts))
            continue
        if isinstance(s, ast.If) and _is_test(s.test, "EO is None"):
            counts["if EO is None (kept: its body)"] += 1
            out.extend(_prune(s.body, counts))
            continue
        if isinstance(s, ast.Assign) and _text(s) in REMOVED_ASSIGNS:
            counts["ElRobot-only top-level assignments (removed)"] += 1
            continue
        for field in ("body", "orelse", "finalbody"):
            block = getattr(s, field, None)
            if isinstance(block, list):
                setattr(s, field, _prune(block, counts))
        out.append(s)
    return out


def _body_assign(stmts, name):
    """The index of the top-level assignment ``name = ...`` in ``stmts`` (exactly one)."""
    found = [i for i, s in enumerate(stmts) if isinstance(s, ast.Assign) and len(s.targets) == 1
             and isinstance(s.targets[0], ast.Name) and s.targets[0].id == name]
    assert len(found) == 1, f"expected one top-level assignment to {name}, found {len(found)}"
    return found[0]


def _inline_name(stmts, name, counts, key):
    """Replaces the one use of the staging name ``name`` by its assigned value and drops the assignment."""
    i = _body_assign(stmts, name)
    value = stmts[i].value
    del stmts[i]
    uses = [n for s in stmts for n in ast.walk(s) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)]
    assert len(uses) == 1, f"the staging name {name} must have one use, found {len(uses)}"
    use = uses[0]
    parent = next(n for s in stmts for n in ast.walk(s) if any(c is use for c in ast.iter_child_nodes(n)))
    for field, val in ast.iter_fields(parent):
        if val is use:
            setattr(parent, field, value)
        elif isinstance(val, list):
            for k, item in enumerate(val):
                if item is use:
                    val[k] = value
                elif isinstance(item, ast.keyword) and item.value is use:
                    item.value = value
    counts[key] += 1


def _base_savez(base_main):
    """The base's array write (a statement of its episode loop), as a copy."""
    found = [n for n in ast.walk(base_main) if isinstance(n, ast.Expr) and _text(n).startswith("np.savez_compressed(")]
    assert len(found) == 1, f"the base main must have one np.savez_compressed statement, found {len(found)}"
    return copy.deepcopy(found[0])


def _base_send(base_main):
    """The base's act message (the policy's conn.send with its dict literal), as a copy."""
    found = [n for n in ast.walk(base_main) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
             and _text(n.value.func) == "conn.send" and n.value.args and isinstance(n.value.args[0], ast.Dict)
             and any(isinstance(k, ast.Constant) and k.value == "cmd" and isinstance(v, ast.Constant) and v.value == "act"
                     for k, v in zip(n.value.args[0].keys, n.value.args[0].values))]
    assert len(found) == 1, f"the base main must have one act message (conn.send of the act dict), found {len(found)}"
    return copy.deepcopy(found[0])


class _Expressions(ast.NodeTransformer):
    def __init__(self, counts):
        self.counts = counts

    def visit_comprehension(self, node):
        kept = [c for c in node.ifs if _text(c) != "n in cam_names"]  # --cameras: the sensors of the cameras named
        self.counts["--cameras filter of the sensors (removed)"] += len(node.ifs) - len(kept)
        node.ifs = kept
        self.generic_visit(node)
        return node

    def visit_Name(self, node):
        if node.id == "cam_names" and isinstance(node.ctx, ast.Load):  # the default tuple, as the base writes it
            self.counts["cam_names read as the base's tuple"] += 1
            return ast.Tuple(elts=[ast.Constant("front"), ast.Constant("wrist")], ctx=ast.Load())
        return node

    def visit_IfExp(self, node):
        self.generic_visit(node)
        if _is_test(node.test, "EO is None"):
            self.counts["X if EO is None else Y (kept: X)"] += 1
            return node.body
        return node

    def visit_keyword(self, node):
        if node.arg == "deadline" and _text(node.value) == "None if EO is None else run.planner.deadline(run)":
            self.counts["dice_place's deadline keyword (removed)"] += 1
            return None
        if node.arg == "first_deg" and _text(node.value) == "None if EO is None else robot_base['first_deg']":
            self.counts["dice_place's first_deg keyword (removed)"] += 1
            return None
        if node.arg == "second_deg" and _text(node.value) == "None if EO is None else robot_base['second_deg']":
            self.counts["dice_place's second_deg keyword (removed)"] += 1  # the base's dice_place has no such argument
            return None
        if node.arg == "second_offset_deg" and _text(node.value) == "90.0 if EO is None else robot_base['second_offset_deg']":
            self.counts["dice_place's second_offset_deg keyword (removed)"] += 1
            return None
        if node.arg == "yaw0" and _text(node.value) == "knife_yaw":
            self.counts["dice_outcome's yaw0 keyword (removed)"] += 1
            return None
        if node.arg == "floor_plane_visible" and _text(node.value) == "floor_plane_visible(args, visual_bg)":
            # the flag's rule (2026-12-03): the base's own expression, which is what the Franka's runs draw (the flag is refused there)
            self.counts["floor_plane_visible(args, visual_bg) (the base's expression)"] += 1
            node.value = ast.parse("True if visual_bg is None else visual_bg.floor_plane_visible", mode="eval").body
            return node
        self.generic_visit(node)
        if node.arg == "include_robots" and _is_test(node.value, "EO is None"):
            self.counts["include_robots=(EO is None) (True)"] += 1
            node.value = ast.Constant(value=True)
        return node

    def visit_Attribute(self, node):
        self.generic_visit(node)
        if _text(node) == "run.edge_knife":
            self.counts["run.edge_knife (CHEF_KNIFE, the EpisodeRun default)"] += 1
            return ast.Name(id="CHEF_KNIFE", ctx=ast.Load())
        return node


def normalise_main(main, base_main):
    """``main`` with the ElRobot's nodes taken out (a copy). Returns ``(tree, counts)``; ``counts`` has every key of EXPECTED."""
    counts = {k: 0 for k in EXPECTED}
    tree = copy.deepcopy(main)
    base = copy.deepcopy(base_main)
    tree.body = _prune(tree.body, counts)
    _inline_name(tree.body, "configs", counts, "configs staged in a name (inlined)")
    _inline_name(tree.body, "setup_doc", counts, "setup_doc staged in a name (inlined)")
    # the episode's write sits inside the episode loop, in a block of its own
    for node in ast.walk(tree):
        for field in ("body", "orelse"):
            block = getattr(node, field, None)
            if isinstance(block, list):
                for k, s in enumerate(block):
                    if isinstance(s, ast.Expr) and _text(s).startswith("write_episode_npz("):
                        block[k] = _base_savez(base)
                        counts["write_episode_npz(...) (the base's np.savez_compressed statement)"] += 1
                    if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and _text(s.value.func) == "conn.send" \
                            and s.value.args and isinstance(s.value.args[0], ast.Call) \
                            and _text(s.value.args[0].func) == "policy_act_message":
                        block[k] = _base_send(base)
                        counts["policy message via policy_act_message (base's literal)"] += 1
    _Expressions(counts).visit(tree)
    ast.fix_missing_locations(tree)  # the substituted nodes take their parents' positions (the tests compile some of them)
    return tree, counts
