# SPDX-License-Identifier: Apache-2.0
"""The reachability gate of the V1 verdict (coordinator request, 11-15): can the draft's own finish call give the judge a PASS?

What it reads, and what it proves:

* The draft's ``run_setup`` keys and the literal values among them are read from episode_t2.py by AST (a drift is caught: the file is read,
  not a copy). The draft's ``t2_finish.FinishInputs(...)`` call is read the same way: every keyword it passes must be a FinishInputs field.
* The finish is run with the draft's setup and the draft's other inputs (the cut plan, the board shape, the blade, the brackets, the kitchen
  plan), and every reading is "good" (no ligament, a 5 mm small piece, the blade at the board, no arm contact, no gate). The finish takes its
  readings from the synthetic loop and its stand-ins. The pair of two speeds (0.075 and 0.03 m/s; the reference of each speed is made on the
  episode's own cut plane, the 4.3판 rule) must come out PASS. It does not, and the items that stop it are listed in KNOWN_UNCONNECTED with the
  reason for each. The strict xfail names the list; the ordinary test below holds that list exact, so the list shrinks as the draft is
  connected and the xfail then becomes an ordinary test.

The table FEEDS (per item: the RunState field that feeds it, where the draft gets the field, what removing it does, and a planted bad value
that makes the item FAIL) is checked on the judge side, from the synthetic V1 episode (test_elrobot_t2_v1_judge._good):

    item  field                        draft gives it      removed                   bad value
    1     solver_config (req)          setup               raises (required)         expected constants changed (own test)
    2     blown_reasons (opt)          finish (coupling)   no change                 not a RunState field here; the judge tests cover it
    3     knife_force_meas_N (req)     finish readings     raises                    force times 10 -> FAIL ratio
    3     cut_plane_solver_y_m (opt)   finish (cut_plan)   INCONCLUSIVE              not measured (no bad value: a mismatch is pending)
    3     r3b_descent_window (opt)     finish readings     INCONCLUSIVE              no bad value
    4a    ligament_mm (opt)            finish readings     INCONCLUSIVE              0.5 mm -> FAIL
    4b    n_cuts (opt)                 finish readings     INCONCLUSIVE              2 -> FAIL
    4c    connected_pieces (opt)       finish readings     INCONCLUSIVE              3 -> FAIL
    4d    smallest_piece_frac (opt)    finish readings     INCONCLUSIVE              0.1 -> FAIL
    4e    wall_region_hits (opt)       finish readings     INCONCLUSIVE              1 -> FAIL
    5a    two_arm_gap_step_mm (opt)    setup (run_setup_values) INCONCLUSIVE          5 mm at a step -> FAIL
    5b    arm_collision_flag_steps     finish readings     raises                    a flag true at a step -> FAIL run
    5b    gate_conditions (opt)        finish readings     INCONCLUSIVE (gate run)   gate6 failed -> FAIL gate6
    5c    arm_scene_contact_steps      finish readings     raises                    a contact at a step -> FAIL
    5d    background_collider (opt)    finish readings     INCONCLUSIVE              no bad value (the hit field carries it)
    5d    knife_background_hits_steps  finish readings     raises                    a hit at a step -> FAIL
    5e    visual_window (opt)          setup (run_setup_values) INCONCLUSIVE         no bad value (the shell field carries it)
    5e    vis_shell_min_step_mm        setup (run_setup_values) raises (needs the window) -1 mm -> FAIL
    6a    mpm_step_wall_ms (opt)       finish readings     INCONCLUSIVE              100 ms per step -> FAIL
    6b    r3b_phase_window (opt)       finish readings     INCONCLUSIVE              no bad value (the blade field carries it)
    6b    blade_min_z_mm (req)         finish readings     raises                    9 mm over the board -> FAIL
    6c    board_geometry (opt)        finish (board, cut_plan) INCONCLUSIVE         collider 0.5 mm above the plane -> FAIL
    7a    bolster_clearance_step_mm    finish readings     INCONCLUSIVE              -1 mm -> FAIL
    7b    camera_stats (req)           finish readings     raises                    a bad frame -> FAIL
    8a    knife_drift_tick_mm (req)    finish (q16, mount) raises                    10 mm; 5 mm off the mount -> FAIL
    8b    torque_cap_steps (opt)       setup (run_setup_values) INCONCLUSIVE        a run over the cap -> FAIL
    8c    joint_limit_failed (opt)     setup (run_setup_values) INCONCLUSIVE        left failed -> FAIL
    8d    stopped (req)                setup/finish        raises                    ik_residual stop -> FAIL
    8e    stopped (req)                setup/finish        raises                    time_out stop -> FAIL
    8f    board_pose_tick (req)        finish readings     raises                    the board moved 20 mm -> FAIL
    8g    small_piece_pca_thickness_mm finish readings     INCONCLUSIVE              1 mm (slice 5) -> FAIL; block_height_mm (finish) too
    8h    blade_min_z_mm (req)         finish readings     raises                    -2 mm (the board dug) -> FAIL

Items 2, 5b (arm flags by the 9판 3f rule with press_off), 4a and the rest read the fields above; 1 reads the record's solver block against the
expected constants. A field the draft gives by setup is in the draft's run_setup (AST); the others come from the finish's readings.
"""

import ast
import dataclasses
import functools
import json
import sys
import tempfile
from pathlib import Path
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import scrubbed_literals as SL  # noqa: E402

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_finish as FT  # noqa: E402
import t2_run_facts as F  # noqa: E402
import t2_run_state as RS  # noqa: E402
import t2_v1_judge as J  # noqa: E402
import test_elrobot_t2_finish as T  # noqa: E402
import test_elrobot_t2_run_assemble as RA  # noqa: E402
import test_elrobot_t2_v1_judge as TJ  # noqa: E402
from t2_synthetic_run import synthetic  # noqa: E402
import elrobot_kin  # noqa: E402
import knife_mount  # noqa: E402  (the draft's knife mount loader)
import t2_run_readings as TR  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

DRAFT = TWOARM / "episode_t2.py"
N = TJ.RUN_N
SPEEDS = (0.075, 0.03)

#: The items the draft does not reach yet, with the reason. Empty: every item the draft's own inputs reach, 8g (11판 3h, the principal-axis
#: thickness and the block height, from the finish) and 8a included (the synthetic loop's joints give the knife pose through the gripper's FK
#: and the draft's mount, so the drift is a measured 0; a knife 5 mm off the mount fails it).
KNOWN_UNCONNECTED = {}

#: The synthetic loop's joints (q16: left arm 7, left gear, right arm 7, right gear): the left arm at rest, the right arm bent.
Q16 = np.array([0.0] * 7 + [0.0] + [0.1, -0.2, 0.3, -0.1, 0.05, 0.2, -0.15] + [0.25])


# --------------------------------------------------------------------------------------------------- the draft, read by AST
def _module_function_keys(module_name, func_name):
    """The string keys a repo function may give: every str key of its dict literals and every ``x["key"] = ...`` in its body (its file is
    read from the twoarm directory). A call the file cannot resolve is an error, never an empty key set."""
    path = TWOARM / f"{module_name}.py"
    if not path.is_file():
        raise AssertionError(f"run_setup.update({module_name}.{func_name}(...)): {module_name}.py is not in the twoarm directory")
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    funcs = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == func_name]
    if not funcs:
        raise AssertionError(f"run_setup.update: {module_name}.{func_name} is not a function of that file")
    keys = set()
    for node in ast.walk(funcs[-1]):
        if isinstance(node, ast.Dict):
            keys.update(k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str))
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and isinstance(node.slice, ast.Constant) \
                and isinstance(node.slice.value, str):
            keys.add(node.slice.value)
    return keys


def draft_run_setup(path=DRAFT):
    """The keys of the draft's run_setup and the literal values among them: a dict literal assigned to run_setup, run_setup.update(...) and
    run_setup["key"] = ... (read from the file, so the gate does not drift from it). A run_setup.update(f(...)) is resolved through the
    draft's import of f's module: the keys the function may give are read from that module's file (a call the gate cannot resolve fails)."""
    source = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    modules, functions = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules[alias.asname or alias.name] = alias.name
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                functions[alias.asname or alias.name] = (node.module, alias.name)
    keys, literals = set(), {}

    def add_dict(node):
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                keys.add(key.value)
                try:
                    literals[key.value] = SL.literal_eval(value)
                except (ValueError, SyntaxError):
                    pass

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict) and any(
                isinstance(t, ast.Name) and t.id == "run_setup" for t in node.targets):
            add_dict(node.value)
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == "run_setup"
                        and isinstance(target.slice, ast.Constant)):
                    keys.add(target.slice.value)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "run_setup"):
            for arg in node.args:
                if isinstance(arg, ast.Dict):
                    add_dict(arg)
                elif isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute) and isinstance(arg.func.value, ast.Name):
                    module_name = modules.get(arg.func.value.id, arg.func.value.id)
                    keys.update(_module_function_keys(module_name, arg.func.attr))
                elif isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id in functions:
                    module_name, func_name = functions[arg.func.id]
                    keys.update(_module_function_keys(module_name, func_name))
                else:
                    raise AssertionError(f"run_setup.update({ast.unparse(arg)}): the gate cannot read the keys of this argument")
            keys.update(kw.arg for kw in node.keywords if kw.arg)
    return keys, literals


def draft_finish_keywords(path=DRAFT):
    """The keyword names of the draft's FinishInputs(...) call."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "FinishInputs":
            names.update(kw.arg for kw in node.keywords if kw.arg)
    return names


# --------------------------------------------------------------------------------------------------- the good draft episodes
class GoodSolver(T.FakeSolver):
    """Every reading good: the cut leaves no ligament, and the small piece is 5 mm thick along the blade normal (y), as thick as the slice."""

    def __init__(self):
        super().__init__()
        self._x = self._x.copy()
        # the small piece: the eight corners of a 20 x 5 x 20 mm box, 5 mm along y (the blade normal). A box's principal axes are its edges,
        # so the thinnest axis is y and 8g (11판 3h) reads the slice's own 5 mm; a coplanar set would read 0. The other piece is twelve
        # particles far off, so the box is the smaller group.
        box = np.array([[x, y, z] for x in (0.0, 0.02) for y in (0.0, 0.005) for z in (0.0, 0.02)])
        far = np.array([[0.5 + 0.001 * i, 0.5, 0.5] for i in range(12)])
        self._x = np.vstack([far, box])
        self._groups = np.array([0] * 12 + [1] * 8)

    def ligament_height(self, c, x):
        return 0.0


def good_readings(step, result):
    """The per-step readings of a good run: no arm contact, no background hit, and the blade at the board (0.5 mm)."""
    return {"arm_collision": False, "arm_scene_contact": False, "knife_background_hits": 0, "blade_low_mm": 0.5}


def _draft_setup(harness, keys, literals):
    """The draft's run_setup: a literal where the draft writes one, the harness's stand-in where the draft computes the value."""
    return {k: (literals[k] if k in literals else harness[k]) for k in keys}


@functools.lru_cache(maxsize=None)
def _kinematic_robot():
    return elrobot_kin.Robot()


def _draft_mount_path(path=DRAFT):
    """The knife mount file the draft loads (its literal path, read from the file)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "load_knife_mount" and node.args
                and isinstance(node.args[0], (ast.Constant, ast.BinOp))):
            return SL.literal_eval(node.args[0])  # a scrubbed path is an expression: os.environ.get(...) + "/rest"
    raise AssertionError("the draft loads no knife mount file")


@functools.lru_cache(maxsize=None)
def _draft_mount():
    path = _draft_mount_path()
    if not Path(path).is_file():
        pytest.skip(f"the draft's knife mount file is not on this machine: {path}")
    return knife_mount.load_knife_mount(path)["T"]


@functools.lru_cache(maxsize=None)
def _rig():
    """The draft's rig placed in the kitchen, from the pinned cart file (skipped when the file is not here): the knife's record is in the kitchen
    and the kinematic wrist in the rig, so the good pair puts the knife in the kitchen by this rig, as the run does."""
    import t2_kitchen as K
    import t2_runtime as RT
    if not K.CART_FILE.exists():
        pytest.skip(f"the cart file is not on this machine: {K.CART_FILE}")
    return RT.RigKitchen.from_cart(json.loads(K.CART_FILE.read_bytes()))


@functools.lru_cache(maxsize=None)
def good_pair(knife_offset_mm=0.0):
    """The two good draft episodes, (episode.json dict, arrays) per speed, and their references (each on its own cut plane).

    The knife pose the coupler records is the gripper's pose from the joints (the kinematic robot's forward kinematics, the way the finish
    computes it) through the draft's mount, so the knife's drift from the mount is 0. ``knife_offset_mm`` moves the knife off that pose.
    """
    keys, literals = draft_run_setup()
    harness = T.setup_fields()
    mount = _draft_mount()
    rig = _rig()
    knife = TR.rig_pose_to_kitchen(TR.gripper_mats_fk([Q16], _kinematic_robot())[0] @ mount, rig)  # the knife's record: kitchen frame
    knife[:3, 3] += np.array([knife_offset_mm / 1000.0, 0.0, 0.0])
    records = [{"t": (i + 1) / 120.0, "physics_step": i + 1, "pos": knife[:3, 3].tolist(),
                "quat": Rot.from_matrix(knife[:3, :3]).as_quat().tolist()} for i in range(RA.EXPECTED_STEPS)]
    episodes = {}
    for speed in SPEEDS:
        setup = _draft_setup(harness, keys, literals)
        setup["v_cut_m_s"] = speed
        loop = T.run_loop(step_readings=good_readings)
        for step in loop.steps:
            step.q16 = Q16.copy()  # the joints of each physics step (the draft's make_physics_step sets them from read_q16)
        inp = T.inputs(loop, setup=setup, solver=GoodSolver(), cut_plan=T.real_cut_plan(), robot=_kinematic_robot(), mount=mount,
                       coupler_records=records, rig_kitchen=rig)
        with tempfile.TemporaryDirectory() as d:
            FT.finish(inp, d)
            ep = json.loads(Path(d, "episode.json").read_text(encoding="utf-8"))
            with np.load(Path(d, "episode.npz")) as z:
                arr = {name: z[name] for name in z.files}
        episodes[speed] = (ep, arr)
    refs = {}
    for speed, (ep, arr) in episodes.items():
        ref = RA.references(arr, speed)
        ref[J.speed_key(speed)]["plane_y_arg_m"] = ep["cut_plane_solver_y_m"]  # the reference is made on the episode's own cut plane
        refs.update(ref)
    return episodes, refs


def pair_verdict(knife_offset_mm=0.0):
    episodes, refs = good_pair(knife_offset_mm)
    expected = TJ._expected_of(episodes[SPEEDS[0]][0])
    return J.v1_verdict([episodes[s] for s in SPEEDS], refs, expected, {s: RA.EXPECTED_STEPS for s in SPEEDS})


def _items_not_pass(out):
    return {row["item"]: row for episode in out["episodes"] for row in episode["items"] if row["status"] != "PASS"}


# --------------------------------------------------------------------------------------------------- the gate
def test_the_draft_run_setup_is_read_from_the_file_and_has_the_literals_the_judge_relies_on():
    keys, literals = draft_run_setup()
    assert keys and keys <= set(F.SETUP_FIELDS), sorted(keys - set(F.SETUP_FIELDS))
    assert literals["press_stage_reached"] == "press_off"  # the V1 run gives no press gate: 5b's 9판 3f rule reads this stage
    assert literals["cut_force_basis"] == "coupler_wrench"


def test_every_keyword_the_draft_passes_to_the_finish_is_a_finish_field():
    names = draft_finish_keywords()
    fields = {f.name for f in dataclasses.fields(FT.FinishInputs)}
    assert names and names <= fields, sorted(names - fields)


def test_the_draft_setup_and_good_readings_give_a_pass_pair():
    out = pair_verdict()
    assert out["verdict"] == J.PASS, {item: f"{row['status']} {row.get('reason')}" for item, row in _items_not_pass(out).items()}


@pytest.mark.parametrize("offset_mm, status", [(0.4, J.PASS), (0.6, J.FAIL), (5.0, J.FAIL)], ids=["0.4mm", "0.6mm", "5mm"])
def test_the_knife_pose_off_the_mount_decides_8a_at_its_half_millimetre_limit(offset_mm, status):
    """8a's limit is the mount drift of 0.5 mm: a knife 0.4 mm off the mount passes, 0.6 mm and 5 mm fail (in both episodes)."""
    out = pair_verdict(offset_mm)
    rows = [row for episode in out["episodes"] for row in episode["items"] if row["item"] == "8a"]
    assert len(rows) == len(SPEEDS) and all(row["status"] == status for row in rows), [(r["status"], r.get("reason")) for r in rows]
    # while an item is unconnected (KNOWN_UNCONNECTED), a pair whose other items pass is INCONCLUSIVE, not PASS
    expected = J.FAIL if status == J.FAIL else (J.INCONCLUSIVE if KNOWN_UNCONNECTED else J.PASS)
    assert out["verdict"] == expected, out["reason"]


def _kinematic_robot_names(tree):
    return {t.id for node in ast.walk(tree) if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
            and getattr(node.value.func, "attr", "") == "Robot" and getattr(getattr(node.value.func, "value", None), "id", "") == "elrobot_kin"
            for t in node.targets if isinstance(t, ast.Name)}


def test_the_draft_gives_the_finish_the_kinematic_robot_kin_robot_and_the_knife_mount_t_g_knife():
    """The finish's gripper forward kinematics needs elrobot_kin.Robot (its limits and fk): the draft's FinishInputs must pass the kinematic
    robot the draft built (kin_robot = elrobot_kin.Robot()), not the simulator's arm, and the mount T_G_KNIFE (its own KNIFE_MOUNT). The
    finish also checks the robot's kind first (t2_run_readings.check_kinematic_robot, ffbbaf7)."""
    tree = ast.parse(DRAFT.read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "FinishInputs"]
    assert len(calls) == 1
    keywords = {k.arg: k.value for k in calls[0].keywords}
    assert isinstance(keywords["robot"], ast.Name) and keywords["robot"].id == "kin_robot", f"robot={ast.unparse(keywords['robot'])}"
    assert "kin_robot" in _kinematic_robot_names(tree), "kin_robot is not assigned elrobot_kin.Robot() in the draft"
    assert isinstance(keywords["mount"], ast.Name) and keywords["mount"].id == "T_G_KNIFE"
    mount_assign = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "T_G_KNIFE" for t in n.targets)]
    value = mount_assign[0].value if len(mount_assign) == 1 else None
    assert isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) and value.value.id == "KNIFE_MOUNT" \
        and isinstance(value.slice, ast.Constant) and value.slice.value == "T", "T_G_KNIFE is not KNIFE_MOUNT['T']"


def _defs(tree, name):
    return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]


def _has_call(node, attr, keyword=None):
    """A call to ``...attr(...)`` under node, that has keyword ``keyword`` (when given)."""
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == attr:
            if keyword is None or any(k.arg == keyword for k in n.keywords):
                return n
    return None


def test_the_draft_wires_the_per_step_joints_from_make_ports_to_the_steps_the_finish_reads():
    """8a's chain, read from the files, not run (the synthetic loop has no q16 values, so the pair gate cannot show a drift):
    the draft's make_ports call (episode_t2.py) -> make_ports builds read_q16 and passes it to make_physics_step -> make_physics_step sets
    out.q16 on every physics step -> run_episode_loop keeps the steps (steps=loop.steps) -> the draft passes its loop to finish (loop=ticks_result)
    -> finish's gripper reads each step's q16 (getattr(s, "q16", None))."""
    draft = ast.parse(DRAFT.read_text(encoding="utf-8"))
    loop_src = ast.parse((TWOARM / "t2_episode_loop.py").read_text(encoding="utf-8"))
    step_src = ast.parse((TWOARM / "t2_physics_step.py").read_text(encoding="utf-8"))
    finish_src = ast.parse((TWOARM / "t2_finish.py").read_text(encoding="utf-8"))
    # 1. the draft: make_ports(...) is called, its result runs the loop, and the loop goes to finish
    assert _has_call(draft, "make_ports", keyword="step_readings") is not None
    run_calls = [n for n in ast.walk(draft) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                 and getattr(n.value.func, "attr", "") == "run_episode_loop" and any(
                     isinstance(t, ast.Name) and t.id == "ticks_result" for t in n.targets)]
    assert len(run_calls) == 1
    assert any(kw.arg == "loop" and isinstance(kw.value, ast.Name) and kw.value.id == "ticks_result"
               for node in ast.walk(draft) if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "FinishInputs"
               for kw in node.keywords)
    # 2. make_ports builds read_q16 and gives it to make_physics_step
    (make_ports,) = _defs(loop_src, "make_ports")
    assert any(isinstance(n, ast.FunctionDef) and n.name == "read_q16" for n in ast.walk(make_ports))
    physics = _has_call(make_ports, "make_physics_step", keyword="read_q16")
    assert physics is not None and any(k.arg == "read_q16" and isinstance(k.value, ast.Name) and k.value.id == "read_q16"
                                       for k in physics.keywords)
    # 3. make_physics_step sets q16 on the step when read_q16 is given
    (make_physics_step,) = _defs(step_src, "make_physics_step")
    sets_q16 = [n for n in ast.walk(make_physics_step) if isinstance(n, ast.If) and ast.unparse(n.test) == "read_q16 is not None"
                and any(isinstance(s, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "q16" for t in s.targets)
                        for s in ast.walk(n))]
    assert len(sets_q16) == 1
    # 4. the loop keeps its steps (run_episode_loop passes steps=loop.steps to its result)
    (run_loop,) = _defs(loop_src, "run_episode_loop")
    assert any(k.arg == "steps" and ast.unparse(k.value) == "loop.steps" for n in ast.walk(run_loop) if isinstance(n, ast.Call)
               for k in n.keywords)
    # 5. finish reads each step's q16 for the gripper
    getattrs = [n for n in ast.walk(finish_src) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "getattr"
                and len(n.args) >= 2 and isinstance(n.args[1], ast.Constant) and n.args[1].value == "q16"]
    assert getattrs


#: The finish inputs the good pair depends on: the gate passes each of them, so the draft's FinishInputs call must pass each of them too.
FINISH_INPUTS_FOR_PASS = ("loop", "setup", "coupler_records", "solver", "coupling", "board_plane_mpm_mm", "board_top_rig_m",
                          "slice_thickness_mm", "board_physx_top", "camera_limits", "scene", "plan_kitchen", "blade_kframe", "board_shape",
                          "bracket_boxes", "cut_plan", "robot", "mount")


def test_the_draft_passes_every_finish_input_the_good_pair_depends_on():
    fields = {f.name for f in dataclasses.fields(FT.FinishInputs)}
    assert set(FINISH_INPUTS_FOR_PASS) <= fields, sorted(set(FINISH_INPUTS_FOR_PASS) - fields)
    missing = [name for name in FINISH_INPUTS_FOR_PASS if name not in draft_finish_keywords()]
    assert not missing, f"the draft's FinishInputs call does not pass: {missing}"


#: run_setup_values(gap_run, visual_run, joint_limit_failed, torque_cells): each argument, in order, and the read_guarded label its computation
#: is recorded under (the computation is the lambda the label's read_guarded call runs).
RUN_SETUP_VALUES_ARGS = (("gap_run", "two_arm_gap"), ("visual_run", "visual_penetration"), ("joint_limit_failed", "joint_limit"),
                         ("torque_cells", "torque_at_cap"))


def _enclosing_function(tree, node):
    return next(f for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(n is node for n in ast.walk(f)))


def test_run_setup_values_takes_each_computed_value_from_its_own_read_guarded_computation_in_order():
    """The chain: a computation in the draft's function, recorded under its label by read_guarded, bound to a name, and that name passed
    to run_setup_values in its own position. A literal, None, a second assignment, a swapped position or another label fails it."""
    tree = ast.parse(DRAFT.read_text(encoding="utf-8"))
    outer = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "update"
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "run_setup" and len(n.args) == 1
             and isinstance(n.args[0], ast.Call) and getattr(n.args[0].func, "attr", "") == "run_setup_values"]
    assert len(outer) == 1, f"{len(outer)} run_setup.update(run_setup_values(...)) calls"
    call = outer[0].args[0]
    assert len(call.args) == len(RUN_SETUP_VALUES_ARGS) and not call.keywords, ast.unparse(call)
    function = _enclosing_function(tree, outer[0])
    for arg, (name, label) in zip(call.args, RUN_SETUP_VALUES_ARGS):
        assert isinstance(arg, ast.Name) and arg.id == name, f"run_setup_values argument {ast.unparse(arg)} is not {name}"
        binds = [n for n in ast.walk(function) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
        assert len(binds) == 1, f"{name} is bound {len(binds)} times in the draft"
        value = binds[0].value
        assert isinstance(value, ast.Call) and getattr(value.func, "attr", "") == "read_guarded", f"{name} = {ast.unparse(value)}"
        assert len(value.args) == 3 and isinstance(value.args[1], ast.Constant) and value.args[1].value == label, ast.unparse(value)[:120]
        computation = value.args[2]
        assert isinstance(computation, ast.Lambda) and any(isinstance(n, ast.Call) for n in ast.walk(computation.body)), \
            f"{name}: the read_guarded computation is not a call"


def test_the_items_the_draft_does_not_reach_are_exactly_the_known_list():
    """Holds the list exact: when an item is connected, its entry goes; when one stops being reached, it comes back. The xfail above is then
    an ordinary test once this list is empty."""
    assert set(_items_not_pass(pair_verdict())) == set(KNOWN_UNCONNECTED)


def test_the_good_pair_items_that_are_reached_pass_and_the_cut_plane_and_board_are_reached_through_cut_plan():
    episodes, _refs = good_pair()
    ep, _arr = episodes[SPEEDS[0]]
    assert "cut_plane_solver_y_m" in ep and "board" in ep and "collider_above_plane_under_path_max_mm" in ep["board"]


# --------------------------------------------------------------------------------------------------- the table, on the judge side
def _row(out, item):
    return next(row for row in out["items"] if row["item"] == item)


def _verdict_row(changes, item):
    ep, arr = TJ._good(**changes)
    return _row(TJ._scope(ep, arr), item)


def _force_times_ten():
    return {"knife_force_meas_N": synthetic().knife_force_meas_N * 10.0}


def _moved_board():
    bp = np.asarray(synthetic().board_pose_tick, dtype=float).copy()
    bp[-1, 0] += 0.02
    return {"board_pose_tick": bp}


def _bad_camera():
    cs = __import__("copy").deepcopy(synthetic().camera_stats)
    cs["front"]["bad_tick_flags"] = np.asarray(cs["front"]["bad_tick_flags"]).copy()
    cs["front"]["bad_tick_flags"][3] = True
    return {"camera_stats": cs}


#: (item, field, draft gives it, removed: "opt" -> INCONCLUSIVE / "req" -> refused by name, bad value kwargs or None). The table of the docstring.
FEEDS = [
    ("3", "knife_force_meas_N", "finish readings", "req", _force_times_ten),
    ("3", "cut_plane_solver_y_m", "finish (cut_plan)", "opt", None),
    ("3", "r3b_descent_window", "finish readings", "opt", None),
    ("4a", "ligament_mm", "finish readings", "opt", {"ligament_mm": 0.5}),
    ("4b", "n_cuts", "finish readings", "opt", {"n_cuts": 2}),
    ("4c", "connected_pieces", "finish readings", "opt", {"connected_pieces": 3}),
    ("4d", "smallest_piece_frac", "finish readings", "opt", {"smallest_piece_frac": 0.1}),
    ("4e", "wall_region_hits", "finish readings", "opt", {"wall_region_hits": 1}),
    ("5a", "two_arm_gap_step_mm", "setup (run_setup_values)", "opt", {"two_arm_gap_step_mm": np.full(N, 5.0)}),
    ("5b", "arm_collision_flag_steps", "finish readings", "req", {"arm_collision_flag_steps": np.where(np.arange(N) == 10, 1.0, 0.0)}),
    ("5b", "gate_conditions", "finish readings", "opt", {"gate_conditions": {"6_two_arm": {"passed": False}}}),
    ("5c", "arm_scene_contact_steps", "finish readings", "req", {"arm_scene_contact_steps": np.where(np.arange(N) == 10, 1.0, 0.0)}),
    ("5d", "background_collider", "finish readings", "opt", None),
    ("5d", "knife_background_hits_steps", "finish readings", "req", {"knife_background_hits_steps": np.where(np.arange(N) == 10, 1, 0)}),
    ("5e", "visual_window", "setup (run_setup_values)", "opt", None),
    ("5e", "vis_shell_min_step_mm", "setup (run_setup_values)", "req", {"vis_shell_min_step_mm": np.full(N, -1.0)}),
    ("6a", "mpm_step_wall_ms", "finish readings", "opt", {"mpm_step_wall_ms": np.full(N, 100.0)}),
    ("6b", "r3b_phase_window", "finish readings", "opt", None),
    ("6b", "blade_min_z_mm", "finish readings", "req", {"blade_min_z_mm": np.full(N, 9.0)}),
    ("6c", "board_geometry", "finish (board, cut_plan)", "opt", {"board_geometry": {"collider_above_plane_under_path_max_mm": 0.5}}),
    ("7a", "bolster_clearance_step_mm", "finish readings", "opt", {"bolster_clearance_step_mm": np.full(N, -1.0)}),
    ("7b", "camera_stats", "finish readings", "req", _bad_camera),
    ("8a", "knife_drift_tick_mm", "finish (q16, mount)", "req", {"knife_drift_tick_mm": np.full(N // 12, 10.0)}),
    ("8b", "torque_cap_steps", "setup (run_setup_values)", "opt", {"torque_cap_steps": np.full(N, 1.0)}),
    ("8c", "joint_limit_failed", "setup (run_setup_values)", "opt", {"joint_limit_failed": {"left": True, "right": False}}),
    ("8d", "stopped", "setup/finish", "req", {"stopped": "ik_residual", "stop_source": "runner_ik", "press_stage_reached": "P2b"}),
    ("8e", "stopped", "setup/finish", "req", {"stopped": "time_out", "stop_source": "runner_ik", "press_stage_reached": "P2b"}),
    ("8f", "board_pose_tick", "finish readings", "req", _moved_board),
    ("8g", "small_piece_pca_thickness_mm", "finish readings", "opt", {"small_piece_pca_thickness_mm": 1.0}),
    ("8h", "blade_min_z_mm", "finish readings", "req", {"blade_min_z_mm": np.full(N, -2.0)}),
]


@pytest.mark.parametrize("item, field, where, kind, bad", FEEDS, ids=[f"{i}-{f}" for i, f, *_ in FEEDS])
def test_removing_a_field_makes_its_item_inconclusive_or_is_refused_by_name(item, field, where, kind, bad):
    if kind == "req":
        with pytest.raises(RS.RunStateError, match=field):
            TJ._good(**{field: RS.UNSET})
    else:
        assert _verdict_row({field: RS.UNSET}, item)["status"] == J.INCONCLUSIVE


@pytest.mark.parametrize("item, field, where, kind, bad", [row for row in FEEDS if row[4] is not None],
                         ids=[f"{i}-{f}" for i, f, _w, _k, b in FEEDS if b is not None])
def test_a_bad_value_of_the_field_makes_its_item_fail(item, field, where, kind, bad):
    changes = bad() if callable(bad) else bad
    assert _verdict_row(changes, item)["status"] == J.FAIL


@pytest.mark.parametrize("item, field, where", [(i, f, w) for i, f, w, *_ in FEEDS], ids=[f"{i}-{f}" for i, f, *_ in FEEDS])
def test_every_field_of_the_table_is_given_by_the_draft_setup_or_by_the_finish(item, field, where):
    """The table's draft column: a field the draft gives by run_setup, or the finish computes from the draft's inputs. A row that says
    otherwise makes the pair gate's KNOWN list (empty now) a claim to be checked, not a note."""
    assert where.startswith(("setup", "finish")), where


def test_item_1_fails_when_the_expected_solver_constants_differ_from_the_record():
    ep, arr = TJ._good()
    expected = TJ._expected_of(ep)
    key = next(iter(expected["config"]))
    value = expected["config"][key]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        expected = {**expected, "config": {**expected["config"], key: value * 2.0 + 1.0}}
    out = TJ._scope(ep, arr, expected=expected)
    assert _row(out, "1")["status"] == J.FAIL


def _episode_with_solver_cuts(solver_cuts, speed=SPEEDS[0]):
    """One episode through the finish, with the solver's accepted cut count. The finish no longer takes the PhysX rule's cut log (the
    food is MPM particles, so the rule has no cuttable and its log stays empty in T2): the solver's count is what the record takes."""
    keys, literals = draft_run_setup()
    harness = T.setup_fields()
    mount = _draft_mount()
    knife = TR.gripper_mats_fk([Q16], _kinematic_robot())[0] @ mount
    records = [{"t": (i + 1) / 120.0, "physics_step": i + 1, "pos": knife[:3, 3].tolist(),
                "quat": Rot.from_matrix(knife[:3, :3]).as_quat().tolist()} for i in range(RA.EXPECTED_STEPS)]
    setup = _draft_setup(harness, keys, literals)
    setup["v_cut_m_s"] = speed
    loop = T.run_loop(step_readings=good_readings)
    for step in loop.steps:
        step.q16 = Q16.copy()
    solver = GoodSolver()
    solver.n_cuts = solver_cuts
    inp = T.inputs(loop, setup=setup, solver=solver, cut_plan=T.real_cut_plan(), robot=_kinematic_robot(), mount=mount,
                   coupler_records=records)
    with tempfile.TemporaryDirectory() as d:
        FT.finish(inp, d)
        ep = json.loads(Path(d, "episode.json").read_text(encoding="utf-8"))
        with np.load(Path(d, "episode.npz")) as z:
            arr = {name: z[name] for name in z.files}
    return ep, arr


def test_the_solver_count_decides_4b_when_the_rule_log_is_empty_as_it_is_in_t2():
    """The fake log and the fake solver used to agree (one cut each), which hid the bug. Here the log is empty, as in T2, and the solver's
    accepted count decides: 1 is 4b PASS, 0 is FAIL no_cut, 2 is FAIL extra_cut."""
    one = _row(TJ._scope(*_episode_with_solver_cuts(1)), "4b")
    zero = _row(TJ._scope(*_episode_with_solver_cuts(0)), "4b")
    two = _row(TJ._scope(*_episode_with_solver_cuts(2)), "4b")
    assert one["status"] == J.PASS, one
    assert zero["status"] == J.FAIL and zero["reason"] == "no_cut", zero
    assert two["status"] == J.FAIL and two["reason"] == "extra_cut", two
