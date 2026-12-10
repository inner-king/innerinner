# SPDX-License-Identifier: Apache-2.0
"""The draft's solver settings, from the draft's own code, through the finish's record into the judge's item 1.

Why: attempt 1 read "wrong knife" on item 1: the draft wrote solver.knife as the request's knife block without knife_in_link and usd_sha256,
and the judge expects the full block (t2_knife_geometry.as_record). The pair test could not see it: its solver block was a stand-in, and its
expected knife was copied from the episode itself (test_elrobot_t2_v1_judge._expected_of), so item 1 compared the record with itself.

This test takes each solver setting (solver_knife, solver_config, solver_coupling, solver_plate, solver_plate_source, solver_material) from the
draft's run_setup expression: the expression is sliced out of main() by AST, its statements are executed (not copied), and the solver and the
coupling are real CPU objects built by the draft's build call. The record comes from the draft's finish, and the judge's own expected_constants
gives the expected side.

The draft is taken from the environment, so the same test runs on another tree: T2_DRAFT (the episode_t2.py path; default: this repo's draft) and
T2_DRAFT_SHA256 (optional: when given, the file's SHA256 must match). The control is the 1548ce0 draft: item 1 must read FAIL "wrong knife" there.
The mutants below are checked on this draft: the old form (sr["knife"]), a knife without knife_in_link, a knife without usd_sha256, and a wrong
hash (refused).
"""

import ast
import copy
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))

DRAFT_PATH = Path(os.environ.get("T2_DRAFT", str(TWOARM / "episode_t2.py")))
DRAFT_SHA = os.environ.get("T2_DRAFT_SHA256")

import t2_asset_guard as AG  # noqa: E402
import t2_finish as FT  # noqa: E402
import t2_mpm_tofu as MT  # noqa: E402
import t2_run_readings as TR  # noqa: E402
import t2_v1_judge as J  # noqa: E402
import test_elrobot_t2_finish as T  # noqa: E402
import test_elrobot_t2_mpm_tofu as MTT  # noqa: E402  (the kitchen plan and the fake coupler of the solver build)
import test_elrobot_t2_reachability as RE  # noqa: E402  (the cart, mount, kinematic robot, good readings and the GoodSolver)
import test_elrobot_t2_run_assemble as RA  # noqa: E402  (the reference of a speed)

ITEM1_KEYS = ("solver_knife", "solver_config", "solver_coupling", "solver_plate", "solver_plate_source", "solver_material")
EXTERNAL = {"solver", "coupling", "ASSET_GUARD"}  # the names the test provides (the solver and the coupling built below, the guard's record)
SPEED = 0.03


def _draft_bytes():
    data = DRAFT_PATH.read_bytes()
    if DRAFT_SHA is not None:
        assert hashlib.sha256(data).hexdigest() == DRAFT_SHA, f"{DRAFT_PATH} is not the draft named by T2_DRAFT_SHA256"
    return data


def _draft_tree():
    return ast.parse(_draft_bytes().decode("utf-8"))


def _main(tree):
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")


def _run_setup_index(main):
    """The statement that gives run_setup its dict literal with the solver keys, and that dict (key -> value node)."""
    for i, stmt in enumerate(main.body):
        if (isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "run_setup" for t in stmt.targets)
                and isinstance(stmt.value, ast.Dict)):
            keys = {k.value: v for k, v in zip(stmt.value.keys, stmt.value.values) if isinstance(k, ast.Constant)}
            if "solver_knife" in keys:
                return i, keys
    raise AssertionError("the draft has no run_setup dict literal with a solver_knife key")


def _bound_names(stmt):
    names = set()
    if isinstance(stmt, ast.Assign):
        for t in stmt.targets:
            names |= {n.id for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    elif isinstance(stmt, ast.Import):
        names |= {a.asname or a.name.split(".")[0] for a in stmt.names}
    elif isinstance(stmt, ast.ImportFrom):
        names |= {a.asname or a.name for a in stmt.names}
    return names


def _loads(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def evaluate_setting(tree, key, namespace):
    """The value of run_setup[key] in the draft, from the draft's own statements: the expression is sliced out of main() with the statements
    that bind the names it reads (before run_setup, last first), and run as written. The solver, the coupling and the guard are the test's."""
    main = _main(tree)
    i, keys = _run_setup_index(main)
    value = keys[key]
    needed = _loads(value) - EXTERNAL
    kept = []
    for stmt in reversed(main.body[:i]):
        bound = _bound_names(stmt)
        if bound and bound & needed and isinstance(stmt, (ast.Assign, ast.Import, ast.ImportFrom)):
            kept.append(stmt)
            needed = (needed - bound) | (_loads(stmt) - EXTERNAL)
    body = list(reversed(kept)) + [ast.Assign(targets=[ast.Name(id="__value__", ctx=ast.Store())], value=value)]
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(module, f"<draft run_setup[{key!r}]>", "exec"), namespace)
    return namespace["__value__"]


def _namespace(sim, coupling, knife_sha):
    return {"solver": sim, "coupling": coupling, "ASSET_GUARD": {"robot_pins": {"knife_usd": {"sha256": knife_sha}}},
            "t2_mpm_tofu": MT, "t2_asset_guard": AG, "np": np, "json": json}


def _settings(tree, sim, coupling, knife_sha):
    ns = _namespace(sim, coupling, knife_sha)
    return {key: evaluate_setting(tree, key, ns) for key in ITEM1_KEYS}


def _good_episode(settings):
    """The draft's finish on the good readings, with the draft's run_setup values in settings: (episode.json dict, arrays)."""
    keys, literals = RE.draft_run_setup(DRAFT_PATH)
    setup = RE._draft_setup(T.setup_fields(), keys, literals)
    setup["v_cut_m_s"] = SPEED
    setup.update(settings)
    rig, mount = RE._rig(), RE._draft_mount()
    knife = TR.rig_pose_to_kitchen(TR.gripper_mats_fk([RE.Q16], RE._kinematic_robot())[0] @ mount, rig)
    records = [{"t": (i + 1) / 120.0, "physics_step": i + 1, "pos": knife[:3, 3].tolist(),
                "quat": Rot.from_matrix(knife[:3, :3]).as_quat().tolist()} for i in range(RA.EXPECTED_STEPS)]
    loop = T.run_loop(step_readings=RE.good_readings)
    for step in loop.steps:
        step.q16 = RE.Q16.copy()
    inp = T.inputs(loop, setup=setup, solver=RE.GoodSolver(), cut_plan=T.real_cut_plan(), robot=RE._kinematic_robot(), mount=mount,
                   coupler_records=records, rig_kitchen=rig)
    with tempfile.TemporaryDirectory() as d:
        FT.finish(inp, d)
        ep = json.loads(Path(d, "episode.json").read_text(encoding="utf-8"))
        with np.load(Path(d, "episode.npz")) as z:
            arr = {name: z[name] for name in z.files}
    return ep, arr


def item1(settings):
    """The judge's item 1 row for the draft's episode: episode_verdict with the judge's own expected constants (the plate of a press-off run)."""
    ep, arr = _good_episode(settings)
    refs = {}
    ref = RA.references(arr, SPEED)
    ref[J.speed_key(SPEED)]["plane_y_arg_m"] = ep["cut_plane_solver_y_m"]  # the reference is made on the episode's own cut plane
    refs.update(ref)
    expected = J.expected_constants(None)  # the judge's constants: the T2 knife's record, the SimConfig, the coupling and the press-off plate
    out = J.episode_verdict(ep, arr, refs, expected, RA.EXPECTED_STEPS)
    row = next(r for r in out["items"] if r["item"] == "1")
    return row, ep


@pytest.fixture(scope="module")
def built():
    plan = MTT._kitchen_plan()
    sim, coupling, _coupler, _S = MT.build_run_solver(plan, "/World/knife", "cpu", plan["board_top_kitchen_m"], coupler_factory=MTT._FakeCoupler)
    return sim, coupling


@pytest.fixture(scope="module")
def knife_sha():
    try:
        pins = AG.check_robot_pins()  # the files on disk, each checked against its pin (a different file raises)
    except AG.RobotPinError as err:
        pytest.skip(f"the ElRobot files are not as pinned on this machine: {err}")
    return pins["knife_usd"]["sha256"]


def test_the_draft_solver_settings_give_item_1_pass_through_its_own_record_and_the_judge(built, knife_sha):
    sim, coupling = built
    settings = _settings(_draft_tree(), sim, coupling, knife_sha)
    row, ep = item1(settings)
    assert row["status"] == "PASS", row  # the verdict first: on a draft that writes the wrong knife, this is the row that says so
    assert ep["solver"]["knife"] == settings["solver_knife"]
    assert settings["solver_knife"]["knife_in_link"] and settings["solver_knife"]["usd_sha256"] == knife_sha


def _with_solver_knife(tree, value_source):
    """The draft's tree with run_setup["solver_knife"] given another expression: the mutant's expression, parsed in place of the draft's."""
    mutated = copy.deepcopy(tree)
    main = _main(mutated)
    i, _keys = _run_setup_index(main)
    setup = main.body[i].value
    for n, k in enumerate(setup.keys):
        if isinstance(k, ast.Constant) and k.value == "solver_knife":
            setup.values[n] = ast.parse(value_source, mode="eval").body
            return mutated
    raise AssertionError("no solver_knife key to mutate")


def test_the_old_form_sr_knife_is_refused_by_item_1_as_the_wrong_knife_control(built, knife_sha):
    sim, coupling = built
    tree = _with_solver_knife(_draft_tree(), 'sr["knife"]')
    settings = _settings(tree, sim, coupling, knife_sha)
    assert "knife_in_link" not in settings["solver_knife"] and "usd_sha256" not in settings["solver_knife"]
    row, _ep = item1(settings)
    assert row["status"] == "FAIL" and "wrong knife" in row["reason"], row


def test_a_knife_without_knife_in_link_is_refused_by_item_1(built, knife_sha, monkeypatch):
    sim, coupling = built
    real = MT.run_knife_record

    def without_knife_in_link(sim_, coupling_, usd_sha256):
        knife = real(sim_, coupling_, usd_sha256)
        del knife["knife_in_link"]
        return knife

    monkeypatch.setattr(MT, "run_knife_record", without_knife_in_link)
    row, _ep = item1(_settings(_draft_tree(), sim, coupling, knife_sha))
    assert row["status"] == "FAIL" and "wrong knife" in row["reason"], row


def test_a_knife_without_usd_sha256_is_refused_by_item_1(built, knife_sha, monkeypatch):
    sim, coupling = built
    real = MT.run_knife_record

    def without_usd_sha256(sim_, coupling_, usd_sha256):
        knife = real(sim_, coupling_, usd_sha256)
        del knife["usd_sha256"]
        return knife

    monkeypatch.setattr(MT, "run_knife_record", without_usd_sha256)
    row, _ep = item1(_settings(_draft_tree(), sim, coupling, knife_sha))
    assert row["status"] == "FAIL" and "wrong knife" in row["reason"], row


def test_a_wrong_knife_hash_is_refused_before_the_record_is_written(built):
    sim, coupling = built
    with pytest.raises(ValueError, match="not the pinned"):
        MT.run_knife_record(sim, coupling, "0" * 64)
