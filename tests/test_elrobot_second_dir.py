# SPDX-License-Identifier: Apache-2.0
"""The dice's second direction forced by the base file's dice.second_deg (-90 or +90), in the knife plan and in the search for the
food's place, against the placement rule tool's forced plans (tests/data/second_dir_reference_v9b3.json) on the CPU stub."""

import ast
import hashlib
import json
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting")]
BASE_COMMIT = "63fb36d"  # the planner before the forced direction
REF = json.loads((REPO / "tests" / "data" / "second_dir_reference_v9b3.json").read_text())
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scrubbed_literals as SL  # noqa: E402
V9B3 = Path(SL.data_path(REF["base_json"]["path"]))
RULE_V9B = V9B3.parent / "RULE_v9b_ko.md"
YAW_FILE = V9B3.parent / "v9b3_tofu_nominal_yaw_20261130_220854_r1.json"  # the tofu turned +25 deg, as smoke3 ran v9b3
YAW_RULE = V9B3.parent / "RULE_v9b_addendum3_ko.md"


def _gen():
    pytest.importorskip("torch")  # the generator's solver module: the simfoundry environment
    import tofu_policy_episodes as G

    return G


# ---- the base file's key ----

@pytest.mark.parametrize("value, want", [(-90, -90), (90, 90), (-90.0, -90), (90.0, 90)])
def test_only_minus_or_plus_90_is_read(value, want):
    pytest.importorskip("torch")
    import elrobot_onearm as EO

    got = EO.read_second_deg({"dice": {"second_deg": value, "counts": [3, 3]}})
    assert got == want and type(got) is int


@pytest.mark.parametrize("value", [0, 180, "-90", "90", 45, -90.5, None, True, False, [-90], {"deg": -90}, float("nan"), 270])
def test_any_other_value_is_refused(value):
    pytest.importorskip("torch")
    import elrobot_onearm as EO

    with pytest.raises(EO.BaseError, match="second_deg must be -90 or 90"):
        EO.read_second_deg({"dice": {"second_deg": value}})


def test_without_the_key_the_plan_chooses_and_a_dice_that_is_not_an_object_is_refused():
    pytest.importorskip("torch")
    import elrobot_onearm as EO

    for content in ({}, {"dice": {}}, {"dice": {"counts": [3, 3]}}):
        assert EO.read_second_deg(content) is None
    for dice in (None, -90, [1], "second_deg"):
        with pytest.raises(EO.BaseError, match="dice must be an object"):
            EO.read_second_deg({"dice": dice})


def test_load_base_reads_the_key(tmp_path):
    pytest.importorskip("torch")
    import elrobot_onearm as EO

    if not V9B3.is_file():
        pytest.skip("research 1's v9b3 base is not on this machine")
    assert EO.load_base(V9B3)["second_deg"] is None  # v9b3's dice block has counts and the food, no second_deg
    doc = json.loads(V9B3.read_text())
    doc["dice"]["second_deg"] = 90
    path = tmp_path / "base.json"
    path.write_text(json.dumps(doc))
    assert EO.load_base(path)["second_deg"] == 90
    doc["dice"]["second_deg"] = 45
    path.write_text(json.dumps(doc))
    with pytest.raises(EO.BaseError, match="second_deg"):
        EO.load_base(path)


# ---- the plan ----

def test_the_forced_sides_are_the_tools(tmp_path):
    G = _gen()
    y = 0.3
    assert G.direction_yaws(y) == (y, y + math.pi)
    assert G.direction_yaws(y, 90) == (y,) and G.direction_yaws(y, -90) == (y + math.pi,)
    for bad in (0, 180, 45):
        with pytest.raises(ValueError):
            G.direction_yaws(y, bad)


class _Sim:
    def __init__(self, G):
        self.knife_geometry = G.CHEF_KNIFE
        self.block_min = np.array([0.04, 0.04, 0.016])
        self.block_max = np.array([0.136, 0.132, 0.039])
        self.board_z = 0.016


def _case(seed):
    """A food pose, a robot base and boxes near it, drawn."""
    rng = np.random.default_rng(seed)
    yaw = rng.uniform(-math.pi, math.pi)
    W = np.eye(4)
    W[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    W[:3, 3] = [rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), 0.0]
    boxes = []
    for k in range(3):
        c = np.array([rng.uniform(-0.3, 0.4), rng.uniform(-0.3, 0.4), 0.03])
        h = rng.uniform(0.02, 0.05, 3)
        boxes.append((f"box{k}", c - h, c + h))
    return W, boxes, rng.uniform(-0.6, -0.3, 2), rng.uniform(-math.pi, math.pi)


def _base_functions(G):
    """dice_knife_plan and dice_place as the base commit has them, in the current module's namespace."""
    src = subprocess.run(["git", "show", f"{BASE_COMMIT}:scripts/cutting/tofu_policy_episodes.py"], cwd=REPO, capture_output=True,
                         text=True)
    if src.returncode:
        pytest.skip(f"commit {BASE_COMMIT} is not in this tree")
    tree = ast.parse(src.stdout)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("dice_knife_plan", "dice_place")]
    space = dict(vars(G))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<base>", "exec"), space)  # noqa: S102 - the base's own source
    return space["dice_knife_plan"], space["dice_place"]


def test_without_a_forced_side_the_plan_and_the_place_are_the_base_commits():
    G = _gen()
    base_plan, base_place = _base_functions(G)
    sim = _Sim(G)
    moved = 0
    for seed in range(12):
        W, boxes, base_xy, yaw_a = _case(seed)
        assert G.dice_knife_plan(W, sim, (3, 3), boxes, base_xy, yaw_a) == base_plan(W, sim, (3, 3), boxes, base_xy, yaw_a)

        def W_of(delta, W=W):
            out = W.copy()
            out[:2, 3] += delta
            return out

        got = G.dice_place(W_of, sim, (1, 1), boxes, base_xy, yaw_a, np.array([-0.4, -0.4]), np.array([0.5, 0.5]), step=0.05)
        want = base_place(W_of, sim, (1, 1), boxes, base_xy, yaw_a, np.array([-0.4, -0.4]), np.array([0.5, 0.5]), step=0.05)
        assert np.array_equal(got[0], want[0]) and got[1] == want[1] and got[2] == want[2]
        moved += bool(np.any(got[0]))
    assert moved > 0, "the premise: some places are searched for"


def _same_yaw(a, b):
    return abs(math.atan2(math.sin(a - b), math.cos(a - b))) < 1e-12


def test_a_forced_side_is_the_second_directions_only():
    G = _gen()
    sim = _Sim(G)
    flipped = 0
    for seed in range(12):
        W, boxes, base_xy, yaw_a = _case(seed)
        auto = G.dice_knife_plan(W, sim, (3, 3), boxes, base_xy, yaw_a)
        for forced, side in ((90, 0.0), (-90, math.pi)):
            plan = G.dice_knife_plan(W, sim, (3, 3), boxes, base_xy, yaw_a, second_deg=forced)
            assert plan[0] == auto[0], "the first direction is chosen as before"
            assert _same_yaw(plan[1][0], yaw_a + math.pi / 2 + side)
            if _same_yaw(plan[1][0], auto[1][0]):
                assert plan[1] == auto[1], "forced to the side it chose, the plan is the same"
            else:
                flipped += 1
    assert flipped > 0, "the premise: some forced sides are not the plan's choice"


def test_the_search_for_the_foods_place_forces_every_plan_it_tries(monkeypatch):
    G = _gen()
    seen = []
    seen_offsets = []
    real = G.dice_knife_plan

    def spy(W, sim, counts, obstacles, base_xy, yaw_a, second_deg="not passed", first_deg=None, second_offset_deg="not passed"):
        seen.append(second_deg)
        seen_offsets.append(second_offset_deg)
        plan = real(W, sim, counts, obstacles, base_xy, yaw_a, second_deg=second_deg, first_deg=first_deg,
                    second_offset_deg=second_offset_deg)
        return [(y, u, min(c, 0.0)) for y, u, c in plan]  # nothing clears: every place on the grid is tried, and the fallback

    monkeypatch.setattr(G, "dice_knife_plan", spy)
    W, boxes, base_xy, yaw_a = _case(0)
    for forced in (90, -90, None):
        seen.clear()
        seen_offsets.clear()
        G.dice_place(lambda d: W, _Sim(G), (1, 1), boxes, base_xy, yaw_a, np.array([-1.0, -1.0]), np.array([1.0, 1.0]), step=0.1,
                     second_deg=forced)
        assert len(seen) > 5 and set(seen) == {forced} and set(seen_offsets) == {90.0}
    seen.clear()  # the food on no place of the board: the fallback plan is forced too
    seen_offsets.clear()
    G.dice_place(lambda d: W, _Sim(G), (1, 1), boxes, base_xy, yaw_a, np.array([9.0, 9.0]), np.array([9.1, 9.1]), second_deg=90)
    assert seen == [90] and seen_offsets == [90.0]


# ---- against the rule tool, on its own inputs ----

def _tool_inputs():
    """The inputs the tool gave dice_place, and the ElRobot's hand and box clearance as the generator sets them."""
    G = _gen()
    import dice_box_obstacle as DB
    import elrobot_hand as EH
    import elrobot_onearm as EO

    inp = REF["inputs"]
    sim = _Sim(G)
    sim.knife_geometry = EO.T2_KNIFE
    assert inp["knife"] == type(EO.T2_KNIFE).__name__
    sim.block_min, sim.block_max, sim.board_z = np.array(inp["block_min"]), np.array(inp["block_max"]), inp["board_z"]
    obstacles = [(o[0], np.array(o[1]), np.array(o[2])) + (({k: np.array(v) for k, v in o[3].items()},) if len(o) > 3 else ())
                 for o in inp["obstacles"]]
    centre, W0 = np.array(inp["centre_w"]), np.array(inp["W0"])

    def W_of(delta):
        return G.planar(centre, np.asarray(inp["shift_m"]) + delta, math.radians(inp["yaw_deg"])) @ W0

    assert np.array_equal(W_of(np.zeros(2)), np.array(inp["W_at_zero"])), "the food's map is the tool's"
    assert np.array_equal(W_of(np.array(inp["W_probe_at"])), np.array(inp["W_probe"]))
    points = EH.load_points()[0]
    return G, sim, obstacles, W_of, points, DB.make_dice_clearance(points)


@pytest.mark.parametrize("name, forced", [("-90", -90), ("+90", 90), ("auto", None)])
def test_the_plan_and_the_place_equal_the_rule_tools(monkeypatch, name, forced):
    """The tool's own inputs through the repository's dice_place: the place and the plan are the tool's, every number bit for bit."""
    G, sim, obstacles, W_of, points, box_clearance = _tool_inputs()
    inp = REF["inputs"]
    monkeypatch.setitem(G.DICE_HAND, "points", points)
    monkeypatch.setitem(G.DICE_HAND, "box_clearance", box_clearance)
    delta, plan, ok = G.dice_place(W_of, sim, inp["counts"], obstacles, np.array(inp["base_xy"]), inp["yaw_a"],
                                   np.array(inp["board_lo"]), np.array(inp["board_hi"]), second_deg=forced)
    want = REF["plans"][name]
    assert [float(v) for v in delta] == want["delta"] and bool(ok) is want["plan_clear"]
    assert [[float(y), float(u), float(c)] for y, u, c in plan] == want["plan"]
    assert any(len(o) > 3 for o in obstacles), "the premise: the pedestal's box is among the obstacles"


def test_the_reference_tells_the_forced_sides_apart():
    """+90 differs from the plan's own choice in both the sides and the food's place; -90 is the choice."""
    p = REF["plans"]
    assert p["-90"] == p["auto"] and p["+90"]["directions"][1]["yaw_deg"] == 90.0 and p["-90"]["directions"][1]["yaw_deg"] == -90.0
    assert p["+90"]["food_shift_mm"] != p["auto"]["food_shift_mm"]
    assert REF["same_input"] is True


# ---- the generator ----

def _base_with(tmp_path, second):
    """v9b3 with dice.second_deg (as it is without one), and its yaw file: the yaw file names its base by md5, so a base with the
    key added needs the yaw file written for it (the same numbers, the new md5)."""
    from onearm_generator_harness import OLD_DRAW

    doc = json.loads(V9B3.read_text())
    doc["dice"]["draw"] = OLD_DRAW  # a copy of v9b3 is not v9b3's bytes, so not a trial base: it carries its draw ranges
    doc["dice"]["first_deg"] = 0  # and its first direction (the key under test is the second's)
    if second is not None:
        doc["dice"]["second_deg"] = second
    path = tmp_path / f"base_{second}.json"
    path.write_text(json.dumps(doc))
    yaw = json.loads(YAW_FILE.read_text())
    assert yaw["robot_base_md5"] == hashlib.md5(V9B3.read_bytes()).hexdigest(), "the yaw file is v9b3's"
    yaw["robot_base_md5"] = hashlib.md5(path.read_bytes()).hexdigest()
    yaw_path = tmp_path / f"yaw_{second}.json"
    yaw_path.write_text(json.dumps(yaw))
    return path, yaw_path


def _needs_v9b3():
    pytest.importorskip("torch")
    import elrobot_zcap_control as Z
    import test_elrobot_dice_stub_episode as STUB

    if not (all(f.is_file() for f in (V9B3, RULE_V9B, YAW_FILE, YAW_RULE, STUB.CAM)) and Z.SCENE.is_dir()):
        pytest.skip("the v9b3 base, its rule and yaw files, the boardfit scene or the camera are not here")
    return Z, STUB


def _argv(Z, STUB, out, base_and_yaw):
    base, yaw = base_and_yaw
    return Z.argv(out, seeds=(0, 1), base_json=base, rule=RULE_V9B) + ["--top-camera", str(STUB.CAM), "--cameras", "top,wrist",
                                                                       "--tofu-yaw-file", str(yaw), "--tofu-yaw-rule", str(YAW_RULE)]


def _wrapped_deg(a):
    return round((a + 180.0) % 360.0 - 180.0, 1)


@pytest.mark.parametrize("second", [90, -90, None], ids=["+90", "-90", "auto"])
def test_the_base_files_key_reaches_the_plan_and_is_recorded(tmp_path, monkeypatch, second):
    """The generator on the stub with base v9b3: every knife plan gets the base's value, the episode's second side is the forced
    one, and setup.json and the episode say so. (The stub's obstacles are not the scene's, so the tool's numbers are compared on
    the tool's inputs above.) The dice stops at its second unit, after the plan, so the run is short."""
    Z, STUB = _needs_v9b3()
    import elrobot_self_eye as SEC
    import onearm_generator_harness as H
    import onearm_stub_env as OS

    calls, given = [], []
    real_check, real_under, real_load = SEC.UnitGate.check, SEC.under_bar, H.load_generator

    def check(gate, unit, *a, **k):
        calls.append(unit)
        SEC.under_bar = (lambda m: ("(i)", "knife_self", {**m["knife_self"], "mm": 1.0, "label": unit}, "forced")) \
            if len(calls) == 4 else (lambda m: None)  # 1: home0, 2: the episode's home, 3: the first dice unit, 4: refused
        try:
            real_check(gate, unit, *a, **k)
        finally:
            SEC.under_bar = real_under

    def load(path, name):
        module = real_load(path, name)
        real_plan = module.dice_knife_plan

        def plan(*a, **k):
            given.append(k.get("second_deg", "not passed"))
            return real_plan(*a, **k)

        module.dice_knife_plan = plan
        return module

    STUB.tracker_calls.__wrapped__(monkeypatch)
    monkeypatch.setattr(SEC.UnitGate, "check", check)
    monkeypatch.setattr(H, "load_generator", load)
    base_and_yaw = _base_with(tmp_path, second)
    if second is None:  # no second direction named: only a trial base runs, and the plan chooses
        import elrobot_draw

        monkeypatch.setattr(elrobot_draw, "TRIAL_BASE_SHA256", (hashlib.sha256(base_and_yaw[0].read_bytes()).hexdigest(),))
    cap = OS.run_to_episode(_argv(Z, STUB, tmp_path / "out", base_and_yaw), name=f"gen_second_{second}")
    plan = cap["episode"]["outcome"]["dice_plan"]
    assert given and set(given) == {second}, "every plan the search made, and the episode's"
    if second is not None:
        assert plan["directions"][1]["yaw_deg"] == _wrapped_deg(plan["directions"][0]["yaw_deg"] + second)
    assert plan["second_candidates"] == (2 if second is None else 1)
    assert cap["setup"]["dice_second"] == {"deg": second, "source": "auto" if second is None else "base json dice.second_deg"}


def test_a_bad_value_is_refused_before_the_environment(tmp_path, capsys):
    Z, STUB = _needs_v9b3()
    from onearm_generator_harness import Stop, run_to_environment
    from onearm_stub_env import GEN

    built = []

    def environment(configs):
        built.append(configs)
        raise Stop()

    with pytest.raises(SystemExit) as err:
        run_to_environment(GEN, _argv(Z, STUB, tmp_path / "out", _base_with(tmp_path, 45)), name="gen_second_bad", environment=environment)
    assert err.value.code == 2 and built == [] and "dice.second_deg must be -90 or 90" in capsys.readouterr().err
