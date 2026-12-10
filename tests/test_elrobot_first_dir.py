# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The dice's first direction forced by the base file's dice.first_deg (0 or 180), and both cutting directions required of a base that
is not a trial base (elrobot_onearm.require_directions).

The plumbing runs B and C of 12-02 (scenes whose props were removed, so the knife plan's obstacles were the pedestal's box alone) chose
the first direction pi on their own, a plan that did not finish; the rule's tools had confirmed (0, -90) only. CPU only."""

import hashlib, os
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting")]
V9E = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/placement/v9e_robot_base_20261202_142143.json'))
V9E_SHA256 = "62ba25e0128de5c59ec827fbb69441cbfd2ad37546591972d39f02bd3cddf44d"  # pinned: the file is read where it is, never copied


def _eo():
    pytest.importorskip("torch")
    import elrobot_onearm as EO

    return EO


# ------------------------------------------------------------ the base file's key

@pytest.mark.parametrize("value, want", [(0, 0), (180, 180), (0.0, 0), (180.0, 180)])
def test_only_0_or_180_is_read(value, want):
    got = _eo().read_first_deg({"dice": {"first_deg": value, "counts": [3, 3]}})
    assert got == want and type(got) is int


@pytest.mark.parametrize("value", [90, -90, -180, 360, 45, 180.5, "0", "180", None, True, False, [0], {"deg": 0}, float("nan")])
def test_any_other_value_is_refused(value):
    EO = _eo()
    with pytest.raises(EO.BaseError, match="first_deg must be 0 or 180"):
        EO.read_first_deg({"dice": {"first_deg": value}})


def test_without_the_key_the_plan_chooses_and_a_dice_that_is_not_an_object_is_refused():
    EO = _eo()
    for content in ({}, {"dice": {}}, {"dice": {"second_deg": -90}}):
        assert EO.read_first_deg(content) is None
    for dice in (None, 0, [1], "first_deg"):
        with pytest.raises(EO.BaseError, match="dice must be an object"):
            EO.read_first_deg({"dice": dice})


def test_load_base_gives_both_directions(tmp_path):
    EO = _eo()
    doc = {"pos_m": [0.2, 0.0, 0.1], "yaw_rad": 0.3, "q_home0": [0.1] * 7, "lift_m": 0.05, "dice": {"first_deg": 180, "second_deg": 90}}
    path = tmp_path / "base.json"
    path.write_text(json.dumps(doc))
    base = EO.load_base(path)
    assert base["first_deg"] == 180 and base["second_deg"] == 90
    del doc["dice"]
    path.write_text(json.dumps(doc))
    base = EO.load_base(path)
    assert base["first_deg"] is None and base["second_deg"] is None
    doc["dice"] = {"first_deg": 90}
    path.write_text(json.dumps(doc))
    with pytest.raises(EO.BaseError, match="base.json: dice.first_deg must be 0 or 180"):
        EO.load_base(path)


def test_research_1s_final_base_names_everything_and_is_accepted():
    """The final base v9e (path and sha256 pinned): both directions, the draw ranges and the dice's other keys, which are not refused."""
    EO = _eo()
    if not V9E.is_file():
        pytest.skip("research 1's v9e base is not on this machine")
    assert hashlib.sha256(V9E.read_bytes()).hexdigest() == V9E_SHA256, "the pinned file changed: a new base is a new test input"
    import elrobot_draw as DR

    base = EO.load_base(V9E)
    assert base["first_deg"] == 0 and base["second_deg"] == -90 and base["draw"] is not None
    assert {"counts", "food_m", "retime_f", "lift_turn_m_max", "hand_parts"} <= set(base["content"]["dice"])
    EO.require_directions(base)
    nothing = {arg: None for arg in DR.ARGS}
    _, record = DR.bind(base["draw"], base["sha256"], V9E, nothing, {arg: base["draw"][key] for key, arg, _ in DR.FIELDS})
    assert record["source"] == DR.SOURCE_BASE and record["range"] == base["draw"]


# ------------------------------------------------------------ a base that is not a trial base names both

def _base(first, second, sha="0123456789abcdef" * 4, path="/x/final.json"):
    return {"first_deg": first, "second_deg": second, "sha256": sha, "path": path}


@pytest.mark.parametrize("first, second, named", [(None, -90, "dice.first_deg"), (0, None, "dice.second_deg"),
                                                  (None, None, "dice.first_deg, dice.second_deg")])
def test_a_final_base_without_a_direction_is_refused_naming_the_key(first, second, named):
    EO = _eo()
    with pytest.raises(EO.BaseError) as err:
        EO.require_directions(_base(first, second))
    message = str(err.value)
    assert f"has no {named} and" in message and "/x/final.json" in message
    assert "sha256 0123456789ab…" in message and "not a TRIAL base" in message


def test_a_final_base_with_both_passes_and_a_trial_base_with_neither_passes(monkeypatch):
    EO = _eo()
    import elrobot_draw as DR

    EO.require_directions(_base(0, -90))
    EO.require_directions(_base(180, 90))
    with pytest.raises(EO.BaseError):
        EO.require_directions(_base(None, None, sha="a" * 64))
    monkeypatch.setattr(DR, "TRIAL_BASE_SHA256", ("a" * 64,))
    for first, second in ((None, None), (None, -90), (0, None)):
        EO.require_directions(_base(first, second, sha="a" * 64))


# ------------------------------------------------------------ the plan and the place

def _helpers():
    import test_elrobot_second_dir as S

    return S


def test_the_forced_first_sides(tmp_path):
    G = _helpers()._gen()
    y = 0.3
    assert G.first_yaws(y) == (y, y + math.pi)
    assert G.first_yaws(y, 0) == (y,) and G.first_yaws(y, 180) == (y + math.pi,)
    for bad in (90, -90, 45, 360):
        with pytest.raises(ValueError):
            G.first_yaws(y, bad)


def test_the_forced_first_direction_is_the_plans_first_direction_only():
    S = _helpers()
    G = S._gen()
    sim = S._Sim(G)
    flipped = 0
    for seed in range(12):
        W, boxes, base_xy, yaw_a = S._case(seed)
        auto = G.dice_knife_plan(W, sim, (3, 3), boxes, base_xy, yaw_a)
        for forced, side in ((0, 0.0), (180, math.pi)):
            plan = G.dice_knife_plan(W, sim, (3, 3), boxes, base_xy, yaw_a, first_deg=forced)
            assert S._same_yaw(plan[0][0], yaw_a + side), "the first direction is the forced one (0: yaw_a, 180: yaw_a + pi)"
            assert plan[1] == auto[1], "the second direction is chosen as before"
            if S._same_yaw(plan[0][0], auto[0][0]):
                assert plan[0] == auto[0], "forced to the side it chose, the plan is the same"
            else:
                flipped += 1
    assert flipped > 0, "the premise: some forced sides are not the plan's choice"


def test_both_directions_forced_at_once():
    S = _helpers()
    G = S._gen()
    sim = S._Sim(G)
    for seed in range(6):
        W, boxes, base_xy, yaw_a = S._case(seed)
        for first, second in ((0, -90), (0, 90), (180, -90), (180, 90)):
            plan = G.dice_knife_plan(W, sim, (3, 3), boxes, base_xy, yaw_a, second_deg=second, first_deg=first)
            assert S._same_yaw(plan[0][0], yaw_a + (0.0 if first == 0 else math.pi))
            assert S._same_yaw(plan[1][0], yaw_a + math.pi / 2 + (0.0 if second == 90 else math.pi))


def test_the_search_for_the_foods_place_forces_the_first_side_too():
    S = _helpers()
    G = S._gen()
    for forced, side in ((0, 0.0), (180, math.pi)):
        for seed in range(6):
            W, boxes, base_xy, yaw_a = S._case(seed)

            def W_of(delta, W=W):
                out = W.copy()
                out[:2, 3] += delta
                return out

            delta, plan, ok = G.dice_place(W_of, S._Sim(G), (1, 1), boxes, base_xy, yaw_a, np.array([-0.4, -0.4]), np.array([0.5, 0.5]),
                                           step=0.05, first_deg=forced)
            assert S._same_yaw(plan[0][0], yaw_a + side), (forced, seed)


def test_the_search_passes_the_first_side_to_every_plan_it_tries_and_the_fallback(monkeypatch):
    S = _helpers()
    G = S._gen()
    seen = []
    seen_offsets = []
    real = G.dice_knife_plan

    def spy(W, sim, counts, obstacles, base_xy, yaw_a, second_deg=None, first_deg="not passed", second_offset_deg="not passed"):
        seen.append(first_deg)
        seen_offsets.append(second_offset_deg)
        plan = real(W, sim, counts, obstacles, base_xy, yaw_a, second_deg=second_deg, first_deg=first_deg,
                    second_offset_deg=second_offset_deg)
        return [(y, u, min(c, 0.0)) for y, u, c in plan]  # nothing clears: every place on the grid is tried, and the fallback

    monkeypatch.setattr(G, "dice_knife_plan", spy)
    W, boxes, base_xy, yaw_a = S._case(0)
    for forced in (0, 180, None):
        seen.clear()
        seen_offsets.clear()
        G.dice_place(lambda d: W, S._Sim(G), (1, 1), boxes, base_xy, yaw_a, np.array([-1.0, -1.0]), np.array([1.0, 1.0]), step=0.1,
                     first_deg=forced)
        assert len(seen) > 5 and set(seen) == {forced} and set(seen_offsets) == {90.0}
    seen.clear()  # the food on no place of the board: the fallback plan is forced too
    seen_offsets.clear()
    G.dice_place(lambda d: W, S._Sim(G), (1, 1), boxes, base_xy, yaw_a, np.array([9.0, 9.0]), np.array([9.1, 9.1]), first_deg=180)
    assert seen == [180] and seen_offsets == [90.0]


def test_without_the_first_side_the_plan_and_the_place_are_as_before():
    """first_deg None is the plan as the second-direction commit had it: the same numbers, bit for bit."""
    S = _helpers()
    G = S._gen()
    base_plan, base_place = S._base_functions(G)
    sim = S._Sim(G)
    for seed in range(6):
        W, boxes, base_xy, yaw_a = S._case(seed)
        assert G.dice_knife_plan(W, sim, (3, 3), boxes, base_xy, yaw_a) == base_plan(W, sim, (3, 3), boxes, base_xy, yaw_a)


def test_the_plumbing_scene_without_props_chose_pi_and_the_base_files_pair_gives_0_and_minus_90(monkeypatch):
    """The knife plan's inputs of the rule tool (the base v9b3 spot, seed 0), with the pedestal's box as the only obstacle, as in a scene
    whose props were removed (the plumbing runs B and C, whose plan was (pi, +pi/2)): the plan's own choice is (180, +90) there; with the
    base file's first_deg 0 and second_deg -90 it is (0, -90)."""
    S = _helpers()
    G, sim, obstacles, W_of, points, box_clearance = S._tool_inputs()
    monkeypatch.setitem(G.DICE_HAND, "points", points)
    monkeypatch.setitem(G.DICE_HAND, "box_clearance", box_clearance)
    inp = S.REF["inputs"]
    only_the_box = [o for o in obstacles if len(o) > 3]
    assert [o[0] for o in only_the_box] == ["pedestal_onearm"] and len(obstacles) > 1, "the premise: the props are what is taken away"

    def yaws(**kw):
        _, plan, ok = G.dice_place(W_of, sim, inp["counts"], only_the_box, np.array(inp["base_xy"]), inp["yaw_a"],
                                   np.array(inp["board_lo"]), np.array(inp["board_hi"]), **kw)
        assert ok
        return [round(math.degrees(y)) % 360 for y, _, _ in plan]

    assert yaws() == [180, 90], "no key: the plumbing's plan (pi, +pi/2)"
    assert yaws(first_deg=0, second_deg=-90) == [0, 270], "the pair the rule's tool confirmed: (0, -90)"
    assert yaws(first_deg=0) == [0, 90] and yaws(second_deg=-90) == [180, 270]


# ------------------------------------------------------------ the runner

def _runner():
    import test_elrobot_draw as D

    return D


@pytest.mark.parametrize("dice, named", [({"draw": "OLD"}, "dice.first_deg, dice.second_deg"),
                                         ({"draw": "OLD", "second_deg": -90}, "dice.first_deg and"),
                                         ({"draw": "OLD", "first_deg": 0}, "dice.second_deg and")])
def test_the_run_refuses_a_final_base_without_a_direction_before_the_environment(tmp_path, candidate, capsys, dice, named):
    D = _runner()
    from onearm_generator_harness import OLD_DRAW

    with pytest.raises(SystemExit):
        D._run(tmp_path, {**candidate, "dice": {k: (OLD_DRAW if v == "OLD" else v) for k, v in dice.items()}})
    err = capsys.readouterr().err
    assert f"has no {named}" in err and "not a TRIAL base" in err and "base.json" in err


@pytest.mark.parametrize("value", [90, "0", None, True])
def test_the_run_refuses_a_bad_first_direction(tmp_path, candidate, capsys, value):
    D = _runner()
    from onearm_generator_harness import OLD_DRAW

    with pytest.raises(SystemExit):
        D._run(tmp_path, {**candidate, "dice": {"draw": OLD_DRAW, "first_deg": value, "second_deg": -90}})
    assert "dice.first_deg must be 0 or 180" in capsys.readouterr().err


def test_a_trial_base_without_the_directions_runs(tmp_path, candidate, monkeypatch):
    D = _runner()
    run = D._run(tmp_path, candidate, "--shift", "0.01", "--yaw-deg", "15", trial=True, monkeypatch=monkeypatch)
    assert run["args"].shift == 0.01


@pytest.mark.parametrize("first, second", [(0, -90), (180, -90), (0, 90), (180, 90)])
def test_the_run_reaches_the_environment_with_a_base_that_names_both(tmp_path, candidate, first, second):
    from onearm_generator_harness import OLD_DRAW

    D = _runner()
    run = D._run(tmp_path, {**candidate, "dice": {"draw": OLD_DRAW, "first_deg": first, "second_deg": second}}, mode="dice")
    assert run["configs"] is not None


def test_the_episode_records_the_first_direction_the_base_names(tmp_path, monkeypatch):
    """Every plan the search made, and the episode's, gets the base's first side; the episode's first direction is the knife's own yaw
    (0), the second the base's (-90); setup.json and the plan say so."""
    import elrobot_zcap_control as Z
    import onearm_generator_harness as H

    D = _runner()
    S = _helpers()
    doc = json.loads(Z.drawn_base_json().read_text())
    assert doc["dice"]["first_deg"] == 0 and doc["dice"]["second_deg"] == -90
    given, real_load = [], H.load_generator

    def load(path, name):
        module = real_load(path, name)
        real_plan = module.dice_knife_plan

        def plan(W, sim, counts, obstacles, base_xy, yaw_a, **k):
            given.append((yaw_a, k.get("first_deg", "not passed")))
            return real_plan(W, sim, counts, obstacles, base_xy, yaw_a, **k)

        module.dice_knife_plan = plan
        return module

    monkeypatch.setattr(H, "load_generator", load)
    cap = D._stub_episode(tmp_path, D._write(tmp_path / "base.json", doc))
    plan = cap["episode"]["outcome"]["dice_plan"]
    assert given and {first for _, first in given} == {0}
    assert len({round(yaw_a, 9) for yaw_a, _ in given}) == 1, "the premise: one knife yaw in the run"
    assert plan["directions"][0]["yaw_deg"] == pytest.approx(S._wrapped_deg(math.degrees(given[0][0])), abs=0.06)  # recorded to 0.1 deg
    assert cap["setup"]["dice_first"] == {"deg": 0, "source": "base json dice.first_deg"}
    assert plan["first_candidates"] == 1 and plan["second_candidates"] == 1


def test_the_episode_of_a_trial_base_records_that_the_plan_chose(tmp_path, monkeypatch):
    import elrobot_draw
    import elrobot_zcap_control as Z

    D = _runner()
    doc = json.loads(Z.drawn_base_json().read_text())
    del doc["dice"]["first_deg"], doc["dice"]["second_deg"]
    base = D._write(tmp_path / "base.json", doc)
    monkeypatch.setattr(elrobot_draw, "TRIAL_BASE_SHA256", (D._sha(base),))
    cap = D._stub_episode(tmp_path, base, "--shift", "0.02", "--yaw-deg", "20")
    plan = cap["episode"]["outcome"]["dice_plan"]
    assert cap["setup"]["dice_first"] == {"deg": None, "source": "auto"}
    assert plan["first_candidates"] == 2 and plan["second_candidates"] == 2


from test_elrobot_draw import candidate  # noqa: E402, F401 - the candidate base content the runner's tests start from
