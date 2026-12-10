# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The ElRobot dice's plan budget (elrobot_timing.PLAN_BUDGET_S, --plan-budget-s): an episode whose planning time (plan_s: the place
search, every unit's retiming, the self and eye checks) passes the budget is refused, and the run goes on to the next seed.

The loops that look at the clock are tested on their own (retime_segment, its pose loop, retime_turn, dice_place); the whole run on the
stub environment (onearm_stub_env, CPU) with a solve that takes real time, switched on once the first episode begins, so that the setup's move
to home0 does not use the budget up. No simulator, no GPU.

Nothing here reads the wall clock. Every test runs on a virtual one (``virtual_clock``): time.perf_counter and the clock EpisodeTiming
binds as its default are one counter that only the tests' own stand-ins advance (``_pause`` is a solve, a place or a check that "takes"
that long). A test that raced the real clock failed on 2026-12-02 when it shared CPUs with a mutation run."""

import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting")]

import elrobot_retime as R  # noqa: E402
import elrobot_self_eye as SEC  # noqa: E402
import elrobot_timing as TM  # noqa: E402


CLOCK = {"t": None}  # the virtual clock's reading [s]; None outside a test


@pytest.fixture(autouse=True)
def virtual_clock(monkeypatch):
    CLOCK["t"] = 1000.0
    monkeypatch.setattr(time, "perf_counter", lambda: CLOCK["t"])
    # EpisodeTiming(clock=time.perf_counter) bound the real function when the module was imported: bind the virtual one instead
    monkeypatch.setattr(TM.EpisodeTiming.__init__, "__defaults__", (lambda: CLOCK["t"],))
    yield CLOCK
    CLOCK["t"] = None


def _pause(seconds):
    """Something that takes ``seconds`` of planning time: it moves the virtual clock, and nothing waits."""
    CLOCK["t"] += seconds


# ------------------------------------------------------------ the loops

DT = 1.0 / 120.0
V = np.full(7, 4.71)


def _poses(n=60, step=0.004):
    out = []
    for i in range(n):
        P = np.eye(4)
        P[:3, 3] = [step * i, 0.0, 0.0]
        out.append(P)
    return np.asarray(out)


def _solve(counter=None, delay=0.0, jump=1.0):
    """A stand-in for the arm's IK: the joints follow the pose's position (one rad per ``jump`` m x 100)."""
    def solve(prev, pose):
        if counter is not None:
            counter.append(1)
        if delay:
            _pause(delay)
        return np.array([100.0 * jump * pose[0, 3], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    return solve


def _same(a, b):
    assert (a.ok, a.reason, a.passes, a.added_s) == (b.ok, b.reason, b.passes, b.added_s)
    assert np.array_equal(a.poses, b.poses) and np.array_equal(a.q, b.q) and np.array_equal(a.index, b.index)


def test_without_a_deadline_the_retiming_is_what_it_was():
    poses = _poses(30, 0.0008)  # a joint 2.4 times too fast: one pass cuts each transition in three
    base = R.retime_segment(poses, np.zeros(7), _solve(), DT, V)
    assert base.passes > 0, "the premise: the path is retimed"
    _same(R.retime_segment(poses, np.zeros(7), _solve(), DT, V, deadline=None), base)
    _same(R.retime_segment(poses, np.zeros(7), _solve(), DT, V, deadline=time.perf_counter() + 3600.0), base)


def test_a_deadline_already_past_stops_retime_segment_before_it_solves_anything():
    calls = []
    with pytest.raises(TM.PlanBudgetExceeded) as err:
        R.retime_segment(_poses(), np.zeros(7), _solve(calls), DT, V, deadline=time.perf_counter() - 1.0)
    assert err.value.where == "retime_segment" and calls == []


def test_a_slow_solve_stops_the_pose_loop_part_way():
    calls = []
    poses = _poses(400)
    with pytest.raises(TM.PlanBudgetExceeded) as err:
        R.retime_segment(poses, np.zeros(7), _solve(calls, delay=0.01), DT, V, deadline=time.perf_counter() + 0.12)
    assert err.value.where == "retime_segment"
    assert 3 < len(calls) < 40, f"{len(calls)} poses solved of {len(poses)}: the first pass is cut, not run to its end"


def test_time_that_passes_between_two_passes_stops_the_next_pass_before_it_solves(monkeypatch):
    """No solve is slow: the time goes between the passes (the cutting of the transitions into pieces). The loop's own check, before the
    second pass, is the one that raises, so that pass solves no pose."""
    calls, clock = [], {"t": 100.0}
    monkeypatch.setattr(time, "perf_counter", lambda: clock["t"])
    real_subdivide = R._subdivide

    def subdivide(*a, **k):
        clock["t"] += 10.0
        return real_subdivide(*a, **k)

    monkeypatch.setattr(R, "_subdivide", subdivide)

    def solve(prev, pose):
        calls.append(1)
        return np.array([100.0 * pose[0, 3], 0, 0, 0, 0, 0, 0])

    poses = _poses(30, 0.0008)
    with pytest.raises(TM.PlanBudgetExceeded) as err:
        R.retime_segment(poses, np.zeros(7), solve, DT, V, deadline=105.0)
    assert err.value.where == "retime_segment" and len(calls) == 2 * 30, "q0_speed and the first pass solved; the second did not"


def test_retime_turn_checks_the_clock_before_each_candidate(monkeypatch):
    """The first candidate fails (its jump needs more time than the cap) and the time passes the deadline after its last pose, in the
    cutting into pieces: the second candidate is never tried. The check of retime_turn's own loop is the one that raises."""
    clock = {"t": 100.0}
    monkeypatch.setattr(time, "perf_counter", lambda: clock["t"])
    real_pieces, tried = R._pieces, []

    def pieces(*a, **k):
        clock["t"] += 1.0  # after the last solve of the first candidate
        return real_pieces(*a, **k)

    monkeypatch.setattr(R, "_pieces", pieces)

    def solve(prev, pose):
        clock["t"] += 0.5
        tried.append(1)
        return np.array([1000.0 * pose[0, 3], 0, 0, 0, 0, 0, 0])

    far = _poses(8, 0.05)
    candidates = [("first", [("a", far)]), ("second", [("b", far)])]
    with pytest.raises(TM.PlanBudgetExceeded) as err:
        R.retime_turn(candidates, np.zeros(7), solve, DT, V, cap_s=0.01, deadline=108.5)  # 16 solves end at 108.0, the pieces at 109.0
    assert err.value.where == "retime_turn", "the candidate loop noticed, not the pose loop"
    assert len(tried) == 16, "the first candidate was worked on, the second was not"


def test_a_past_deadline_stops_retime_turn_at_its_first_candidate():
    calls = []
    with pytest.raises(TM.PlanBudgetExceeded) as err:
        R.retime_turn([("first", [("a", _poses())])], np.zeros(7), _solve(calls), DT, V, deadline=time.perf_counter() - 1.0)
    assert err.value.where == "retime_turn" and calls == []


def test_no_deadline_means_no_budget_in_either_function():
    poses = _poses(30, 0.0008)
    name, results = R.retime_turn([("direct", [("turn", poses)])], np.zeros(7), _solve(), DT, V, deadline=None)
    assert name == "direct" and results[0].ok


def test_dice_place_checks_the_clock_before_each_place():
    pytest.importorskip("torch")
    from test_elrobot_second_dir import _Sim, _case, _gen

    G = _gen()
    W, boxes, base_xy, yaw_a = _case(0)
    args = (lambda d: W, _Sim(G), (1, 1), boxes, base_xy, yaw_a, np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    with pytest.raises(TM.PlanBudgetExceeded) as err:
        G.dice_place(*args, step=0.1, deadline=time.perf_counter() - 1.0)
    assert err.value.where == "dice_place"
    same = G.dice_place(*args, step=0.1)
    far = G.dice_place(*args, step=0.1, deadline=time.perf_counter() + 3600.0)
    assert np.array_equal(same[0], far[0]) and same[1:] == far[1:], "a deadline not reached changes nothing"


# ------------------------------------------------------------ the planner's accounting and the record

class _Run:
    def __init__(self, spent):
        self.timing = TM.EpisodeTiming()
        self.timing.add("plan_s", spent)


def test_the_deadline_is_the_budget_less_what_the_episode_spent():
    import elrobot_path as PL

    planner = PL.ElRobotPlanner(lambda q, E: q, budget_s=5.0)
    now = time.perf_counter()
    for spent in (0.0, 3.0, 4.5):
        left = planner.deadline(_Run(spent)) - now
        assert left == pytest.approx(5.0 - spent, abs=0.2), f"{spent} s spent"
    assert PL.ElRobotPlanner(lambda q, E: q).deadline(_Run(100.0)) is None, "no budget, no deadline"
    assert planner.deadline(types.SimpleNamespace()) - now == pytest.approx(5.0, abs=0.2), "a run with no timing (the setup) has all of it"


def test_the_refusal_record_names_everything_and_fails_the_episode():
    record = TM.refusal(300.0, 301.23456, "stroke", "retime", "retime_segment")
    assert record == {"reason": "plan_budget", "budget_s": 300.0, "plan_s": 301.235, "unit": "stroke", "phase": "retime",
                      "where": "retime_segment"}
    outcome = {"success": True, "dice_basic": True, "dice_strict": True}
    SEC.apply_refusal(outcome, record, True)
    assert outcome == {"success": False, "dice_basic": False, "dice_strict": False, "refused": record}
    expert = {"success": True}
    SEC.apply_refusal(expert, record, False)
    assert expert == {"success": False, "refused": record}


def test_the_budget_is_one_constant_and_the_default_is_300():
    assert TM.PLAN_BUDGET_S == 300.0


# ------------------------------------------------------------ the whole run on the stub environment

def _stub(tmp_path, *extra, seeds=(0, 2), patches=None):
    """The stub dice run (test_elrobot_dice_stub_episode's) on base v8a. ``patches(mp)`` adds monkeypatches inside the run."""
    pytest.importorskip("torch")
    pytest.importorskip("warp")
    import elrobot_zcap_control as Z
    import onearm_stub_env as OS
    import test_elrobot_dice_stub_episode as STUB

    if not (Z.available() and STUB.CAM.is_file()):
        pytest.skip("the v8a files, the boardfit scene or the camera are not here")
    argv = Z.argv(tmp_path / "out", seeds=seeds) + ["--top-camera", str(STUB.CAM), "--cameras", "top,wrist", *extra]
    with pytest.MonkeyPatch.context() as mp:
        STUB.tracker_calls.__wrapped__(mp)
        mp.setattr(SEC, "under_bar", lambda measured: None)  # the v8a base's turn passes through base_link: not this test's
        prim = types.SimpleNamespace(SetActive=lambda on: None)  # a second episode hides the first one's food points
        mp.setattr(OS.FakeFoodPoints, "points", types.SimpleNamespace(GetPrim=lambda: prim), raising=False)
        if patches is not None:
            patches(mp)
        cap = OS.run_to_episode(argv, name="gen_plan_budget")
    cap["out"] = tmp_path / "out"
    return cap


def _episodes(cap):
    return [json.loads(p.read_text()) for p in sorted(cap["out"].glob("ep_*.json"))]


def _slow_solve(mp, delay, calls):
    """The arm's IK takes ``delay`` s, from the first episode on (the setup's move to home0 runs at full speed). ``calls`` gets the
    number of solves made when each refused episode is written."""
    import elrobot_onearm as EO

    state = {"on": False, "n": 0}
    real_solve, real_init, real_write = EO.solve_tool_pose, TM.EpisodeTiming.__init__, SEC.write_refused_episode

    def solve(*a, **k):
        if state["on"]:
            state["n"] += 1
            assert state["n"] < 1500, "the slow solves ran far past any budget: no refusal came (a failure that arrives early, not an hour late)"
            _pause(delay)
        return real_solve(*a, **k)

    def init(self, *a, **k):
        state["on"] = True
        real_init(self, *a, **k)

    def write(*a, **k):
        calls.append(state["n"])
        return real_write(*a, **k)

    mp.setattr(EO, "solve_tool_pose", solve)
    mp.setattr(TM.EpisodeTiming, "__init__", init)
    mp.setattr(SEC, "write_refused_episode", write)


def _coarse_place(mp):
    """The place search on a grid five times coarser (the stub scene's takes 19 s on the fine one: it would be the unit to run the budget
    out), so that a test can aim the budget at another unit."""
    import onearm_generator_harness as H

    real_load = H.load_generator

    def load(path, name):
        module = real_load(path, name)
        real_place = module.dice_place
        module.dice_place = lambda *a, **k: real_place(*a, **{**k, "step": 0.05})
        return module

    mp.setattr(H, "load_generator", load)


def test_a_small_budget_refuses_each_episode_in_its_first_unit_and_the_run_goes_on(tmp_path):
    """The budget is above the (coarse) place search and the solves are slow enough that the first unit, the move home, runs it out."""
    calls = []

    def patches(mp):
        _coarse_place(mp)
        _slow_solve(mp, 0.05, calls)

    cap = _stub(tmp_path, "--plan-budget-s", "6", patches=patches)
    eps = _episodes(cap)
    assert [e["seed"] for e in eps] == [0, 1], "the run goes on to the next seed"
    for e in eps:
        o = e["outcome"]
        r = o["refused"]
        assert set(r) == {"reason", "budget_s", "plan_s", "unit", "phase", "where"}
        assert r["reason"] == "plan_budget" and r["budget_s"] == 6.0 and r["unit"] == "home" and r["phase"] == "retime"
        assert r["where"] == "retime_segment" and 6.0 <= r["plan_s"] < 9.0, "the self and eye check of a unit is not cut: it can overshoot"
        assert o["success"] is False and o["dice_basic"] is False and o["dice_strict"] is False and o["physics_steps"] == 0
        assert not (cap["out"] / f"ep_{e['seed']:05d}.npz").exists() and e["draw_range"]["source"] == "base json dice.draw"
    assert cap["setup"]["plan_budget"]["budget_s"] == 6.0 and cap["setup"]["plan_budget"]["source"] == "--plan-budget-s"
    assert cap["setup"]["args"]["plan_budget_s"] == 6.0
    first, second = calls[0], calls[1] - calls[0]
    assert first > 20 and second > 0.5 * first, f"the second episode counts from 0 too: {first} solves, then {second}"


def test_the_place_search_is_budgeted_too(tmp_path):
    def patches(mp):
        import onearm_generator_harness as H  # the generator the harness loads is a fresh module: wrap it as it loads

        real_load = H.load_generator

        def load(path, name):
            module = real_load(path, name)
            real_plan = module.dice_knife_plan

            def plan(*a, **k):
                _pause(0.05)
                return [(y, u, min(c, 0.0)) for y, u, c in real_plan(*a, **k)]  # nothing clears: the search goes on over the board

            module.dice_knife_plan = plan
            return module

        mp.setattr(H, "load_generator", load)

    cap = _stub(tmp_path, "--plan-budget-s", "0.4", seeds=(0, 1), patches=patches)
    (e,) = _episodes(cap)
    r = e["outcome"]["refused"]
    assert r["unit"] == "dice_place" and r["phase"] == "place_search" and r["where"] == "dice_place" and 0.4 <= r["plan_s"] < 1.2
    assert e["outcome"]["success"] is False and not (cap["out"] / "ep_00000.npz").exists()


def test_a_unit_part_way_through_the_episode_refuses_it_with_what_ran_recorded(tmp_path):
    """The budget runs out in the turn between the two directions (retime_turn's candidates): the strokes before it ran and are
    recorded, the episode fails, and the refusal names the unit and the function."""
    given = []

    def patches(mp):
        def turn(*a, **k):
            given.append(k.get("deadline"))
            raise TM.PlanBudgetExceeded("retime_turn")

        mp.setattr(R, "retime_turn", turn)

    cap = _stub(tmp_path, "--plan-budget-s", "250", seeds=(0, 1), patches=patches)
    assert given and all(d is not None for d in given), "the planner hands the turn's retiming the episode's deadline"
    (e,) = _episodes(cap)
    o = e["outcome"]
    r = o["refused"]
    assert r["unit"] == "turn" and r["phase"] == "turn_candidates" and r["where"] == "retime_turn" and r["budget_s"] == 250.0
    assert o["success"] is False and o["dice_basic"] is False and o["dice_strict"] is False
    assert o["physics_steps"] > 0 and (cap["out"] / "ep_00000.npz").is_file(), "the strokes before the turn ran"


def test_the_budget_is_checked_again_after_the_self_and_eye_check_and_the_unit_is_not_run(tmp_path):
    """The check of a unit cannot be cut short. A check that ends past the budget refuses the episode at once, with the time it took in
    the record (plan_s above the budget), and the unit that was just measured is never run."""
    def patches(mp):
        _coarse_place(mp)
        state = {"on": False}
        real_init, real_check = TM.EpisodeTiming.__init__, SEC.UnitGate.check

        def init(self, *a, **k):
            state["on"] = True
            real_init(self, *a, **k)

        def check(gate, *a, **k):
            out = real_check(gate, *a, **k)
            if state["on"]:
                _pause(6.0)  # this unit's check takes longer than the whole budget
            return out

        mp.setattr(TM.EpisodeTiming, "__init__", init)
        mp.setattr(SEC.UnitGate, "check", check)

    cap = _stub(tmp_path, "--plan-budget-s", "5", seeds=(0, 1), patches=patches)
    (e,) = _episodes(cap)
    o = e["outcome"]
    r = o["refused"]
    assert r["unit"] == "home" and r["phase"] == "self_eye_check" and r["where"] == "self_eye" and r["budget_s"] == 5.0
    assert r["plan_s"] >= 6.0 and r["plan_s"] > r["budget_s"], "the check's own 6 s are in plan_s: the overshoot is plan_s less the budget"
    assert o["physics_steps"] == 0 and not (cap["out"] / "ep_00000.npz").exists(), "the unit that was just measured is not run"
    assert o["success"] is False and o["dice_basic"] is False


def test_the_next_episode_starts_clean_after_a_refused_one(tmp_path):
    """Seed 0 is refused in its first unit (the retiming raises once); seed 1 is a whole episode with no trace of it: no refusal, its own
    planning time, its strokes run and recorded."""
    def patches(mp):
        state = {"on": False, "n": 0}
        real_retime, real_init = R.retime_segment, TM.EpisodeTiming.__init__

        def init(self, *a, **k):
            state["on"] = True
            real_init(self, *a, **k)

        def retime(*a, **k):
            if state["on"] and state["n"] == 0:
                state["n"] += 1
                _pause(150.0)  # the first episode spent 150 s of its planning time before it was refused
                raise TM.PlanBudgetExceeded("retime_segment")
            return real_retime(*a, **k)

        mp.setattr(R, "retime_segment", retime)
        mp.setattr(TM.EpisodeTiming, "__init__", init)

    cap = _stub(tmp_path, "--plan-budget-s", "250", patches=patches)
    first, second = _episodes(cap)
    assert first["outcome"]["refused"]["unit"] == "home" and first["outcome"]["success"] is False
    o = second["outcome"]
    assert "refused" not in o and o["physics_steps"] > 0 and (cap["out"] / "ep_00001.npz").is_file()
    assert o["timing"]["plan_s"] < 100.0, "its own planning time, not the first episode's 150 s added to it"
    assert first["outcome"]["refused"]["plan_s"] >= 150.0, "the premise: the first episode did spend them"


def test_an_episode_inside_its_budget_has_no_refusal_and_the_default_is_recorded(tmp_path):
    cap = _stub(tmp_path, seeds=(0, 1))
    (e,) = _episodes(cap)
    o = e["outcome"]
    assert "refused" not in o and o["timing"]["plan_s"] <= TM.PLAN_BUDGET_S
    assert cap["setup"]["plan_budget"]["budget_s"] == TM.PLAN_BUDGET_S and cap["setup"]["plan_budget"]["source"] == "default"
    assert "plan_budget_s" not in cap["setup"]["args"]


# ------------------------------------------------------------ the option

@pytest.mark.parametrize("value", ["0", "-1", "-0.5", "nan"])
def test_a_budget_that_is_not_above_zero_is_refused_before_the_environment(tmp_path, candidate, capsys, value):
    import test_elrobot_draw as D
    from onearm_generator_harness import BASE_DICE

    with pytest.raises(SystemExit):
        D._run(tmp_path, {**candidate, "dice": dict(BASE_DICE)}, "--plan-budget-s", value, mode="dice")
    assert "--plan-budget-s must be above 0" in capsys.readouterr().err


def test_the_option_is_the_dices_and_the_elrobots(tmp_path, candidate, capsys):
    import test_elrobot_draw as D
    from onearm_generator_harness import BASE_DICE

    with pytest.raises(SystemExit):
        D._run(tmp_path, {**candidate, "dice": dict(BASE_DICE)}, "--plan-budget-s", "60", mode="expert")
    assert "--plan-budget-s is the dice's" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        D._run(tmp_path, candidate, "--plan-budget-s", "60", robot=False)
    assert "--plan-budget-s needs --robot elrobot" in capsys.readouterr().err
    run = D._run(tmp_path, {**candidate, "dice": dict(BASE_DICE)}, "--plan-budget-s", "60", mode="dice")
    assert run["args"].plan_budget_s == 60.0


from test_elrobot_draw import candidate  # noqa: E402, F401 - the candidate base content the runner's tests start from
