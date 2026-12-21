# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The ElRobot dice stroke's board gap (--dice-board-gap-mm), its records, the knife-board contact record, and the second door that asks the
tools which read dice episodes together for one gap (--board-gap-mm, no default). CPU only: the stub environment (onearm_stub_env) and fake
contact lists stand in for the simulator, whose real contact values come from a GPU run."""

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
CUTTING = REPO / "scripts" / "cutting"
sys.path[:0] = [str(REPO / "tests"), str(CUTTING), str(CUTTING / "policy"), str(CUTTING / "dice_eval")]

import draw_gate as DG  # noqa: E402

BASE_GAP = 1.0e-3  # tofu_og_cut.BOARD_GAP [m]


def _gen():
    pytest.importorskip("torch")
    import tofu_policy_episodes as G

    return G


# ------------------------------------------------------------ the gap itself

def test_without_the_option_the_dice_stroke_gap_is_board_gap_to_the_bit():
    G = _gen()
    import tofu_og_cut as T

    assert G.dice_board_gap(types.SimpleNamespace(dice_board_gap_mm=None)) == T.BOARD_GAP == BASE_GAP
    assert G.dice_board_gap(types.SimpleNamespace()) == T.BOARD_GAP, "an args without the option (the Franka's) is the same"
    assert G.dice_board_gap(types.SimpleNamespace(dice_board_gap_mm=1.0, knife="v4_handmade")) == T.BOARD_GAP, "1.0 mm is the default, bit for bit"


@pytest.mark.parametrize("mm", [0.0, -1.0, 0.5, -2.0, 2.0])
def test_the_option_is_millimetres_above_the_boards_top(mm):
    G = _gen()
    assert G.dice_board_gap(types.SimpleNamespace(dice_board_gap_mm=mm)) == pytest.approx(1e-3 * mm, abs=0.0)


def _strokes(G, gap):
    from simfoundry.cutting.knife import KnifeTrajectory  # the class dice_expert imports

    return KnifeTrajectory.strokes([(0.1, 0.1, 0.3)], top_z=0.04, board_z=0.016, start_time=0.0, clearance=0.012, board_gap=gap,
                                     descend_speed=0.04, settle=0.05)


def test_the_strokes_lowest_point_follows_the_gap_by_a_millimetre_each():
    """The knife edge's floor over the whole stroke, from the same trajectory the dice builds: 1.0 mm above the board's top by default,
    and 1.0 and 2.0 mm lower for 0 and -1 mm."""
    G = _gen()

    def floor(gap):
        traj = _strokes(G, gap)
        return min(float(traj.state(t)[0].origin[2]) for t in np.linspace(0.0, traj.duration, 400))  # the edge midpoint

    base, zero, minus = floor(G.dice_board_gap(types.SimpleNamespace(dice_board_gap_mm=None))), \
        floor(G.dice_board_gap(types.SimpleNamespace(dice_board_gap_mm=0.0))), floor(G.dice_board_gap(types.SimpleNamespace(dice_board_gap_mm=-1.0)))
    assert base - zero == pytest.approx(1e-3, abs=1e-9) and base - minus == pytest.approx(2e-3, abs=1e-9)
    default = _strokes(G, G.dice_board_gap(types.SimpleNamespace(dice_board_gap_mm=None)))
    same = _strokes(G, BASE_GAP)
    for t in np.linspace(0.0, default.duration, 50):
        assert np.array_equal(default.state(t)[0].origin, same.state(t)[0].origin), "no option: the stroke is the one from before the option"


# ------------------------------------------------------------ the option's refusals (the harness stops before the environment)

def _run_args(tmp_path, content, *extra, mode="dice", robot=True):
    import test_elrobot_draw as D

    return D._run(tmp_path, content, *extra, mode=mode, robot=robot)


@pytest.fixture
def candidate_base(request):
    return request.getfixturevalue("candidate")


from test_elrobot_draw import candidate  # noqa: E402, F401 - the candidate base content the runner's tests start from


@pytest.mark.parametrize("value", ["-2.01", "2.01", "nan", "inf", "100"])  # argparse reads "-inf" as an option: refused there
def test_a_value_outside_minus_2_to_2_or_not_finite_is_refused(tmp_path, candidate, capsys, value):
    from onearm_generator_harness import BASE_DICE

    with pytest.raises(SystemExit):
        _run_args(tmp_path, {**candidate, "dice": dict(BASE_DICE)}, "--dice-board-gap-mm", value)
    assert "--dice-board-gap-mm must be a finite number from -2.0 to 2.0 mm" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["-2.0", "-1", "0", "0.5", "1.0", "2.0"])
def test_a_value_within_the_range_reaches_the_environment(tmp_path, candidate, value):
    from onearm_generator_harness import BASE_DICE

    run = _run_args(tmp_path, {**candidate, "dice": dict(BASE_DICE)}, "--dice-board-gap-mm", value)
    assert run["args"].dice_board_gap_mm == float(value)


def test_the_option_is_the_elrobot_dices_only(tmp_path, candidate, capsys):
    from onearm_generator_harness import BASE_DICE

    base = {**candidate, "dice": dict(BASE_DICE)}
    with pytest.raises(SystemExit):
        _run_args(tmp_path, candidate, "--dice-board-gap-mm", "0", robot=False)
    assert "--dice-board-gap-mm needs --robot elrobot" in capsys.readouterr().err
    for mode in ("expert",):
        with pytest.raises(SystemExit):
            _run_args(tmp_path, base, "--dice-board-gap-mm", "0", mode=mode)
        assert "--dice-board-gap-mm is the dice's" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _run_args(tmp_path, base, "--dice-board-gap-mm", "0", "--action-mode", "joint", mode="policy")
    assert "--dice-board-gap-mm is the dice's" in capsys.readouterr().err


# ------------------------------------------------------------ the whole run on the stub environment

def _spied_run(tmp_path, *extra, seeds=(0, 1), patches=None):
    """A stub dice run that also records the board_gap of every KnifeTrajectory.strokes call (the dice strokes) and of every cook_stroke call
    (the nominal home's and the expert stroke's)."""
    import onearm_generator_harness as H
    import test_elrobot_plan_budget as PB

    seen = {"dice": [], "cook": []}

    def hook(mp):
        from simfoundry.cutting.knife import KnifeTrajectory

        real_strokes = KnifeTrajectory.strokes

        def strokes(*a, **k):
            seen["dice"].append(k.get("board_gap"))
            return real_strokes(*a, **k)

        mp.setattr(KnifeTrajectory, "strokes", staticmethod(strokes))
        real_load = H.load_generator

        def load(path, name):
            module = real_load(path, name)
            real_cook = module.cook_stroke

            def cook(*a, **k):
                seen["cook"].append(k.get("board_gap"))
                return real_cook(*a, **k)

            module.cook_stroke = cook
            return module

        mp.setattr(H, "load_generator", load)
        if patches is not None:
            patches(mp)

    cap = PB._stub(tmp_path, *extra, seeds=seeds, patches=hook)
    return cap, seen, PB._episodes(cap)


def test_a_run_without_the_option_keeps_board_gap_everywhere_and_records_the_default(tmp_path):
    cap, seen, (ep,) = _spied_run(tmp_path)
    import tofu_og_cut as T

    assert seen["dice"] and set(seen["dice"]) == {T.BOARD_GAP} and set(seen["cook"]) == {T.BOARD_GAP}
    assert cap["setup"]["dice_board_gap_mm"] == {"value": 1.0, "source": "default"} and "dice_board_gap_mm" not in cap["setup"]["args"]
    assert ep["dice_board_gap_mm"] == 1.0


def test_minus_1_mm_reaches_the_dice_strokes_alone_and_is_recorded(tmp_path):
    """The six dice strokes aim 1 mm below the board; the nominal home's stroke and the expert one (cook_stroke) keep BOARD_GAP."""
    cap, seen, (ep,) = _spied_run(tmp_path, "--dice-board-gap-mm", "-1")
    import tofu_og_cut as T

    assert len(seen["dice"]) >= 6 and set(seen["dice"]) == {-1e-3}, seen["dice"]
    assert seen["cook"] and set(seen["cook"]) == {T.BOARD_GAP}, "the nominal home (traj0) and the expert stroke are not the dice's"
    assert cap["setup"]["dice_board_gap_mm"] == {"value": -1.0, "source": "CLI"} and cap["setup"]["args"]["dice_board_gap_mm"] == -1.0
    assert ep["dice_board_gap_mm"] == -1.0


def test_a_refused_episode_carries_the_gap_too(tmp_path):
    """The place search is refused for the plan budget (raised at once: no clock, which a busy machine would move), before any recorded step."""
    import elrobot_timing as TM
    import onearm_generator_harness as H

    def patches(mp):
        real_load = H.load_generator

        def load(path, name):
            module = real_load(path, name)

            def place(*a, **k):
                raise TM.PlanBudgetExceeded("dice_place")

            module.dice_place = place
            return module

        mp.setattr(H, "load_generator", load)

    cap, _, (ep,) = _spied_run(tmp_path, "--dice-board-gap-mm", "0.5", patches=patches)
    assert ep["outcome"]["refused"]["reason"] == "plan_budget" and not (cap["out"] / "ep_00000.npz").exists()
    assert ep["dice_board_gap_mm"] == 0.5


def test_the_episode_records_the_knife_board_contact_arrays_and_summary(tmp_path):
    """The stub has no contacts: the arrays exist, as long as the other step_* ones, and the summary says no contact."""
    cap, _, (ep,) = _spied_run(tmp_path)
    z = np.load(cap["out"] / "ep_00000.npz")
    n = len(z["step_q"])
    assert z["step_board_force_n"].shape == (n,) and z["step_board_contact"].shape == (n,) and z["step_board_contact"].dtype == bool
    assert not z["step_board_contact"].any() and not z["step_board_force_n"].any()
    assert ep["outcome"]["board_contact"] == {"max_n": 0.0, "step": None, "t_s": None, "phase": None, "steps_in_contact": 0}


# ------------------------------------------------------------ the knife-board contact: fake contact lists

class _Link:
    def __init__(self, path, steps):
        self.prim_path, self.steps, self.k = path, steps, -1

    def contact_list(self):
        self.k += 1
        return self.steps[self.k] if self.k < len(self.steps) else []


def _contact(me, other, impulse):
    return types.SimpleNamespace(body0=me, body1=other, impulse=np.asarray(impulse, float))


def _log(G, steps_by_link, dt=0.01, board="/World/board"):
    links = [(name, _Link(path, steps)) for name, (path, steps) in steps_by_link.items()]
    log = G.StepLog(links, dt, board_path=board)
    run = types.SimpleNamespace(rows=[], arm=types.SimpleNamespace(joints=lambda: np.zeros(7)))
    n = max(len(steps) for _, (_, steps) in steps_by_link.items())
    for i in range(n):
        run.rows.append({"t": 0.1 * i, "phase": "stroke" if i >= 2 else "home"})
        log.record(run)
    return log, run


def test_only_the_knifes_contacts_with_the_board_add_up_to_the_board_force():
    G = _gen()
    me = "/World/knife/base_link"
    steps = [
        [],  # step 0: nothing
        [_contact(me, "/World/board/base_link", (0.0, 0.0, 0.3)),  # step 1: 0.3 / 0.01 = 30 N on the board
         _contact("/World/iter_2/base_link", me, (0.5, 0.0, 0.0)),  # another object: not the board
         _contact(me, "/World/robot0/Gripper_Base", (0.0, 0.7, 0.0))],  # the robot's own link: not the board
        [_contact(me, "/World/board/base_link", (0.0, 0.4, 0.0)), _contact("/World/board", me, (0.0, 0.0, 0.1))],  # 40 + 10 N, both orders
        [_contact(me, "/World/robot0/Gripper_Base", (1.0, 0.0, 0.0))],  # only a self-link contact: no board force
        [_contact(me, "/World/board2/base_link", (0.0, 0.0, 9.0))],  # a path that only starts like the board's: not the board
        [_contact(me, "/World/board/base_link", (0.0, 0.0, 0.0))],  # a contact with zero impulse is left out, as in the contact record
        [_contact(me, "/World/board/base_link", (0.005, 0.0, 0.0))],  # 0.5 N: a light touch is a contact too
    ]
    robot_steps = [[_contact("/World/robot0/Link_3", "/World/board/base_link", (0.0, 0.0, 5.0))] for _ in steps]  # a robot link on the board
    log, run = _log(G, {"robot:Link_3": ("/World/robot0/Link_3", robot_steps), "knife": (me, steps)})
    assert log.board_force == pytest.approx([0.0, 30.0, 50.0, 0.0, 0.0, 0.0, 0.5])
    out = log.arrays()
    assert out["step_board_force_n"].dtype == np.float32 and out["step_board_force_n"].tolist() == pytest.approx([0, 30, 50, 0, 0, 0, 0.5])
    assert out["step_board_contact"].tolist() == [False, True, True, False, False, False, True]
    assert len(out["step_board_force_n"]) == len(out["step_q"]) == 7, "as long as the other step_* arrays"
    summary = log.board_contact(run.rows)
    assert summary == {"max_n": pytest.approx(50.0), "step": 2, "t_s": pytest.approx(0.2), "phase": "stroke", "steps_in_contact": 3}
    assert [c[1] for c in log.contacts].count("knife") >= 4, "the older contact record still has the knife's contacts"


def test_a_run_with_no_board_contact_says_so_and_a_log_without_a_board_path_adds_no_keys():
    G = _gen()
    me = "/World/knife/base_link"
    log, run = _log(G, {"knife": (me, [[], [_contact(me, "/World/iter_2/x", (1.0, 0.0, 0.0))]])})
    assert log.board_contact(run.rows) == {"max_n": 0.0, "step": None, "t_s": None, "phase": None, "steps_in_contact": 0}
    bare = G.StepLog([("knife", _Link(me, [[]]))], 0.01)
    bare.record(types.SimpleNamespace(rows=[{"t": 0.0, "phase": "p"}], arm=types.SimpleNamespace(joints=lambda: np.zeros(7))))
    assert "step_board_force_n" not in bare.arrays() and "step_board_contact" not in bare.arrays()
    empty = G.StepLog([], 0.01, board_path="/World/board")
    assert empty.board_contact([]) is None


# ------------------------------------------------------------ the second door: the four tools

def _tool(name):
    folder = CUTTING / ("dice_eval" if name == "dice_eval_summary" else "policy")
    spec = importlib.util.spec_from_file_location(f"{name}_gap", folder / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _episodes(folder, gaps, mode="dice", robot="elrobot"):
    """One complete episode per entry of ``gaps`` (None: the key is left out), through the safety tests' builder, with the ElRobot's
    draw_range and the dice's board gap."""
    from test_elrobot_safety import _episode

    for seed, gap in enumerate(gaps):
        j = _episode(folder, seed, robot, "clean" if robot == "elrobot" else "none")
        info = json.loads(j.read_text())
        info["mode"] = mode
        if gap is not None:
            info["dice_board_gap_mm"] = gap
        info["outcome"]["dice"] = {"planned_cuts": 8, "expected_pieces": 25, "cut_complete": [True] * 8, "n_cuts": 8, "pieces_over_tenth": 25,
                                   "mass_cv": 0.1, "ratio_min": 0.6, "ratio_max": 1.2}
        info["outcome"].update(other_objects_moved_mm={"iter_2": 0.5}, max_force_n=1.5, wall_s=10.0)
        j.write_text(json.dumps(info))
    return folder


TOOLS = ("select_demos", "eval_summary", "dice_select", "dice_eval_summary")
picked = []  # the board gap the ElRobot picking was handed by dice_select


def _call(name, runs, out, monkeypatch, gap=None, knife="v4_handmade"):
    flag = ([] if gap is None else ["--board-gap-mm", str(gap)]) + ([] if knife is None else ["--knife", knife])
    if name == "select_demos":
        pytest.importorskip("PIL")
        argv = ["--runs", *map(str, runs), "--out", str(out), *flag]
    elif name == "dice_select":
        index = []
        if any(json.loads(j.read_text()).get("robot") == "elrobot" for d in runs for j in Path(d).glob("ep_*.json")):
            import demo_selection  # the ElRobot's picking starts after the second door: here it only records what it was given

            picked.clear()
            monkeypatch.setattr(demo_selection, "run",
                                lambda o, r, b, trial=False, board_gap=None, when=None, knife=None, quota=None: picked.append(board_gap) or print("picked"))
            index = ["--background-index", "0"]
        argv = [*flag, *index, str(out), *map(str, runs)]
    else:
        argv = [*flag, *(f"r{k}={d}" for k, d in enumerate(runs))]
        monkeypatch.setenv("EVAL_SUMMARY_OUT", str(out / "eval_summary.json"))
    monkeypatch.setattr(sys, "argv", [f"{name}.py", *argv])
    _tool(name).main()


def _refused(name, runs, out, monkeypatch, capsys, words, gap=None, knife="v4_handmade"):
    with pytest.raises(SystemExit) as err:
        _call(name, runs, out, monkeypatch, gap, knife)
    assert str(err.value).startswith("refused: ") and words in str(err.value), err.value
    assert capsys.readouterr().out == "" and not out.exists(), "nothing printed or written"


@pytest.mark.parametrize("name", TOOLS)
def test_the_gap_is_required_with_no_default_when_there_are_elrobot_dice_episodes(tmp_path, monkeypatch, capsys, name):
    runs = [_episodes(tmp_path / "a", [1.0, 1.0])]
    _refused(name, runs, tmp_path / "out", monkeypatch, capsys, "--board-gap-mm X (no default)")


@pytest.mark.parametrize("name", TOOLS)
@pytest.mark.parametrize("given", [0.0, 1.5, -1.0])
def test_a_value_that_is_not_every_episodes_is_refused(tmp_path, monkeypatch, capsys, name, given):
    runs = [_episodes(tmp_path / "a", [1.0, 1.0])]
    _refused(name, runs, tmp_path / "out", monkeypatch, capsys, f"dice_board_gap_mm is 1.0, not --board-gap-mm {given}", gap=given)


@pytest.mark.parametrize("name", TOOLS)
def test_episodes_with_two_gaps_are_never_read_together(tmp_path, monkeypatch, capsys, name):
    runs = [_episodes(tmp_path / "a", [1.0]), _episodes(tmp_path / "b", [0.0])]
    _refused(name, runs, tmp_path / "out", monkeypatch, capsys, "dice_board_gap_mm is 0.0, not --board-gap-mm 1.0", gap=1.0)


@pytest.mark.parametrize("name", TOOLS)
def test_an_elrobot_dice_episode_without_a_recorded_gap_is_refused(tmp_path, monkeypatch, capsys, name):
    runs = [_episodes(tmp_path / "a", [1.0, None])]
    _refused(name, runs, tmp_path / "out", monkeypatch, capsys, "no dice_board_gap_mm", gap=1.0)


@pytest.mark.parametrize("name", TOOLS)
def test_the_value_every_episode_has_is_read(tmp_path, monkeypatch, capsys, name):
    runs = [_episodes(tmp_path / "a", [-1.0, -1.0]), _episodes(tmp_path / "b", [-1.0])]
    _call(name, runs, tmp_path / "out", monkeypatch, gap=-1.0)
    assert capsys.readouterr().out
    if name == "dice_select":
        assert picked == [-1.0], "the picking's own second door is asked with the same gap"


@pytest.mark.parametrize("name", TOOLS)
def test_other_robots_and_policy_episodes_need_no_gap(tmp_path, monkeypatch, capsys, name):
    """A Franka bundle (no key) and an ElRobot policy bundle (mode policy: no stroke depth) are read without the argument, as before."""
    franka = [_episodes(tmp_path / "f", [None, None], mode="dice", robot="franka")]
    _call(name, franka, tmp_path / "o1", monkeypatch)
    assert capsys.readouterr().out
    policy = [_episodes(tmp_path / "p", [None], mode="policy")]
    if name in ("eval_summary", "dice_eval_summary"):  # the tools that read policy evaluations
        _call(name, policy, tmp_path / "o2", monkeypatch)
        assert capsys.readouterr().out


@pytest.mark.parametrize("name", TOOLS)
def test_a_franka_bundle_with_the_argument_is_still_read(tmp_path, monkeypatch, capsys, name):
    _call(name, [_episodes(tmp_path / "f", [None], robot="franka")], tmp_path / "out", monkeypatch, gap=1.0)
    assert capsys.readouterr().out


def test_the_gate_itself_orders_draw_before_gap_and_takes_only_numbers():
    ep = {"robot": "elrobot", "mode": "dice", "draw_range": {"range": {"shift_m": 0.02, "yaw_deg": 20.0, "start_jitter_m": 0.02,
                                                                       "tilt_deg": [20.0, 40.0], "descend_m_s": [0.05, 0.1]},
                                                              "source": "base json dice.draw"}}
    for bad in ("1.0", True, None, [1.0]):
        with pytest.raises(DG.DrawGateError, match="no dice_board_gap_mm"):
            DG.check_bundle([("e.json", {**ep, "dice_board_gap_mm": bad})], board_gap_mm=1.0, knife="v4_handmade")
    DG.check_bundle([("e.json", {**ep, "dice_board_gap_mm": 1})], board_gap_mm=1.0, knife="v4_handmade")  # an int that is equal
    with pytest.raises(DG.DrawGateError, match="draw_range"):
        DG.check_bundle([("e.json", {k: v for k, v in ep.items() if k != "draw_range"})], board_gap_mm=1.0, knife="v4_handmade")
    assert DG.take_option(["a", "--board-gap-mm", "-1.5", "b"], "--board-gap-mm") == (["a", "b"], -1.5)
    assert DG.take_option(["a"], "--board-gap-mm") == (["a"], None)
    with pytest.raises(SystemExit, match="takes a number"):
        DG.take_option(["--board-gap-mm", "x"], "--board-gap-mm")
    with pytest.raises(SystemExit, match="takes a number"):
        DG.take_option(["--board-gap-mm"], "--board-gap-mm")


@pytest.mark.parametrize("name", ("eval_summary", "dice_eval_summary"))
def test_one_elrobot_dice_episode_among_policy_episodes_still_needs_the_argument(tmp_path, monkeypatch, capsys, name):
    """A bundle that mixes a dice run and a policy evaluation: the policy episodes need no gap, but the dice episode does, so the argument is
    required, and then the dice episode's value must be it."""
    runs = [_episodes(tmp_path / "dice", [1.0]), _episodes(tmp_path / "pol", [None], mode="policy")]
    _refused(name, runs, tmp_path / "out", monkeypatch, capsys, "--board-gap-mm X (no default)")
    _call(name, runs, tmp_path / "out", monkeypatch, gap=1.0)
    assert capsys.readouterr().out
