# SPDX-License-Identifier: Apache-2.0
"""The ElRobot's dice strokes on the CPU: the bottom's rest (2 ticks), the edge's slip (3 ticks at the bottom), the per-cut minima of the
edge above the board (measured and commanded), and the reach the slip is checked against. No simulator; ``--mode dice`` for the ElRobot
reaches the environment and ``--mode policy`` stays refused (test_the_elrobot_dice_reaches_the_environment_and_the_policy_stays_refused).

What is checked:

- KnifeTrajectory.strokes without a slip is the same trajectory it was (tests/dice_strokes_golden.json, recorded before the slip);
- the rest is DICE_DWELL_TICKS ticks at any policy rate, and the slip's bottom is three ticks with the edge moving -s/2 -> +s/2;
- the minima of each cut's window: measured against commanded, and the window's ends (mutants of cut_clearance_minima);
- the command's clearance chain in EpisodeRun.step is the hand command's, not the measured knife's.
"""

import ast
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "scripts" / "cutting")]

from simfoundry.cutting.knife import KnifeTrajectory  # noqa: E402

import tofu_policy_episodes as P  # noqa: E402
from test_onearm_scene_drive import base_file  # noqa: F401,E402 - the base file of the ElRobot's candidate

GOLDEN = json.loads((ROOT / "tests" / "dice_strokes_golden.json").read_text(encoding="utf-8"))
BOARD_Z = 0.0
BOTTOM_Z = BOARD_Z + 0.3e-3


def _strokes(cuts, **kw):
    base = dict(top_z=0.05, board_z=BOARD_Z, descend_speed=0.05, clearance=0.012, settle=0.05, board_gap=0.3e-3)
    base.update(kw)
    return KnifeTrajectory.strokes(cuts, **base)


def _bottom_time(traj):
    """The time the edge spends at the board's bottom stop (its height), the rests and the slide."""
    return sum(s.t1 - s.t0 for s in traj.segments if abs(s.p0[2] - BOTTOM_Z) < 1e-9 and abs(s.p1[2] - BOTTOM_Z) < 1e-9)


# ---- the strokes without a slip are unchanged (the Franka's path) ----

@pytest.mark.parametrize("name, cuts, kw", [
    ("one_cut", [(0.10, 0.20, 0.30)], dict()),
    ("two_cuts", [(0.10, 0.20, 0.30), (0.12, 0.25, 0.30)], dict(descend_speed=0.04, settle=0.2)),
])
def test_the_strokes_without_a_slip_are_the_recorded_trajectories(name, cuts, kw):
    tr = _strokes(cuts, **kw)
    now = [[round(s.t0, 9), round(s.t1, 9), s.p0.round(9).tolist(), s.p1.round(9).tolist(), s.begins_cut] for s in tr.segments]
    assert now == GOLDEN[name]


# ---- the rest at the bottom: DICE_DWELL_TICKS ticks at any policy rate ----

@pytest.mark.parametrize("hz", [10.0, 5.0, 20.0])
def test_the_bottom_rests_two_ticks_whatever_the_policy_rate(hz):
    tick = 1.0 / hz
    tr = _strokes([(0.10, 0.20, 0.30)], **P.stroke_timing(hz, 0.0))
    assert _bottom_time(tr) == pytest.approx(P.DICE_DWELL_TICKS * tick, abs=1e-12)


def test_dice_dwell_is_two_ticks_in_seconds_at_the_policy_rate():
    assert P.dice_dwell_s(10.0) == pytest.approx(0.2)
    assert P.dice_dwell_s(5.0) == pytest.approx(0.4)
    assert P.dice_dwell_s(20.0) == pytest.approx(0.1)


def test_mutant_a_constant_dwell_fails_at_another_rate():
    """Control: a constant 0.2 s rest (the 10 Hz value) is two ticks at 10 Hz and not at 5 Hz, where the check above fails."""
    tr = _strokes([(0.10, 0.20, 0.30)], dwell=0.2)  # the constant
    assert _bottom_time(tr) == pytest.approx(2 * 0.1)
    assert _bottom_time(tr) != pytest.approx(P.DICE_DWELL_TICKS / 5.0)


def test_mutant_one_tick_fails_the_two_tick_rest():
    tr = _strokes([(0.10, 0.20, 0.30)], dwell=1.0 / 10.0)  # one tick instead of two
    assert _bottom_time(tr) != pytest.approx(P.DICE_DWELL_TICKS / 10.0)


# ---- the slip: the edge goes -s/2 -> +s/2 at the bottom, three ticks ----

def test_the_slip_is_centred_on_the_cut_and_the_stroke_is_three_ticks_at_the_bottom():
    hz, s = 10.0, 0.010
    tick = 1.0 / hz
    tr = _strokes([(0.10, 0.20, 0.0)], **P.stroke_timing(hz, s), slip_dir=(1.0, 0.0))
    assert _bottom_time(tr) == pytest.approx(3 * tick, abs=1e-12)
    descent = next(seg for seg in tr.segments if seg.begins_cut)
    assert descent.p1[0] == pytest.approx(0.10 - 0.5 * s) and descent.p1[1] == pytest.approx(0.20)  # down at -s/2
    slides = [seg for seg in tr.segments if abs(seg.p0[2] - BOTTOM_Z) < 1e-9 and abs(seg.p1[2] - BOTTOM_Z) < 1e-9 and seg.p0[0] != seg.p1[0]]
    assert len(slides) == 1 and slides[0].t1 - slides[0].t0 == pytest.approx(tick, abs=1e-12)
    assert slides[0].p0[0] == pytest.approx(0.10 - 0.5 * s) and slides[0].p1[0] == pytest.approx(0.10 + 0.5 * s)  # to +s/2
    up = [seg for seg in tr.segments if seg.p0[2] == pytest.approx(BOTTOM_Z) and seg.p1[2] > BOTTOM_Z + 0.01]
    assert up and up[0].p0[0] == pytest.approx(0.10 + 0.5 * s)  # up at +s/2
    assert len(tr.cut_times) == 1  # one press, the rests and the slide are not cuts


def test_the_slip_bottom_is_three_ticks_at_any_rate():
    for hz in (5.0, 10.0):
        tr = _strokes([(0.10, 0.20, 0.0)], **P.stroke_timing(hz, 0.008), slip_dir=(0.0, 1.0))
        assert _bottom_time(tr) == pytest.approx(3.0 / hz, abs=1e-12)


def test_a_slip_needs_its_direction_and_a_tick():
    with pytest.raises(ValueError):
        _strokes([(0.1, 0.2, 0.0)], slip=0.01, tick=0.1)  # no slip_dir
    with pytest.raises(ValueError):
        _strokes([(0.1, 0.2, 0.0)], slip=0.01, slip_dir=(1.0, 0.0))  # no tick


def test_mutant_a_two_tick_slide_is_caught_by_the_three_tick_check():
    """Control: a slide of two ticks makes the bottom four ticks; the three-tick check above fails on it."""
    tick = 0.1
    tr = _strokes([(0.10, 0.20, 0.0)], slip=0.010, slip_dir=(1.0, 0.0), tick=tick)
    slid = [seg for seg in tr.segments if seg.p0[0] != seg.p1[0] and abs(seg.p0[2] - BOTTOM_Z) < 1e-9]
    assert slid and slid[0].t1 - slid[0].t0 == pytest.approx(tick)  # the mutant would double this slide
    assert _bottom_time(tr) != pytest.approx(4 * tick)


def test_the_slip_length_is_the_food_plus_margins_less_the_usable_span():
    assert P.slip_length(0.0963, 0.0973) == pytest.approx(0.0963 + 0.010 - 0.0973)  # 9.0 mm, the brief's 96.3 mm case
    assert P.slip_length(0.0974, 0.0973) == pytest.approx(0.0974 + 0.010 - 0.0973)  # 10.1 mm
    assert P.slip_length(0.080, 0.0973) == 0.0  # a short food the edge covers: no slip
    assert P.slip_length(0.0963, 0.0973, margin=0.0) == 0.0  # without the margins the edge covers this food


def test_the_usable_span_is_the_recorded_length_of_the_t2_and_chef_blades():
    """The lead's values: the T2 edge is 97.31 mm (97.3 in the brief), the chef knife 122.65 mm, both from edge_span."""
    import elrobot_onearm as EO
    from simfoundry.cutting.knife import CHEF_KNIFE

    assert P.span_length(EO.T2_KNIFE) == pytest.approx(0.09731, abs=1e-5)
    assert P.span_length(CHEF_KNIFE) == pytest.approx(0.12265, abs=1e-5)


@pytest.mark.parametrize("food_len", [0.0963, 0.0974])
def test_with_a_slip_the_food_is_centred_so_both_ends_have_the_five_mm_margin(food_len):
    """96.3 mm gives a slip of 9.0 mm (a 4.5 mm end without centring); 97.4 mm gives 10.1 mm. Centred, each end has 5 mm counting the
    slip's sweep past the usable span."""
    import elrobot_onearm as EO

    span = P.edge_span(EO.T2_KNIFE)
    a_lo, a_hi = -0.5 * food_len, 0.5 * food_len  # the food centred on the cut's midpoint, along the edge
    slip = P.slip_length(food_len, span[1] - span[0])
    assert slip > 0.0
    u_cut = P.dice_u_cut(0.0, span[0] - a_lo, span[1] - a_hi, slip)
    left, right = P.end_margins(a_lo, a_hi, u_cut, span, slip)
    assert left == pytest.approx(P.SLIP_MARGIN_M, abs=1e-9) and right == pytest.approx(P.SLIP_MARGIN_M, abs=1e-9)


def test_without_a_slip_the_planned_place_is_kept_where_the_food_fits():
    """The Franka's and the no-slip case: the planned place (clipped to where the food fits), as before."""
    assert P.dice_u_cut(0.02, -0.01, 0.03, 0.0) == pytest.approx(0.02)
    assert P.dice_u_cut(0.10, -0.01, 0.03, 0.0) == pytest.approx(0.03)  # clipped to the end where the food still fits
    assert P.dice_u_cut(0.10, 0.03, -0.01, 0.0) == pytest.approx(0.01)  # the food fits nowhere: the middle of the range


def _u_cut_mutant(old, new):
    import ast as _ast

    text = (ROOT / "scripts" / "cutting" / "tofu_policy_episodes.py").read_text(encoding="utf-8")
    assert text.count(old) == 1, f"the mutant anchor is not unique: {old!r}"
    tree = _ast.parse(text.replace(old, new))
    keep = [n for n in tree.body if isinstance(n, _ast.FunctionDef) and n.name == "dice_u_cut"]
    ns = {"np": np}
    exec(compile(_ast.Module(body=keep, type_ignores=[]), "mutant", "exec"), ns)  # noqa: S102 - the mutant's own function
    return ns["dice_u_cut"]


def test_mutant_a_slip_keeps_the_clipped_place_is_caught_by_the_centring_check():
    """Control: the clipped place with a slip leaves one end with only slip/2 (4.5 mm for 96.3 mm), so the margin check above fails."""
    mutant = _u_cut_mutant("    if slip > 0.0 or u_lo > u_hi:", "    if u_lo > u_hi:")
    import elrobot_onearm as EO

    span = P.edge_span(EO.T2_KNIFE)
    food_len = 0.0963
    a_lo, a_hi = -0.5 * food_len, 0.5 * food_len
    slip = P.slip_length(food_len, span[1] - span[0])
    u_cut = mutant(span[1] - a_hi, span[0] - a_lo, span[1] - a_hi, slip)  # the planned place at the far clip
    left, right = P.end_margins(a_lo, a_hi, u_cut, span, slip)
    assert min(left, right) == pytest.approx(0.5 * slip, abs=1e-9) and min(left, right) < P.SLIP_MARGIN_M - 1e-4


# ---- the per-cut minima of the edge above the board ----

ROWS = [
    {"cut": None, "clear_mm": 50.0, "clear_cmd_mm": 60.0},
    {"cut": 0, "clear_mm": 2.0, "clear_cmd_mm": 9.0},       # cut 0 begins here
    {"cut": None, "clear_mm": 5.0, "clear_cmd_mm": 8.0},
    {"cut": 1, "clear_mm": 1.0, "clear_cmd_mm": 3.0},       # cut 1 begins here
    {"cut": None, "clear_mm": 4.0, "clear_cmd_mm": 2.0},
]
EXPECTED = [
    {"cut": 0, "measured_min_mm": 2.0, "command_min_mm": 8.0},   # rows 1..2
    {"cut": 1, "measured_min_mm": 1.0, "command_min_mm": 2.0},   # rows 3..4
]


def test_the_minima_are_per_cut_measured_and_commanded_over_each_cuts_window():
    assert P.cut_clearance_minima(ROWS) == EXPECTED


def test_a_window_with_no_finite_value_gives_none():
    rows = [{"cut": 0, "clear_mm": float("nan")}, {"cut": 1, "clear_mm": 3.0, "clear_cmd_mm": 4.0}]
    out = P.cut_clearance_minima(rows)
    assert out[0] == {"cut": 0, "measured_min_mm": None, "command_min_mm": None}
    assert out[1] == {"cut": 1, "measured_min_mm": 3.0, "command_min_mm": 4.0}


def _minima_mutant(old, new):
    """cut_clearance_minima and its helper, with one line replaced (the module itself is not run)."""
    import ast as _ast

    text = (ROOT / "scripts" / "cutting" / "tofu_policy_episodes.py").read_text(encoding="utf-8")
    assert text.count(old) == 1, f"the mutant anchor is not unique: {old!r}"
    tree = _ast.parse(text.replace(old, new))
    keep = [n for n in tree.body if isinstance(n, _ast.FunctionDef) and n.name in ("cut_clearance_minima", "_min_or_none")]
    ns = {"np": np}
    exec(compile(_ast.Module(body=keep, type_ignores=[]), "mutant", "exec"), ns)  # noqa: S102 - the mutant's two functions
    return ns["cut_clearance_minima"]


def test_mutant_measured_and_commanded_swapped_is_caught():
    swapped = _minima_mutant('"measured_min_mm": _min_or_none(r.get("clear_mm") for r in window)',
                             '"measured_min_mm": _min_or_none(r.get("clear_cmd_mm") for r in window)')
    assert swapped(ROWS) != EXPECTED


def test_mutant_window_one_row_too_long_is_caught():
    longer = _minima_mutant("hi = first[order[i + 1]] if i + 1 < len(order) else len(rows)",
                            "hi = first[order[i + 1]] + 1 if i + 1 < len(order) else len(rows)")
    assert longer(ROWS) != EXPECTED


def test_mutant_window_from_the_cut_s_next_row_is_caught():
    later = _minima_mutant("window = rows[first[c]:hi]", "window = rows[first[c] + 1:hi]")
    assert later(ROWS) != EXPECTED


def test_mutant_window_running_to_the_end_is_caught():
    whole = _minima_mutant("hi = first[order[i + 1]] if i + 1 < len(order) else len(rows)", "hi = len(rows)")
    assert whole(ROWS) != EXPECTED


# ---- the reach the slip is checked against: the measured edge along its own direction from the cut's centre ----

def test_the_reach_is_the_edge_s_extent_along_the_blade_from_the_centre():
    rows = [{"edge_x": 0.10 - 0.005, "edge_y": 0.20}, {"edge_x": 0.10 + 0.0049, "edge_y": 0.20}, {"edge_x": float("nan"), "edge_y": 0.2}]
    least, greatest = P.slip_reach(rows, (0.10, 0.20), (1.0, 0.0))
    assert least == pytest.approx(-0.005) and greatest == pytest.approx(0.0049)
    assert P.slip_reach([], (0.1, 0.2), (1.0, 0.0)) is None


# ---- the command's clearance is the hand command's knife, not the measured one ----

def test_the_command_clearance_is_taken_from_the_hand_command_through_the_knife_in_the_hand(monkeypatch):
    run = P.EpisodeRun.__new__(P.EpisodeRun)  # an EpisodeRun without the simulator: the attributes step() reads
    run.arm = SimpleNamespace()
    run.rows, run.rec, run.cmd_steps, run.tracker, run.mount_check = [], None, None, None, None
    run.overview_every, run.edge_min, run.S, run.W = 0, math.inf, np.eye(4), np.eye(4)
    run.knife_in_link = None
    run.K_in_E = np.eye(4)  # the knife sits at the hand's origin
    run.board_top = lambda xy: 0.0
    run.edge_knife = SimpleNamespace(lowest_edge_point=lambda p, n: np.asarray(p.origin) + np.array([0.0, 0.0, -0.01]))
    measured = np.eye(4)
    measured[2, 3] = 0.050  # the knife's body: 5 cm up, so its edge is 4 cm up
    monkeypatch.setattr(P.T.Run, "step", lambda self, E_cmd, gripper, K_cmd=None, extra=None: (self.rows.append({}), measured)[1])
    E_cmd = np.eye(4)
    E_cmd[2, 3] = 0.030  # the hand's command: 3 cm up, so the commanded edge is 2 cm up
    run.step(E_cmd, None)
    assert run.rows[-1]["clear_mm"] == pytest.approx(40.0, abs=1e-6)
    assert run.rows[-1]["clear_cmd_mm"] == pytest.approx(20.0, abs=1e-6)


# ---- --mode dice on the ElRobot: open since the knife height cap (elrobot_zcap) and the tofu spot are wired; the policy stays refused ----

def test_the_elrobot_dice_reaches_the_environment_and_the_policy_stays_refused(tmp_path, base_file, capsys):
    from onearm_generator_harness import Stop, run_to_environment
    from test_onearm_elrobot_generator import _argv

    built = []

    def environment(configs):
        built.append(configs)
        raise Stop()

    generator = ROOT / "scripts" / "cutting" / "tofu_policy_episodes.py"
    for extra in (["--mode", "dice"], ["--mode", "dice", "--dice-plan-only"]):
        argv = _argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base_file), *extra)
        run_to_environment(generator, argv, name="gen_dice_open", environment=environment)
    assert len(built) == 2, "the ElRobot dice must reach the environment (a base file without z_cap_m: no cap, no rule file)"
    argv = _argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base_file), "--mode", "policy")
    with pytest.raises(SystemExit):
        run_to_environment(generator, argv, name="gen_policy_refused", environment=environment)
    assert "--mode expert or --mode dice" in capsys.readouterr().err
    assert len(built) == 2, "the ElRobot policy run must not reach the environment"
