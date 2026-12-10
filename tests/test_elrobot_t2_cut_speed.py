# SPDX-License-Identifier: Apache-2.0
"""The V1 cut speed (scripts/elrobot/twoarm/t2_cut_speed.py) and its three uses in the copy, on CPU.

The variable has no default: a missing, empty, non-numeric or other value refuses the run (before physics, the copy's env block). The two speeds
give the planned steps the report expects (0.075 m/s: 1824; 0.030 m/s: 1896); the copy passes the speed to v1_plan, sets the setup's v_cut_m_s from
it, and builds the cut plan's rows at that speed (text checks of the copy: a mutant that puts a constant or the speed-independent rows back fails)."""

import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
COPY = TWOARM / "episode_t2.py"
sys.path.insert(0, str(TWOARM))
import t2_cut_speed as CS  # noqa: E402


@pytest.mark.parametrize("environ", [{}, {"V_CUT_M_S": ""}, {"V_CUT_M_S": "   "}])
def test_a_missing_or_empty_speed_is_refused_and_there_is_no_default(environ):
    with pytest.raises(CS.CutSpeedError, match="not set"):
        CS.from_env(environ)


@pytest.mark.parametrize("raw", ["0.05", "0.0300000001", "0.1", "fast", "nan"])
def test_a_speed_that_is_not_a_v1_speed_is_refused(raw):
    with pytest.raises(CS.CutSpeedError):
        CS.from_env({"V_CUT_M_S": raw})


@pytest.mark.parametrize("raw, expected", [("0.075", 0.075), ("0.03", 0.030), ("0.030", 0.030), (" 0.075 ", 0.075)])
def test_the_two_v1_speeds_are_returned_as_the_constant(raw, expected):
    assert CS.from_env({"V_CUT_M_S": raw}) == expected


def test_the_copy_reads_the_speed_before_the_simulator_is_imported():
    """The refusal is at the copy's top level (its env block, before the simulator's import), so no physics can start before it."""
    text = COPY.read_text(encoding="utf-8")
    guard = text.index("t2_cut_speed.from_env(os.environ)")
    first_sim = text.index("import omnigibson as og")
    assert guard < first_sim
    assert "except t2_cut_speed.CutSpeedError as _speed_err:" in text and "raise SystemExit(str(_speed_err))" in text


def test_the_copy_passes_the_speed_to_both_plans_sets_the_setup_and_builds_the_cut_rows_at_it():
    text = COPY.read_text(encoding="utf-8")
    assert text.count("v1_plan(kin_robot, T_G_KNIFE, v_cut_m_s=V_CUT_M_S)") == 2  # the press plan and the ports' plan
    assert '"v_cut_m_s": V_CUT_M_S' in text and '"v_cut_m_s": t2_knife_path.V_CUT_DEFAULT_M_S' not in text
    assert "t2_knife_path.plan_rows_for_speed(press_rows_top, press_names_top, V_CUT_M_S, robot=kin_robot, T_knife=T_G_KNIFE)" in text
    assert '"rows": cut_rows, "names": cut_names' in text


@pytest.mark.skipif(not (TWOARM.parent.parent.parent / "tests").exists(), reason="repository layout")
def test_the_two_speeds_have_the_report_s_planned_steps():
    """Each speed's planned physics steps (the phases' ticks times 12) are the report's plan_steps: 1824 at 0.075 m/s, 1896 at 0.030 m/s."""
    import elrobot_kin as ek
    import t2_episode_loop as EL
    import t2_knife_path as KP
    import t2_v1_report as RP

    try:
        robot, T_knife = ek.Robot(), KP.load_t_knife()
    except Exception as exc:  # the robot and the knife mount are pinned files: a machine without them skips
        pytest.skip(f"the robot or the knife mount is not on this machine: {type(exc).__name__}: {exc}")
    for speed, steps in ((0.075, 1824), (0.030, 1896)):
        phases, _rows = EL.v1_plan(robot, T_knife, v_cut_m_s=speed)
        counted = sum(n for _code, _name, n in phases) * 12
        assert counted == RP.plan_steps(speed) == steps


def test_the_record_holds_the_speed_the_run_was_made_at():
    """The record's v_cut_m_s is the run's speed (the judge picks the reference and the expected steps by it): the value the setup gave."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import t2_record as REC
    from t2_synthetic_run import synthetic

    for speed in CS.ALLOWED_M_S:
        ep, _arr = REC.build_episode_record(synthetic(v_cut_m_s=speed))
        assert ep["v_cut_m_s"] == speed
