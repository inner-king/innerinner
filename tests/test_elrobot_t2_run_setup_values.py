# SPDX-License-Identifier: Apache-2.0
"""The V1 setup values the copy gives the run's setup (scripts/elrobot/twoarm/episode_t2.py, the run setup block), on CPU: the input record names the
environment (t2_finish.input_record_of), the controller is an empty dict that passes RunState, the judge's thresholds are the whole T2 table, and a
press that is off ("press_off") does not stop the outcome."""

import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_finish as FT  # noqa: E402
import t2_record as REC  # noqa: E402
import tofu_outcome_t2 as OUT  # noqa: E402
import tofu_thresholds_t2 as TT2  # noqa: E402
from t2_synthetic_run import synthetic  # noqa: E402


def test_the_input_record_names_the_data_path_and_says_when_it_is_not_set(monkeypatch, tmp_path):
    guard = {"kept": [], "robot_pins": {}}
    rec = FT.input_record_of(guard, environ={"OMNIGIBSON_DATA_PATH": str(tmp_path)})
    assert rec["asset_identity"] == guard
    assert rec["input_environment"]["OMNIGIBSON_DATA_PATH"] == str(tmp_path)
    assert rec["input_environment"]["OMNIGIBSON_DATA_PATH_realpath"] == str(tmp_path.resolve())
    assert rec["input_environment"]["python"] == sys.version.split()[0]
    unset = FT.input_record_of(guard, environ={})
    assert unset["input_environment"]["OMNIGIBSON_DATA_PATH"] == "not set"
    assert unset["input_environment"]["OMNIGIBSON_DATA_PATH_realpath"] == "not set"


def test_an_empty_controller_passes_the_run_check_and_is_recorded_as_empty():
    run = synthetic(controller_params={}, cut_force_basis="coupler_wrench")  # RunState's check runs in synthetic (RS.new)
    ep, _arr = REC.build_episode_record(run)
    assert ep["thresholds"]["controller"] == {} and ep["press_controller"] == {}
    assert ep["cut_force_basis"] == "coupler_wrench"


def test_the_judge_thresholds_are_the_whole_t2_table():
    assert isinstance(TT2.THRESHOLDS_T2, dict) and len(TT2.THRESHOLDS_T2) > 0
    run = synthetic(thresholds_judge=dict(TT2.THRESHOLDS_T2))
    ep, _arr = REC.build_episode_record(run)
    assert ep["thresholds"]["judge"] == dict(TT2.THRESHOLDS_T2)


def test_a_press_that_is_off_does_not_stop_the_outcome():
    """V1 has no press: its stage is "press_off", and the run stopped with no stop word. The outcome must still evaluate to the end (its verdict
    is for the judge; the stage is a record value the judge reads only for a press stop)."""
    run = synthetic(press_stage_reached="press_off", stopped=None)
    ep, _arr = REC.build_episode_record(run)
    facts = REC.facts_from_record(ep)
    verdict = OUT.evaluate_outcome_t2(facts)
    assert "success" in verdict
