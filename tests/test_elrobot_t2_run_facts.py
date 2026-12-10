# SPDX-License-Identifier: Apache-2.0
"""The runner's facts mapped from the simple readings (scripts/elrobot/twoarm/t2_run_facts.py), on CPU with no simulator.

The round trip: a run's facts are cut into readings the way the copy's reading code gives them, mapped back, and compared element by element.
The completeness check: every required RunState field is either a loop field, a facts key, or one the assembly always fills (record_errors,
coupling_blown). A reading of the wrong shape, an unknown or missing reading, and a NaN flag that must stay NaN are each refused or kept.
"""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_run_assemble as A  # noqa: E402
import t2_run_facts as F  # noqa: E402
import t2_run_state as RS  # noqa: E402
from t2_synthetic_run import N, synthetic  # noqa: E402
from test_elrobot_t2_run_assemble_values import _loop  # noqa: E402

ASSEMBLY_FILLS = {"record_errors", "coupling_blown"}  # the assembly always sets these (from the facts and the loop)


def _runner_facts():
    """The synthetic run's facts without the loop's fields (the runner's own values)."""
    base = synthetic()
    return {f.name: getattr(base, f.name) for f in dataclasses.fields(RS.RunState)
            if getattr(base, f.name) is not RS.UNSET and f.name not in A.LOOP_FIELDS}


def _readings(facts):
    """The readings of a run, cut from its facts the way the copy's reading code gives them."""
    return {
        "n_steps": N,
        "setup": {k: v for k, v in facts.items() if k in F.SETUP_FIELDS},
        "camera_stats": facts["camera_stats"],
        "scene": {"background_collider": facts.get("background_collider")},
        "board": {"top_rig_m": facts["board_top_rig_m"], "plane_mpm_mm": facts["board_plane_mpm_mm"],
                  "physx_top_mm": facts["board_physx_top_mm"]},
        "cut": {key: facts.get(field) for key, (field, _kind) in F.CUT_READINGS.items()},  # the piece reads absent from the synthetic run: None
        "step": {"step_t_s": facts["step_t_s"], "blade_low_mm": facts["blade_min_z_mm"], "knife_pos_m": facts["knife_pos_m"],
                 "knife_quat_xyzw": facts["knife_quat_xyzw"], "arm_collision": facts["arm_collision_flag_steps"],
                 "arm_scene_contact": facts["arm_scene_contact_steps"], "knife_background_hits": facts["knife_background_hits_steps"]},
        "tick": {"knife_drift_mm": facts["knife_drift_tick_mm"], "knife_drift_deg": facts["knife_drift_tick_deg"],
                 "force_balance_residual_N": facts["force_balance_residual_tick_N"]},
    }


def test_the_readings_round_trip_to_the_synthetic_facts_element_by_element():
    facts = _runner_facts()
    back = F.facts_from_readings(_readings(facts))
    for field, value in back.items():
        if field == "setup":
            continue
        if field not in facts:  # a piece read the synthetic run does not carry: the readings give it as not read (NaN), like the other float reads
            assert np.isnan(value), field
            continue
        original = facts[field]
        if isinstance(original, np.ndarray):
            np.testing.assert_array_equal(np.asarray(value), original, err_msg=field)
        elif field == "camera_stats":
            assert set(value) == set(original)
            for cam in original:
                np.testing.assert_array_equal(value[cam]["bad_tick_flags"], np.asarray(original[cam]["bad_tick_flags"], dtype=bool))
        else:
            assert value == original, field


def test_the_facts_are_the_runner_fields_only_and_every_required_field_has_a_source():
    facts = F.facts_from_readings(_readings(_runner_facts()))
    assert not (set(facts) & A.LOOP_FIELDS)  # the loop gives its own fields
    assert RS.unfilled_required(A.LOOP_FIELDS, facts, ASSEMBLY_FILLS) == []  # coder 1's check: nothing required is left without a source
    assert RS.unknown_names(A.LOOP_FIELDS, facts) == []  # no key that is not a RunState field


def test_the_facts_with_the_loop_build_a_validated_run_state():
    facts = F.facts_from_readings(_readings(_runner_facts()))
    run = A.assemble_run_state(_loop(), facts)
    assert run.n_steps == N and run.knife_pos_m.shape == (N, 3) and run.knife_quat_xyzw.shape == (N, 4)
    assert run.board_top_rig_m == _runner_facts()["board_top_rig_m"] and run.n_cuts == 1


def test_a_flag_that_was_not_read_stays_nan_and_is_not_zero():
    readings = _readings(_runner_facts())
    readings["step"]["arm_collision"] = np.array([np.nan] + [0.0] * (N - 1))
    facts = F.facts_from_readings(readings)
    assert np.isnan(facts["arm_collision_flag_steps"][0]) and facts["arm_collision_flag_steps"][1] == 0.0


def test_an_unknown_reading_is_refused_so_a_typo_cannot_drop_a_value():
    readings = _readings(_runner_facts())
    readings["step"]["blade_low_mmm"] = readings["step"].pop("blade_low_mm")  # a misspelt step reading: the key is now unknown
    with pytest.raises(F.ReadingError):
        F.facts_from_readings(readings)
    readings = _readings(_runner_facts())
    readings["extra"] = 1
    with pytest.raises(F.ReadingError, match="unknown readings"):
        F.facts_from_readings(readings)


def test_a_missing_top_level_reading_is_refused():
    readings = _readings(_runner_facts())
    del readings["cut"]
    with pytest.raises(F.ReadingError, match="missing readings"):
        F.facts_from_readings(readings)


def test_a_reading_of_the_wrong_length_is_refused():
    readings = _readings(_runner_facts())
    readings["step"]["knife_pos_m"] = readings["step"]["knife_pos_m"][:-1]  # one step short
    with pytest.raises(F.ReadingError, match="knife_pos_m"):
        F.facts_from_readings(readings)
    readings = _readings(_runner_facts())
    readings["tick"]["knife_drift_mm"] = np.zeros(N)  # per step, not per tick
    with pytest.raises(F.ReadingError, match="knife_drift_mm"):
        F.facts_from_readings(readings)


def test_a_setup_name_that_is_not_a_runner_field_is_refused_and_a_loop_field_is_one():
    readings = _readings(_runner_facts())
    readings["setup"]["stopped"] = "gate"  # a loop field: the runner does not set it
    with pytest.raises(F.ReadingError, match="setup names"):
        F.facts_from_readings(readings)


def test_a_run_length_that_is_not_whole_ticks_is_refused():
    readings = _readings(_runner_facts())
    readings["n_steps"] = N - 1
    with pytest.raises(F.ReadingError, match="multiple of 12"):
        F.facts_from_readings(readings)


def test_a_camera_without_its_six_keys_is_refused():
    readings = _readings(_runner_facts())
    readings["camera_stats"]["front"] = {k: v for k, v in readings["camera_stats"]["front"].items() if k != "flat"}
    with pytest.raises(F.ReadingError, match="camera front"):
        F.facts_from_readings(readings)


def test_the_scene_reading_maps_the_background_collider_and_an_absorbed_one_leaves_its_key_out():
    readings = _readings(_runner_facts())
    readings["scene"] = {"background_collider": {"visual_only": True, "collision_prims": 0}}
    facts = F.facts_from_readings(readings)
    assert facts["background_collider"] == {"visual_only": True, "collision_prims": 0}
    assert "background_collider" not in F.SETUP_FIELDS  # a reading now, not the runner's setup
    readings["scene"] = {"background_collider": None}  # the reading raised: the key is left out, the item INCONCLUSIVE
    assert "background_collider" not in F.facts_from_readings(readings)


def test_a_malformed_background_collider_is_refused():
    readings = _readings(_runner_facts())
    readings["scene"] = {"background_collider": {"visual_only": True}}
    with pytest.raises(F.ReadingError, match="background_collider has keys"):
        F.facts_from_readings(readings)
    readings["scene"] = {"background_collider": {"visual_only": "yes", "collision_prims": 0}}
    with pytest.raises(F.ReadingError, match="visual_only must be a bool"):
        F.facts_from_readings(readings)
    readings["scene"] = {"background_collider": {"visual_only": True, "collision_prims": -1}}
    with pytest.raises(F.ReadingError, match="collision_prims must be"):
        F.facts_from_readings(readings)


def test_an_absorbed_camera_reading_is_nan_for_every_camera_and_the_run_state_still_builds():
    """A camera reading that raised (None) keeps RunState's keys and flag length, so the run still builds; every count and flag is NaN, and the
    flags stay float: a bool cast of NaN would read every tick as bad (the 7b trap)."""
    readings = _readings(_runner_facts())
    readings["camera_stats"] = None
    facts = F.facts_from_readings(readings)
    ticks = N // 12  # 12 physics steps per tick
    for cam in RS.CAMERAS:
        stats = facts["camera_stats"][cam]
        assert set(stats) == set(RS.CAMERA_KEYS)
        assert all(np.isnan(stats[key]) for key in RS.CAMERA_KEYS if key != "bad_tick_flags")
        assert stats["bad_tick_flags"].shape == (ticks,) and np.isnan(stats["bad_tick_flags"]).all()
    run = A.assemble_run_state(_loop(), facts)
    assert run.camera_stats["wrist_left"]["bad_tick_flags"].dtype == float
