# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the runner's drive settings (scripts/elrobot/twoarm/drive_settings.py, coder 2, 2026-11-14): the armature from
ARM_ARMATURE (default 0.01 kg·m², zero allowed for the old behaviour), the solver position count from SOLVER_POS_ITER (default 32),
and the json blocks that name the estimate and the known artefact."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "drive_settings", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "drive_settings.py")
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)


@pytest.mark.parametrize("value", [None, "", "   "])
def test_unset_or_blank_armature_is_the_p6_default(value):
    assert ds.resolve_armature(value) == pytest.approx(0.01)


def test_zero_is_allowed_for_the_old_behaviour():
    assert ds.resolve_armature("0") == 0.0


def test_a_value_is_read():
    assert ds.resolve_armature("0.005") == pytest.approx(0.005)


@pytest.mark.parametrize("bad", ["x", "-0.01", "nan", "inf"])
def test_a_bad_armature_is_refused(bad):
    with pytest.raises(ValueError):
        ds.resolve_armature(bad)


def test_the_position_count_defaults_to_32_and_reads_a_whole_number():
    assert ds.resolve_pos_iter(None) == 32
    assert ds.resolve_pos_iter("128") == 128


@pytest.mark.parametrize("bad", ["0", "-1", "2.5", "x"])
def test_a_bad_position_count_is_refused(bad):
    with pytest.raises(ValueError):
        ds.resolve_pos_iter(bad)


@pytest.mark.parametrize("bad", ["0.1", "1000"])
def test_an_armature_above_the_probed_range_is_refused(bad):
    with pytest.raises(ValueError):
        ds.resolve_armature(bad)


def test_the_armature_cap_is_the_largest_value_the_probe_ran():
    assert ds.ARM_ARMATURE_MAX == pytest.approx(0.05)
    assert ds.resolve_armature("0.05") == pytest.approx(0.05)


@pytest.mark.parametrize("bad", ["256", "1000"])
def test_a_position_count_above_the_probed_range_is_refused(bad):
    with pytest.raises(ValueError):
        ds.resolve_pos_iter(bad)


def test_the_position_cap_is_the_largest_count_the_probe_ran():
    assert ds.SOLVER_POS_ITER_MAX == 255
    assert ds.resolve_pos_iter("255") == 255


def test_the_armature_record_names_the_estimate_and_the_zero_artefact():
    rec0 = ds.armature_record(0.0, {"right": [0.0] * 7, "left": [0.0] * 7}, {"right": [0.0, 0.0], "left": [0.0, 0.0]})
    assert rec0["note"] == ds.ZERO_NOTE
    assert "estimate, not checked against a datasheet" in rec0["basis"]
    assert rec0["jaws_note"] == ds.JAWS_NOTE
    assert rec0["estimate_kg_m2"] == pytest.approx(0.012)


def test_a_nonzero_armature_has_no_zero_note():
    rec = ds.armature_record(0.01, {"right": [0.01] * 7, "left": [0.01] * 7}, {"right": [0.0, 0.0], "left": [0.0, 0.0]})
    assert rec["note"] is None and rec["set_kg_m2"] == pytest.approx(0.01)


def test_the_torque_note_says_the_record_is_motor_side_and_the_output_shaft_is_not_recorded():
    assert "motor-side" in ds.TORQUE_NOTE and "armature·q̈" in ds.TORQUE_NOTE and "not recorded" in ds.TORQUE_NOTE


def _reading(max_effort=2.94, stiffness=80.0, damping=5.0):
    return {"stiffness": stiffness, "damping": damping, "max_effort": max_effort}


def _drive(max_effort=2.94, jaw_effort=2.94):
    return {side: {**{jn: _reading(max_effort) for jn in ds.ARM_JOINTS},
                   "rev_motor_08_1": _reading(jaw_effort), "rev_motor_08_2": _reading(jaw_effort)}
            for side in ("left", "right")}


def test_a_readback_with_every_arm_joint_at_the_expected_effort_and_unchanged_passes():
    rec = ds.readback_record(_drive(), _drive())
    assert rec["arm_max_effort_ok"] is True and rec["unchanged"] is True
    assert rec["arm_max_effort_expected_N_m"] == pytest.approx(2.94)


def test_an_arm_joint_at_the_wrong_effort_at_the_end_fails_both_checks():
    end = _drive()
    end["right"]["rev_motor_03"]["max_effort"] = 2.9
    rec = ds.readback_record(_drive(), end)
    assert rec["arm_max_effort_ok"] is False and rec["unchanged"] is False


def test_a_changed_stiffness_is_not_unchanged_but_the_effort_check_still_passes():
    end = _drive()
    end["left"]["rev_motor_05"]["stiffness"] = 79.0
    rec = ds.readback_record(_drive(), end)
    assert rec["arm_max_effort_ok"] is True and rec["unchanged"] is False


def test_a_changed_jaw_is_recorded_but_not_checked():
    end = _drive()
    end["left"]["rev_motor_08_2"]["max_effort"] = 42.6
    rec = ds.readback_record(_drive(), end)
    assert rec["arm_max_effort_ok"] is True and rec["unchanged"] is True
    assert rec["end"]["left"]["rev_motor_08_2"]["max_effort"] == pytest.approx(42.6)


def test_a_joint_missing_from_either_reading_fails_both_checks():
    end = _drive()
    del end["left"]["rev_motor_05"]
    rec = ds.readback_record(_drive(), end)
    assert rec["arm_max_effort_ok"] is False and rec["unchanged"] is False


def test_the_effort_tolerance_is_a_micro_newton_metre():
    assert ds.readback_record(_drive(), _drive(max_effort=2.94 + 5e-7))["arm_max_effort_ok"] is True
    assert ds.readback_record(_drive(), _drive(max_effort=2.94 + 1e-5))["arm_max_effort_ok"] is False


def test_the_readback_record_is_json_serialisable():
    import json
    json.dumps(ds.readback_record(_drive(), _drive()))
