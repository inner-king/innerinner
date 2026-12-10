# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the outcome's thresholds (scripts/elrobot/twoarm/tofu_thresholds.py, OUTCOME spec section 5): the values are the design's,
they are the values the spec's table names, and each one that a module already defines (knife_blade, effort_model, press_gates, press_checks)
is equal to that module's constant. A value kept in two places fails here if the two drift apart.
"""

import json
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import tofu_thresholds as th  # noqa: E402


def test_the_design_values_are_the_spec_table():
    T = th.THRESHOLDS
    assert T["knife_not_down_mm"] == 2.0
    assert T["board_dig_mm"] == -1.0
    assert T["board_moved_mm"] == 2.0
    assert T["knife_mount_drift_mm"] == 0.5 and T["knife_mount_drift_deg"] == 0.5
    assert T["after_gate_push_mm"] == 1.0 and T["after_gate_push_deg"] == 1.0
    assert T["piece_fraction_min"] == 0.20
    assert T["thickness_tol_mm"] == 2.0
    assert T["torque_at_cap_run_steps"] == 12
    assert T["torque_cap_Nm"] == 2.94 and T["torque_cap_eps_Nm"] == 1e-6
    assert T["visual_penetration_mm"] == 0.0
    assert T["bolster_clearance_mm"] == 0.0


def test_the_values_a_module_already_defines_are_equal_to_its_constant():
    import effort_model
    import knife_blade
    import press_checks
    import press_gates
    assert th.THRESHOLDS["knife_not_down_mm"] == knife_blade.KNIFE_NOT_DOWN_MM
    assert th.THRESHOLDS["torque_cap_Nm"] == effort_model.TORQUE_LIMIT_NM
    G = th.GATE_RECORD
    assert G["MOVE_TOL_MM"] == press_gates.MOVE_TOL_MM
    assert G["YAW_TOL_DEG"] == press_gates.YAW_TOL_DEG
    assert G["NORMAL_TOL_DEG"] == press_gates.NORMAL_TOL_DEG
    assert G["JOINT_LIMIT_TOL_RAD"] == press_gates.JOINT_LIMIT_TOL_RAD
    assert G["JOINT_LIMIT_RUN_STEPS"] == press_gates.JOINT_LIMIT_RUN_STEPS
    assert G["IN_RANGE_FRACTION"] == press_checks.IN_RANGE_FRACTION


def test_as_dict_is_a_plain_copy_that_the_json_can_hold():
    d = th.as_dict()
    assert d == th.THRESHOLDS and d is not th.THRESHOLDS
    d["board_moved_mm"] = 99.0  # the caller's copy must not change the module's values
    assert th.THRESHOLDS["board_moved_mm"] == 2.0
    json.dumps(th.as_dict())


def test_the_camera_values_are_the_coordinators_and_research_3s_condition_9():
    T = th.THRESHOLDS
    assert T["camera_black_mean"] == 5.0 and T["camera_flat_std"] == 10.0
    assert T["camera_occluded_channel_max"] == 5 and T["camera_occluded_fraction"] == 0.05
    assert T["camera_bad_frames_max"] == 0
