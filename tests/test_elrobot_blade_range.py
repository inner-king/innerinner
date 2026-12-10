# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the blade-axis range (the coordinator's decision of 2026-11-14: the tofu centre along the blade within ±7 mm of the cut
point). Since the outcome spec (2026-11-14, section 2, row 10) the range is a record, not a reason: bolster_risk_reasons has two reasons
(the clearance below zero, another knife shape touching the tofu), and the offset is written to the outcome's details.axis_offset_mm.
The tip-side clearance is recorded (tip_clearance_mm), not judged."""

import importlib.util
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))  # tofu_checks imports tofu_bolster, which lives beside it
_spec = importlib.util.spec_from_file_location("tofu_checks", TWOARM / "tofu_checks.py")
tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tc)


def test_the_decision_is_the_symmetric_seven_mm_range_and_it_is_only_a_record():
    assert tc.BLADE_AXIS_RANGE_MM == (-7.0, 7.0)
    with pytest.raises(TypeError):
        tc.bolster_risk_reasons(6.0, [], ["knife_blade"], axis_range_mm=(-7.0, 5.0))  # no axis argument any more


@pytest.mark.parametrize("clearance", [0.0, 5.0])
def test_a_blade_axis_offset_outside_the_range_is_not_a_bolster_risk_reason(clearance):
    # the offset is 7.01 mm outside the decision's range: the reasons do not see it (it goes to the outcome's details)
    assert tc.bolster_risk_reasons(clearance, [], ["knife_blade"]) == []
