# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-text checks of the runner's blade-edge wiring (scripts/elrobot/twoarm/episode_tofu.py, coder 2, 2026-11-14; the code lead's request
for the edge_axis declaration). The knife is built from a copy of knife_asset.CUTTING_SPEC, the first refresh is followed by a check that the
blade's edge is the declared one (SystemExit otherwise, with the value in the reason), and the cutting_rule json block names the edge fields.
The declaration itself is checked on the CPU: the spec's (1, 0, 0) is the straight edge, with the source "declared"."""

from pathlib import Path

import numpy as np

from simfoundry.cutting import cut_checks, knife_asset

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"


def _src():
    return (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")


def test_the_knife_is_built_from_a_copy_of_the_cutting_spec_and_the_runner_types_no_axis():
    src = _src()
    assert "from simfoundry.cutting import knife_asset" in src
    assert "cutting=dict(knife_asset.CUTTING_SPEC)" in src
    assert "1.0, 0.0, 0.0" not in src and "(1, 0, 0)" not in src  # the axis lives in knife_asset.py only
    assert '"edge_axis": ' not in src  # the runner never writes a declaration; it reads the rule's edge_fields output, which is a read only


def test_the_first_refresh_is_followed_by_the_declared_edge_check_that_stops_the_episode():
    src = _src()
    refresh = src.index("scene.transition_rule_api.refresh_all_rules()")
    begin = src.index("# --- 두부 전용 begin: knife edge check ---")
    end = src.index("# --- 두부 전용 end: knife edge check ---")
    block = src[begin:end]
    assert refresh < begin < end  # right after the refresh the rule has read the blade in
    assert "cut_rule.edge_fields(knife)" in block
    assert 'edge_fields["edge_axis_source"] != "declared"' in block
    assert "raise SystemExit(" in block
    assert "{edge_fields}" in block and "rule.cutting_spec(knife)" in block  # the reason names both values that decide it
    assert end < src.index("# --- 두부 전용 begin: knife contact log ---")  # before the contact log and the settle


def test_the_cutting_rule_json_names_the_edge_fields():
    src = _src()
    start = src.index('"cutting_rule": {')
    end = src.index('"sustain_s": rule.SETTINGS.sustain_s', start)
    assert "**cut_rule.edge_fields(knife)" in src[start:end]


def test_the_declared_spec_is_the_straight_edge_with_source_declared():
    axis, source = cut_checks.edge_direction(None, dict(knife_asset.CUTTING_SPEC).get("edge_axis"))
    assert source == "declared"
    np.testing.assert_allclose(axis, [1.0, 0.0, 0.0])
