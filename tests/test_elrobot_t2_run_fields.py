# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The RunState field lists (t2_run_state: required, optional, conditional) and the checks a runner's facts go through (coder 1, 2026-11-15).

The synthetic run (tests/t2_synthetic_run.py) is the reference table: every required field is given there. The checks take any sources of
names (a loop's fields, a facts dict's keys) and say which required field none of them gives, and which name is not a RunState field.
"""

import dataclasses
import sys
from pathlib import Path


TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_record as R  # noqa: E402
import t2_run_state as RS  # noqa: E402
from t2_synthetic_run import synthetic  # noqa: E402

#: RunState field -> the top-level record key that carries it (the names differ where the record summarises the field).
RECORD_KEY_OF = {
    "vis_shell_min_step_mm": "visual_penetration",
    "vis_particle_min_step_mm": "visual_penetration",
    "vis_part_step": "visual_penetration",
    "knife_drift_tick_mm": "knife_mount_drift",
    "knife_drift_tick_deg": "knife_mount_drift",
    "torque_cap_steps": "torque_at_cap",
    "joint_limit_failed": "joint_limit",
    "board_pose_tick": "board",
    "blade_min_z_mm": "blade_edge_min_mm",
    "two_arm_gap_step_mm": "two_arm_gap",
    "mpm_step_wall_ms": "mpm_step_ms",
    "tick_names": "tick_names",
}


def _given(run):
    return {f.name for f in dataclasses.fields(RS.RunState) if getattr(run, f.name) is not RS.UNSET}


def test_the_required_fields_are_the_req_and_null_ones_and_the_tri_field_is_not_among_them():
    required = RS.required_fields()
    assert len(required) == 51  # 59 less the seven post-run reads and batch_sha256, which became optional (a failed read, or no batch, leaves its key out)
    assert not required & {"board_physx_top_mm", "n_cuts", "wall_region_hits", "ligament_mm", "connected_pieces",
                           "smallest_piece_frac", "small_piece_thickness_mm", "batch_sha256"}
    assert {"layout_sha256", "cart_sha256"} <= required
    assert {"n_steps", "tick_names", "knife_force_meas_N", "begin_cut_commanded_step"} <= required
    assert "begin_cut_observed_step" not in required and "pose_error" not in required


def test_the_synthetic_run_gives_every_required_field():
    run = synthetic()
    assert RS.required_fields() <= _given(run)


def test_an_unfilled_required_field_is_named_and_a_full_source_leaves_none():
    run = synthetic()
    assert RS.unfilled_required(_given(run)) == []
    assert RS.unfilled_required(_given(run) - {"knife_force_meas_N"}) == ["knife_force_meas_N"]
    assert RS.unfilled_required() == sorted(RS.required_fields())


def test_a_loop_and_a_facts_source_together_cover_the_required_fields_when_each_gives_its_half():
    names = sorted(RS.required_fields())
    loop, facts = names[: len(names) // 2], names[len(names) // 2:]
    assert RS.unfilled_required(loop, facts) == []
    assert RS.unfilled_required(loop) == facts


def test_a_name_that_is_not_a_runstate_field_is_reported_as_unknown():
    assert RS.unknown_names(["n_steps", "shell_min_step"], ["knife_force_meas_N"]) == ["shell_min_step"]
    assert RS.unknown_names(sorted(RS.field_specs())) == []


def test_the_conditional_notes_name_optional_fields_and_the_tri_field_is_conditional():
    specs = RS.field_specs()
    for name in RS.CONDITIONAL_NOTES:
        assert name in specs and specs[name][0] == "opt", name
    assert RS.conditional_fields() == frozenset({"begin_cut_observed_step"}) | frozenset(RS.CONDITIONAL_NOTES)


def test_each_mapped_field_is_carried_by_its_record_key():
    ep, _arr = R.build_episode_record(synthetic())
    for field, key in RECORD_KEY_OF.items():
        assert field in RS.field_specs(), field
        assert key in ep, (field, key)
