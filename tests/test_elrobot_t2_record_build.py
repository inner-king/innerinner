# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""build_episode_record (scripts/elrobot/twoarm/t2_record.py) and its RunState (t2_run_state.py), W6c stage 2, coder 1, 2026-11-15.

CPU only and synthetic: each run's facts are made here with known numbers, so each record key can be checked against the number it
should be. The key test reads the schema snapshot in tests/fixtures/t2_schema/ (its SOURCE.md names the original and its hash).
"""

import dataclasses
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import press_gates as pg  # noqa: E402
import t2_record as R  # noqa: E402
import t2_visual_probe as V  # noqa: E402
import t2_run_state as RS  # noqa: E402

SCHEMA_COPY = Path(__file__).resolve().parent / "fixtures" / "t2_schema" / "T2_RECORD_SCHEMA_ko.md"
from t2_synthetic_run import (N, T, TICK_NAMES, POSE_ERROR, _knife_record, _gap_measured, _gap_planned, synthetic)



RIG_Z_M = 0.07104  # the rig's z shift in the kitchen (the cart's placement): kitchen = rig + t

def build(**changes):
    return R.build_episode_record(synthetic(**changes), rig_z_m=RIG_Z_M)


def _null_paths(obj, path=""):
    """The paths of every None in a record (a null in the json)."""
    if obj is None:
        return [path]
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in _null_paths(v, f"{path}.{k}" if path else k)]
    if isinstance(obj, (list, tuple)):
        return [p for i, v in enumerate(obj) for p in _null_paths(v, f"{path}[{i}]")]
    return []


#: The nulls the schema keeps as values (T2_RECORD_SCHEMA_ko.md §0): the stop and the cut command, the solver's plate, and a camera's
#: first and last bad tick when there is none.
NULL_VALUES = {"stopped", "stop_source", "begin_cut_commanded_step", "solver.plate", "camera_frames.front.first_bad_tick",
               "camera_frames.front.last_bad_tick", "camera_frames.wrist_left.first_bad_tick", "camera_frames.wrist_left.last_bad_tick",
               "camera_frames.wrist_right.first_bad_tick", "camera_frames.wrist_right.last_bad_tick"}


# -- the RunState: kinds, shapes and errors --------------------------------------------------------------------


def test_a_synthetic_run_is_valid_and_its_record_is_plain_json():
    ep, arr = build()
    json.dumps(ep, allow_nan=False)
    assert ep["ticks"] == T and ep["solver"]["particles_per_cell"] == 8
    assert all(isinstance(a, np.ndarray) for a in arr.values())


@pytest.mark.parametrize("name", ["episode_id", "seed", "board_top_rig_m", "step_advanced", "solver_plate_source", "stopped",
                                  "begin_cut_commanded_step", "solver_plate"])
def test_a_missing_required_or_null_field_raises_and_names_it(name):
    with pytest.raises(RS.RunStateError, match=name):
        RS.validate(dataclasses.replace(synthetic(), **{name: RS.UNSET}))


@pytest.mark.parametrize("name", ["episode_id", "board_top_rig_m", "slice_thickness_mm", "solver_plate_source"])
def test_a_none_in_a_required_field_raises(name):
    with pytest.raises(RS.RunStateError, match=name):
        build(**{name: None})


def test_none_is_a_value_for_stopped_begin_cut_commanded_step_and_solver_plate():
    ep, _ = build(begin_cut_commanded_step=None, stopped=None, solver_plate=None)
    assert "stopped" in ep and ep["stopped"] is None
    assert ep["begin_cut_commanded_step"] is None
    assert ep["solver"]["plate"] is None and ep["solver"]["plate_source"] == "private attribute sim._press"


def test_an_optional_field_set_to_none_takes_its_key_out():
    ep, _ = build(press_fk=None, background_collider=None, press_top_face_m=None)
    for key in ("press_fk_check", "background_collider"):
        assert key not in ep
    assert "press_depth_mm" not in ep and ep["sim_blown"] is False and "pose_error" not in ep


def test_a_nan_scalar_in_an_optional_field_takes_its_key_out_and_in_a_required_one_raises():
    ep, _ = build(bottom_layer_height_mm=math.nan)
    assert "bottom_layer_height_mm" not in ep
    with pytest.raises(RS.RunStateError, match="slice_thickness_mm"):
        build(slice_thickness_mm=math.nan)


# the seven post-run reads are optional (a failed read leaves its key out, and the run is still written)
@pytest.mark.parametrize("name, value, expected", [("ligament_mm", 0.25, 0.25), ("connected_pieces", 2, 2),
                                                   ("smallest_piece_frac", 0.4, 0.4), ("small_piece_thickness_mm", 2.5, 2.5),
                                                   ("wall_region_hits", 0, 0), ("n_cuts", 1, 1)])
def test_each_post_run_read_writes_its_key_when_measured(name, value, expected):
    ep, _ = build(**{name: value})
    assert ep[name] == pytest.approx(expected)


@pytest.mark.parametrize("name", ["ligament_mm", "connected_pieces", "smallest_piece_frac", "small_piece_thickness_mm",
                                  "wall_region_hits", "n_cuts"])
def test_each_post_run_read_leaves_its_key_out_when_it_failed_and_the_run_is_written(name):
    ep, _ = build(**{name: math.nan if name not in ("connected_pieces", "wall_region_hits", "n_cuts") else RS.UNSET})
    assert name not in ep
    assert ep["slice_thickness_mm"] == pytest.approx(5.0)  # the plan's thickness stays: the record is still written


# batch_sha256 is optional: a V1 episode has no batch, and the key is left out rather than a hash that names one
def test_a_batch_hash_is_written_when_the_run_has_a_batch():
    ep, _ = build(batch_sha256="e" * 64)
    assert ep["batch_sha256"] == "e" * 64


def test_a_run_with_no_batch_leaves_the_batch_key_out_and_is_still_written():
    ep, _ = build(batch_sha256=RS.UNSET)
    assert "batch_sha256" not in ep
    assert ep["layout_sha256"] == "c" * 64 and ep["cart_sha256"] == "d" * 64  # the layout and the cart are in every record
    assert ep["slice_thickness_mm"] == pytest.approx(5.0)


@pytest.mark.parametrize("name", ["layout_sha256", "cart_sha256"])
def test_the_layout_and_the_cart_hashes_are_still_required(name):
    with pytest.raises(RS.RunStateError, match=name):
        build(**{name: RS.UNSET})


# the counts stay integers and the measures stay floats through the json round trip (a float count would make the verdict's int check UNCHECKED)
def test_the_post_run_counts_are_json_integers_and_the_measures_are_json_floats():
    ep, _ = build(connected_pieces=2, wall_region_hits=0, n_cuts=1, ligament_mm=0.25, smallest_piece_frac=0.4,
                  small_piece_thickness_mm=2.5)
    back = json.loads(json.dumps(ep))
    for key, want in (("connected_pieces", 2), ("wall_region_hits", 0), ("n_cuts", 1)):
        assert type(back[key]) is int and back[key] == want, key
    for key in ("ligament_mm", "smallest_piece_frac", "small_piece_thickness_mm"):
        assert type(back[key]) is float, key


def test_a_failed_board_height_read_leaves_its_two_keys_out_and_keeps_the_plane():
    ep, _ = build(board_physx_top_mm=math.nan)
    assert "physx_top_mm" not in ep["board"] and "highest_point_mm" not in ep["board"]
    assert ep["board"]["plane_height_mm"] == pytest.approx(11.044)


def test_the_observed_cut_step_is_a_three_state_field():
    ep, _ = build(begin_cut_observed_step=RS.NOT_MEASURED)
    assert "begin_cut_observed_step" not in ep
    ep, _ = build(begin_cut_observed_step=None)
    assert ep["begin_cut_observed_step"] is None
    ep, _ = build(begin_cut_observed_step=37)
    assert ep["begin_cut_observed_step"] == 37


def test_the_step_and_tick_counts_must_agree():
    with pytest.raises(RS.RunStateError, match="multiple of 12"):
        synthetic(n_steps=145)
    with pytest.raises(RS.RunStateError, match="tick_names"):
        synthetic(tick_names=TICK_NAMES[:-1])
    with pytest.raises(RS.RunStateError, match="has 143 steps"):
        synthetic(knife_force_meas_N=np.zeros((N - 1, 3)))


def test_a_window_outside_the_steps_is_refused_and_an_r3b_window_must_hold_whole_ticks():
    with pytest.raises(RS.RunStateError, match="not inside the physics steps"):
        synthetic(pre_cut_window=(1, N + 1))
    with pytest.raises(RS.RunStateError, match="multiple of 12"):
        synthetic(r3b_descent_window=(37, 80))


def test_the_descent_window_must_lie_inside_the_phase_and_needs_its_complete_flag():
    with pytest.raises(RS.RunStateError, match="inside the R3b phase"):
        synthetic(r3b_descent_window=(13, 60), r3b_phase_window=(37, 120))
    with pytest.raises(RS.RunStateError, match="r3b_descent_complete"):
        synthetic(r3b_descent_complete=RS.UNSET)


def test_a_visual_window_needs_its_steps_and_a_camera_is_required():
    with pytest.raises(RS.RunStateError, match="visual_window needs"):
        synthetic(vis_shell_min_step_mm=RS.UNSET)
    cams = dict(synthetic().camera_stats)
    cams.pop("front")
    with pytest.raises(RS.RunStateError, match="exactly the cameras"):
        synthetic(camera_stats=cams)


def test_a_pose_error_with_no_count_is_refused_and_a_blown_reason_with_no_blow_is_refused():
    with pytest.raises(RS.RunStateError, match="count"):
        build(pose_error={"tool": "knife", "tools": ["knife"], "t": 1.0, "after_steps": 3}, ended_by="pose_error")
    with pytest.raises(RS.RunStateError, match="blew"):
        build(blown_reasons=["nonfinite_wrench"], coupling_blown=False)


# -- the keys and their numbers ---------------------------------------------------------------------------------


def test_a_pose_error_makes_sim_blown_true_with_its_reason_whatever_the_coupling_said():
    ep, _ = build(pose_error=POSE_ERROR, ended_by="pose_error", coupling_blown=False)
    assert ep["sim_blown"] is True and ep["sim_blown_reason"] == "pose_error"
    assert ep["pose_error"]["tool"] == "knife" and ep["pose_error"]["count"] == 3


def test_the_r3b_window_gives_its_ticks_and_the_max_of_the_measured_force_and_the_phase_is_separate():
    ep, _ = build()
    r3b = ep["r3b"]
    assert (r3b["first_step"], r3b["last_step"], r3b["ticks"], r3b["complete"]) == (37, 84, 4, True)
    force = synthetic().knife_force_meas_N
    assert r3b["max_force_N"] == pytest.approx(float(np.linalg.norm(force[36:84], axis=1).max()))
    assert ep["r3b_phase"] == {"first_step": 37, "last_step": 120, "ticks": 7}


def test_a_nan_inside_the_r3b_window_leaves_its_max_force_out():
    force = synthetic().knife_force_meas_N.copy()
    force[40] = np.nan
    ep, _ = build(knife_force_meas_N=force)
    assert "max_force_N" not in ep["r3b"] and ep["r3b"]["ticks"] == 4


def test_blade_force_is_the_mean_and_max_of_each_tick_and_the_downward_part_is_minus_fz():
    force = np.zeros((N, 3))
    force[:12, 2] = 3.0  # tick 0: |F| = 3 everywhere
    force[12:24, 2] = np.linspace(1.0, 2.0, 12)  # tick 1: mean 1.5, max 2
    ep, arr = build(knife_force_meas_N=force)
    assert arr["blade_force_tick_mean_N"][0] == pytest.approx(3.0)
    assert arr["blade_force_tick_mean_N"][1] == pytest.approx(1.5)
    assert arr["blade_force_tick_max_N"][1] == pytest.approx(2.0)
    assert arr["blade_force_tick_down_N"][0] == pytest.approx(-3.0)  # -F_z: an upward push (F_z > 0) is negative
    assert ep["blade_force_N"]["max"] == pytest.approx(3.0)


def test_a_press_depth_is_the_top_face_minus_the_plate_underside_centre_in_mm_down_positive():
    z = np.full(N, 0.0105)
    z[:12] = 0.0100  # tick 0: the plate underside is 1.0 mm below the top face (0.0110)
    ep, arr = build(plate_centre_m=np.column_stack([np.zeros(N), np.zeros(N), z]), press_top_face_m=0.0110)
    assert arr["press_depth_tick_mean_mm"][0] == pytest.approx(1.0)
    assert arr["press_depth_tick_mean_mm"][1] == pytest.approx(0.5)
    assert ep["press_depth_mm"]["max"] == pytest.approx(1.0)


def test_the_nominal_pressure_is_the_tick_mean_force_over_the_footprint_in_kpa():
    ep, arr = build(press_force_step_N=np.tile([0.0, 0.0, 0.5], (N, 1)))
    expected = 0.5 / (4 * 3.0e-3 * 9.4e-3) / 1000.0
    assert arr["press_pressure_tick_kpa"][0] == pytest.approx(expected)
    assert ep["press_pressure_nominal_kpa"]["mean"] == pytest.approx(expected)
    assert ep["press_force_N"]["mean_xyz"] == pytest.approx([0.0, 0.0, 0.5])


def test_the_solver_sideways_force_is_turned_into_the_kitchen_frame_by_the_solver_map():
    solver_xy = np.tile([1.0, 0.0], (N, 1))
    run = synthetic(press_tangential_solver_step_N=solver_xy)
    _, arr = R.build_episode_record(run)
    expected = R.tangential_to_world(solver_xy, run.solver_from_world)
    assert arr["press_tangential_step_N"].shape == (N, 2)
    assert np.allclose(arr["press_tangential_step_N"], expected)
    assert np.allclose(arr["press_tangential_solver_step_N"], solver_xy)


def test_the_knife_not_down_is_the_lowest_blade_point_over_the_whole_r3b_phase_including_the_hold():
    z = np.full(N, 5.0)
    z[100] = 0.4  # step 101: inside the phase's bottom hold (steps 37..120)
    ep, _ = build(blade_min_z_mm=z)
    assert ep["knife_not_down"]["min_mm"] == pytest.approx(0.4)
    assert ep["pre_cut_contact"]["min_edge_mm"] == pytest.approx(5.0)


def test_the_knife_mount_drift_takes_the_tick_of_its_largest_millimetre_and_that_ticks_phase():
    drift = np.zeros(T)
    drift[5] = 0.9
    ep, _ = build(knife_drift_tick_mm=drift)
    assert ep["knife_mount_drift"]["max_mm"] == pytest.approx(0.9)
    assert ep["knife_mount_drift"]["tick"] == 5 and ep["knife_mount_drift"]["phase"] == "R3b"


def test_the_after_gate_move_and_turn_are_taken_from_the_first_tick_of_the_window():
    centroid = np.tile([0.0, 0.0, 0.05], (T, 1))
    centroid[6] = [0.003, 0.004, 0.05]  # 5 mm from tick 4's centroid
    axis = np.tile([1.0, 0.0, 0.0], (T, 1))
    axis[7] = [0.0, 1.0, 0.0]  # 90 degrees from tick 4's axis
    ep, _ = build(food_centroid_tick_m=centroid, food_axis_tick=axis)
    assert ep["after_gate"]["centroid_move_mm"] == pytest.approx(5.0)
    assert ep["after_gate"]["axis_turn_deg"] == pytest.approx(90.0)
    assert ep["after_gate"]["first_tick"] == 4 and ep["after_gate"]["last_tick"] == 9


def test_the_visual_penetration_takes_the_two_minima_and_the_phase_of_the_smaller_and_the_part_only_from_the_shell():
    part_mm = np.full(N, 2.0)
    part_mm[50] = 0.2  # step 51: tick 4, phase R3b
    parts = np.array(["left:jaw"] * N, dtype="<U16")
    parts[50] = "right:knife"
    ep, _ = build(vis_particle_min_step_mm=part_mm, vis_part_step=parts)
    vp = ep["visual_penetration"]
    assert vp["particle_min_mm"] == pytest.approx(0.2) and vp["shell_min_mm"] == pytest.approx(1.0)
    assert "part" not in vp and vp["tick"] == 4 and vp["phase"] == "R3b"  # vis_part_step is the shell's part name
    assert vp["steps"] == N - 13 + 1 and vp["unmeasured_steps"] == 0
    shell = np.full(N, 2.0)
    shell[50] = 0.2
    ep, _ = build(vis_shell_min_step_mm=shell, vis_part_step=parts)
    vp = ep["visual_penetration"]
    assert vp["shell_min_mm"] == pytest.approx(0.2) and vp["part"] == "right:knife" and vp["tick"] == 4


def test_the_visual_window_counts_its_unmeasured_steps():
    shell = np.full(N, 1.0)
    shell[30] = np.nan
    ep, _ = build(vis_shell_min_step_mm=shell)
    assert ep["visual_penetration"]["unmeasured_steps"] == 1
    assert ep["visual_penetration"]["shell_min_mm"] == pytest.approx(1.0)


def test_the_torque_cap_gives_the_longest_run_its_first_step_and_stages_and_the_arm_and_joint():
    tq = build()[0]["torque_at_cap"]
    assert tq["max_run_steps"] == 5 and tq["total_steps_at_cap"] == 5 and tq["first_step"] == 21
    assert tq["start_stage"] == "P2b" and tq["end_stage"] == "P2b"  # steps 21..25 are ticks 1..2: both P2b
    assert tq["arm"] == "left" and tq["joint"] == "shoulder"


def test_the_background_contact_has_no_first_tick_when_it_never_touched():
    ep, _ = build()
    assert ep["knife_background_contact"] == {"count": 0}
    hits = np.zeros(N)
    hits[47] = 2.0  # step 48: tick 3
    ep, _ = build(knife_background_hits_steps=hits)
    assert ep["knife_background_contact"] == {"count": 2, "first_tick": 3}


def test_the_board_gives_its_move_turn_and_the_rig_minus_p3_in_micrometres():
    pose = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (T, 1))
    pose[7, :3] = [0.001, 0.0, 0.0]  # 1 mm
    # the run's board top is the rig's (-0.06 m); the record moves it to the kitchen by the rig's z shift (0.07104 m) before the P3 comparison
    ep, _ = R.build_episode_record(synthetic(board_pose_tick=pose, board_top_rig_m=-0.06), rig_z_m=0.07104)
    assert ep["board"]["max_move_mm"] == pytest.approx(1.0) and ep["board"]["max_turn_deg"] == pytest.approx(0.0, abs=1e-9)
    assert ep["board"]["highest_point_mm"] == pytest.approx(-0.044) and "plane_minus_physx_mm" not in ep["board"]
    assert ep["board_plane_rig_vs_p3_um"] == pytest.approx(-4.0, abs=1e-6)


def test_a_camera_without_a_bad_tick_has_null_first_and_last_and_one_with_one_has_their_tick():
    cams = dict(synthetic().camera_stats)
    flags = np.zeros(T, bool)
    flags[4] = True
    cams["wrist_left"] = dict(cams["wrist_left"], bad_tick_flags=flags)
    ep, arr = build(camera_stats=cams)
    assert ep["camera_frames"]["front"]["first_bad_tick"] is None
    assert ep["camera_frames"]["wrist_left"]["first_bad_tick"] == 4
    assert ep["camera_frames"]["wrist_left"]["bad_frames"] == 1
    assert arr["camera_bad_tick_flags"].shape == (T, 3)


def test_the_edge_sag_summary_is_recorded_its_arrays_have_their_shapes_and_the_record_has_no_null():
    ep, arr = build()
    sag = ep["press_edge_sag_mm"]
    assert sag["ref_step"] == 72 and "minus_v" in sag and sag["minus_v"]["r3b_end"]
    assert arr["press_edge_sag_tick_mm"].shape == (T, 2, 4) and arr["press_edge_sag_far_tick_mm"].shape == (T,)
    assert set(_null_paths(ep)) <= NULL_VALUES, sorted(set(_null_paths(ep)) - NULL_VALUES)
    assert ep["solver"]["plate"] is None  # the one null the schema keeps as a value (solver.plate)


def test_the_solver_block_carries_the_knife_config_coupling_and_plate_and_the_cube_of_the_particles_per_axis():
    solver = build()[0]["solver"]
    assert solver["dx_m"] == 0.004 and solver["particles_per_axis"] == 2 and solver["particles_per_cell"] == 8
    assert solver["knife"]["knife_in_link"][0][3] == 0.08 and solver["config"]["dx"] == 0.004
    assert solver["material"] == "firm_tofu" and solver["plate_source"] == "private attribute sim._press"


def test_a_record_without_its_source_drops_the_keys_it_would_need():
    ep, arr = build(edge_sag_ref=None, edge_sag_window_ticks=RS.UNSET, edge_sag_z_tick=None, edge_sag_gate_rows=None,
                    press_top_face_m=None, press_force_step_N=None, plate_centre_m=None, press_tangential_solver_step_N=None)
    for key in ("press_edge_sag_mm", "press_depth_mm", "press_pressure_nominal_kpa", "press_force_N"):
        assert key not in ep
    assert "press_edge_sag_tick_mm" not in arr and "press_tangential_step_N" not in arr


# -- the schema: the record has every key the schema names, and no other ------------------------------------------

#: The schema names the record does not write by design: cut_log (T2 leaves it out; request 6: "T1 칸은 남기지 않아요").
NOT_WRITTEN = {"cut_log", "cut_plane_plan_solver_y_m", "cut_plane_angle_deg",  # the diagnostic pair: written only when measured
               # written only from a timed particle-probe run (the synthetic run has none)
               "vis_particle_probe_median_ms", "vis_particle_probe_max_ms", "vis_particle_probe_steps", "vis_particle_probe_rebuilds",
               # written by t2_finish just before the file is written, not by build_episode_record
               "finish_timing_s",
               # optional, written only when the loop gave them (tests/test_elrobot_t2_record_optional.py)
               "q16_step", "coupling_blown_first", "solver_warnings",
               # 11판 3h, optional: written only when the finish gives them (tests/test_elrobot_t2_record_optional.py)
               "small_piece_pca_thickness_mm", "small_piece_pca_axis_vs_ev_deg", "block_height_mm"}


def _schema_names():
    """(json keys, npz arrays) from the schema snapshot. §1 and §2: the first column of each table (a row starts with a backticked name).
    §7.1 and §7.2 (the additions): the plain names in backticks on the bullet lines; a dotted or starred name is a nested key or a
    pattern, not a key of its own, and is left out."""
    json_keys, array_keys = set(), set()
    tag = ""
    plain = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    for line in SCHEMA_COPY.read_text(encoding="utf-8").splitlines():
        heading = re.match(r"^#+ (\d+(?:\.\d+)?)\.? ", line)
        if heading:
            tag = heading.group(1)
            continue
        if tag in ("7.1", "7.2") and line.startswith("- ") and "중첩" not in line:  # a nested solver key is not a top-level key
            names = [n for n in re.findall(r"`([^`]+)`", line) if plain.match(n)]
            (json_keys if tag == "7.1" else array_keys).update(names)
            continue
        if not line.startswith("| `"):
            continue
        names = re.findall(r"`([^`]+)`", line.split("|")[1])
        if tag == "1" or tag.startswith("1."):
            json_keys.update(names)
        elif tag == "2" or tag.startswith("2."):
            array_keys.update(names)
    return json_keys, array_keys


def test_the_schema_snapshot_is_the_one_its_source_memo_names():
    import hashlib
    memo = (SCHEMA_COPY.parent / "SOURCE.md").read_text(encoding="utf-8")
    digest = hashlib.sha256(SCHEMA_COPY.read_bytes()).hexdigest()
    assert digest in memo


def test_the_full_record_has_every_schema_key_and_nothing_else():
    json_keys, array_keys = _schema_names()
    assert json_keys and array_keys
    ep, arr = R.build_episode_record(synthetic(pose_error=POSE_ERROR, ended_by="pose_error", blown_reasons=["wall_band"]))
    assert set(ep) == json_keys - NOT_WRITTEN, (sorted(set(ep) - json_keys), sorted(json_keys - set(ep)))
    assert set(arr) == array_keys - NOT_WRITTEN, (sorted(set(arr) - array_keys), sorted(array_keys - set(arr)))


def test_the_pose_error_run_carries_the_keys_that_only_a_blow_gives():
    ep, _ = R.build_episode_record(synthetic(pose_error=POSE_ERROR, ended_by="pose_error", blown_reasons=["wall_band"]))
    assert ep["sim_blown_reason"] == "pose_error" and ep["blown_reasons"] == ["wall_band"] and ep["sim_blown"] is True


def test_a_nan_press_force_step_is_not_a_zero_in_its_tick_or_the_means():
    pf = np.tile([0.0, 0.0, 0.5], (N, 1))
    pf[:12] = np.nan  # tick 0 is not measured at all
    ep, arr = build(press_force_step_N=pf)
    assert np.isnan(arr["press_force_tick_mean_N"][0]) and np.isnan(arr["press_pressure_tick_kpa"][0])
    assert arr["press_force_tick_mean_N"][1] == pytest.approx(0.5)
    assert ep["press_force_N"]["mean_xyz"] == pytest.approx([0.0, 0.0, 0.5])  # the NaN steps left out, not counted as zero
    assert ep["press_pressure_nominal_kpa"]["mean"] == pytest.approx(arr["press_pressure_tick_kpa"][1])


def test_the_r3b_window_includes_its_first_and_its_last_step():
    force = synthetic().knife_force_meas_N.copy() * 0.0
    force[36] = [0.0, 0.0, 9.0]  # step 37, the window's first
    ep, _ = build(knife_force_meas_N=force)
    assert ep["r3b"]["max_force_N"] == pytest.approx(9.0)
    force = synthetic().knife_force_meas_N.copy() * 0.0
    force[83] = [0.0, 0.0, 7.0]  # step 84, the window's last
    ep, _ = build(knife_force_meas_N=force)
    assert ep["r3b"]["max_force_N"] == pytest.approx(7.0)
    force[84] = [0.0, 0.0, 50.0]  # step 85: outside the window
    ep, _ = build(knife_force_meas_N=force)
    assert ep["r3b"]["max_force_N"] == pytest.approx(7.0)


def test_a_none_begin_cut_command_stays_none_and_a_missing_observed_step_leaves_its_key_out():
    ep, _ = build(begin_cut_commanded_step=None, begin_cut_observed_step=RS.NOT_MEASURED)
    assert ep["begin_cut_commanded_step"] is None and "begin_cut_observed_step" not in ep


def test_the_scalar_passthroughs_are_copied_as_they_are():
    ep, _ = build(n_cuts=3, ligament_mm=1.25, connected_pieces=4, smallest_piece_frac=0.31, small_piece_thickness_mm=2.7,
                  slice_thickness_mm=4.4, wall_region_hits=2, bottom_layer_height_mm=0.6, floating_count=5, vram_max_mb=1500.0)
    assert ep["n_cuts"] == 3 and ep["connected_pieces"] == 4 and ep["wall_region_hits"] == 2 and ep["floating_count"] == 5
    assert ep["ligament_mm"] == pytest.approx(1.25) and ep["smallest_piece_frac"] == pytest.approx(0.31)
    assert ep["small_piece_thickness_mm"] == pytest.approx(2.7) and ep["slice_thickness_mm"] == pytest.approx(4.4)
    assert ep["bottom_layer_height_mm"] == pytest.approx(0.6) and ep["vram_mb"] == {"max": pytest.approx(1500.0)}


# -- the review's gaps: every solver field reaches its record key; the knife-not-down window; the step split; the stops ----------

SOLVER_BLOCK_KEYS = {"commit", "dx_m", "particles_per_axis", "particles_per_cell", "dt_s", "n_particles", "device", "material",
                     "knife", "config", "coupling", "plate", "plate_source", "solver_from_world"}
SOLVER_CASES = [
    ("solver_commit", "commit", "other-commit", {"commit"}),
    ("solver_device", "device", "cuda:1", {"device"}),
    ("solver_dt_s", "dt_s", 0.0042, {"dt_s"}),
    ("solver_n_particles", "n_particles", 999, {"n_particles"}),
    ("solver_material", "material", "other_material", {"material"}),
    ("solver_plate", "plate", {"half_u_m": 0.003, "half_v_m": 0.0094, "footprint": 1.0, "kappa": 2.0, "eta": 3.0, "mu": 0.5},
     {"plate"}),
    ("solver_plate_source", "plate_source", "some other attribute", {"plate_source"}),
    ("solver_coupling", "coupling", {"auto_cut": True, "cut_height": 0.011, "settle": 4}, {"coupling"}),
    ("solver_config", "config", {"dx": 0.0025, "particles_per_axis": 3, "side_margin": 0.02}, {"config", "dx_m",
                                                                                                  "particles_per_axis",
                                                                                                  "particles_per_cell"}),
    ("solver_knife", "knife", dict(_knife_record(), half_length=0.09), {"knife"}),
]


def test_the_solver_block_has_exactly_its_keys():
    solver = build()[0]["solver"]
    assert set(solver) == SOLVER_BLOCK_KEYS, (sorted(set(solver) ^ SOLVER_BLOCK_KEYS))


@pytest.mark.parametrize("field, key, value, allowed", SOLVER_CASES)
def test_each_solver_field_reaches_its_record_key_as_it_was_given(field, key, value, allowed):
    ep, _ = build(**{field: value})
    assert ep["solver"][key] == value, key


def test_the_solver_coupling_is_copied_and_an_empty_coupling_is_not_the_recorded_one():
    run = synthetic(solver_coupling={"auto_cut": True, "cut_height": 0.011, "settle": 4})
    ep, _ = R.build_episode_record(run)
    assert ep["solver"]["coupling"] == run.solver_coupling and ep["solver"]["coupling"] != {}


def test_the_solver_solver_from_world_and_the_knife_in_link_are_copied_as_given():
    run = synthetic()
    ep, _ = R.build_episode_record(run)
    assert np.allclose(np.asarray(ep["solver"]["solver_from_world"]), run.solver_from_world)
    assert ep["solver"]["knife"]["knife_in_link"] == run.solver_knife["knife_in_link"]


@pytest.mark.parametrize("field, key, value, allowed", SOLVER_CASES)
def test_a_changed_solver_field_changes_only_its_own_record_entries(field, key, value, allowed):
    base, _ = build()
    changed, _ = build(**{field: value})
    differing = {k for k in base["solver"] if base["solver"][k] != changed["solver"][k]}
    assert differing and differing <= allowed, (sorted(differing), sorted(allowed))


def test_the_knife_not_down_minimum_comes_from_the_bottom_hold_when_the_blade_sinks_there():
    z = np.full(N, 2.6)  # the blade ends the descent (steps 37..84) 2.6 mm above the board
    z[84:120] = np.linspace(2.6, 0.1, 36)  # the hold (steps 85..120): the PD lag lets the blade sink to 0.1 mm
    z[120] = 0.0  # step 121, outside the R3b phase: must not count
    ep, _ = build(blade_min_z_mm=z)
    assert ep["knife_not_down"]["min_mm"] == pytest.approx(0.1)


def test_the_solver_and_idle_steps_split_the_steps_by_their_flag():
    adv = np.ones(N)
    adv[::3] = 0.0
    ep, _ = build(step_advanced=adv)
    assert ep["solver_steps"] == int(np.sum(adv == 1)) and ep["idle_steps"] == int(np.sum(adv == 0))
    assert ep["solver_steps"] + ep["idle_steps"] == N and ep["idle_steps"] == 48


@pytest.mark.parametrize("stopped, source", [("press_tick_cap", "gate"), ("ik_residual", "runner_ik"),
                                             ("press_early_contact", "guard"), ("time_out", "controller")])
def test_a_stop_and_its_source_are_written_as_they_are(stopped, source):
    ep, _ = build(stopped=stopped, stop_source=source)
    assert ep["stopped"] == stopped and ep["stop_source"] == source


def test_a_pose_error_ending_has_no_stop_name_and_its_facts_carry_sim_blown():
    # the loop ends a pose-error run with stopped and stop_source None (coder 2, abb4cd6): the blow-up is the record's pose_error and
    # sim_blown, and the judge's facts carry them too
    ep, _ = build(pose_error=POSE_ERROR, ended_by="pose_error", coupling_blown=False, stopped=None, stop_source=None)
    assert ep["stopped"] is None and ep["stop_source"] is None
    assert ep["sim_blown"] is True and ep["sim_blown_reason"] == "pose_error" and ep["pose_error"]["count"] == 3
    facts = R.facts_from_record(ep)
    assert facts["sim_blown"] is True and facts["sim_blown_reason"] == "pose_error"


def test_a_pose_error_ending_is_marked_ended_by_pose_error_and_the_judge_facts_do_not_carry_the_mark():
    ep, _ = build(pose_error=POSE_ERROR, ended_by="pose_error", coupling_blown=False)
    assert ep["ended_by"] == "pose_error" and ep["stopped"] is None and ep["stop_source"] is None
    assert ep["sim_blown"] is True and ep["sim_blown_reason"] == "pose_error"
    assert "ended_by" not in R.facts_from_record(ep)


def test_a_normal_ending_has_no_ended_by_key():
    ep, _ = build()
    assert "ended_by" not in ep


@pytest.mark.parametrize("value", ["gate", "guard", "pose"])
def test_an_unknown_ended_by_is_refused(value):
    with pytest.raises(RS.RunStateError, match="ended_by must be one of"):
        build(pose_error=POSE_ERROR, ended_by=value)


def test_ended_by_without_a_pose_error_is_refused():
    with pytest.raises(RS.RunStateError, match="without a pose_error"):
        build(ended_by="pose_error")


def test_a_pose_error_without_ended_by_is_refused_so_the_record_cannot_read_as_no_stop():
    with pytest.raises(RS.RunStateError, match="must be 'pose_error'"):
        build(pose_error=POSE_ERROR)


# -- the two arms' exact gap (prereg V1 run scope) ------------------------------------------------------------------


def test_the_measured_gap_minimum_has_its_step_tick_and_phase_and_the_planned_side_has_its_own_step():
    ep, arr = build()
    gap = ep["two_arm_gap"]
    assert gap["min_mm"] == pytest.approx(10.5) and gap["step"] == 50 and gap["tick"] == 4 and gap["phase"] == TICK_NAMES[4]
    assert gap["steps_measured"] == N and gap["steps_failed"] == 0
    assert gap["planned_min_mm"] == pytest.approx(10.924) and gap["planned_step_min"] == 20  # not the measured step
    assert gap["planned_at_measured_min_mm"] == pytest.approx(11.0)
    assert arr["two_arm_gap_step_mm"].shape == (N,) and arr["two_arm_gap_planned_step_mm"].shape == (N,)


def test_a_nan_step_is_counted_as_failed_and_never_takes_the_minimum():
    measured = np.full(N, 12.0)
    measured[49] = np.nan  # the step of the lowest value is not counted
    measured[60] = 10.0  # step 61: the lowest counted step
    gap = build(two_arm_gap_step_mm=measured)[0]["two_arm_gap"]
    assert gap["min_mm"] == pytest.approx(10.0) and gap["step"] == 61
    assert gap["steps_failed"] == 1 and gap["steps_measured"] == N - 1 and gap["steps_measured"] + gap["steps_failed"] == N


def test_a_gap_with_no_measured_step_keeps_only_the_planned_keys():
    gap = build(two_arm_gap_step_mm=np.full(N, np.nan))[0]["two_arm_gap"]
    assert "min_mm" not in gap and "steps_measured" not in gap and gap["planned_min_mm"] == pytest.approx(10.924)


def test_a_gap_with_neither_side_has_no_two_arm_gap_key():
    ep, _ = build(two_arm_gap_step_mm=None, two_arm_gap_planned_step_mm=None)
    assert "two_arm_gap" not in ep
    ep, _ = build(two_arm_gap_step_mm=np.full(N, np.nan), two_arm_gap_planned_step_mm=np.full(N, np.nan))
    assert "two_arm_gap" not in ep


def test_a_side_without_its_array_takes_out_only_its_own_keys():
    gap = build(two_arm_gap_planned_step_mm=None)[0]["two_arm_gap"]
    assert gap["min_mm"] == pytest.approx(10.5) and "planned_min_mm" not in gap and "planned_at_measured_min_mm" not in gap
    gap = build(two_arm_gap_step_mm=None)[0]["two_arm_gap"]
    assert "min_mm" not in gap and "steps_measured" not in gap and gap["planned_min_mm"] == pytest.approx(10.924)


def test_the_planned_gap_at_the_measured_minimum_is_left_out_when_that_step_is_not_planned():
    planned = _gap_planned()
    planned[49] = np.nan  # the measured minimum's step has no planned gap
    gap = build(two_arm_gap_planned_step_mm=planned)[0]["two_arm_gap"]
    assert "planned_at_measured_min_mm" not in gap and gap["planned_min_mm"] == pytest.approx(10.924)


def test_a_gap_array_of_the_wrong_length_is_refused():
    with pytest.raises(RS.RunStateError, match="has 143 steps"):
        build(two_arm_gap_step_mm=np.zeros(N - 1))


# -- the R3b window median, beside its maximum (low priority; the V1 verdict's statistic) -----------------------------


def test_the_r3b_median_is_the_median_of_the_descent_window_counted_from_one_with_both_ends():
    force = np.zeros((N, 3))
    force[:, 2] = np.arange(1, N + 1, dtype=float)  # step s has |F| = s
    force[35, 2] = force[85, 2] = 1000.0  # steps 36 and 86, outside the window 37..84: they must not count
    ep, _ = build(knife_force_meas_N=force)
    assert ep["r3b"]["median_force_N"] == pytest.approx(60.5)  # median of 37..84 (48 values): (60 + 61) / 2
    assert ep["r3b"]["max_force_N"] == pytest.approx(84.0)


def test_the_r3b_median_read_from_zero_is_not_the_median():
    force = np.zeros((N, 3))
    force[:, 2] = np.arange(1, N + 1, dtype=float)
    assert R.window_median_force(force, 37, 84) == pytest.approx(60.5)
    assert float(np.median(np.arange(36.0, 84.0))) != pytest.approx(60.5)  # the same window read from zero


def test_a_nan_step_in_the_r3b_window_leaves_the_median_out():
    force = synthetic().knife_force_meas_N.copy()
    force[40] = np.nan
    ep, _ = build(knife_force_meas_N=force)
    assert "median_force_N" not in ep["r3b"] and "max_force_N" not in ep["r3b"]


def test_the_record_median_is_the_verdict_median_on_the_same_force():
    import t2_v1_judge as J

    rng = np.random.default_rng(3)
    force = rng.normal(size=(N, 3))
    assert R.window_median_force(force, 37, 84) == pytest.approx(J.window_median_force(force, 37, 84), abs=0.0)


def test_the_phase_of_the_two_arm_gap_minimum_is_the_phase_of_its_own_tick_at_a_phase_boundary():
    # ticks 0-2 are P2b and tick 3 is R3b: the minimum at step 37 (tick 3, the first R3b step) must name R3b, the tick before's P2b is
    # the wrong answer
    assert TICK_NAMES[2] == "P2b" and TICK_NAMES[3] == "R3b"
    gap = _gap_measured()
    gap[:] = 12.0
    gap[36] = 9.0  # step 37
    ep, _ = build(two_arm_gap_step_mm=gap)
    two_arm = ep["two_arm_gap"]
    assert two_arm["step"] == 37 and two_arm["tick"] == 3
    assert two_arm["phase"] == "R3b" and two_arm["phase"] != TICK_NAMES[2]


# -- the visual check without a particle probe (V1 has none): the shell's counts and minimum stand alone ---------------


def test_a_visual_window_without_a_particle_array_has_no_particle_keys_and_counts_the_shell_alone():
    shell = np.full(N, 1.0)
    shell[30] = np.nan  # one step of the window the shell could not measure
    ep, _ = build(vis_particle_min_step_mm=None, vis_shell_min_step_mm=shell)  # no error: the particle array is optional
    vp = ep["visual_penetration"]
    assert vp["shell_min_mm"] == pytest.approx(1.0) and "particle_min_mm" not in vp and "particle_unmeasured_steps" not in vp
    assert vp["shell_unmeasured_steps"] == 1 and vp["unmeasured_steps"] == 1  # the shell alone


def test_the_shell_and_particle_unmeasured_steps_are_counted_apart_and_unmeasured_steps_is_their_union():
    shell = np.full(N, 1.0)
    shell[30] = np.nan  # step 31
    shell[40] = np.nan  # step 41: also unmeasured in the particle array below
    particle = np.full(N, 2.0)
    particle[40] = np.nan
    particle[50] = np.nan  # step 51: only the particle
    ep, _ = build(vis_shell_min_step_mm=shell, vis_particle_min_step_mm=particle)
    vp = ep["visual_penetration"]
    assert vp["shell_unmeasured_steps"] == 2 and vp["particle_unmeasured_steps"] == 2
    assert vp["unmeasured_steps"] == 3  # steps 31, 41 and 51


def test_a_shell_with_no_value_keeps_its_counts_and_leaves_out_its_minimum():
    shell = np.full(N, np.nan)
    ep, _ = build(vis_shell_min_step_mm=shell, vis_particle_min_step_mm=None)
    vp = ep["visual_penetration"]
    assert "shell_min_mm" not in vp and vp["shell_unmeasured_steps"] == vp["steps"] == N - 13 + 1
    assert "phase" not in vp and "tick" not in vp  # no value, no minimum location


def test_without_a_part_array_there_is_no_part_name_but_the_tick_and_phase_of_the_minimum_remain():
    shell = np.full(N, 1.0)
    shell[49] = 0.5  # step 50: tick 4, R3b
    ep, _ = build(vis_shell_min_step_mm=shell, vis_particle_min_step_mm=None, vis_part_step=None)
    vp = ep["visual_penetration"]
    assert "part" not in vp and vp["tick"] == 4 and vp["phase"] == "R3b" and vp["shell_min_mm"] == pytest.approx(0.5)


def test_the_tick_names_are_the_runs_tick_names():
    ep, _ = R.build_episode_record(synthetic())
    assert ep["tick_names"] == TICK_NAMES


def _joint_ep(q, lo, hi, **changes):
    """A record of the synthetic run with the left arm's failure flagged and the joint arrays given (the flags are the runner's, the arrays its own)."""
    ep, _ = R.build_episode_record(synthetic(joint_limit_failed={"left": True, "right": False}, joint_q_steps=q,
                                             joint_limit_lo=lo, joint_limit_hi=hi, **changes))
    return ep


def test_the_joint_first_step_is_the_longest_runs_first_step_counted_from_one():
    q = np.zeros((N, 14))
    lo, hi = np.full(14, -1.0), np.full(14, 1.0)
    q[39:52, 2] = -1.0 + 0.0005  # left joint 3 within the tolerance of its lower limit at steps 40..52: 13 steps
    ep = _joint_ep(q, lo, hi)
    assert ep["joint_limit"]["left"]["longest_run_first_step"] == 40
    assert ep["joint_limit"]["right"]["longest_run_first_step"] is None


def test_a_tie_gives_the_earlier_run():
    q = np.zeros((N, 14))
    lo, hi = np.full(14, -1.0), np.full(14, 1.0)
    q[59:72, 0] = -1.0 + 0.0005  # left joint 1: steps 60..72, 13 steps
    q[9:22, 4] = -1.0 + 0.0005  # left joint 5: steps 10..22, 13 steps, the earlier one
    assert _joint_ep(q, lo, hi)["joint_limit"]["left"]["longest_run_first_step"] == 10


def test_the_run_length_is_the_one_press_gates_measures_including_steps_exactly_at_the_tolerance():
    rng = np.random.default_rng(3)
    lo, hi = np.zeros(14), np.ones(14)
    q = rng.uniform(0.002, 0.998, size=(N, 14))
    q[:, 3] = np.where(rng.random(N) < 0.5, 0.001, 0.5)  # left joint 4 exactly at the tolerance on half the steps
    q[20:60, 9] = 0.999  # right joint 3 exactly at the upper limit's tolerance
    for cols in (slice(0, 7), slice(7, 14)):
        length, _first = R._arm_longest_run(q[:, cols], lo[cols], hi[cols], pg.JOINT_LIMIT_TOL_RAD)
        assert length == max(pg.joint_limit_record(q[:, cols], lo[cols], hi[cols])["longest_run_steps"])


def test_the_joint_first_step_key_is_absent_without_the_joint_arrays():
    ep, _ = R.build_episode_record(synthetic())
    assert "longest_run_first_step" not in ep["joint_limit"]["left"]


def test_the_board_max_move_step_is_the_first_step_of_its_tick_counted_from_one():
    pose = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (T, 1))
    pose[5, 0] = 0.002
    ep, _ = R.build_episode_record(synthetic(board_pose_tick=pose))
    assert ep["board"]["max_move_mm"] == pytest.approx(2.0)
    assert ep["board"]["max_move_step"] == 5 * 12 + 1


def _probe_ep(seconds, rebuilds=None):
    changes = {"vis_particle_probe_seconds": seconds}
    if rebuilds is not None:
        changes["vis_particle_probe_rebuilds"] = rebuilds
    ep, _ = R.build_episode_record(synthetic(**changes))
    return ep


def test_the_probe_timing_keys_are_the_median_max_and_steps_in_ms_with_the_rebuild_count():
    ep = _probe_ep([0.0089, 0.0095, 0.0090], rebuilds=2)
    assert ep["vis_particle_probe_median_ms"] == pytest.approx(9.0)
    assert ep["vis_particle_probe_max_ms"] == pytest.approx(9.5)
    assert ep["vis_particle_probe_steps"] == 3
    assert ep["vis_particle_probe_rebuilds"] == 2


def test_the_median_is_the_middle_step_and_not_the_mean():
    ep = _probe_ep([0.001, 0.002, 0.100])
    assert ep["vis_particle_probe_median_ms"] == pytest.approx(2.0)
    assert ep["vis_particle_probe_max_ms"] == pytest.approx(100.0)


def test_an_empty_timing_list_leaves_all_four_keys_out():
    ep = _probe_ep([], rebuilds=4)
    assert not {"vis_particle_probe_median_ms", "vis_particle_probe_max_ms", "vis_particle_probe_steps", "vis_particle_probe_rebuilds"} & set(ep)


def test_the_rebuild_count_is_written_only_when_it_is_given():
    ep = _probe_ep([0.005])
    assert "vis_particle_probe_rebuilds" not in ep
    assert ep["vis_particle_probe_median_ms"] == pytest.approx(5.0) and ep["vis_particle_probe_steps"] == 1


@pytest.mark.parametrize("band_name", ["", "-1"])
def test_a_band_step_has_no_part_name_and_the_band_value_is_the_minimum(band_name):
    particle = np.full(N, 15.0)
    particle[49] = 12.0  # step 50, tick 4 (R3b): at the band, the part index -1 (the runner names it '' or '-1')
    parts = np.array(["left:jaw"] * N, dtype="<U16")
    parts[49] = band_name
    ep, _ = build(vis_shell_min_step_mm=np.full(N, 20.0), vis_particle_min_step_mm=particle, vis_part_step=parts)
    vp = ep["visual_penetration"]
    assert vp["particle_min_mm"] == pytest.approx(12.0)
    assert "part" not in vp
    assert vp["tick"] == 4 and vp["phase"] == "R3b"


def test_non_finite_particle_steps_are_unmeasured_and_never_the_band():
    particle = np.full(N, 4.0)
    particle[20:23] = np.nan  # steps 21..23: the probe's positions were not finite
    ep, _ = build(vis_particle_min_step_mm=particle)
    vp = ep["visual_penetration"]
    assert vp["particle_min_mm"] == pytest.approx(4.0)
    assert vp["particle_unmeasured_steps"] == 3 and vp["unmeasured_steps"] == 3


def test_an_all_non_finite_particle_run_has_no_particle_minimum():
    ep, _ = build(vis_particle_min_step_mm=np.full(N, np.nan))
    vp = ep["visual_penetration"]
    assert "particle_min_mm" not in vp
    assert vp["particle_unmeasured_steps"] == vp["steps"]


PROBE_KEYS = ("vis_particle_probe_median_ms", "vis_particle_probe_max_ms", "vis_particle_probe_steps", "vis_particle_probe_rebuilds")


def test_the_record_keys_are_the_probe_modules_step_time_summary_with_its_cache():
    seconds = [0.0089, 0.0095, 0.0090, 0.0101]  # asymmetric: the median (9.25 ms) is not the mean (9.4 ms)
    cache = V.Cache()
    cache.rebuilds = 3
    expected = V.step_time_summary(seconds, cache)
    ep = _probe_ep(seconds, rebuilds=3)
    assert {k for k in ep if k in PROBE_KEYS} == set(expected) == set(PROBE_KEYS)
    for key in expected:
        assert ep[key] == pytest.approx(expected[key]), key


def test_without_a_cache_the_module_and_the_record_both_leave_the_rebuild_count_out():
    seconds = [0.0089, 0.0095, 0.0090, 0.0101]
    expected = V.step_time_summary(seconds)
    ep = _probe_ep(seconds)
    assert "vis_particle_probe_rebuilds" not in expected and "vis_particle_probe_rebuilds" not in ep
    assert {k for k in ep if k in PROBE_KEYS} == set(expected)
    for key in expected:
        assert ep[key] == pytest.approx(expected[key]), key


def test_an_empty_list_gives_no_keys_in_the_module_or_the_record():
    assert V.step_time_summary([]) == {}
    assert V.step_time_summary([], V.Cache()) == {}
    assert not {k for k in _probe_ep([], rebuilds=0) if k in PROBE_KEYS}


def test_a_step_with_a_non_finite_part_pose_is_unmeasured_and_leaves_the_minimum_alone():
    # the probe's rule (6a0d50b): one non-finite part pose makes the whole step unmeasured, every value NaN and every part -1
    particle = np.full(N, 4.0)
    particle[29:32] = np.nan  # steps 30..32
    parts = np.array(["left:jaw"] * N, dtype="<U16")
    parts[29:32] = "-1"
    parts[59] = "right:knife"  # step 60: the particle minimum once the whole-NaN steps are out
    particle[59] = 3.0
    ep, _ = build(vis_particle_min_step_mm=particle, vis_part_step=parts, vis_shell_min_step_mm=np.full(N, 20.0))
    vp = ep["visual_penetration"]
    assert vp["particle_min_mm"] == pytest.approx(3.0)
    assert vp["particle_unmeasured_steps"] == 3 and vp["unmeasured_steps"] == 3
    assert "part" not in vp and vp["tick"] == 4  # the particle minimum: no part name


@pytest.mark.parametrize("raw, expected", [(" -1 ", None), (" right:knife ", "right:knife"), ("  ", None)])
def test_a_padded_shell_part_name_is_read_without_its_spaces_and_a_padded_minus_one_is_no_part(raw, expected):
    shell = np.full(N, 20.0)
    shell[49] = 0.5  # step 50: the shell's minimum (vis_part_step names the shell's part)
    parts = np.array(["left:jaw"] * N, dtype="<U16")
    parts[49] = raw
    ep, _ = build(vis_shell_min_step_mm=shell, vis_particle_min_step_mm=np.full(N, 15.0), vis_part_step=parts)
    vp = ep["visual_penetration"]
    assert vp.get("part") == expected


def test_no_after_gate_window_and_no_food_arrays_give_no_after_gate_key():
    run = synthetic()
    run.food_centroid_tick_m = RS.UNSET
    run.food_axis_tick = RS.UNSET
    run.after_gate_window = RS.UNSET  # V1 has no after-gate block (V2): the record builds without it
    ep, _ = R.build_episode_record(run)
    assert "after_gate" not in ep


def _bolster_of(clear, window=None):
    run = synthetic(bolster_clearance_step_mm=clear)
    if window is not None:
        run.r3b_phase_window = window
    ep, _ = R.build_episode_record(run)
    return ep["bolster"]


def test_the_whole_episode_minimum_is_the_clearance_with_its_step_tick_and_phase():
    clear = np.full(N, 16.0)
    clear[4] = -0.5  # step 5: tick 0, the P2b phase
    b = _bolster_of(clear)
    assert b["clearance_mm"] == pytest.approx(-0.5) and b["min_step"] == 5 and b["min_tick"] == 0 and b["min_phase"] == "P2b"


@pytest.mark.parametrize("step, expected", [(36, 16.0), (37, -0.5), (120, -0.5), (121, 16.0)])
def test_the_r3b_minimum_takes_the_r3b_window_with_both_ends_in(step, expected):
    clear = np.full(N, 16.0)
    clear[step - 1] = -0.5  # 1-based step: the window is 37..120 in the synthetic run
    assert _bolster_of(clear)["r3b_min_mm"] == pytest.approx(expected)


def test_a_negative_step_outside_the_r3b_window_sets_the_clearance_and_not_the_r3b_minimum():
    clear = np.full(N, 16.0)
    clear[4] = -0.5
    b = _bolster_of(clear)
    assert b["clearance_mm"] == pytest.approx(-0.5) and b["r3b_min_mm"] == pytest.approx(16.0)


def test_unmeasured_steps_are_counted_and_never_the_minimum():
    clear = np.full(N, 16.0)
    clear[10:13] = np.nan
    b = _bolster_of(clear)
    assert b["unmeasured_steps"] == 3 and b["clearance_mm"] == pytest.approx(16.0)


def test_no_r3b_window_gives_no_r3b_minimum_but_the_whole_episode_minimum_stays():
    clear = np.full(N, 16.0)
    clear[4] = -0.5
    b = _bolster_of(clear, window=RS.UNSET)
    assert "r3b_min_mm" not in b and b["clearance_mm"] == pytest.approx(-0.5)


def test_an_all_unmeasured_array_gives_the_count_and_no_clearance():
    b = _bolster_of(np.full(N, np.nan))
    assert b["unmeasured_steps"] == N and "clearance_mm" not in b and "r3b_min_mm" not in b


def test_a_minimum_at_the_first_step_of_a_tick_names_that_tick():
    clear = np.full(N, 16.0)
    clear[12] = -0.5  # step 13: the first step of tick 1 (P2b in the synthetic run's tick names)
    b = _bolster_of(clear)
    assert b["min_step"] == 13 and b["min_tick"] == 1 and b["min_phase"] == "P2b"


def test_the_mpm_step_mean_is_over_the_advanced_steps_and_the_median_is_kept():
    wall = np.array([1.0, 2.0, np.nan] + [3.0] * (N - 3))  # step 3 rests (NaN): it is not in the mean
    ep, _ = R.build_episode_record(synthetic(mpm_step_wall_ms=wall))
    assert ep["mpm_step_ms"]["mean"] == pytest.approx(np.mean(wall[np.isfinite(wall)]))
    assert ep["mpm_step_ms"]["median"] == pytest.approx(3.0)


def test_the_cut_plane_keys_are_written_when_measured_and_left_out_when_not():
    ep, _ = R.build_episode_record(synthetic())
    assert ep["cut_plane_solver_y_m"] == pytest.approx(0.1223) and ep["cut_plane_from_plus_v_mm"] == pytest.approx(0.0)
    run = synthetic()
    run.cut_plane_solver_y_m = float("nan")  # a NaN scalar is not measured (the optional key is left out)
    ep2, _ = R.build_episode_record(run)
    assert "cut_plane_solver_y_m" not in ep2


def test_the_cut_plane_keys_are_the_exact_values_with_a_repr_round_trip():
    run = synthetic()
    run.cut_plane_solver_y_m = 0.12231472936454514  # the coordinator's and the solver's value: every digit is the key's
    run.cut_plane_from_plus_v_mm = 23.985270635454846
    ep, _ = R.build_episode_record(run)
    assert ep["cut_plane_solver_y_m"] == 0.12231472936454514
    assert ep["cut_plane_from_plus_v_mm"] == 23.985270635454846
    assert float(repr(ep["cut_plane_solver_y_m"])) == ep["cut_plane_solver_y_m"]


def test_the_diagnostic_pair_is_written_exact_and_left_out_when_not_measured():
    run = synthetic()
    run.cut_plane_plan_solver_y_m = 0.12231472936454514
    run.cut_plane_angle_deg = -179.73456789012345
    ep, _ = R.build_episode_record(run)
    assert ep["cut_plane_plan_solver_y_m"] == 0.12231472936454514 and ep["cut_plane_angle_deg"] == -179.73456789012345
    ep2, _ = R.build_episode_record(synthetic())
    assert "cut_plane_plan_solver_y_m" not in ep2 and "cut_plane_angle_deg" not in ep2


def test_the_board_geometry_keys_are_copied_exactly_as_floats_and_gaps_keep_min_median_max():
    geometry = {"collider_above_plane_under_path_max_mm": 0.12231472936454514, "bolster_handle_clearance_mm": 11.13,
                "bolster_handle_plan_mm": 12.287, "footprint_gap_mm": {"min": 0.5, "median": 1.25, "max": 3.0},
                "path_gap_mm": {"min": 0.6, "median": 0.7, "max": 0.8}, "visible_footprint_gap_mm": {"min": 0.1, "median": 0.2, "max": 0.3},
                "visible_path_gap_mm": {"min": 0.4, "median": 0.5, "max": 0.6}}
    ep, _ = R.build_episode_record(synthetic(board_geometry=geometry))
    b = ep["board"]
    assert b["collider_above_plane_under_path_max_mm"] == 0.12231472936454514
    assert b["bolster_handle_clearance_mm"] == 11.13 and b["bolster_handle_plan_mm"] == 12.287
    assert b["path_gap_mm"] == {"min": 0.6, "median": 0.7, "max": 0.8}
    assert b["footprint_gap_mm"] == {"min": 0.5, "median": 1.25, "max": 3.0}
    assert b["visible_footprint_gap_mm"] == {"min": 0.1, "median": 0.2, "max": 0.3}
    assert b["visible_path_gap_mm"] == {"min": 0.4, "median": 0.5, "max": 0.6}


def test_a_non_finite_collider_value_and_a_gap_with_a_missing_part_are_left_out():
    geometry = {"collider_above_plane_under_path_max_mm": float("nan"),
                "path_gap_mm": {"min": 0.6, "median": float("nan"), "max": 0.8}}
    ep, _ = R.build_episode_record(synthetic(board_geometry=geometry))
    assert "collider_above_plane_under_path_max_mm" not in ep["board"] and "path_gap_mm" not in ep["board"]


def test_the_live_path_collider_value_is_written_beside_the_judged_one_when_finite():
    geometry = {"collider_above_plane_under_path_max_mm": -0.236, "collider_above_plane_under_live_path_max_mm": 0.1234567891234}
    ep, _ = R.build_episode_record(synthetic(board_geometry=geometry))
    assert ep["board"]["collider_above_plane_under_path_max_mm"] == -0.236
    assert ep["board"]["collider_above_plane_under_live_path_max_mm"] == 0.1234567891234  # exact, no rounding


@pytest.mark.parametrize("live", [float("nan"), None, "x"])
def test_a_missing_or_non_finite_live_path_value_leaves_its_key_out_and_the_judged_value_stays(live):
    geometry = {"collider_above_plane_under_path_max_mm": -0.236, "collider_above_plane_under_live_path_max_mm": live}
    ep, _ = R.build_episode_record(synthetic(board_geometry=geometry))
    assert "collider_above_plane_under_live_path_max_mm" not in ep["board"]
    assert ep["board"]["collider_above_plane_under_path_max_mm"] == -0.236
