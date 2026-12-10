# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The T2 record against T1's own record, for the keys whose meaning is the same (T2_RUN_STATE_ko.md §5; W6c stage 2, coder 1, 2026-11-15).

The fixture (tests/fixtures/t1_s0/overlap.json) is the overlapping values of one T1 episode (s0), read once and kept in the repository.
The original folder is outside the checkout and is read only if it is present, to check that the fixture is still its copy. The adapter
below maps the fixture to a RunState. Every other field is a placeholder of the right shape: only the keys named here are compared, and
the keys T1 and T2 name the same but mean differently are not compared (listed in NOT_COMPARED with the reason).
"""

import hashlib, os
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_record as R  # noqa: E402
import t2_run_state as RS  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "t1_s0" / "overlap.json"
T1_DIR = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu_episodes/T1_v2_batch20/s0'))
#: The keys T1 and T2 share with the same meaning, and the ones that differ in shape only (a subset of T1's dict).
COMPARED = ("stopped", "stop_source", "phases_run", "arm_collision", "ticks", "record_errors", "camera_frames", "seed",
            "layout_sha256", "joint_limit", "knife_mount_drift", "bolster")
#: The overlapping names that are not compared, and why (T2_RUN_STATE_ko.md §5 and §6).
NOT_COMPARED = {
    "knife_not_down": "T2 takes the lowest blade point over the R3b phase from the per-step blade height; the fixture holds only T1's "
                      "summary, and the blade height is not the same quantity (§6-9)",
    "visual_penetration": "T1 holds one minimum; T2 is the W4 format with the shell and particle minima (§6-2)",
    "thresholds": "T1's thresholds are a flat dict; T2's are judge and controller (§1.1)",
    "solver": "T1's solver is the PhysX scene solver; T2's is the MPM solver (§6-6)",
}


def _fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _adapter(values):
    """A RunState from T1's values: the fields the compared keys read, and placeholders of the right shape for the rest."""
    ticks = values["ticks"]
    n = ticks * RS.STEPS_PER_TICK
    names = ["P2b"] * ticks
    drift = values["knife_mount_drift"]
    names[drift["tick"]] = drift["phase"]  # T1's own phase of the max-mm tick
    zeros_n = np.zeros(n)
    arm = np.zeros(n)  # T1: arm_collision false, so no step had a contact
    deg = np.zeros(ticks)
    deg[drift["deg_tick"]] = drift["max_deg"]
    mm = np.zeros(ticks)
    mm[drift["tick"]] = drift["max_mm"]
    bolster = np.full(n, np.nan)
    bolster[values["bolster"]["first_touch_step"] - 1] = values["bolster"]["clearance_mm"]
    cams = {}
    for cam, st in values["camera_frames"].items():
        assert st["bad_frames"] == 0, f"{cam}: the fixture holds no bad-frame flags"
        cams[cam] = {"frames": st["frames"], "black": st["black"], "flat": st["flat"], "occluded": st["occluded"],
                     "max_dark_fraction": st["max_dark_fraction"], "bad_tick_flags": np.zeros(ticks, bool)}
    jl = values["joint_limit"]
    rng = np.random.default_rng(1)
    force = rng.normal(size=(n, 3)) * 0.01
    return dict(
        episode_id="t1-s0", seed=values["seed"], cut_force_basis="placeholder", material={"name": "placeholder"},
        solver_commit="placeholder", solver_device="cpu", solver_config={"dx": 0.004, "particles_per_axis": 2},
        solver_coupling={}, solver_knife={"half_length": 0.08, "knife_in_link": np.eye(4).tolist(), "usd_sha256": "x"},
        solver_material="placeholder", solver_plate=None, solver_plate_source="placeholder", solver_dt_s=8.3e-3,
        solver_n_particles=1, batch_sha256="0" * 64, layout_sha256=values["layout_sha256"], cart_sha256="0" * 64,
        input_record={"asset_identity": [], "input_environment": {}}, thresholds_judge={}, controller_params={},
        stopped=values["stopped"], stop_source=values["stop_source"], press_stage_reached="GATE",
        phases_run=values["phases_run"], coupling_blown=False, n_steps=n, tick_names=names, v_cut_m_s=0.03,
        begin_cut_commanded_step=None, bolster_axis_offset_mm=values["bolster"]["axis_offset_mm"],
        bolster_first_touch_step=values["bolster"]["first_touch_step"], joint_limit_failed={"left": jl["left"]["failed"],
                                                                                          "right": jl["right"]["failed"]},
        board_top_rig_m=0.011044, board_plane_mpm_mm=11.0, board_physx_top_mm=11.0, n_cuts=0, ligament_mm=0.0,
        connected_pieces=1, smallest_piece_frac=0.0, small_piece_thickness_mm=0.0, slice_thickness_mm=0.0, wall_region_hits=0,
        camera_stats=cams, record_errors=values["record_errors"], step_t_s=zeros_n, step_advanced=np.ones(n),
        step_rest_reason=np.array([""] * n), knife_force_meas_N=force, knife_force_applied_N=force,
        knife_moment_meas_Nm=np.zeros((n, 3)), knife_moment_applied_Nm=np.zeros((n, 3)), knife_capped=zeros_n,
        knife_pos_m=np.zeros((n, 3)), knife_quat_xyzw=np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)), blade_min_z_mm=np.full(n, 5.0),
        arm_collision_flag_steps=arm, arm_scene_contact_steps=np.zeros(n), knife_background_hits_steps=np.zeros(n),
        bolster_clearance_step_mm=bolster, knife_drift_tick_mm=mm, knife_drift_tick_deg=deg,
        force_balance_residual_tick_N=np.zeros(ticks), board_pose_tick=np.tile([0, 0, 0, 0, 0, 0, 1.0], (ticks, 1)),
    )


def _record():
    values = _fixture()["values"]
    run = RS.new(**_adapter(values))
    ep, _ = R.build_episode_record(run)
    return ep, values


def test_the_fixture_holds_the_compared_keys_and_the_three_cameras_with_no_bad_frame():
    fixture = _fixture()
    assert set(COMPARED) <= set(fixture["values"])
    assert set(fixture["keys"]) == set(fixture["values"])
    assert all(fixture["values"]["camera_frames"][c]["bad_frames"] == 0 for c in ("front", "wrist_left", "wrist_right"))


@pytest.mark.parametrize("key", ["stopped", "stop_source", "phases_run", "arm_collision", "ticks", "record_errors", "seed",
                                 "layout_sha256", "camera_frames"])
def test_a_t2_key_the_same_as_t1(key):
    ep, values = _record()
    assert ep[key] == values[key], key


def test_the_knife_mount_drift_the_bolster_and_the_joint_limit_give_the_same_numbers_as_t1():
    ep, values = _record()
    drift = values["knife_mount_drift"]
    km = ep["knife_mount_drift"]
    for key in ("max_mm", "max_deg", "phase", "tick"):
        assert km[key] == drift[key], key
    bl = ep["bolster"]
    assert bl["clearance_mm"] == values["bolster"]["clearance_mm"]
    assert bl["first_touch_tick"] == values["bolster"]["first_touch_tick"]  # (1250 - 1) // 12 = 104: the same tick convention as T1
    assert bl["axis_offset_mm"] == values["bolster"]["axis_offset_mm"]
    for side in ("left", "right"):
        assert ep["joint_limit"][side]["failed"] == values["joint_limit"][side]["failed"]


def test_the_keys_not_compared_are_listed_with_their_reason():
    assert set(NOT_COMPARED) == {"knife_not_down", "visual_penetration", "thresholds", "solver"}
    assert all(reason for reason in NOT_COMPARED.values())


def test_the_fixture_is_still_the_t1_files_it_came_from_when_they_are_present():
    fixture = _fixture()
    if not (T1_DIR / "episode.json").exists():
        pytest.skip("the T1 folder is not on this machine: the fixture is checked against its recorded hashes only")
    assert hashlib.sha256((T1_DIR / "episode.json").read_bytes()).hexdigest() == fixture["episode_json_sha256"]
    assert hashlib.sha256((T1_DIR / "episode.npz").read_bytes()).hexdigest() == fixture["episode_npz_sha256"]
