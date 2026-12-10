# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A synthetic T2 run for the record and judge tests (coder 1, 2026-11-15): every RunState field set, with known numbers, so an episode
record built from it is a full one. ``synthetic(**changes)`` replaces fields by name. Moved here from test_elrobot_t2_record_build.py
unchanged, so both test files read the same run.
"""

import sys
from pathlib import Path

import numpy as np

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_edge_sag as S  # noqa: E402
import t2_run_state as RS  # noqa: E402
import tofu_outcome_t2 as judge  # noqa: E402

N = 144  # physics steps: 12 ticks
T = 12
TICK_NAMES = ["P2b"] * 3 + ["R3b"] * 7 + ["L5"] * 2  # R3b on ticks 3..9: the R3b phase is steps 37..120
EDGE_CENTRE = np.zeros(3)
EDGE_EXPECTED = {"minus_v": 8.0, "minus_u": 8.0}
KNIFE_PLANE = (np.array([0.5, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
EDGE_POSITIONS = np.array([[0.0, -12.0e-3, 0.0], [1.0e-3, -14.0e-3, 0.0], [-8.0e-3, 0.0, 0.0], [30.0e-3, 0.0, 5.0e-3]])
POSE_ERROR = {"tool": "knife", "tools": ["knife"], "t": 1.5, "after_steps": 60, "count": 3}


def _edge_count():
    return len(S.EdgeSag(EDGE_POSITIONS, EDGE_CENTRE, 0.0, EDGE_EXPECTED, knife_plane=KNIFE_PLANE, ref_step=72).indices)


def _knife_record():
    return {"half_length": 0.08, "belly_length": 0.064, "tip_rise": 0.016, "height": 0.045, "edge_thickness": 0.4e-3,
            "spine_thickness": 1.87e-3, "bevel_height": 0.045, "handle_length": 0.11, "spine_taper": 0.101807,
            "knife_in_link": [[1, 0, 0, 0.08], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "usd_sha256": "a" * 64}


def _gap_measured():
    """The measured two-arm gap: 12 mm everywhere, 10.5 mm at step 50 (tick 4, R3b)."""
    gap = np.full(N, 12.0)
    gap[49] = 10.5
    return gap


def _gap_planned():
    """The planned gap: 11.5 mm everywhere, 10.924 mm at step 20 (tick 1), 11.0 mm at step 50."""
    planned = np.full(N, 11.5)
    planned[19] = 10.924
    planned[49] = 11.0
    return planned


def synthetic(**changes):
    """A RunState with every field set (no pose error, no blown reason). ``changes`` replace fields by name."""
    rng = np.random.default_rng(0)
    force = rng.normal(size=(N, 3)) * 0.01
    force[:, 2] = 0.02
    values = dict(
        episode_id="syn-0", seed=7, cut_force_basis="synthetic", material={"name": "firm_tofu", "E_Pa": 1.0e4},
        solver_commit="abc123", solver_device="cpu",
        solver_config={"dx": 0.004, "particles_per_axis": 2, "side_margin": 0.02}, solver_coupling={"auto_cut": False},
        solver_knife=_knife_record(), solver_material="firm_tofu", solver_plate=None,
        solver_plate_source="private attribute sim._press", solver_dt_s=8.3e-3, solver_n_particles=1234,
        solver_from_world=np.array([[np.cos(0.5), -np.sin(0.5), 0, 0.1], [np.sin(0.5), np.cos(0.5), 0, -0.2], [0, 0, 1, 0],
                                    [0, 0, 0, 1.0]]),
        batch_sha256="b" * 64, layout_sha256="c" * 64, cart_sha256="d" * 64,
        input_record={"asset_identity": [], "input_environment": {"python": "3"}},
        thresholds_judge={"knife_not_down_mm": 2.0},
        controller_params={"F_touch_N": 0.5, "sigma_membrane": 1.0, "sigma_gate": 1.0, "upward_bounce_N": 0.1},
        margin_thresholds={"knife_clearance": 2.0, "tip": 1.0}, margin_measured={"knife_clearance": 3.0, "tip": 0.5},
        margin_senses={"knife_clearance": "min", "tip": "max"},
        stopped=None, stop_source=None, press_stage_reached="GATE", phases_run=["P2b", "P4", "R3b", "L5"],
        gate_conditions={g[0]: {"passed": True} for g in judge.GATE_CONDITIONS_T2},
        pose_error=None, coupling_blown=False, blown_reasons=None,
        n_steps=N, tick_names=list(TICK_NAMES), v_cut_m_s=0.03,
        begin_cut_commanded_step=37, begin_cut_observed_step=37,
        cut_plane_solver_y_m=0.1223, cut_plane_from_plus_v_mm=0.0,  # synthetic: the reference plane; the plus-v value is a placeholder
        pre_cut_window=(1, 36), r3b_descent_window=(37, 84), r3b_descent_complete=True, r3b_phase_window=(37, 120),
        after_gate_window=(4, 9), torque_cap_arm="left", torque_cap_joint="shoulder",
        joint_limit_failed={"left": False, "right": False},
        background_collider={"visual_only": True, "collision_prims": 0}, bolster_axis_offset_mm=6.3,
        bolster_first_touch_step=40, visual_window=(13, 144), visual_window_end={"event": "end", "step": 144},
        visual_steps_not_reached=0, press_fk={"layout_mm": 0.2, "tick_mm": 0.3}, press_top_face_m=0.0110,
        edge_sag_ref={"positions": EDGE_POSITIONS, "plate_centre": EDGE_CENTRE, "plate_yaw_rad": 0.0,
                      "expected_edge_mm": EDGE_EXPECTED, "knife_plane": KNIFE_PLANE, "ref_step": 72},
        edge_sag_window_ticks=(2, 9), edge_sag_gate_rows=[2, 3, 4, 5],
        board_top_rig_m=-0.06, board_plane_mpm_mm=11.044, board_physx_top_mm=11.0,  # the rig's value (the layout's): kitchen = this + the rig's z shift
        board_geometry={"collider_above_plane_under_path_max_mm": -0.5},  # synthetic: the collider stays below the plane over the path
        n_cuts=1, ligament_mm=0.0,
        connected_pieces=2, smallest_piece_frac=0.4, small_piece_thickness_mm=2.5, slice_thickness_mm=5.0, wall_region_hits=0,
        bottom_layer_height_mm=0.7, floating_count=0, vram_max_mb=2048.0,
        camera_stats={cam: {"frames": T, "black": 0, "flat": 0, "occluded": 0, "max_dark_fraction": 0.01,
                            "bad_tick_flags": np.zeros(T, bool)} for cam in RS.CAMERAS},
        record_errors={},
        step_t_s=np.arange(1, N + 1) / 120.0, step_advanced=np.ones(N), step_rest_reason=np.array([""] * N),
        knife_force_meas_N=force, knife_force_applied_N=force * 0.9, knife_moment_meas_Nm=np.zeros((N, 3)),
        knife_moment_applied_Nm=np.zeros((N, 3)), knife_capped=np.zeros(N), knife_pos_m=np.zeros((N, 3)),
        knife_quat_xyzw=np.tile([0.0, 0.0, 0.0, 1.0], (N, 1)), blade_min_z_mm=np.full(N, 5.0),
        arm_collision_flag_steps=np.zeros(N), arm_scene_contact_steps=np.zeros(N), knife_background_hits_steps=np.zeros(N),
        plate_centre_m=np.tile([0.0, 0.0, 0.0105], (N, 1)), plate_yaw_rad=np.zeros(N),
        press_force_step_N=np.tile([0.0, 0.0, 0.5], (N, 1)), press_moment_step_Nm=np.zeros((N, 3)),
        press_load_centre_step_mm=np.zeros((N, 2)), press_penetration_step_mm=np.zeros(N),
        press_penetration_wmean_step_mm=np.zeros(N), press_work_step_J=np.zeros(N), press_contacts_step=np.ones(N),
        press_capped_step=np.zeros(N), press_area_step_m2=np.full(N, 1e-5),
        press_tangential_solver_step_N=np.zeros((N, 2)), press_clamped_step=np.zeros(N), press_xi_max_step_m=np.zeros(N),
        press_slip_step_m=np.zeros(N), press_rest_reason_step=np.array([""] * N),
        torque_cap_steps=np.array([1.0 if 20 <= i <= 24 else 0.0 for i in range(N)]),
        vis_shell_min_step_mm=np.full(N, 1.0), vis_particle_min_step_mm=np.full(N, 2.0),
        vis_part_step=np.array(["left:jaw"] * N), bolster_clearance_step_mm=np.full(N, 16.0),
        mpm_step_wall_ms=np.linspace(1.0, 2.0, N),
        knife_drift_tick_mm=np.linspace(0.0, 0.2, T), knife_drift_tick_deg=np.linspace(0.0, 0.05, T),
        force_balance_residual_tick_N=np.zeros(T), board_pose_tick=np.tile([0, 0, 0, 0, 0, 0, 1.0], (T, 1)),
        edge_sag_z_tick=np.zeros((T, _edge_count())), food_centroid_tick_m=np.tile([0.0, 0.0, 0.05], (T, 1)),
        food_axis_tick=np.tile([1.0, 0.0, 0.0], (T, 1)),
        two_arm_gap_step_mm=_gap_measured(), two_arm_gap_planned_step_mm=_gap_planned(),
    )
    values.update(changes)
    return RS.new(**values)
