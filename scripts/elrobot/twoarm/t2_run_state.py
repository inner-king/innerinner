# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The raw facts of one T2 run, as the runner hands them to ``t2_record.build_episode_record`` (coder 1, W6c stage 2, 2026-11-15).

Data and validation only. A field is raw: a value the runner measured, computed by the solver, or read from an object it holds. The
values computed from them (maxima, windows, margins, the episode's keys) are not fields; they are made in t2_record. The names, units and
who fills each field are in twoarm/t2_runner/T2_RUN_STATE_ko.md.

Three kinds of field (T2_RUN_STATE_ko.md §0):

* ``req``: must be set and not None. A missing or None value raises RunStateError.
* ``null``: must be set; None is a value (the schema's ``str or null``), and the key stays in the record.
* ``opt``: None or unset means "no source": the key the field feeds is left out of the record.
* ``tri``: unset or NOT_MEASURED leaves the key out; None is a value the schema gives meaning (for begin_cut_observed_step: the cut did
  not begin).

A NaN scalar is "not measured": it is an error in a ``req`` field and leaves the key out of an ``opt`` one. A NaN inside an array is
the measured-nothing step and is kept as NaN (T2_RECORD_SCHEMA_ko.md §0). Nothing here turns a NaN into zero.
"""

import dataclasses
import math

import numpy as np

#: The physics steps of one tick (the runner's 12; press_control_mpm.STEPS_PER_TICK).
STEPS_PER_TICK = 12


class _Sentinel:
    def __init__(self, name):
        self._name = name

    def __repr__(self):
        return self._name


#: The field was not given. Read as "no source" for opt, and as an error for req.
UNSET = _Sentinel("UNSET")
#: The step was not measured (a tri field): the key it feeds is left out. Not the same as None (the cut did not begin).
NOT_MEASURED = _Sentinel("NOT_MEASURED")


class RunStateError(ValueError):
    """A run's facts are missing, the wrong shape, or inconsistent: the record is not built."""


def _field(kind, shape=None, dtype="float", axis=None):
    """A RunState field: its kind (req, null, opt, tri), the shape of its values, the dtype, and the axis of the shape (step, tick or
    None for a scalar, a dict or a list). ``shape`` lists the trailing sizes (for example (3,) for a vector per step)."""
    return dataclasses.field(default=UNSET, metadata={"kind": kind, "shape": shape, "dtype": dtype, "axis": axis})


@dataclasses.dataclass
class RunState:
    # -- identity, configuration and hashes --------------------------------------------------------------
    episode_id: str = _field("req", dtype="str")
    seed: int = _field("req", dtype="int")
    cut_force_basis: str = _field("req", dtype="str")
    material: dict = _field("req", dtype="dict")
    solver_commit: str = _field("req", dtype="str")
    solver_device: str = _field("req", dtype="str")
    #: The solver record's config (t2_mpm_tofu.solver_record(...)["config"], the SimConfig as written): dx, particles_per_axis, ...
    solver_config: dict = _field("req", dtype="dict")
    #: The solver record's coupling (the nine COUPLING_PARAMS, as the coupling object holds them).
    solver_coupling: dict = _field("req", dtype="dict")
    #: The knife the solver holds: the record's knife (as_record) with knife_in_link and usd_sha256 added.
    solver_knife: dict = _field("req", dtype="dict")
    #: The material name the solver was built with ("firm_tofu").
    solver_material: str = _field("req", dtype="str")
    #: The solver's press plate (the record's "plate": half_u_m, half_v_m, footprint, kappa, eta, mu), or None when there is no plate.
    #: None is a value: the V1 record keeps it (T2_RUN_STATE_ko.md §0).
    solver_plate: dict = _field("null", dtype="dict")
    #: Where the plate came from, as the solver record names it ("private attribute sim._press" for now; the coordinator asked for it in
    #: the record).
    solver_plate_source: str = _field("req", dtype="str")
    #: The solver's time step and particle count, as the solver object holds them.
    solver_dt_s: float = _field("req")
    solver_n_particles: int = _field("req", dtype="int")
    #: The 4x4 map from the kitchen to the solver frame (t2_runtime.solver_frame). Needed for press_tangential_step_N.
    solver_from_world: np.ndarray = _field("opt", shape=(4, 4), dtype="float")
    #: The batch file's sha256. A V1 episode has no batch, so the record leaves the key out rather than write a made-up hash that names one.
    batch_sha256: str = _field("opt", dtype="str")
    layout_sha256: str = _field("req", dtype="str")
    cart_sha256: str = _field("req", dtype="str")
    input_record: dict = _field("req", dtype="dict")
    thresholds_judge: dict = _field("req", dtype="dict")
    controller_params: dict = _field("req", dtype="dict")
    margin_thresholds: dict = _field("opt", dtype="dict")
    margin_measured: dict = _field("opt", dtype="dict")
    margin_senses: dict = _field("opt", dtype="dict")

    # -- the stop and the gate ----------------------------------------------------------------------------
    stopped: str = _field("null", dtype="str")
    stop_source: str = _field("null", dtype="str")
    press_stage_reached: str = _field("req", dtype="str")
    phases_run: list = _field("req", dtype="list")
    gate_conditions: dict = _field("opt", dtype="dict")
    pose_error: dict = _field("opt", dtype="dict")
    #: How the episode ended, when the loop says it ended without a stop name: "pose_error" (the coupling skipped steps). Only for
    #: that ending; a normal ending or an ending with a stop name leaves it out (the record then has no ended_by key).
    ended_by: str = _field("opt", dtype="str")
    coupling_blown: bool = _field("req", dtype="bool")
    blown_reasons: list = _field("opt", dtype="list")
    #: The coupling's first blow: {step, solver_t, reason} (two_tool_cosim._blow: the step counter then, the solver's time, the reason). Unset
    #: or None when it never blew. Record-only.
    coupling_blown_first: dict = _field("opt", dtype="dict")
    #: The solver's warnings, one message each (the MPM solver's own list). Record-only; an empty list is a run with no warning.
    solver_warnings: list = _field("opt", dtype="list")

    # -- the run's steps, ticks and knife windows ----------------------------------------------------------
    #: The physics steps of the episode (a multiple of 12). The tick count is n_steps / 12.
    n_steps: int = _field("req", dtype="int")
    #: The phase name of every tick (length n_steps / 12).
    tick_names: list = _field("req", dtype="list")
    v_cut_m_s: float = _field("req")
    begin_cut_commanded_step: int = _field("null", dtype="int")
    begin_cut_observed_step: int = _field("tri", dtype="int")
    #: The solver y (m) of the cut plane the V1 cut took at begin_cut, and the same plane measured from the plus-v edge (mm). The force
    #: reference is chosen by the first (4.2판 §2b). Optional: without the first, the force verdict is not_measured.
    cut_plane_solver_y_m: float = _field("opt")
    cut_plane_from_plus_v_mm: float = _field("opt")
    #: The diagnostic pair (coder 2, the code lead's request): the solver y (m) of the plan's first R3b pose's cut plane (the ideal pose), and
    #: the blade axis's angle to the solver x (deg, signed, atan2 of the axis's y and x). Record only; both optional, never rounded.
    cut_plane_plan_solver_y_m: float = _field("opt")
    cut_plane_angle_deg: float = _field("opt")
    #: Windows are (first, last) with both ends included. Physics steps count from 1; tick windows count from 0.
    pre_cut_window: tuple = _field("opt", dtype="pair")
    r3b_descent_window: tuple = _field("opt", dtype="pair")
    #: Whether the descent window is the whole descent (t2_knife_path.r3b_cut_window's CutWindow.complete).
    r3b_descent_complete: bool = _field("opt", dtype="bool")
    r3b_phase_window: tuple = _field("opt", dtype="pair")
    after_gate_window: tuple = _field("opt", dtype="tickpair")
    torque_cap_arm: str = _field("opt", dtype="str")
    torque_cap_joint: str = _field("opt", dtype="str")
    joint_limit_failed: dict = _field("opt", dtype="dict")
    #: The arms' joints at each physics step (rad: the left arm's seven, then the right's) and the same fourteen limits (rad): the
    #: arrays press_gates.joint_limit_record reads. They give the record its joint_limit first steps; without them there is no such key.
    joint_q_steps: np.ndarray = _field("opt", shape=(14,), axis="step")
    joint_limit_lo: np.ndarray = _field("opt", shape=(14,))
    joint_limit_hi: np.ndarray = _field("opt", shape=(14,))
    #: The particle probe's time per physics step [s], copy included, and the number of times its candidate lists were rebuilt (optional).
    #: The record writes its four timing keys from a non-empty list, and the rebuild count only when it is given.
    vis_particle_probe_seconds: list = _field("opt", dtype="list")
    vis_particle_probe_rebuilds: int = _field("opt", dtype="int")
    background_collider: dict = _field("opt", dtype="dict")
    bolster_axis_offset_mm: float = _field("opt")
    #: The physics step of the first contact of the bolster (1-based), or None when there was none.
    bolster_first_touch_step: int = _field("opt", dtype="int")
    visual_window: tuple = _field("opt", dtype="pair")
    visual_window_end: dict = _field("opt", dtype="dict")
    visual_steps_not_reached: int = _field("opt", dtype="int")
    press_fk: dict = _field("opt", dtype="dict")
    #: The first top face of the tofu, in the kitchen frame, z [m] (t2_press_loop's first_top_z_kitchen_m).
    press_top_face_m: float = _field("opt")
    #: The edge sag's reference: positions (N_p, 3) m, plate_centre (3,), plate_yaw_rad, expected_edge_mm {minus_v, minus_u},
    #: knife_plane (point, normal) or None, ref_step.
    edge_sag_ref: dict = _field("opt", dtype="dict")
    #: The ticks the sag is recorded in: (first, last) tick indices, both included (P2b's first tick to the start of L5).
    edge_sag_window_ticks: tuple = _field("opt", dtype="tickpair")
    #: The tick rows of the gate window (P4's measured ticks 2 to 5, mapped through st.ticks).
    edge_sag_gate_rows: list = _field("opt", dtype="list")

    # -- the board, the cut and the solver's end state ----------------------------------------------------
    board_top_rig_m: float = _field("req")
    board_plane_mpm_mm: float = _field("req")
    board_physx_top_mm: float = _field("opt")
    #: The board geometry of 7판 3e절 (coder 2's pure computation): a dict with collider_above_plane_under_path_max_mm (mm; the judged value,
    #: > 0 is above the MPM plane over the knife path F), footprint_gap_mm, path_gap_mm, visible_footprint_gap_mm, visible_path_gap_mm
    #: ({min, median, max}, mm, plane minus the collider's top), bolster_handle_clearance_mm and bolster_handle_plan_mm (mm). Optional:
    #: without the collider value, 6c is board_collider_not_read.
    board_geometry: dict = _field("opt", dtype="dict")
    n_cuts: int = _field("opt", dtype="int")
    ligament_mm: float = _field("opt")
    connected_pieces: int = _field("opt", dtype="int")
    smallest_piece_frac: float = _field("opt")
    small_piece_thickness_mm: float = _field("opt")
    #: 11판 3h: the small piece's thickness along its own thinnest axis, mm (piece_facts). The value item 8g judges. Absent with fewer than two
    #: groups or no cut, and then 8g is INCONCLUSIVE (the e_v thickness above is not put in its place).
    small_piece_pca_thickness_mm: float = _field("opt")
    #: The angle between that thinnest axis and the blade normal e_v, degrees in 0–90. Record only: no judge reads it.
    small_piece_pca_axis_vs_ev_deg: float = _field("opt")
    #: The solver block's height along z, mm (t2_finish: 1e3 × (block_max[2] − block_min[2])). Item 8g reads it: a slice as thick as the block
    #: has no thinnest axis to read the thickness on. Absent, 8g is INCONCLUSIVE (block_height_not_measured); no constant is put in its place.
    block_height_mm: float = _field("opt")
    slice_thickness_mm: float = _field("req")
    wall_region_hits: int = _field("opt", dtype="int")
    bottom_layer_height_mm: float = _field("opt")
    floating_count: int = _field("opt", dtype="int")
    vram_max_mb: float = _field("opt")
    #: Per camera ("front", "wrist_left", "wrist_right"): frames, black, flat, occluded, max_dark_fraction, bad_tick_flags (T, bool).
    camera_stats: dict = _field("req", dtype="dict")
    record_errors: dict = _field("req", dtype="dict")

    # -- per-step arrays (length n_steps) ------------------------------------------------------------------
    step_t_s: np.ndarray = _field("req", axis="step")
    step_advanced: np.ndarray = _field("req", axis="step")
    step_rest_reason: np.ndarray = _field("req", axis="step", dtype="str")
    knife_force_meas_N: np.ndarray = _field("req", shape=(3,), axis="step")
    knife_force_applied_N: np.ndarray = _field("req", shape=(3,), axis="step")
    knife_moment_meas_Nm: np.ndarray = _field("req", shape=(3,), axis="step")
    knife_moment_applied_Nm: np.ndarray = _field("req", shape=(3,), axis="step")
    knife_capped: np.ndarray = _field("req", axis="step")
    knife_pos_m: np.ndarray = _field("req", shape=(3,), axis="step")
    knife_quat_xyzw: np.ndarray = _field("req", shape=(4,), axis="step")
    #: The lowest point of the blade over the MPM board plane, mm (the runner's, from the knife pose and the blade geometry).
    blade_min_z_mm: np.ndarray = _field("req", axis="step")
    arm_collision_flag_steps: np.ndarray = _field("req", axis="step")
    arm_scene_contact_steps: np.ndarray = _field("req", axis="step")
    knife_background_hits_steps: np.ndarray = _field("req", axis="step")
    #: The joints after each physics step, the loop's q16 (left 7, left gear, right 7, right gear): (N, 16). What the knife's mount drift is
    #: recomputed from (the knife in the kitchen frame against the wrist's forward kinematics in the rig frame). Record-only: the judge does
    #: not read it, and it is left out when the loop did not read the joints.
    q16_step: np.ndarray = _field("opt", shape=(16,), axis="step")
    plate_centre_m: np.ndarray = _field("opt", shape=(3,), axis="step")
    plate_yaw_rad: np.ndarray = _field("opt", axis="step")
    press_force_step_N: np.ndarray = _field("opt", shape=(3,), axis="step")
    press_moment_step_Nm: np.ndarray = _field("opt", shape=(3,), axis="step")
    press_load_centre_step_mm: np.ndarray = _field("opt", shape=(2,), axis="step")
    press_penetration_step_mm: np.ndarray = _field("opt", axis="step")
    press_penetration_wmean_step_mm: np.ndarray = _field("opt", axis="step")
    press_work_step_J: np.ndarray = _field("opt", axis="step")
    press_contacts_step: np.ndarray = _field("opt", axis="step")
    press_capped_step: np.ndarray = _field("opt", axis="step")
    press_area_step_m2: np.ndarray = _field("opt", axis="step")
    press_tangential_solver_step_N: np.ndarray = _field("opt", shape=(2,), axis="step")
    press_clamped_step: np.ndarray = _field("opt", axis="step")
    press_xi_max_step_m: np.ndarray = _field("opt", axis="step")
    press_slip_step_m: np.ndarray = _field("opt", axis="step")
    press_rest_reason_step: np.ndarray = _field("opt", axis="step", dtype="str")
    torque_cap_steps: np.ndarray = _field("opt", axis="step")
    vis_shell_min_step_mm: np.ndarray = _field("opt", axis="step")
    vis_particle_min_step_mm: np.ndarray = _field("opt", axis="step")
    vis_part_step: np.ndarray = _field("opt", axis="step", dtype="str")
    bolster_clearance_step_mm: np.ndarray = _field("opt", axis="step")
    mpm_step_wall_ms: np.ndarray = _field("opt", axis="step")

    # -- per-tick arrays (length n_steps / 12) --------------------------------------------------------------
    knife_drift_tick_mm: np.ndarray = _field("req", axis="tick")
    knife_drift_tick_deg: np.ndarray = _field("req", axis="tick")
    force_balance_residual_tick_N: np.ndarray = _field("req", axis="tick")
    board_pose_tick: np.ndarray = _field("req", shape=(7,), axis="tick")
    edge_sag_z_tick: np.ndarray = _field("opt", shape="any", axis="tick")
    food_centroid_tick_m: np.ndarray = _field("opt", shape=(3,), axis="tick")
    food_axis_tick: np.ndarray = _field("opt", shape=(3,), axis="tick")
    #: The two arms' exact gap per physics step [mm] (the exact distance between the two arms' hulls), counted on the CPU after the run;
    #: NaN where a step was not counted. None when it was not counted at all.
    two_arm_gap_step_mm: np.ndarray = _field("opt", axis="step")
    #: The planned gap per physics step [mm], from the planned rows before the run (the same exact distance); NaN where not known.
    two_arm_gap_planned_step_mm: np.ndarray = _field("opt", axis="step")


#: The cameras, in the order of the bad-frame columns in the arrays.
CAMERAS = ("front", "wrist_left", "wrist_right")
#: The fields of one camera's statistics.
CAMERA_KEYS = ("frames", "black", "flat", "occluded", "max_dark_fraction", "bad_tick_flags")
#: The fields of the edge sag reference.
EDGE_SAG_REF_KEYS = ("positions", "plate_centre", "plate_yaw_rad", "expected_edge_mm", "knife_plane", "ref_step")


def _is_int(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _is_nan_scalar(x):
    return isinstance(x, (float, np.floating)) and math.isnan(float(x))


def _is_window(x):
    return isinstance(x, (tuple, list)) and len(x) == 2


def n_ticks(run):
    """The tick count of the run: n_steps / 12 (the run's own n_steps must already be checked)."""
    return run.n_steps // STEPS_PER_TICK


def _check_steps_pair(name, pair, n):
    first, last = pair
    if not (1 <= first <= last <= n):
        raise RunStateError(f"{name} = {pair} is not inside the physics steps 1..{n} (both ends included)")


def _check_ticks_pair(name, pair, t):
    first, last = pair
    if not (0 <= first <= last < t):
        raise RunStateError(f"{name} = {pair} is not inside the ticks 0..{t - 1} (both ends included)")


def _check_array(name, value, meta, n, t):
    arr = np.asarray(value)
    axis = meta["axis"]
    length = n if axis == "step" else t
    shape = meta["shape"]
    if shape == "any":  # a 2-D array whose second size is set by the edge sag's reference (the chosen particles)
        if arr.ndim < 1:
            raise RunStateError(f"{name} must have one {axis} axis of {length}")
    elif arr.ndim != 1 + (0 if shape is None else len(shape)):
        raise RunStateError(f"{name} has shape {arr.shape}: expected one {axis} axis of {length} and trailing {shape}")
    if arr.shape[0] != length:
        raise RunStateError(f"{name} has {arr.shape[0]} {axis}s, the run has {length}")
    if shape not in (None, "any") and arr.shape[1:] != tuple(shape):
        raise RunStateError(f"{name} has trailing shape {arr.shape[1:]}: expected {tuple(shape)}")


def _check_scalar(name, value, meta):
    dtype = meta["dtype"]
    if dtype == "int" and not _is_int(value):
        raise RunStateError(f"{name} must be an int, got {value!r}")
    if dtype == "bool" and not isinstance(value, (bool, np.bool_)):
        raise RunStateError(f"{name} must be a bool, got {value!r}")
    if dtype == "str" and not isinstance(value, str):
        raise RunStateError(f"{name} must be a str, got {value!r}")
    if dtype == "dict" and not isinstance(value, dict):
        raise RunStateError(f"{name} must be a dict, got {value!r}")
    if dtype == "list" and not isinstance(value, (list, tuple)):
        raise RunStateError(f"{name} must be a list, got {value!r}")
    if dtype == "float" and not (isinstance(value, (int, float, np.floating)) and not isinstance(value, bool)):
        raise RunStateError(f"{name} must be a number, got {value!r}")


def validate(run):
    """Checks every field against its kind and shape, and the run's step and tick counts against each other.

    Returns:
        RunState: ``run`` itself, so calls chain.

    Raises:
        RunStateError: naming the first field that is missing, of the wrong type or shape, or inconsistent.
    """
    if not isinstance(run, RunState):
        raise RunStateError(f"expected a RunState, got {type(run).__name__}")
    n_steps = run.n_steps
    if n_steps is UNSET or not _is_int(n_steps) or n_steps < STEPS_PER_TICK or n_steps % STEPS_PER_TICK:
        raise RunStateError(f"n_steps must be a multiple of {STEPS_PER_TICK} that is at least {STEPS_PER_TICK}, got {n_steps!r}")
    t = n_ticks(run)
    for f in dataclasses.fields(RunState):
        value, meta, name, kind = getattr(run, f.name), f.metadata, f.name, f.metadata["kind"]
        if kind == "tri":
            if value is UNSET or value is NOT_MEASURED:
                continue
            if value is not None and (not _is_int(value) or not 1 <= value <= n_steps):
                raise RunStateError(f"{name} must be None (the cut did not begin), NOT_MEASURED, or a physics step 1..{n_steps}")
            continue
        if value is UNSET:
            if kind in ("req", "null"):
                raise RunStateError(f"{name} is required")
            continue
        if value is None:
            if kind == "req":
                raise RunStateError(f"{name} is required, and None is not a value for it")
            continue  # null: None is the value; opt: no source
        if _is_nan_scalar(value):
            if kind in ("req", "null"):
                raise RunStateError(f"{name} is NaN: a required value must be measured")
            continue  # opt: no source
        if meta["axis"] is not None:
            _check_array(name, value, meta, n_steps, t)
        elif meta["dtype"] == "pair":
            _check_steps_pair(name, _as_pair(name, value), n_steps)
        elif meta["dtype"] == "tickpair":
            _check_ticks_pair(name, _as_pair(name, value), t)
        elif meta["shape"] is not None:  # the 4x4 solver frame
            arr = np.asarray(value, dtype=float)
            if arr.shape != tuple(meta["shape"]):
                raise RunStateError(f"{name} has shape {arr.shape}, expected {meta['shape']}")
        else:
            _check_scalar(name, value, meta)
            _check_known(name, value, n_steps)
    if len(run.tick_names) != t:
        raise RunStateError(f"tick_names has {len(run.tick_names)} names, the run has {t} ticks")
    if not all(isinstance(x, str) for x in run.tick_names):
        raise RunStateError("tick_names must be phase-name strings")
    _check_consistency(run)
    return run


#: The keys a dict field must have, exactly: the record writes each key from them, so a wrong name is refused rather than written under it.
DICT_KEYS = {"coupling_blown_first": ("reason", "solver_t", "step")}


def _is_finite_number(x):
    return isinstance(x, (int, float, np.floating)) and not isinstance(x, bool) and math.isfinite(float(x))


def _check_known(name, value, n_steps):
    if name in DICT_KEYS:
        if sorted(value) != list(DICT_KEYS[name]):
            raise RunStateError(f"{name} must have exactly the keys {', '.join(DICT_KEYS[name])}; got {sorted(value)}")
        if not _is_int(value["step"]) or not 0 <= value["step"] <= n_steps:
            raise RunStateError(f"{name}['step'] must be the coupling's step counter (0..{n_steps}), got {value['step']!r}")
        if not _is_finite_number(value["solver_t"]):
            raise RunStateError(f"{name}['solver_t'] must be a finite time, got {value['solver_t']!r}")
        if not isinstance(value["reason"], str) or not value["reason"]:
            raise RunStateError(f"{name}['reason'] must be a non-empty str, got {value['reason']!r}")
    if name == "solver_warnings" and not all(isinstance(x, str) for x in value):
        raise RunStateError("solver_warnings must be a list of str")


def _as_pair(name, value):
    if not (isinstance(value, (tuple, list)) and len(value) == 2 and all(_is_int(v) for v in value)):
        raise RunStateError(f"{name} must be a (first, last) pair of ints, got {value!r}")
    return int(value[0]), int(value[1])


#: The endings a run can have without a stop name (coder 2's LoopResult.ended_by; only "pose_error" for now).
ENDED_BY_VALUES = ("pose_error",)


def _check_consistency(run):
    """Cross-field rules the record depends on."""
    has_pose_error = isinstance(run.pose_error, dict)
    if isinstance(run.coupling_blown_first, dict) and not bool(run.coupling_blown):  # a np.bool_ True is a blown coupling too
        raise RunStateError("coupling_blown_first is given, but the coupling is not blown: the first blow is recorded for a blown coupling only")
    if run.ended_by is not UNSET and run.ended_by is not None:
        if run.ended_by not in ENDED_BY_VALUES:
            raise RunStateError(f"ended_by must be one of {ENDED_BY_VALUES}, got {run.ended_by!r}")
        if not has_pose_error:
            raise RunStateError("ended_by is set without a pose_error: only a pose_error ending is recorded as ended_by")
    if has_pose_error and run.ended_by != "pose_error":
        raise RunStateError("a run with a pose_error ended by it: ended_by must be 'pose_error' (the record must not read as no stop)")
    if isinstance(run.edge_sag_ref, dict):
        missing = [k for k in EDGE_SAG_REF_KEYS if k not in run.edge_sag_ref]
        if missing:
            raise RunStateError(f"edge_sag_ref lacks {missing}")
        if not isinstance(run.edge_sag_z_tick, np.ndarray) or run.edge_sag_window_ticks is UNSET:
            raise RunStateError("edge_sag_ref needs edge_sag_z_tick and edge_sag_window_ticks (the recorded ticks)")
    if isinstance(run.camera_stats, dict):
        if tuple(sorted(run.camera_stats)) != tuple(sorted(CAMERAS)):
            raise RunStateError(f"camera_stats must hold exactly the cameras {CAMERAS}, got {sorted(run.camera_stats)}")
        for cam in CAMERAS:
            stats = run.camera_stats[cam]
            missing = [k for k in CAMERA_KEYS if k not in stats]
            if missing:
                raise RunStateError(f"camera_stats[{cam!r}] lacks {missing}")
            flags = np.asarray(stats["bad_tick_flags"])
            if flags.shape != (n_ticks(run),):
                raise RunStateError(f"camera_stats[{cam!r}].bad_tick_flags must have one value per tick ({n_ticks(run)})")
    if not isinstance(run.v_cut_m_s, (int, float)) or not math.isfinite(float(run.v_cut_m_s)) or float(run.v_cut_m_s) <= 0:
        raise RunStateError(f"v_cut_m_s must be a positive finite speed, got {run.v_cut_m_s!r}")
    if _is_window(run.r3b_descent_window):
        length = run.r3b_descent_window[1] - run.r3b_descent_window[0] + 1
        if length % STEPS_PER_TICK:
            raise RunStateError(f"r3b_descent_window has {length} steps: the R3b tick count needs a multiple of {STEPS_PER_TICK}")
    if _is_window(run.r3b_phase_window):
        length = run.r3b_phase_window[1] - run.r3b_phase_window[0] + 1
        if length % STEPS_PER_TICK:
            raise RunStateError(f"r3b_phase_window has {length} steps: the R3b tick count needs a multiple of {STEPS_PER_TICK}")
    if _is_window(run.r3b_descent_window) and _is_window(run.r3b_phase_window):
        if not (run.r3b_phase_window[0] <= run.r3b_descent_window[0] and run.r3b_descent_window[1] <= run.r3b_phase_window[1]):
            raise RunStateError("the R3b descent window must lie inside the R3b phase window")
    if _is_window(run.visual_window):
        # the shell is always measured; the particle array (V1 has no particle probe) and the part names are optional
        if not isinstance(run.vis_shell_min_step_mm, np.ndarray):
            raise RunStateError("visual_window needs vis_shell_min_step_mm (the shell's steps of the visual check)")
    if _is_window(run.after_gate_window):
        needed = [k for k in ("food_centroid_tick_m", "food_axis_tick") if not isinstance(getattr(run, k), np.ndarray)]
        if needed:
            raise RunStateError(f"after_gate_window needs {needed} (the tofu's centroid and axis per tick)")
    if _is_window(run.r3b_descent_window) and run.r3b_descent_complete is UNSET:
        raise RunStateError("r3b_descent_window needs r3b_descent_complete (whether it is the whole descent)")


def new(**values):
    """A RunState from keyword values, validated. Fields not given stay UNSET (and are then checked by their kind)."""
    unknown = set(values) - {f.name for f in dataclasses.fields(RunState)}
    if unknown:
        raise RunStateError(f"not RunState fields: {sorted(unknown)}")
    return validate(RunState(**values))


# -- the field lists a runner's facts are checked against (the code lead's request, 2026-11-15) -----------------------------

#: The optional fields whose presence depends on a condition the producer checks (kind opt, so no check fails when they are absent): the
#: condition is written beside each. The record code gives the keys these feed only when the condition holds.
CONDITIONAL_NOTES = {
    "pose_error": "only when the coupler saw a pose error; then it carries an int count (the record refuses it without one)",
    "ended_by": "only with pose_error (ended_by is 'pose_error' then)",
    "joint_q_steps": "with joint_limit_lo and joint_limit_hi together: the joint limit's first steps",
    "joint_limit_lo": "with joint_q_steps and joint_limit_hi together",
    "joint_limit_hi": "with joint_q_steps and joint_limit_lo together",
    "vis_particle_min_step_mm": "absent in V1 (no particle probe): the record then has no particle keys",
    "vis_part_step": "absent when the probe gives no part names",
    "vis_particle_probe_seconds": "the probe's per-step time; an empty or absent list gives no timing keys",
    "vis_particle_probe_rebuilds": "with the timing list: the candidate-list rebuild count when given",
}


def field_specs():
    """Every RunState field as {name: (kind, shape, dtype, axis)}, from its declaration, in declaration order. The kinds: req (a value, never
    None or NaN), null (a value, None allowed, UNSET refused), opt (may be UNSET: see CONDITIONAL_NOTES), tri (the cut's start: None, NOT_MEASURED,
    UNSET or a physics step)."""
    return {f.name: (f.metadata["kind"], f.metadata["shape"], f.metadata["dtype"], f.metadata["axis"]) for f in dataclasses.fields(RunState)}


def required_fields():
    """The fields a run must give: kind req or null (see field_specs). A frozenset of names."""
    return frozenset(name for name, spec in field_specs().items() if spec[0] in ("req", "null"))


def conditional_fields():
    """The tri fields (the cut's start, whose value depends on the cut) and the opt fields that CONDITIONAL_NOTES explains."""
    specs = field_specs()
    return frozenset(name for name, spec in specs.items() if spec[0] == "tri") | frozenset(CONDITIONAL_NOTES)


def unfilled_required(*sources):
    """The required fields that none of the given sources gives: a loop's fields, a facts dict's keys, and so on (each an iterable of names).
    An empty list means every required field has a source, so the run can be built from them."""
    given = set().union(*(set(source) for source in sources)) if sources else set()
    return sorted(required_fields() - given)


def unknown_names(*sources):
    """The names the sources give that are not RunState fields (a misspelt key, or a name the run does not take)."""
    given = set().union(*(set(source) for source in sources)) if sources else set()
    return sorted(given - set(field_specs()))
