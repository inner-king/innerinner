# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The records of a T2 episode and the facts the outcome judge reads from them (W6, coder 1, 2026-11-15).

The names and formats are the schema in twoarm/t2_runner/T2_RECORD_SCHEMA_ko.md, which the episode runner writes. This module
turns the records into the facts that tofu_outcome_t2.evaluate_outcome_t2 reads, and into the LeRobot episode columns. Pure: no
simulator, and no import of the modules that write the records.

Rules that the functions keep:

* A value that was not measured is NaN, and a NaN is never turned into a zero (tick_stats, window_max_force).
* A fact the record does not hold is left out of the facts, so the judge marks the kind unchecked. Nothing is filled with 0 or False.
* The R3b window is a range of physics step numbers, counted from 1 as the coupler counts them, both ends included.
"""

import copy
import itertools
import math

import numpy as np

import t2_edge_sag as edge_sag
import t2_run_state as rs
import t2_runtime as rt
import press_gates as pg
import tofu_outcome_t2 as judge

#: The steps of one tick (the runner's 12 physics steps; press_control_mpm.STEPS_PER_TICK).
STEPS_PER_TICK = 12
#: The knife force band of the R3b window that the request's V-gate uses (todo 18). It is a record of the batch, not a judgement
#: (batch_force_line); it is not in THRESHOLDS_T2 and no kind reads it.
N3_HIGH_N = 0.235
#: The facts the judge reads and the record holds under the same name (copied as they are, see facts_from_record).
FACT_KEYS = (
    "stopped", "stop_source", "press_stage_reached", "phases_run", "gate", "arm_collision", "arm_scene_contact",
    "visual_penetration", "knife_mount_drift", "bolster", "torque_at_cap", "joint_limit", "after_gate", "ligament_mm", "n_cuts",
    "knife_not_down", "connected_pieces", "small_piece_thickness_mm", "slice_thickness_mm", "smallest_piece_frac",
    "blade_edge_min_mm", "board", "camera_frames", "record_errors", "bottom_layer_height_mm", "floating_count",
)
#: The recorded-only facts of the contract's last row: no judge reads them, and they are passed through when the record has them.
RECORDED_ONLY_KEYS = ("blade_force_N", "press_force_N", "press_depth_mm", "press_pressure_nominal_kpa",
                      "press_load_centre_uv_mm", "force_balance_residual_N", "mpm_step_ms", "solver_steps", "idle_steps")
#: The six gate conditions of the judge's order (tofu_outcome_t2.GATE_CONDITIONS_T2).
GATE_NAMES = tuple(name for name, _kind, _key in judge.GATE_CONDITIONS_T2)


def _is_finite_number(x):
    return isinstance(x, (int, float, np.floating, np.integer)) and not isinstance(x, bool) and math.isfinite(float(x))


def _steps(force_steps):
    """(N,) of |F| from (N,) values or (N, 3) vectors, as floats (NaN kept)."""
    a = np.asarray(force_steps, dtype=float)
    if a.ndim == 2 and a.shape[1] == 3:
        return np.linalg.norm(a, axis=1)
    if a.ndim == 1:
        return np.abs(a)
    raise ValueError(f"force steps are (N,) magnitudes or (N, 3) vectors, got shape {a.shape}")


def tick_stats(values12):
    """The mean, minimum and maximum of one tick's 12 step values (a dict of floats).

    NaN steps (not measured) are left out of the three numbers; when every step is NaN the three are NaN. A step is never taken as
    zero.

    Raises:
        ValueError: if the tick is not 12 values.
    """
    v = np.asarray(values12, dtype=float).reshape(-1)
    if v.shape != (STEPS_PER_TICK,):
        raise ValueError(f"a tick has {STEPS_PER_TICK} steps: got {v.size}")
    good = v[np.isfinite(v)]
    if good.size == 0:
        return {"mean": math.nan, "min": math.nan, "max": math.nan}
    return {"mean": float(good.mean()), "min": float(good.min()), "max": float(good.max())}


def _check_steps(n, first_step, last_step):
    for name, value in (("first_step", first_step), ("last_step", last_step)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an int physics step number: {value!r}")
    if not 1 <= first_step <= last_step <= n:
        raise ValueError(f"the window {first_step}..{last_step} is not inside the {n} physics steps 1..{n}")


def window_median_force(force_steps, first_step, last_step):
    """The median |F| over the physics steps first_step..last_step (1-based, both ends included), or None when a step of the window is
    not measured (NaN). The same definition as the V1 verdict's median (t2_v1_judge.window_median_force); recorded beside the maximum."""
    mags = _steps(force_steps)
    _check_steps(mags.size, first_step, last_step)
    part = mags[first_step - 1:last_step]
    if np.isnan(part).any():
        return None
    return float(np.median(part))


def window_max_force(force_steps, first_step, last_step):
    """The largest |F| over the physics steps first_step..last_step (1-based, both ends included), or None.

    ``force_steps`` holds one value per physics step (the magnitude, or the vector). Steps outside the window do not count. A NaN
    inside the window means a step was not measured, so the maximum is not known and the result is None: a maximum over the steps
    that were measured would be a smaller number than the window's.

    Raises:
        ValueError: if the window is not inside the steps.
    """
    mags = _steps(force_steps)
    _check_steps(mags.size, first_step, last_step)
    part = mags[first_step - 1:last_step]
    if np.isnan(part).any():
        return None
    return float(part.max())


def whole_episode_max(force_steps):
    """The largest finite |F| over every physics step (recorded only), or None when no step has a finite value."""
    mags = _steps(force_steps)
    good = mags[np.isfinite(mags)]
    return float(good.max()) if good.size else None


#: The fact whose null is a value: ``stopped: null`` says the episode was not stopped, and the judge reads it as its context 'none'.
#: Every other null is a value that was not measured, and the fact is left out. (stop_source's null reads as absent in the judge's
#: _Context, so it is left out too; it does not need to be a value.)
NULL_IS_A_VALUE = ("stopped",)


def _copy_key(rec, key, out):
    if key not in rec:
        return
    if rec[key] is None and key not in NULL_IS_A_VALUE:
        return
    out[key] = copy.deepcopy(rec[key])


def facts_from_record(rec):
    """The facts of one episode for ``tofu_outcome_t2.evaluate_outcome_t2``, from the episode record (episode.json as a dict).

    Each fact keeps the record's name and format (T2_RECORD_SCHEMA_ko.md §4). A fact the record does not hold is left out, so the
    judge gives unchecked, and nothing is put in its place. NaN, inf and bool values are passed as they are: the judge reads them as
    missing (unchecked), which is its rule. ``sim_blown`` is written through t2_runtime.assemble_facts when there is a pose_error,
    which makes it True with the reason "pose_error"; without a pose_error it is the record's own flag, or absent.

    The thresholds are not in the facts: they go to evaluate_outcome_t2 as its own argument.

    Args:
        rec (dict): the episode record. Its ``head`` holds the cut_force_basis.

    Returns:
        dict: the facts.
    """
    facts = {}
    for key in FACT_KEYS:
        _copy_key(rec, key, facts)
    if isinstance(facts.get("gate"), dict):
        conditions = facts["gate"].get("conditions")
        if isinstance(conditions, dict):
            facts["gate"] = {"conditions": {name: conditions[name] for name in GATE_NAMES if name in conditions}}
        else:
            del facts["gate"]
    for key in RECORDED_ONLY_KEYS:
        _copy_key(rec, key, facts)
    head = rec.get("head") if isinstance(rec.get("head"), dict) else {}
    _copy_key(head, "cut_force_basis", facts)
    pose_error = rec.get("pose_error")
    if pose_error is not None:
        if not isinstance(pose_error, dict) or not isinstance(pose_error.get("count"), int):
            raise ValueError("pose_error must be the coupler's record with an int count")
        facts = rt.assemble_facts(facts, pose_error=pose_error, pose_error_steps=pose_error["count"])
    elif "sim_blown" in rec and isinstance(rec["sim_blown"], bool):
        facts["sim_blown"] = rec["sim_blown"]
    return facts


def _step_or_null(x):
    """True when x is a physics step number (an int from 1) or null: the values the cut-start fields may hold."""
    return x is None or (isinstance(x, (int, np.integer)) and not isinstance(x, bool) and int(x) >= 1)


def cut_start_check(rec):
    """Whether the cut began on its command, from the three step numbers (T2_RECORD_SCHEMA_ko.md §1.3, the V1 assertion).

    ``begin_cut_commanded_step`` is the physics step on which the runner gave begin_cut=True; ``begin_cut_observed_step`` is the first
    step at which the coupling's CouplingStep.cut was not None (null: no cut began). The R3b window's first step is ``r3b.first_step``.
    A cut that began on its command has commanded == r3b.first_step == observed. The statuses:

    * "ok": all three agree.
    * "auto": a cut began at a step other than the command (or with no command): the coupling's own rule began it.
    * "not_began": a command was given and no cut began.
    * "r3b_mismatch": the command is not the R3b window's first step.
    * "none": no command and no cut.
    * "no_r3b": the R3b window's first step is missing.
    * "invalid": a value is not a physics step number from 1, or null. Nothing is guessed.

    Returns:
        dict: ``status``, ``commanded``, ``observed``, ``r3b_first``.
    """
    commanded = rec.get("begin_cut_commanded_step")
    observed = rec.get("begin_cut_observed_step")
    r3b = rec.get("r3b") if isinstance(rec.get("r3b"), dict) else {}
    r3b_first = r3b.get("first_step")
    out = {"commanded": commanded, "observed": observed, "r3b_first": r3b_first}
    if not (_step_or_null(commanded) and _step_or_null(observed)):
        return dict(out, status="invalid")
    if r3b_first is not None and not _step_or_null(r3b_first):
        return dict(out, status="invalid")
    if r3b_first is None:
        return dict(out, status="no_r3b")
    if commanded is None and observed is None:
        return dict(out, status="none")
    if commanded is None or observed != commanded:
        return dict(out, status="auto" if observed is not None else "not_began")
    if commanded != r3b_first:
        return dict(out, status="r3b_mismatch")
    return dict(out, status="ok")


def tangential_to_world(solver_xy, S):
    """The sideways force of the press plate, from the solver's frame to the kitchen (world) frame: a turn only, no shift.

    ``press_tangential_step_N`` is the world frame's (the kitchen's, the frame press_force_N is in). The solver gives it in its own
    frame, two components; ``S`` is the 4x4 map from solver_frame (world to solver), so world = R^T solver, with R its rotation
    (a turn about z). The third component is zero, so the two world components are returned.

    Args:
        solver_xy: (N, 2) or (2,) the solver-frame components [N].
        S: (4, 4) the map from solver_frame.

    Returns:
        (N, 2) (or (2,)) the world-frame components [N], the same length.

    Raises:
        ValueError: if S does not turn about z only (its z axis is the world's z).
    """
    S = np.asarray(S, dtype=float)
    R = S[:3, :3]
    if abs(R[2, 2] - 1.0) > 1e-9 or abs(R[2, 0]) > 1e-9 or abs(R[2, 1]) > 1e-9:
        raise ValueError("S must turn about z only (its z axis is the world's z) to carry a sideways force")
    v = np.asarray(solver_xy, dtype=float)
    single = v.ndim == 1
    v2 = v.reshape(1, 2) if single else v.reshape(-1, 2)
    v3 = np.column_stack([v2, np.zeros(v2.shape[0])])
    world = v3 @ R  # row vectors: (R^T v)^T = v^T R
    out = world[:, :2]
    return out.reshape(2) if single else out


#: The episode columns' names, in the order episode_columns gives them.
COLUMN_NAMES = ("t2_failure", "t2_failures", "t2_failure_where", "t2_success", "t2_basic_success", "t2_unchecked", "t2_stopped",
                "t2_sim_blown", "t2_pose_error_tool", "t2_r3b_max_force_N", "t2_force_whole_max_N", "t2_v_cut_m_s", "t2_r3b_ticks",
                "t2_ticks", "t2_n_cuts", "t2_knife_not_down_min_mm", "t2_begin_cut_commanded_step", "t2_begin_cut_observed_step",
                "t2_cut_start_status")


def _float_or_none(x):
    return float(x) if _is_finite_number(x) else None


def _step_or_none(x):
    """A physics step number from 1, or None: a bool, a float or a number below 1 is not a step."""
    return int(x) if _step_or_null(x) and x is not None else None


def episode_columns(rec, outcome):
    """The LeRobot episode columns (``--episode-extra``) of one episode: the outcome's kind and state, the record's force and
    speed, and one margin column per thin margin (``t2_margin_<name>_mm``). A missing value is None, never 0.

    Args:
        rec (dict): the episode record.
        outcome (dict): the result of ``tofu_outcome_t2.evaluate_outcome_t2``.

    Returns:
        dict: column name to value (str, bool, float, int or None).
    """
    failures = outcome.get("failures") or []
    where = outcome.get("failure_where") or {}
    unchecked = outcome.get("unchecked") or {}
    r3b = rec.get("r3b") if isinstance(rec.get("r3b"), dict) else {}
    pose_error = rec.get("pose_error") if isinstance(rec.get("pose_error"), dict) else None
    kd = rec.get("knife_not_down") if isinstance(rec.get("knife_not_down"), dict) else {}
    # The same value the facts give: a pose_error is a blow-up whatever the record's own flag says (assemble_facts).
    sim_blown = True if pose_error else (rec.get("sim_blown") if isinstance(rec.get("sim_blown"), bool) else None)
    ticks = None
    if isinstance(rec.get("ticks"), int) and not isinstance(rec.get("ticks"), bool):
        ticks = rec["ticks"]
    n_cuts = rec.get("n_cuts")
    cols = {
        "t2_failure": outcome.get("failure"),
        "t2_failures": "|".join(failures),
        "t2_failure_where": where.get(outcome.get("failure")) if outcome.get("failure") else None,
        "t2_success": bool(outcome.get("success")),
        "t2_basic_success": outcome.get("basic_success") if isinstance(outcome.get("basic_success"), bool) else None,
        "t2_unchecked": "|".join(sorted(unchecked)),
        "t2_stopped": rec.get("stopped") if isinstance(rec.get("stopped"), str) else None,
        "t2_sim_blown": sim_blown,
        "t2_pose_error_tool": pose_error.get("tool") if pose_error else None,
        "t2_r3b_max_force_N": _float_or_none(r3b.get("max_force_N")),
        "t2_force_whole_max_N": _float_or_none(rec.get("force_whole_max_N")),
        "t2_v_cut_m_s": _float_or_none(rec.get("v_cut_m_s")),
        "t2_r3b_ticks": r3b.get("ticks") if isinstance(r3b.get("ticks"), int) and not isinstance(r3b.get("ticks"), bool) else None,
        "t2_ticks": ticks,
        "t2_n_cuts": n_cuts if isinstance(n_cuts, int) and not isinstance(n_cuts, bool) else None,
        "t2_knife_not_down_min_mm": _float_or_none(kd.get("min_mm")),
        "t2_begin_cut_commanded_step": _step_or_none(rec.get("begin_cut_commanded_step")),
        "t2_begin_cut_observed_step": _step_or_none(rec.get("begin_cut_observed_step")),
        "t2_cut_start_status": cut_start_check(rec)["status"],
    }
    for name, row in (rec.get("margins") or {}).items():
        cols[f"t2_margin_{name}_mm"] = _float_or_none(row.get("margin_mm")) if isinstance(row, dict) else None
    return cols


def batch_force_line(records):
    """The batch's R3b force line: each episode's R3b window maximum |F| against N3_HIGH_N (0.235 N), reported and not judged.

    Each record gives ``r3b.max_force_N`` (window_max_force over the R3b window), ``force_whole_max_N`` (the whole episode) and
    ``v_cut_m_s``. A value that is missing, NaN, inf or a bool is unchecked: it is listed with None and counted in ``unchecked``, so
    no episode disappears from the line. A value equal to 0.235 N is not over it; only a larger value is counted.

    Returns:
        dict: ``values`` (one entry per record, in order: r3b_max_force_N, force_whole_max_N, v_cut_m_s, over_limit (bool or None)),
        ``over`` (the count of R3b maxima above N3_HIGH_N), ``unchecked`` (the count without a finite R3b maximum), ``limit_N``,
        and ``line`` (one text line for the batch's log).
    """
    values, over, unchecked = [], 0, 0
    for index, rec in enumerate(records):
        if not isinstance(rec, dict):
            values.append({"episode": index, "r3b_max_force_N": None, "force_whole_max_N": None, "v_cut_m_s": None,
                           "over_limit": None})
            unchecked += 1
            continue
        r3b = rec.get("r3b") if isinstance(rec.get("r3b"), dict) else {}
        r3b_max = _float_or_none(r3b.get("max_force_N"))
        whole = _float_or_none(rec.get("force_whole_max_N"))
        speed = _float_or_none(rec.get("v_cut_m_s"))
        over_limit = None if r3b_max is None else r3b_max > N3_HIGH_N
        if r3b_max is None:
            unchecked += 1
        elif over_limit:
            over += 1
        values.append({"episode": index, "r3b_max_force_N": r3b_max, "force_whole_max_N": whole, "v_cut_m_s": speed,
                       "over_limit": over_limit})
    shown = ", ".join("-" if v["r3b_max_force_N"] is None else f"{v['r3b_max_force_N']:.4f}" for v in values)
    line = (f"R3b max |F| per episode (N): [{shown}]; over {N3_HIGH_N} N: {over}; unchecked (no finite R3b maximum): {unchecked}")
    return {"values": values, "over": over, "unchecked": unchecked, "limit_N": N3_HIGH_N, "line": line}


# -- the episode record from a run's facts (W6c stage 2) ------------------------------------------------------
#
# build_episode_record turns one run's RunState (t2_run_state.py) into the record of T2_RECORD_SCHEMA_ko.md: episode.json's dict and
# episode.npz's arrays. Each key is either a field copied as it is, or a computation from the fields with the functions above. A key
# whose source is missing is left out (never 0, False or null), except where the schema says null is a value (T2_RUN_STATE_ko.md §0).

SCHEMA_VERSION = "t2_episode/1"
#: The frames of the record's values (schema §1.1 head.frames).
EPISODE_FRAMES = {"world": "kitchen", "press_tangential_step_N": "world", "press_tangential_solver_step_N": "solver",
                  "press_force_N": "world"}
#: The press footprint 4 x 3.0 x 9.4 mm^2 (= 112.8 mm^2) in m^2: the area the nominal pressure divides by (schema §1.4).
PRESS_FOOTPRINT_M2 = 4 * 3.0e-3 * 9.4e-3
#: The per-step arrays the record always holds (schema §2.1 and the runner's steps).
STEP_ARRAYS = ("step_t_s", "step_advanced", "step_rest_reason", "knife_force_meas_N", "knife_force_applied_N", "knife_moment_meas_Nm",
               "knife_moment_applied_Nm", "knife_capped", "knife_pos_m", "knife_quat_xyzw", "blade_min_z_mm")
#: The per-step arrays that exist when the press ran (schema §2.1).
PRESS_STEP_ARRAYS = ("plate_centre_m", "plate_yaw_rad", "press_force_step_N", "press_moment_step_Nm", "press_load_centre_step_mm",
                     "press_penetration_step_mm", "press_penetration_wmean_step_mm", "press_work_step_J", "press_contacts_step",
                     "press_capped_step", "press_area_step_m2", "press_clamped_step", "press_xi_max_step_m", "press_slip_step_m",
                     "press_rest_reason_step")
#: The raw arrays the schema adds (T2_RECORD_SCHEMA_ko.md §7): the flags, the visual and bolster steps, the board and drift ticks.
ADDED_STEP_ARRAYS = ("arm_collision_flag_steps", "arm_scene_contact_steps", "knife_background_hits_steps", "torque_cap_steps",
                     "vis_shell_min_step_mm", "vis_particle_min_step_mm", "vis_part_step", "bolster_clearance_step_mm",
                     "mpm_step_wall_ms", "two_arm_gap_step_mm", "two_arm_gap_planned_step_mm", "q16_step")
ADDED_TICK_ARRAYS = ("knife_drift_tick_mm", "knife_drift_tick_deg", "force_balance_residual_tick_N", "board_pose_tick",
                     "edge_sag_z_tick", "food_centroid_tick_m", "food_axis_tick")


def _given(x):
    """A value was given: not unset, not None, not the NOT_MEASURED marker, and not a NaN scalar (a scalar NaN is not measured)."""
    if x is rs.UNSET or x is None or x is rs.NOT_MEASURED:
        return False
    return not (isinstance(x, (float, np.floating)) and math.isnan(float(x)))


def _nan_reduce(values, fn):
    """fn over the finite values (None when there are none), with no warning for an all-NaN input."""
    a = np.asarray(values, dtype=float)
    good = a[np.isfinite(a)]
    return float(fn(good)) if good.size else None


def _nanmean(values):
    return _nan_reduce(values, np.mean)


def _nanmin(values):
    return _nan_reduce(values, np.min)


def _nanmax(values):
    return _nan_reduce(values, np.max)


def _nanmean_by_axis(values, axis):
    """The mean over ``axis`` of the finite values; a position with none is NaN (no warning)."""
    a = np.asarray(values, dtype=float)
    finite = np.isfinite(a)
    total = np.where(finite, a, 0.0).sum(axis=axis)
    count = finite.sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _tick_of_step(step):
    """The tick (from 0) that holds a physics step (from 1): the tick t holds steps 12t+1 .. 12t+12."""
    return (int(step) - 1) // STEPS_PER_TICK


def _tick_stats_array(values, n_ticks):
    """The mean, minimum and maximum of each tick's 12 step values (tick_stats); each is (T,), NaN where a tick has no value."""
    rows = [tick_stats(r) for r in np.asarray(values, dtype=float).reshape(n_ticks, STEPS_PER_TICK)]
    return (np.array([r["mean"] for r in rows]), np.array([r["min"] for r in rows]), np.array([r["max"] for r in rows]))


def _flag_any(flags):
    """True when a step has the flag, False when none has it and all are measured, None when a step is unmeasured and none has it."""
    a = np.asarray(flags, dtype=float)
    if np.any(a == 1):
        return True
    if np.isnan(a).any():
        return None
    return False


def _flag_count(flags):
    """How many steps have the flag, or None when a step is unmeasured (the count would not be known)."""
    a = np.asarray(flags, dtype=float)
    if np.isnan(a).any():
        return None
    return int(np.sum(a == 1))


def _solver_block(run):
    """The solver's record: the commit, the grid, the knife, the config and the coupling as the solver and coupling objects held them."""
    cfg = dict(run.solver_config)
    for key in ("dx", "particles_per_axis"):
        if key not in cfg:
            raise rs.RunStateError(f"solver_config lacks {key!r}")
    ppa = int(cfg["particles_per_axis"])
    block = {"commit": run.solver_commit, "dx_m": float(cfg["dx"]), "particles_per_axis": ppa,
             "particles_per_cell": ppa ** 3, "dt_s": float(run.solver_dt_s), "n_particles": int(run.solver_n_particles),
             "device": run.solver_device, "material": run.solver_material, "knife": dict(run.solver_knife), "config": cfg,
             "coupling": dict(run.solver_coupling),
             "plate": None if run.solver_plate is None else dict(run.solver_plate),
             "plate_source": run.solver_plate_source}
    if _given(run.solver_from_world):
        block["solver_from_world"] = np.asarray(run.solver_from_world, dtype=float).tolist()
    return block


def _blow_block(run):
    """sim_blown (and its reason, the pose_error and the blown reasons) through t2_runtime.assemble_facts, which checks them."""
    facts = {}
    if _given(run.blown_reasons):
        facts["blown_reasons"] = [str(x) for x in run.blown_reasons]
    pose_error = run.pose_error if _given(run.pose_error) else None
    if pose_error is not None and "count" not in pose_error:
        raise rs.RunStateError("pose_error needs its count (the steps it covers)")
    try:
        out = rt.assemble_facts(facts, pose_error=pose_error, pose_error_steps=pose_error["count"] if pose_error else 0,
                                blown=run.coupling_blown)
    except (ValueError, AssertionError) as exc:
        raise rs.RunStateError(str(exc)) from exc
    return {key: out[key] for key in ("sim_blown", "sim_blown_reason", "pose_error", "blown_reasons") if key in out}


def _two_arm_gap(run):
    """The two arms' exact gap, measured and planned (prereg V1 run scope): the measured minimum over the steps that were counted, with its
    step (from 1), tick and phase; the count of the steps counted and of those that failed; the planned minimum with its step; and the planned
    gap at the measured minimum's step. Each side's keys are left out when that side has no value; NaN steps never take a minimum.
    None when neither side has a value."""
    gap = {}
    measured = np.asarray(run.two_arm_gap_step_mm, dtype=float) if _given(run.two_arm_gap_step_mm) else None
    planned = np.asarray(run.two_arm_gap_planned_step_mm, dtype=float) if _given(run.two_arm_gap_planned_step_mm) else None
    if measured is not None and np.isfinite(measured).any():
        finite = np.isfinite(measured)
        index = int(np.nanargmin(measured))
        step = index + 1
        tick = _tick_of_step(step)
        gap.update(min_mm=float(measured[index]), step=step, tick=tick, phase=run.tick_names[tick],
                   steps_measured=int(finite.sum()), steps_failed=int(measured.size - finite.sum()))
    if planned is not None and np.isfinite(planned).any():
        gap["planned_min_mm"] = float(np.nanmin(planned))
        gap["planned_step_min"] = int(np.nanargmin(planned)) + 1
        if "step" in gap and np.isfinite(planned[gap["step"] - 1]):
            gap["planned_at_measured_min_mm"] = float(planned[gap["step"] - 1])
    return gap or None


def _torque_at_cap(flags, tick_names, arm, joint):
    """torque_at_cap: the longest run of capped steps and the whole count; the start and end stages of the longest run."""
    a = np.asarray(flags, dtype=float)
    if np.isnan(a).any():
        return None
    out = {"max_run_steps": 0, "total_steps_at_cap": int(np.sum(a == 1))}
    if arm is not None:
        out["arm"] = arm
    if joint is not None:
        out["joint"] = joint
    best, pos = (0, None, None), 0
    for value, group in itertools.groupby(a == 1):
        length = sum(1 for _ in group)
        if value and length > best[0]:
            best = (length, pos, pos + length - 1)
        pos += length
    if best[1] is not None:
        first, last = best[1] + 1, best[2] + 1  # physics steps from 1
        out.update(max_run_steps=best[0], first_step=first, start_stage=tick_names[_tick_of_step(first)],
                   end_stage=tick_names[_tick_of_step(last)])
    return out


def _after_gate(centroid, axis, first_tick, last_tick):
    """centroid_move_mm: the largest distance of the tofu's centroid from its first tick in the window; axis_turn_deg: the largest turn of
    its principal axis from the first tick's (the axis has no sign, so the angle is taken between the lines). None when unmeasured."""
    c = np.asarray(centroid, dtype=float)[first_tick:last_tick + 1]
    a = np.asarray(axis, dtype=float)[first_tick:last_tick + 1]
    move = 1e3 * np.linalg.norm(c - c[0], axis=1).max()
    cos = np.abs(a @ a[0]) / (np.linalg.norm(a, axis=1) * np.linalg.norm(a[0]))
    turn = np.degrees(np.arccos(np.clip(cos, 0.0, 1.0))).max()
    if not (math.isfinite(move) and math.isfinite(turn)):
        return None
    return {"centroid_move_mm": float(move), "axis_turn_deg": float(turn)}


def _arm_longest_run(q, lo, hi, tol):
    """The longest run, over an arm's seven joints, of physics steps within ``tol`` of a limit: (its length, its first physics step counted
    from 1). (0, None) when no step is within tol. A tie is the earlier run. press_gates.joint_limit_record measures the same runs (its
    ``<=`` and its per-joint maximum), and the record test checks the two lengths agree."""
    q = np.asarray(q, dtype=float).reshape(-1, 7)
    lo = np.asarray(lo, dtype=float).reshape(7)
    hi = np.asarray(hi, dtype=float).reshape(7)
    near = (q - lo <= tol) | (hi - q <= tol)
    best_len, best_first = 0, None
    for j in range(7):
        run, start = 0, None
        for i in range(near.shape[0]):
            if near[i, j]:
                if run == 0:
                    start = i
                run += 1
                if run > best_len or (run == best_len and start + 1 < best_first):
                    best_len, best_first = run, start + 1
            else:
                run = 0
    return best_len, best_first


def _board_geometry_record(geometry):
    """The board's geometry keys of 7판 3e절, copied exactly (no rounding). A value that is not finite is left out, so the judge gives
    board_collider_not_read for the collider value; the gap dicts keep their own min, median and max.

    The live-path value is the same quantity with the knife's path taken at the recorded blade pose; it is record-only, and the judge (6c)
    reads only the planned-path key, so a live value never decides the verdict."""
    out = {}
    for key in ("collider_above_plane_under_path_max_mm", "collider_above_plane_under_live_path_max_mm",
                "bolster_handle_clearance_mm", "bolster_handle_plan_mm"):
        value = geometry.get(key)
        if _finite_scalar(value):
            out[key] = float(value)
    for key in ("footprint_gap_mm", "path_gap_mm", "visible_footprint_gap_mm", "visible_path_gap_mm"):
        gap = geometry.get(key)
        if isinstance(gap, dict) and all(_finite_scalar(gap.get(name)) for name in ("min", "median", "max")):
            out[key] = {name: float(gap[name]) for name in ("min", "median", "max")}
    return out


def _finite_scalar(x):
    return isinstance(x, (int, float, np.floating)) and not isinstance(x, (bool, np.bool_)) and math.isfinite(float(x))


def _board_motion(pose):
    """The board's largest move [mm] and turn [deg] from its first tick, over the ticks with a finite pose (None when there is none), and the
    physics step of the largest move. The pose is one per tick, so that step is the first step of its tick, counted from 1: the record cannot
    say which step within the tick the board moved in."""
    p = np.asarray(pose, dtype=float)
    ok = np.isfinite(p).all(axis=1)
    if not ok.any():
        return None, None, None
    rows = np.flatnonzero(ok)
    first = int(rows[0])
    dist = 1e3 * np.linalg.norm(p[ok, :3] - p[first, :3], axis=1)
    k = int(np.argmax(dist))
    move = float(dist[k])
    q0 = p[first, 3:7] / np.linalg.norm(p[first, 3:7])
    qn = p[ok, 3:7] / np.linalg.norm(p[ok, 3:7], axis=1)[:, None]
    turn = np.degrees(2.0 * np.arccos(np.clip(np.abs(qn @ q0), 0.0, 1.0))).max()
    return move, float(turn), int(rows[k]) * STEPS_PER_TICK + 1


def _probe_time_keys(seconds, rebuilds):
    """The particle probe's timing keys (the code lead's request): the median and the largest time per step in ms (copy included) and the
    number of timed steps, plus the candidate-list rebuild count when it is given. An empty list gives no keys, so a run without the probe
    carries none of them. The same definition as t2_visual_probe.step_time_summary, computed here so the record does not import the probe."""
    if not seconds:
        return {}
    ms = np.asarray(seconds, dtype=float) * 1000.0
    out = {"vis_particle_probe_median_ms": float(np.median(ms)), "vis_particle_probe_max_ms": float(ms.max()),
           "vis_particle_probe_steps": int(ms.size)}
    if rebuilds is not None:
        out["vis_particle_probe_rebuilds"] = int(rebuilds)
    return out


def _part_name(value):
    """The part name of one step, or None when the step has none. The probe gives part index -1 for a value at or beyond the band (the part
    is not meaningful there), and the runner names that step '' or '-1': the record then writes no part, and never a band in its place."""
    text = "" if value is None else str(value).strip()
    return None if text in ("", "-1", "None", "nan") else text


def _visual_penetration(run):
    """The W4 record of the visual check over the window: the shell and the particle minima, the unmeasured step counts, and where the smaller
    minimum is (its part, its tick and its phase; a tie takes the particle minimum).

    The particle array is optional (V1 has no particle probe): without it there are no particle keys, and unmeasured_steps counts the shell's
    unmeasured steps alone. ``shell_unmeasured_steps`` counts the shell's unmeasured steps (the shell's own count, always given);
    ``particle_unmeasured_steps`` the particle's (given with the particle array); ``unmeasured_steps`` the steps where any given item is
    unmeasured. The part name is the shell's: vis_part_step names the shell's part, so it is given only when the shell's minimum is the
    smaller (a particle minimum has no part until RunState carries particle part names).
    """
    lo, hi = run.visual_window
    shell = np.asarray(run.vis_shell_min_step_mm, dtype=float)[lo - 1:hi]
    has_particle = _given(run.vis_particle_min_step_mm)
    particle = np.asarray(run.vis_particle_min_step_mm, dtype=float)[lo - 1:hi] if has_particle else None
    unmeasured = np.isnan(shell)
    out = {"steps": hi - lo + 1, "shell_unmeasured_steps": int(np.sum(unmeasured))}
    if has_particle:
        out["particle_unmeasured_steps"] = int(np.sum(np.isnan(particle)))
        unmeasured = unmeasured | np.isnan(particle)
    out["unmeasured_steps"] = int(np.sum(unmeasured))
    s_min = _nanmin(shell)
    p_min = _nanmin(particle) if has_particle else None
    if s_min is not None:
        out["shell_min_mm"] = s_min
    if p_min is not None:
        out["particle_min_mm"] = p_min
    candidates = [(value, name) for value, name in ((p_min, "particle"), (s_min, "shell")) if value is not None]
    if candidates:
        _, which = min(candidates)
        index = int(np.nanargmin(shell if which == "shell" else particle))
        step = lo + index
        tick = _tick_of_step(step)
        out.update(tick=tick, phase=run.tick_names[tick])
        if which == "shell" and _given(run.vis_part_step):
            name = _part_name(run.vis_part_step[step - 1])
            if name is not None:
                out["part"] = name
    if _given(run.visual_window_end):
        out["window_ended_by"] = dict(run.visual_window_end)
    if _given(run.visual_steps_not_reached):
        out["steps_not_reached"] = int(run.visual_steps_not_reached)
    return out


def _press_depth_step_mm(run):
    """The plate's depth below the first top face [mm, down is +]: the measured plate's underside centre (plate_centre_m, z) against
    press_top_face_m, both in the kitchen frame. None when the top face is not given."""
    if not _given(run.press_top_face_m):
        return None
    return 1e3 * (float(run.press_top_face_m) - np.asarray(run.plate_centre_m, dtype=float)[:, 2])


def _edge_sag(run, t):
    """The edge sag summary (press_edge_sag_mm) and its arrays (T,2,4) and (T,), from the reference and the recorded ticks."""
    ref = run.edge_sag_ref
    positions = np.asarray(ref["positions"], dtype=float).reshape(-1, 3)
    knife = None
    if ref["knife_plane"] is not None:
        point, normal = ref["knife_plane"]
        knife = (np.asarray(point, dtype=float), np.asarray(normal, dtype=float))
    ed = edge_sag.EdgeSag(positions, ref["plate_centre"], float(ref["plate_yaw_rad"]), ref["expected_edge_mm"], knife_plane=knife,
                          ref_step=ref["ref_step"])
    lo, hi = run.edge_sag_window_ticks
    z = np.asarray(run.edge_sag_z_tick, dtype=float)
    for tick in range(t):
        inside = lo <= tick <= hi
        ed.record(tick, z[tick], in_window=inside)
    r3b_end = _tick_of_step(run.r3b_phase_window[1]) if _given(run.r3b_phase_window) else None
    summary = ed.summary(list(run.edge_sag_gate_rows), r3b_end, phase_of_row={i: name for i, name in enumerate(run.tick_names)})
    per, far = ed.npz_arrays(t)
    return summary, per, far


def rig_board_vs_kitchen_um(board_top_rig_m, rig_z_m):
    """The board's top from the rig's value to the kitchen's (the rig's z shift, rig z_m, added to the rig value) minus the kitchen P3 plane, in um.

    Both sides are then in the kitchen frame: the rig value alone minus the kitchen constant mixes the two frames and reads the rig's shift."""
    return float((board_top_rig_m + rig_z_m - rt.BOARD_TOP_P3_KITCHEN_M) * 1e6)


def build_episode_record(run, rig_z_m=None):
    """The record of one T2 episode from its RunState: (episode_json, arrays).

    ``episode_json`` is the dict of schema §1 (the head keys at the top level; ``solver`` nests the solver's record). ``arrays`` maps each
    name of schema §2 (and the §7 additions) to a float64 array (or a str array for the phase and reason names). A key or an array whose
    source is missing is not in the output.

    Args:
        run (t2_run_state.RunState): the run's facts. Checked first (t2_run_state.validate).

    Returns:
        tuple: (dict, dict of numpy arrays).

    Raises:
        t2_run_state.RunStateError: when a field is missing, of the wrong shape, or the facts disagree (for example a blown coupling with a
            blown reason that is not recorded as blown).
    """
    rs.validate(run)
    t = run.n_steps // STEPS_PER_TICK
    ep, arr = {}, {}
    ep["schema"] = SCHEMA_VERSION
    ep["frames"] = dict(EPISODE_FRAMES)
    ep["episode_id"] = run.episode_id
    ep["seed"] = int(run.seed)
    ep["cut_force_basis"] = run.cut_force_basis
    ep["material"] = dict(run.material)
    if _given(run.batch_sha256):  # a run with no batch (V1) leaves the key out
        ep["batch_sha256"] = run.batch_sha256
    ep["layout_sha256"] = run.layout_sha256
    ep["cart_sha256"] = run.cart_sha256
    ep["input"] = dict(run.input_record)
    ep["solver"] = _solver_block(run)
    ep["thresholds"] = {"judge": dict(run.thresholds_judge), "controller": dict(run.controller_params)}
    if all(_given(x) for x in (run.margin_thresholds, run.margin_measured, run.margin_senses)):
        try:
            ep["margins"] = rt.margins(run.margin_thresholds, run.margin_measured, run.margin_senses)
        except ValueError as exc:
            raise rs.RunStateError(str(exc)) from exc

    # -- the stop, the gate and the blow-up ---------------------------------------------------------------
    ep["stopped"] = run.stopped
    ep["stop_source"] = run.stop_source
    ep["press_stage_reached"] = run.press_stage_reached
    ep["phases_run"] = list(run.phases_run)
    ep["tick_names"] = list(run.tick_names)  # the phase of each tick: the report names a fired row's phase with it
    seconds = list(run.vis_particle_probe_seconds) if _given(run.vis_particle_probe_seconds) else []
    rebuilds = run.vis_particle_probe_rebuilds if _given(run.vis_particle_probe_rebuilds) else None
    ep.update(_probe_time_keys(seconds, rebuilds))
    if _given(run.gate_conditions):
        ep["gate"] = {"conditions": dict(run.gate_conditions)}
    ep.update(_blow_block(run))
    if isinstance(run.coupling_blown_first, dict):  # the coupling's first blow; no key when it never blew
        first = run.coupling_blown_first
        ep["coupling_blown_first"] = {"step": int(first["step"]), "solver_t": float(first["solver_t"]), "reason": str(first["reason"])}
    if _given(run.solver_warnings):  # an empty list is a run with no warning, and the key stays
        ep["solver_warnings"] = [str(x) for x in run.solver_warnings]
    two_arm = _two_arm_gap(run)
    if two_arm is not None:
        ep["two_arm_gap"] = two_arm
    if _given(run.ended_by):
        ep["ended_by"] = run.ended_by  # a pose-error ending says so; a normal ending or one with a stop name has no such key

    # -- the cut and its windows ---------------------------------------------------------------------------
    ep["v_cut_m_s"] = float(run.v_cut_m_s)
    ep["ticks"] = t
    ep["begin_cut_commanded_step"] = None if run.begin_cut_commanded_step is None else int(run.begin_cut_commanded_step)
    if run.begin_cut_observed_step is not rs.UNSET and run.begin_cut_observed_step is not rs.NOT_MEASURED:
        ep["begin_cut_observed_step"] = None if run.begin_cut_observed_step is None else int(run.begin_cut_observed_step)
    force = run.knife_force_meas_N
    if _given(run.pre_cut_window):
        first, last = run.pre_cut_window
        pre = {"first_step": first, "last_step": last}
        m = window_max_force(force, first, last)
        if m is not None:
            pre["max_force_N"] = m
        edge = _nanmin(np.asarray(run.blade_min_z_mm, dtype=float)[first - 1:last])
        if edge is not None:
            pre["min_edge_mm"] = edge
        ep["pre_cut_contact"] = pre
    if _given(run.r3b_descent_window):
        first, last = run.r3b_descent_window
        r3b = {"first_step": first, "last_step": last, "ticks": (last - first + 1) // STEPS_PER_TICK,
               "complete": bool(run.r3b_descent_complete)}
        m = window_max_force(force, first, last)
        if m is not None:
            r3b["max_force_N"] = m
        median = window_median_force(force, first, last)
        if median is not None:
            r3b["median_force_N"] = median  # the verdict's statistic, beside the maximum (T2_RECORD_SCHEMA §1.3)
        ep["r3b"] = r3b
    if _given(run.r3b_phase_window):
        first, last = run.r3b_phase_window
        ep["r3b_phase"] = {"first_step": first, "last_step": last, "ticks": (last - first + 1) // STEPS_PER_TICK}
        kd = _nanmin(np.asarray(run.blade_min_z_mm, dtype=float)[first - 1:last])  # the whole R3b phase, the bottom hold included
        if kd is not None:
            ep["knife_not_down"] = {"min_mm": kd}
    whole = whole_episode_max(force)
    if whole is not None:
        ep["force_whole_max_N"] = whole
    capped = _flag_count(run.knife_capped)
    if capped is not None:
        ep["wrench_cap_steps"] = capped
    edge_min = _nanmin(run.blade_min_z_mm)
    if edge_min is not None:
        ep["blade_edge_min_mm"] = edge_min
    drift_mm = np.asarray(run.knife_drift_tick_mm, dtype=float)
    if np.isfinite(drift_mm).any():
        k = int(np.nanargmax(drift_mm))
        mount = {"max_mm": float(drift_mm[k]), "phase": run.tick_names[k], "tick": k}
        max_deg = _nanmax(run.knife_drift_tick_deg)
        if max_deg is not None:
            mount["max_deg"] = max_deg
        ep["knife_mount_drift"] = mount
    for key, flags in (("arm_collision", run.arm_collision_flag_steps), ("arm_scene_contact", run.arm_scene_contact_steps)):
        value = _flag_any(flags)
        if value is not None:
            ep[key] = value
    hits = np.asarray(run.knife_background_hits_steps, dtype=float)
    count = None if np.isnan(hits).any() else int(np.sum(hits))  # a NaN step leaves the count unknown
    if count is not None:
        background = {"count": count}
        if count > 0:
            background["first_tick"] = _tick_of_step(int(np.flatnonzero(hits > 0)[0]) + 1)
        ep["knife_background_contact"] = background
    if _given(run.after_gate_window) and _given(run.food_centroid_tick_m) and _given(run.food_axis_tick):
        lo, hi = run.after_gate_window
        ag = _after_gate(run.food_centroid_tick_m, run.food_axis_tick, lo, hi)
        if ag is not None:
            ep["after_gate"] = dict(ag, first_tick=lo, last_tick=hi)

    # -- the bolster, the torque, the joints, the background ------------------------------------------------
    bolster = {}
    if _given(run.bolster_clearance_step_mm):
        clear = np.asarray(run.bolster_clearance_step_mm, dtype=float)
        # the steps the clearance could not be read (NaN): counted, never taken as zero or as the band
        bolster["unmeasured_steps"] = int(np.sum(~np.isfinite(clear)))
        if np.isfinite(clear).any():
            index = int(np.nanargmin(clear))  # the whole episode's least value (the verdict reads it), one value per physics step from 1
            tick = _tick_of_step(index + 1)
            bolster.update(clearance_mm=float(clear[index]), min_step=index + 1, min_tick=tick, min_phase=run.tick_names[tick])
            if _given(run.r3b_phase_window):
                first, last = run.r3b_phase_window
                window = clear[first - 1:last]  # the R3b phase window, 1-based, both ends in: recorded for the report, not judged
                if np.isfinite(window).any():
                    bolster["r3b_min_mm"] = float(np.nanmin(window))
    if _given(run.bolster_first_touch_step):
        bolster["first_touch_tick"] = _tick_of_step(run.bolster_first_touch_step)
    if _given(run.bolster_axis_offset_mm):
        bolster["axis_offset_mm"] = float(run.bolster_axis_offset_mm)
    if bolster:
        ep["bolster"] = bolster
    if _given(run.torque_cap_steps):
        torque = _torque_at_cap(run.torque_cap_steps, run.tick_names, run.torque_cap_arm if _given(run.torque_cap_arm) else None,
                                run.torque_cap_joint if _given(run.torque_cap_joint) else None)
        if torque is not None:
            ep["torque_at_cap"] = torque
    if _given(run.joint_limit_failed):
        ep["joint_limit"] = {side: {"failed": bool(run.joint_limit_failed[side])}
                             for side in ("left", "right") if side in run.joint_limit_failed}
        if _given(run.joint_q_steps) and _given(run.joint_limit_lo) and _given(run.joint_limit_hi):
            q, lo, hi = (np.asarray(x, dtype=float) for x in (run.joint_q_steps, run.joint_limit_lo, run.joint_limit_hi))
            for side, cols in (("left", slice(0, 7)), ("right", slice(7, 14))):
                if side in ep["joint_limit"]:
                    _length, first = _arm_longest_run(q[:, cols], lo[cols], hi[cols], pg.JOINT_LIMIT_TOL_RAD)
                    ep["joint_limit"][side]["longest_run_first_step"] = first
    if _given(run.background_collider):
        ep["background_collider"] = dict(run.background_collider)
    if _given(run.visual_window):
        # always written when the window is given: a shell with no value says so through its counts, not by leaving the record out
        ep["visual_penetration"] = _visual_penetration(run)

    # -- the press --------------------------------------------------------------------------------------------
    if _given(run.press_fk):
        ep["press_fk_check"] = dict(run.press_fk)
    ep["press_controller"] = dict(run.controller_params)
    if _given(run.press_force_step_N):
        pf = np.asarray(run.press_force_step_N, dtype=float)
        mag_mean, mag_min, mag_max = _tick_stats_array(np.linalg.norm(pf, axis=1), t)
        arr["press_force_tick_mean_N"], arr["press_force_tick_min_N"], arr["press_force_tick_max_N"] = mag_mean, mag_min, mag_max
        pressure = mag_mean / PRESS_FOOTPRINT_M2 / 1000.0  # kPa
        arr["press_pressure_tick_kpa"] = pressure
        forces = {"mean_xyz": _nanmean_by_axis(pf, 0), "min_xyz": np.nanmin(np.where(np.isfinite(pf), pf, np.inf), axis=0),
                  "max_xyz": np.nanmax(np.where(np.isfinite(pf), pf, -np.inf), axis=0)}
        if np.isfinite(forces["mean_xyz"]).all() and np.isfinite(pf).any(axis=0).all():
            ep["press_force_N"] = {key: [float(v) for v in value] for key, value in forces.items()}
        pressure_stats = {"mean": _nanmean(pressure), "max": _nanmax(pressure)}
        if all(v is not None for v in pressure_stats.values()):
            ep["press_pressure_nominal_kpa"] = pressure_stats
    if _given(run.press_load_centre_step_mm):
        uv = np.asarray(run.press_load_centre_step_mm, dtype=float)
        arr["press_load_centre_tick_mm"] = _nanmean_by_axis(uv.reshape(t, STEPS_PER_TICK, 2), 1)
        mean_u, mean_v = _nanmean(uv[:, 0]), _nanmean(uv[:, 1])
        if mean_u is not None and mean_v is not None:
            ep["press_load_centre_uv_mm"] = {"mean_u": mean_u, "mean_v": mean_v}
    if _given(run.plate_centre_m) and _given(run.press_top_face_m):
        depth = _press_depth_step_mm(run)
        d_mean, d_min, d_max = _tick_stats_array(depth, t)
        arr["press_depth_tick_mean_mm"], arr["press_depth_tick_min_mm"], arr["press_depth_tick_max_mm"] = d_mean, d_min, d_max
        depth_stats = {"mean": _nanmean(d_mean), "min": _nanmin(d_min), "max": _nanmax(d_max)}
        if all(v is not None for v in depth_stats.values()):
            ep["press_depth_mm"] = depth_stats
    if _given(run.press_tangential_solver_step_N):
        arr["press_tangential_solver_step_N"] = np.asarray(run.press_tangential_solver_step_N, dtype=float)
        if _given(run.solver_from_world):
            arr["press_tangential_step_N"] = tangential_to_world(run.press_tangential_solver_step_N, run.solver_from_world)
    if _given(run.edge_sag_ref):
        summary, per, far = _edge_sag(run, t)
        ep["press_edge_sag_mm"] = summary
        arr["press_edge_sag_tick_mm"], arr["press_edge_sag_far_tick_mm"] = per, far

    # -- the blade, the board, the cut's end state ----------------------------------------------------------
    blade_mean, _, blade_max = _tick_stats_array(np.linalg.norm(np.asarray(force, dtype=float), axis=1), t)
    arr["blade_force_tick_mean_N"], arr["blade_force_tick_max_N"] = blade_mean, blade_max
    arr["blade_force_tick_down_N"] = _tick_stats_array(-np.asarray(force, dtype=float)[:, 2], t)[0]
    blade = {"mean": _nanmean(blade_mean), "max": _nanmax(blade_max)}
    if all(v is not None for v in blade.values()):
        ep["blade_force_N"] = blade
    balance = np.asarray(run.force_balance_residual_tick_N, dtype=float)
    mean_balance = _nanmean(balance)
    if mean_balance is not None:
        ep["force_balance_residual_N"] = {"mean": mean_balance}
    move, turn, move_step = _board_motion(run.board_pose_tick)
    plane = float(run.board_plane_mpm_mm)
    board = {"plane_height_mm": plane}
    if _given(run.board_physx_top_mm):  # the PhysX box's highest point (the AABB top) above the MPM plane: recorded, never judged (7판 3e절)
        physx = float(run.board_physx_top_mm)
        board.update(physx_top_mm=physx, highest_point_mm=physx - plane)  # positive is above
    if _given(run.board_geometry):
        board.update(_board_geometry_record(run.board_geometry))
    if move is not None:
        board.update(max_move_mm=move, max_turn_deg=turn, max_move_step=move_step)
    ep["board"] = board
    # the rig's board top moved to the kitchen before the comparison (the kitchen P3 plane); None when the rig is not given: not measured, never the
    # unshifted difference (-71044 um, the slot 2 run's mixed-frame value)
    ep["board_plane_rig_vs_p3_um"] = None if rig_z_m is None else rig_board_vs_kitchen_um(run.board_top_rig_m, rig_z_m)
    if _given(run.n_cuts):  # a read that failed leaves its key out; the verdict reads the missing key as no value (4b)
        ep["n_cuts"] = int(run.n_cuts)
    if _given(run.cut_plane_solver_y_m):  # the force reference's plane (4.2판 §2b); absent when not measured
        ep["cut_plane_solver_y_m"] = float(run.cut_plane_solver_y_m)
    if _given(run.cut_plane_from_plus_v_mm):
        ep["cut_plane_from_plus_v_mm"] = float(run.cut_plane_from_plus_v_mm)  # exact: the force reference is chosen on this value, never rounded
    if _given(run.cut_plane_plan_solver_y_m):
        ep["cut_plane_plan_solver_y_m"] = float(run.cut_plane_plan_solver_y_m)  # the plan's ideal pose's plane, exact (record only)
    if _given(run.cut_plane_angle_deg):
        ep["cut_plane_angle_deg"] = float(run.cut_plane_angle_deg)  # signed, in degrees; near +-180 compare modulo 360 (record only)
    # the post-run reads: a read that failed leaves its key out (the run is still written), and the verdict reads the missing key as no value
    for key, value in (("ligament_mm", run.ligament_mm), ("connected_pieces", run.connected_pieces),
                       ("smallest_piece_frac", run.smallest_piece_frac), ("small_piece_thickness_mm", run.small_piece_thickness_mm),
                       ("wall_region_hits", run.wall_region_hits),
                       # 11판 3h: the principal-axis thickness (judged), its angle to e_v (record only), and the block's height (judged)
                       ("small_piece_pca_thickness_mm", run.small_piece_pca_thickness_mm),
                       ("small_piece_pca_axis_vs_ev_deg", run.small_piece_pca_axis_vs_ev_deg), ("block_height_mm", run.block_height_mm)):
        if _given(value):
            ep[key] = int(value) if key in ("connected_pieces", "wall_region_hits") else float(value)
    ep["slice_thickness_mm"] = float(run.slice_thickness_mm)  # the plan's thickness: required, not a read
    if _given(run.bottom_layer_height_mm):
        ep["bottom_layer_height_mm"] = float(run.bottom_layer_height_mm)
    if _given(run.floating_count):
        ep["floating_count"] = int(run.floating_count)
    if _given(run.mpm_step_wall_ms):
        wall = np.asarray(run.mpm_step_wall_ms, dtype=float)
        finite = wall[np.isfinite(wall)]
        if finite.size:
            # the verdict's 6a statistic is the mean over the steps the solver advanced (rest and skipped steps are NaN and not in it); the median
            # and p90 are kept for the report
            ep["mpm_step_ms"] = {"mean": float(np.mean(finite)), "median": float(np.median(finite)), "p90": float(np.percentile(finite, 90))}
    if _given(run.vram_max_mb):
        ep["vram_mb"] = {"max": float(run.vram_max_mb)}
    adv = np.asarray(run.step_advanced, dtype=float)
    if not np.isnan(adv).any():
        ep["solver_steps"] = int(np.sum(adv == 1))
        ep["idle_steps"] = int(np.sum(adv == 0))
    cameras, flags = {}, []
    for cam in rs.CAMERAS:
        st = run.camera_stats[cam]
        bad = np.asarray(st["bad_tick_flags"], dtype=float)
        bad_ticks = np.flatnonzero(bad == 1)
        cameras[cam] = {"frames": st["frames"], "black": st["black"], "flat": st["flat"], "occluded": st["occluded"],
                        "bad_frames": int(np.sum(bad == 1)),
                        "first_bad_tick": int(bad_ticks[0]) if bad_ticks.size else None,
                        "last_bad_tick": int(bad_ticks[-1]) if bad_ticks.size else None,
                        "max_dark_fraction": st["max_dark_fraction"]}
        flags.append(bad)
    ep["camera_frames"] = cameras
    arr["camera_bad_tick_flags"] = np.column_stack(flags)
    ep["record_errors"] = dict(run.record_errors)

    # -- the arrays --------------------------------------------------------------------------------------------
    for name in STEP_ARRAYS:
        arr[name] = np.asarray(getattr(run, name))
    for name in PRESS_STEP_ARRAYS + ADDED_STEP_ARRAYS + ADDED_TICK_ARRAYS:
        if _given(getattr(run, name)):
            arr[name] = np.asarray(getattr(run, name))
    arr["knife_force_meas_N"] = np.asarray(force, dtype=float)
    arr["tick_phase"] = np.asarray(run.tick_names, dtype=str)
    arr["force_balance_residual_tick_N"] = balance
    arr["blade_force_tick_mean_N"] = blade_mean
    arr["blade_force_tick_max_N"] = blade_max
    arr = {name: (value if value.dtype.kind in "US" else value.astype(float)) for name, value in arr.items()}
    return ep, arr
