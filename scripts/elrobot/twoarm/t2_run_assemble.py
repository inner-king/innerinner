# SPDX-License-Identifier: Apache-2.0
"""The RunState of one T2 run, from the episode loop's result and the runner's facts (2026-11-15).

The loop (t2_episode_loop.run_episode_loop) gives the physics steps (their wrench, cap, rest reason and press reaction), the ticks and their
names, the stop, the plate poses per step, the board's pose per tick, the cut flags and any pose error. The rest of the facts (the solver's
record, the cameras, the sha256s, the gaps counted after the run, the probe's time per step, the knife's pose per step) come from the runner as
``facts``, a dict of RunState fields. This module only joins the two: each loop-derived field is read from the loop's result, and the facts
cannot override it. The checks are the RunState's (t2_run_state.new validates the kinds, shapes and counts).

Unmeasured steps: a step the coupler skipped (SkippedStep: a pose that is not finite) has no wrench and no reaction. Its arrays are NaN, its
rest reason is "", and the record counts it as not measured (T2_RECORD_SCHEMA_ko.md §0: a NaN in an array is the measured-nothing step).
"""

import numpy as np

import t2_knife_path as K
import t2_run_state as RS

#: The fields the loop gives. A key in ``facts`` for one of these is an error (the loop is the one source).
LOOP_FIELDS = frozenset({
    "n_steps", "tick_names", "phases_run", "stopped", "stop_source", "begin_cut_commanded_step", "begin_cut_observed_step",
    "pose_error", "ended_by", "board_pose_tick", "plate_centre_m", "plate_yaw_rad",
    "knife_force_meas_N", "knife_force_applied_N", "knife_moment_meas_Nm", "knife_moment_applied_Nm", "knife_capped",
    "step_advanced", "step_rest_reason", "press_force_step_N", "press_moment_step_Nm", "press_load_centre_step_mm",
    "vis_particle_min_step_mm", "vis_particle_probe_seconds", "vis_particle_probe_rebuilds", "bolster_clearance_step_mm",
    "pre_cut_window", "r3b_descent_window", "r3b_descent_complete", "r3b_phase_window", "mpm_step_wall_ms",
})  # coupling_blown and record_errors are not here: the runner's facts and the loop's are merged for them


def step_arrays(steps):
    """The per-step arrays of the loop's physics-step results. A result the coupler skipped gives NaN in every array and "" as its rest reason.

    Args:
        steps: the loop's step results (TwoToolStep, or SkippedStep with skipped=True), in step order.

    Returns:
        dict: the RunState's step arrays (see LOOP_FIELDS). Press load centre is in mm (the coupling gives metres).
    """
    n = len(steps)
    out = {
        "knife_force_meas_N": np.full((n, 3), np.nan), "knife_force_applied_N": np.full((n, 3), np.nan),
        "knife_moment_meas_Nm": np.full((n, 3), np.nan), "knife_moment_applied_Nm": np.full((n, 3), np.nan),
        "knife_capped": np.full(n, np.nan), "step_advanced": np.full(n, np.nan), "step_rest_reason": np.array([""] * n, dtype=object),
        "press_force_step_N": np.full((n, 3), np.nan), "press_moment_step_Nm": np.full((n, 3), np.nan),
        "press_load_centre_step_mm": np.full((n, 2), np.nan), "mpm_step_wall_ms": np.full(n, np.nan),
    }
    for i, s in enumerate(steps):
        if getattr(s, "skipped", False):
            continue
        out["knife_force_meas_N"][i] = np.asarray(s.force, dtype=float).reshape(3)
        out["knife_force_applied_N"][i] = np.asarray(s.force_applied, dtype=float).reshape(3)
        out["knife_moment_meas_Nm"][i] = np.asarray(s.moment, dtype=float).reshape(3)
        out["knife_moment_applied_Nm"][i] = np.asarray(s.moment_applied, dtype=float).reshape(3)
        out["knife_capped"][i] = 1.0 if s.capped else 0.0
        out["step_advanced"][i] = 1.0 if s.advanced else 0.0
        # the solver's own step clock (cosim's wall_s: it times the MPM advance only; the probe runs after the physics step, outside it).
        # A step the solver did not advance (a rest) ran no MPM step, so it has no MPM time: NaN, not zero.
        if s.advanced:
            out["mpm_step_wall_ms"][i] = 1000.0 * float(getattr(s, "wall_s", np.nan))
        out["step_rest_reason"][i] = str(s.rest_reason)
        if getattr(s, "press_force", None) is not None:
            out["press_force_step_N"][i] = np.asarray(s.press_force, dtype=float).reshape(3)
        if getattr(s, "press_moment", None) is not None:
            out["press_moment_step_Nm"][i] = np.asarray(s.press_moment, dtype=float).reshape(3)
        if getattr(s, "press_load_centre", None) is not None:
            out["press_load_centre_step_mm"][i] = 1000.0 * np.asarray(s.press_load_centre, dtype=float).reshape(2)
    out["step_rest_reason"] = out["step_rest_reason"].astype(str)
    return out


def plate_arrays(plate_poses, n):
    """The plate's pose per step (centre [m], yaw [rad]) from the loop's plate poses; NaN where a step has no plate or was skipped."""
    centre = np.full((n, 3), np.nan)
    yaw = np.full(n, np.nan)
    for i, p in enumerate(plate_poses):
        if p is None:
            continue
        centre[i] = np.asarray(p.centre, dtype=float).reshape(3)
        yaw[i] = float(p.yaw)
    return {"plate_centre_m": centre, "plate_yaw_rad": yaw}


def run_windows(tick_names, v_cut_m_s):
    """The R3b windows of the run as it ran (physics steps counted from 1, both ends included): the R3b phase, the descent (complete is False
    when the run stopped inside it), and the steps before the phase. A window the run never reaches is not given: with no R3b tick, there are
    no such windows at all.

    Args:
        tick_names: the phase name of each tick the loop ran (its own list, so a run that stopped early has its own length).
        v_cut_m_s: the cut speed [m/s] (the descent's tick count follows from it, t2_knife_path.cut_ticks).

    Returns:
        dict of the RunState fields that the run reaches (empty when the run has no R3b tick).
    """
    names = list(tick_names)
    if "R3b" not in names:
        return {}
    phase_first, phase_last = K.phase_steps(names, "R3b")
    cut = K.r3b_cut_window(names, v_cut_m_s)
    out = {"r3b_phase_window": (phase_first, phase_last), "r3b_descent_window": (cut.first, cut.last),
           "r3b_descent_complete": bool(cut.complete)}
    if phase_first > 1:
        out["pre_cut_window"] = (1, phase_first - 1)
    return out


def probe_arrays(probes):
    """The particle probe's record from the loop's per-step probes: the least value per step in mm (NaN where the step is not measured), the
    time of each probe call in seconds (a skipped step, which is not probed, adds none), and the candidate-list builds of the run (the last
    count given). The bolster clearance per step, in mm (signed: a negative value is the depth into the bolster or handle, a positive one a
    conservative lower bound of the distance), for every loop step: 7a judges its minimum over the whole episode, and the R3b window's own
    minimum is recorded apart. Only a step that was not measured (skipped, a raised probe, or a non-finite pose) is NaN.
    Without a probe there are none of these keys: an empty dict. Without a probe that gives the bolster value, the bolster key is left out, and
    V1's 7a is INCONCLUSIVE (the V1 runner must give the probe port the bolster names)."""
    if not probes:
        return {}
    out = {"vis_particle_min_step_mm": np.array([1000.0 * row.min_m for row in probes], dtype=float),
           "vis_particle_probe_seconds": [float(row.seconds) for row in probes if row.seconds is not None]}
    rebuilds = [row.rebuilds for row in probes if row.rebuilds is not None]
    if rebuilds:
        out["vis_particle_probe_rebuilds"] = int(rebuilds[-1])
    if any(row.bolster_m is not None for row in probes):
        out["bolster_clearance_step_mm"] = np.array([1000.0 * row.bolster_m if row.bolster_m is not None else np.nan for row in probes],
                                                    dtype=float)
    return out


def board_array(records):
    """The board's pose per tick, (T, 7): the loop's board row of each tick (NaN where the read failed)."""
    return np.array([np.asarray(r["board"], dtype=float).reshape(7) for r in records], dtype=float).reshape(len(records), 7)


def assemble_run_state(loop, facts):
    """The run's RunState: the loop's values for the loop's fields, the runner's facts for the rest.

    Args:
        loop: the LoopResult of t2_episode_loop.run_episode_loop.
        facts: a dict of the runner's RunState fields (identity, solver, cameras, the gaps, the probe, the knife's pose per step ...). A key
            that is a loop field is an error here: the loop is the one source of those values.

    Returns:
        t2_run_state.RunState, validated.

    Raises:
        ValueError: facts names a loop field.
        t2_run_state.RunStateError: a required field is missing or the values disagree (raised by t2_run_state.new).
    """
    clash = sorted(set(facts) & LOOP_FIELDS)
    if clash:
        raise ValueError(f"the loop gives these fields, the facts must not: {clash}")
    n = len(loop.steps)
    if n != 12 * loop.ticks:
        raise ValueError(f"the loop gave {n} steps for {loop.ticks} ticks (12 a tick)")
    values = dict(facts)
    values.update(step_arrays(loop.steps))
    values.update(plate_arrays(loop.plate_poses, n))
    if "v_cut_m_s" not in facts:
        raise ValueError("the R3b windows need the cut speed (the facts' v_cut_m_s)")
    windows = run_windows(loop.tick_names, facts["v_cut_m_s"])
    values.update(probe_arrays(loop.probes))
    values.update(windows)
    values["n_steps"] = n
    values["tick_names"] = list(loop.tick_names)
    values["phases_run"] = list(loop.phases_run)
    values["stopped"] = loop.stopped
    values["stop_source"] = loop.stop_source
    values["begin_cut_commanded_step"] = loop.begin_cut_commanded_step
    values["begin_cut_observed_step"] = loop.begin_cut_observed_steps[0] if loop.begin_cut_observed_steps else None
    values["board_pose_tick"] = board_array(loop.records)
    if loop.pose_error is not None:
        # the coupler's dict (tool, tools, t, after_steps) gets the count the record needs: the loop keeps it apart (pose_error_steps)
        values["pose_error"] = {**dict(loop.pose_error), "count": int(loop.pose_error_steps)}
        values["ended_by"] = loop.ended_by
    values["coupling_blown"] = bool(facts.get("coupling_blown", False)) or loop.pose_error is not None
    values["record_errors"] = {**dict(facts.get("record_errors", {})), **dict(loop.record_errors)}
    return RS.new(**values)
