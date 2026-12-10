# SPDX-License-Identifier: Apache-2.0
"""The two-arm gap of a T2 run, per physics step: the exact distance between the two arms (the V1 judgement of the actual run; the plan's
gap is the same measure on the plan's rows, recorded beside it), and the V1 shell part of the visual penetration (the arms' stl shells).

The functions return arrays for the run's record (RunState cells: two_arm_gap_step_mm, two_arm_gap_planned_step_mm, vis_shell_min_step_mm,
visual_window, vis_part_step). The summary the record takes (min, step, tick, phase, ...) is made by the record code (t2_record), not here.

One function does the count for the measured run and the plan: given each physics step's joints (the command's 16-entry layout: left 7,
left gear, right 7, right gear), it gives each arm's link poses and the exact distance (tofu_record.pair_gap_by_step, with the knife on the
right arm's mount: the knife's parts are the right side's, so the knife is in the two-arm distance and in the shell). The measured run feeds it
the joints read after each step; the plan feeds it the plan's rows interpolated per physics step (t2_episode_loop.step_targets, the loop's own
formula), so the same input gives the same output.
"""

from pathlib import Path

import numpy as np

import arm_poses
import tofu_record
from arm_ik import BASE_WORLD_M
from t2_episode_loop import step_targets

COLLIDER_HULLS = Path(__file__).resolve().parent / "collider_hulls.npz"  # the hulls the exact distances read (coder 1's C14a)


def two_arm_gap_steps(exact, robot, steps16):
    """The exact two-arm distance at each physics step, in mm.

    Args:
        exact: an exact_clearance.ExactClearance (the union hulls for the gap; the stl shells for the shell part).
        robot: an elrobot_kin.Robot, for the arms' link poses.
        steps16: (N, 16) the joints of each physics step, the command's layout.

    Returns:
        (gap_mm, steps_failed, first_error): gap_mm (N,) with NaN at a step whose pair the exact distance could not measure (counted in
        steps_failed; first_error names the first, as pair_gap_by_step gives it).
    """
    gaps_m, _parts, failed, first = pair_parts_of(exact, robot, steps16)
    return 1000.0 * gaps_m, failed, first


def pair_parts_of(exact, robot, steps16):
    """The exact two-arm distance at each physics step, in metres, with the two parts that give it: (gaps_m (N,), parts, steps_failed,
    first_error). parts[s] is (right part, left part) at a measured step, None where the pair could not be measured (NaN in gaps_m). The right
    side's parts include the knife."""
    steps16 = np.asarray(steps16, dtype=float)
    if steps16.ndim != 2 or steps16.shape[1] != 16:
        raise ValueError(f"the steps must be (N, 16), not {steps16.shape}")
    left = [arm_poses.arm_link_poses(robot, row[0:7], row[7], BASE_WORLD_M["left"]) for row in steps16]
    right = [arm_poses.arm_link_poses(robot, row[8:15], row[15], BASE_WORLD_M["right"]) for row in steps16]
    gaps, failed, first = tofu_record.pair_gap_by_step(exact, left, right)
    gaps_m = np.array([float(g[0]) if g[0] is not None else np.nan for g in gaps], dtype=float)
    parts = [None if g[0] is None else (g[1], g[2]) for g in gaps]
    return gaps_m, parts, failed, first


def planned_steps16(rows, per_tick=12):
    """The plan's joints at each physics sample of a tick: per_tick samples per tick (the run's 12 physics steps by default), the rows'
    interpolation from the previous tick's row (the first tick starts at its own row). Returns (T * per_tick, 16), in order. The reference
    file's per-phase minima are over 15 samples a tick (its between_ticks); the run's planned gap is per physics step."""
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 16:
        raise ValueError(f"the rows must be (T, 16), not {rows.shape}")
    return np.vstack([step_targets(rows[t - 1] if t else rows[0], rows[t], per_tick) for t in range(len(rows))])


def planned_gap_mm(exact, robot, rows):
    """The plan's two-arm gap at each physics step: the rows interpolated per step, then two_arm_gap_steps (the same function as the run's
    measured gap). Returns (gap_mm, steps_failed, first_error), as two_arm_gap_steps."""
    return two_arm_gap_steps(exact, robot, planned_steps16(rows))


def measured_gap_of(steps, exact, robot):
    """The measured two-arm gap of a run: the joints each physics step's result carries (q16, after the step), counted by two_arm_gap_steps.

    Raises:
        ValueError: a step has no joints (the loop's steps need a q16 reader, make_ports gives one), or a step is a skipped one.
    """
    q16 = []
    for i, step in enumerate(steps, start=1):
        if getattr(step, "skipped", False) or getattr(step, "q16", None) is None:
            raise ValueError(f"physics step {i} has no joints (q16): the measured gap needs every step's joints")
        q16.append(np.asarray(step.q16, dtype=float))
    return two_arm_gap_steps(exact, robot, np.vstack(q16))


def run_gap(steps, rows, names, robot, T_knife, exact=None, hulls_path=COLLIDER_HULLS):
    """The V1 two-arm gap of a run, as the arrays the run's record takes: the measured gap per physics step (from the steps' joints, after the
    run) and the planned gap per physics step (from the plan's rows), both with the same exact distance.

    Args:
        steps: the run's physics-step results (each with q16). rows: the planned rows (T, 16); names: each tick's name (used by the caller).
        robot: an elrobot_kin.Robot. T_knife: the knife mount. exact: an ExactClearance; built from hulls_path and T_knife when None.

    Returns:
        dict: measured_mm (N,) and planned_mm (N_plan,) in mm per physics step (NaN where not measured), steps_failed (measured),
        planned_steps_failed, first_error (the first failure's text, measured or planned).
    """
    if exact is None:
        from exact_clearance import ExactClearance  # the exact convex distance between the two arms (the union hulls)

        exact = ExactClearance(hulls_path, T_G_knife=T_knife, shape="union")
    measured, m_failed, m_first = measured_gap_of(steps, exact, robot)
    planned, p_failed, p_first = planned_gap_mm(exact, robot, rows)
    return {"measured_mm": measured, "planned_mm": planned, "steps_failed": m_failed, "planned_steps_failed": p_failed,
            "first_error": m_first or p_first}


def shell_penetration(steps, rows, names, robot, T_knife, exact=None, hulls_path=COLLIDER_HULLS, steps_per_tick=12):
    """The shell part of T1's visual penetration, V1's judged part: the distance between the two arms' stl shells, the knife's shell included
    (the knife's parts are the right side's, as in the two-arm distance), at each physics step from the press's first P2b tick to the end of the
    run. The particle part is V2's and is not here.

    The window's end event (the second accepted cut, OUTCOME spec 2) is not in V1 (one cut); the window runs to the last step.

    Args:
        steps: the run's physics-step results (q16 after each step; a skipped step has none). rows, names: the plan's rows (T, 16) and the tick
            names (the P2b tick is the first named P2b). robot, T_knife: as in run_gap. exact: an ExactClearance with shape "stl"; built from
            the hulls file and T_knife when None.

    Returns:
        dict: vis_shell_min_step_mm (N,): the shell distance in mm at each step of the window, NaN outside it and where the step is unmeasured
        or failed; visual_window: (lo, hi), the window's first and last physics step (counted from 1, both inclusive), or None when the plan has
        no P2b tick; vis_part_step (N,): "<right part> vs <left part>" at each measured window step (the pair that gives the distance), "" elsewhere;
        planned_shell_step_mm (N_plan,): the same measure on the plan's steps from the same tick, in mm (NaN outside; recorded only).
    """
    if exact is None:
        from exact_clearance import ExactClearance  # the visual meshes (shape "stl")

        exact = ExactClearance(hulls_path, T_G_knife=T_knife, shape="stl")
    N = len(steps)
    step_ticks = np.arange(N) // steps_per_tick
    p2b = next((t for t, n in enumerate(names) if n == "P2b"), None)  # the press's descent to the bound starts here (design 5.25)
    shell = np.full(N, np.nan)
    part = np.array([""] * N, dtype=object)
    planned = None
    window = None
    if p2b is not None:
        first = p2b * steps_per_tick + 1  # the first physics step of the P2b tick, counted from 1
        window = (first, N) if N >= first else None  # a run that ends before P2b has no window (not an empty one)
        measured = [s for s in range(N) if step_ticks[s] >= p2b and not getattr(steps[s], "skipped", False)
                    and getattr(steps[s], "q16", None) is not None]
        if measured:
            gaps_m, parts, _failed, _first = pair_parts_of(exact, robot, np.vstack([np.asarray(steps[s].q16, dtype=float) for s in measured]))
            for k, s in enumerate(measured):
                if parts[k] is not None and np.isfinite(gaps_m[k]):
                    shell[s] = 1000.0 * gaps_m[k]
                    part[s] = f"{parts[k][0]} vs {parts[k][1]}"
        plan16 = planned_steps16(rows, steps_per_tick)
        planned = np.full(plan16.shape[0], np.nan)
        window_p = [s for s in range(plan16.shape[0]) if s // steps_per_tick >= p2b]
        if window_p:
            pg, _pp, _pf, _pfirst = pair_parts_of(exact, robot, plan16[window_p])
            planned[window_p] = 1000.0 * pg
    return {"vis_shell_min_step_mm": shell, "visual_window": window, "vis_part_step": part.tolist(),
            "planned_shell_step_mm": planned}
