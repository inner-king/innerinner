# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The end-of-run records of the tofu runner that depend on how far an episode got (coder 2, 2026-11-14; the code lead's review of C6, item 2:
an episode that stopped early must still write its json, and a phase it did not reach is null with the reason, not an exception).

Pure: numpy, effort_model and knife_blade. The runner gives it the per-tick lists it recorded and the physics steps, and gets back the arrays
to save, the montage ticks, the effort and phase records. Every function here works for an episode that ran no tick (T = 0) and for one
that stopped at any tick. The block it replaces is the runner's arrays, torque record, montage and R3b records (C2, C6, C7).
"""

import numpy as np
from scipy.spatial.transform import Rotation as Rot

import effort_model
import knife_blade
import press_checks
import tofu_bolster
import tofu_checks

# the per-tick arrays of the record: the trailing shape and the dtype of each (an episode that ran no tick has zero rows of these)
TICK_ARRAY_KINDS = {"state": (16, np.float32), "action": (16, np.float32), "action_exec": (16, np.float32),
                    "ee_left": (7, np.float32), "ee_right": (7, np.float32), "knife": (7, np.float32),
                    "ff_gravity_torque": (16, np.float32), "torque_model_clipped_mean": (16, np.float32),
                    "torque_demand_absmax": (16, np.float32), "stand_in": (7, np.float32)}
# one row per tick of the lowest blade sample above the board at each physics step (npz knife_edge_step_mm); a tick is 0.1 s, 12 steps at 120 Hz
KNIFE_STEPS_PER_TICK = 12


def stack_or_empty(items, shape, dtype):
    """np.stack of the per-tick items as the dtype, or zero rows of that shape when no tick ran."""
    if len(items):
        return np.stack([np.asarray(x) for x in items]).astype(dtype)
    return np.zeros((0,) + tuple(shape), dtype=dtype)


def knife_edge_step_row(blade_low_mm, width=KNIFE_STEPS_PER_TICK):
    """One tick's lowest blade sample above the board at each physics step [mm], in step order, padded with NaN to width (a tick with fewer
    steps keeps NaN for the rest). A tick with more steps than width is refused, since the record's shape would be wrong."""
    vals = [float(v) for v in blade_low_mm]
    if len(vals) > width:
        raise ValueError(f"a tick has {len(vals)} physics steps, more than the knife step record's {width}")
    return vals + [float("nan")] * (width - len(vals))


def phase_records(phases, phase_start, rec_phase, stopped):
    """One record per phase of PHASES: its code, name, planned ticks (null for the press, which has none), the ticks it ran, its first tick
    (null when it did not start) and, when it did not run, the reason."""
    out = []
    phase_codes = np.array(rec_phase, dtype=int)
    for code, name, n in phases:
        started = name in phase_start
        out.append({"code": int(code), "name": name, "planned_ticks": (None if n is None else int(n)),
                    "ticks_run": int(np.sum(phase_codes == code)), "start_tick": (int(phase_start[name]) if started else None),
                    "reason": None if started else (f"not reached: the episode stopped at {stopped}" if stopped
                                                    else "not reached: the episode did not get this far")})
    return out


def montage_ticks(montage_names, phase_start, T):
    """The first tick of each named phase (a phase not reached shows the episode's last tick); no tick when the episode ran none."""
    if T <= 0:
        return []
    return [int(min(phase_start.get(n, T - 1), T - 1)) for n in montage_names]


def knife_not_down_record(rec_phase, knife_edge_min_mm, r3b_code, stopped):
    """The R3b verdict (C2): the lowest blade sample over R3b's ticks. Null with the reason when R3b did not run."""
    mask = np.array(rec_phase, dtype=int) == int(r3b_code)
    if not mask.any():
        return None, f"not reached: the episode stopped at {stopped}" if stopped else "not reached"
    return knife_blade.knife_not_down(np.array(knife_edge_min_mm, dtype=float)[mask]), None


def r3b_hold_record(phase_start, r3b_motion_ticks, hold_ticks, held_target):
    """The R3b hold's first tick and length (C2); null when R3b did not start."""
    if "R3b" not in phase_start:
        return {"ticks": int(hold_ticks), "first_tick": None, "held_target": held_target, "reason": "not reached"}
    return {"ticks": int(hold_ticks), "first_tick": int(phase_start["R3b"]) + int(r3b_motion_ticks), "held_target": held_target,
            "reason": None}


def _two_columns(raw, run, offset, j, levels):
    cols = {}
    for lv in levels:
        cols[f"demand_over_{lv}_N_m_s"] = round(float(raw[lv][offset + j]), 4)
        cols[f"demand_over_{lv}_N_m_s_without_single_step_spikes"] = round(float(run[lv][offset + j]), 4)
    return cols


def effort_records(steps_demand, steps_clipped, rec_phase, steps_per_tick, phys_dt_s, phases, arm_names, levels=None):
    """The torque record (C5 and the drive model): per arm joint, seconds over each demand level, raw and without single-step spikes, and the
    seconds the clipped output sat at the stall limit; and the same per stage. With no physics step, every value is zero (and the stages are
    empty), so the record exists for a stopped episode too."""
    levels = effort_model.TORQUE_LEVELS_NM if levels is None else levels
    dem = np.asarray(steps_demand, dtype=float)
    clip = np.asarray(steps_clipped, dtype=float)
    if dem.size == 0:
        zero = {lv: np.zeros(14) for lv in levels}
        ot_raw, ot_run, ot_lim = zero, zero, np.zeros(14)
        st_raw, st_run = {}, {}
    else:
        dem = dem.reshape(-1, 14)
        step_stage = np.repeat(np.array(rec_phase, dtype=np.int16), steps_per_tick)
        if len(step_stage) != len(dem):
            raise ValueError("the physics steps do not match the ticks")
        ot_raw = effort_model.over_time_s(dem, phys_dt_s, levels, min_run_steps=1)
        ot_run = effort_model.over_time_s(dem, phys_dt_s, levels, min_run_steps=effort_model.SPIKE_MIN_RUN_STEPS)
        st_raw = effort_model.over_time_by_stage(dem, step_stage, phys_dt_s, levels, min_run_steps=1)
        st_run = effort_model.over_time_by_stage(dem, step_stage, phys_dt_s, levels, min_run_steps=effort_model.SPIKE_MIN_RUN_STEPS)
        ot_lim = effort_model.at_limit_s(clip.reshape(-1, 14) if clip.size else np.zeros((0, 14)), phys_dt_s)
    effort_over_time = {}
    for side, offset in (("left", 0), ("right", 7)):
        effort_over_time[side] = {arm_names[j]: {**_two_columns(ot_raw, ot_run, offset, j, levels),
                                                 "output_at_limit_s": round(float(ot_lim[offset + j]), 4)} for j in range(7)}
    effort_by_stage = {}
    for code, name, _n in phases:
        if code in st_raw:
            effort_by_stage[name] = {side: {arm_names[j]: _two_columns(st_raw[code], st_run[code], offset, j, levels) for j in range(7)}
                                     for side, offset in (("left", 0), ("right", 7))}
    return effort_over_time, effort_by_stage


def _per_tick_or_nan(rec, key, shape):
    """The per-tick items of rec[key] as an array, or one NaN row per tick when the key was not recorded (a runner that predates the key)."""
    if key in rec:
        return stack_or_empty(rec[key], shape, np.float32)
    return np.full((len(rec["phase"]),) + tuple(shape), np.nan, dtype=np.float32)


def episode_arrays(rec, steps_demand, steps_clipped, settle_demand, img):
    """The arrays of the episode (np.savez_compressed), with zero rows for a stopped or empty episode. img is the camera side in pixels."""
    rec_phase = np.array(rec["phase"], dtype=np.int16)
    arrays = {
        "images_front": stack_or_empty(rec["front"], (img, img, 3), np.uint8),
        "images_wrist_left": stack_or_empty(rec["wrist_left"], (img, img, 3), np.uint8),
        "images_wrist_right": stack_or_empty(rec["wrist_right"], (img, img, 3), np.uint8),
    }
    for key, (width, dtype) in TICK_ARRAY_KINDS.items():
        src = rec[key] if key != "stand_in" else rec["stand_in"]
        arrays[key] = stack_or_empty(src, (width,), dtype)
    arrays["torque_demand_steps"] = np.asarray(steps_demand, dtype=np.float32).reshape(-1, 14)
    arrays["torque_clipped_steps"] = np.asarray(steps_clipped, dtype=np.float32).reshape(-1, 14)
    arrays["settle_torque_demand_steps"] = np.asarray(settle_demand, dtype=np.float32)
    arrays["phase"] = rec_phase
    arrays["blade_force_N"] = np.array(rec["blade_force_N"], dtype=np.float32)
    arrays["knife_edge_min_mm"] = np.array(rec["knife_edge_min_mm"], dtype=np.float32)
    arrays["knife_edge_step_mm"] = stack_or_empty(rec["knife_edge_step_mm"], (KNIFE_STEPS_PER_TICK,), np.float32)
    # the two pieces of the last cut, per tick (NaN before the cut), the board's pose per tick (a fixed base), and the board's reaction over R3b to
    # R4: per-step [total, knife, tofu] forces and the per-tick mean and maximum (NaN elsewhere); a key the runner did not record gives NaN rows
    arrays["piece_pose"] = _per_tick_or_nan(rec, "piece_pose", (2, 7))
    arrays["board_pose"] = _per_tick_or_nan(rec, "board_pose", (7,))
    arrays["board_force_step_N"] = _per_tick_or_nan(rec, "board_force_step_N", (KNIFE_STEPS_PER_TICK, 3))
    arrays["board_reaction_N"] = _per_tick_or_nan(rec, "board_reaction_N", (2,))
    # the visual penetration per tick (the code lead's (b)): the least distance [mm] of the arms' STL shells to the tofu over the tick's measured
    # window steps, and that distance's part; NaN and "" where a tick has none, and a key the runner did not record gives the same
    arrays["visual_gap_mm"] = _per_tick_or_nan(rec, "visual_gap_mm", ())
    arrays["visual_gap_link"] = np.array(rec.get("visual_gap_link", [""] * len(rec["phase"])), dtype=str)
    arrays["jaw_touch"] = stack_or_empty(rec["jaw_touch"], (2,), bool)
    dart = stack_or_empty(rec["dart_offset"], (2, 2), np.float32)
    arrays["dart_offset"] = np.concatenate([dart, np.zeros((len(dart), 2, 1), dtype=np.float32)], axis=2).astype(np.float32)
    arrays["press_stage"] = np.array(rec["press_stage"], dtype=str)
    arrays["press_force_N"] = np.array(rec["press_force_N"], dtype=np.float32)
    arrays["press_contact"] = np.array(rec["press_contact"], dtype=bool)
    arrays["press_contact_report"] = np.array(rec["press_contact_report"], dtype=bool)  # a box report of the tick, zero impulse included (diagnostic)
    arrays["press_face_m"] = np.array(rec["press_face_m"], dtype=np.float32).reshape(-1, 3)
    arrays["press_h_mm"] = np.array(rec["press_h_mm"], dtype=np.float32)
    arrays["press_side_xy_mm"] = np.array(rec["press_side_xy_mm"], dtype=np.float32).reshape(-1, 2)
    arrays["press_force_1b_N"] = np.array(rec["press_force_1b_N"], dtype=np.float32)
    return arrays


def episode_record(rec, steps_demand, steps_clipped, settle_demand, steps_per_tick, phys_dt_s, phases, phase_start, phases_run, stopped,
                   arm_names, img, r3b_code, r3b_motion_ticks, r3b_hold_ticks, r3b_held_target, montage_names):
    """Everything the end of a run writes that depends on how far it got. Returns a dict: T (the ticks run), arrays (for np.savez), montage_ticks
    and montage (name to tick), knife_not_down and its reason, r3b_hold, phases (each with its reason when not run), phases_run, effort_over_time
    and effort_by_stage. JSON-serializable apart from the arrays."""
    T = len(rec["phase"])
    arrays = episode_arrays(rec, steps_demand, steps_clipped, settle_demand, img)
    ticks = montage_ticks(montage_names, phase_start, T)
    kn, kn_reason = knife_not_down_record(rec["phase"], rec["knife_edge_min_mm"], r3b_code, stopped)
    effort_over_time, effort_by_stage = effort_records(steps_demand, steps_clipped, rec["phase"], steps_per_tick, phys_dt_s, phases,
                                                       arm_names)
    return {"T": T, "arrays": arrays, "montage_ticks": ticks, "montage": dict(zip(montage_names, ticks)),
            "knife_not_down": kn, "knife_not_down_reason": kn_reason,
            "r3b_hold": r3b_hold_record(phase_start, r3b_motion_ticks, r3b_hold_ticks, r3b_held_target),
            "phases": phase_records(phases, phase_start, rec["phase"], stopped), "phases_run": list(phases_run),
            "effort_over_time": effort_over_time, "effort_by_stage": effort_by_stage}


def episode_outcome(stopped, arm_collision, joint_limit_failed, cut_occurred):
    """The episode's labels (design section 3: an episode keeps its names; it is not discarded). failures lists every label the run carries, the
    stop first; failure is the first of them, or None. force_below_threshold labels a run that reached its end without a cut."""
    failures = []
    if stopped is not None:
        failures.append(str(stopped))
    if arm_collision:
        failures.append("arm_collision")
    if joint_limit_failed:
        failures.append("joint_limit")
    if stopped is None and not cut_occurred:
        failures.append("force_below_threshold")
    return (failures[0] if failures else None), failures


# The actual two-arm gap and the step motion (the code lead's request, 2026-11-14). The distance is ExactClearance's exact convex distance; a
# distance above PAIR_GAP_UPPER_M is not searched, so the minimum is exact whenever it is below that bound.
PAIR_GAP_UPPER_M = 0.1
PAIR_GAP_BELOW_MM = 10.0  # the record counts the physics steps whose gap is below this
STEP_MOTION_HALF_LIMIT_MM = 2.0  # half_below_2mm: whether half of the largest step motion is below this


def guarded_record(errors, name, fn, default=None):
    """Run one record-only computation. A record that no control uses must not stop the episode (the code lead's rule, 2026-11-14): on an
    exception the record takes default, and errors[name] keeps the first error's line and the number of failures."""
    try:
        return fn()
    except Exception as err:  # noqa: BLE001 - any failure of a record-only computation is named in the json and does not stop the run
        text = (str(err).splitlines() or [""])[0]
        entry = errors.setdefault(name, {"first_error": f"{type(err).__name__}: {text}".rstrip(": "), "count": 0})
        entry["count"] += 1
        return default


def _first_line(err):
    """The first line of an exception's message, prefixed with its type."""
    text = (str(err).splitlines() or [""])[0]
    return f"{type(err).__name__}: {text}".rstrip(": ")


def pair_gap_by_step(exact, left_by_step, right_by_step, upper_m=PAIR_GAP_UPPER_M):
    """The exact distance between the two arms at each physics step, with the knife on the right arm's mount (ExactClearance.min_distance).
    Returns (gaps, steps_failed, first_error): gaps is a list of (distance_m, right part, left part), NaN at a step whose pair could not be
    measured (a flat pair that GJK and the hull fallback both fail on: ExactClearance raises RuntimeError there). steps_failed counts those steps,
    and first_error names the first. Any other exception is not one step's failure: it propagates, and the record guard names it."""
    if len(left_by_step) != len(right_by_step):
        raise ValueError(f"the two arms need one pose set per physics step each, got {len(left_by_step)} and {len(right_by_step)}")
    gaps, failed, first = [], 0, None
    for left, right in zip(left_by_step, right_by_step):
        try:
            gaps.append(exact.min_distance(left, right, upper_m=upper_m))
        except RuntimeError as err:
            failed += 1
            first = first or _first_line(err)
            gaps.append((float("nan"), None, None))
    return gaps, failed, first


def actual_gap_record(gaps, step_ticks, elapsed_s, fallbacks=0, steps_failed=0, first_error=None, hulls_sha256=None, shape="union"):
    """json actual_gap: the smallest exact gap over the run's physics steps, the tick it is in, the two parts that realise it, the number of steps
    below PAIR_GAP_BELOW_MM, the time the computation took, and the surface it was measured on (shape, and the sha256 of the hulls file).
    fallbacks counts the pairs the Minkowski hull answered (GJK raised); steps_failed counts the steps whose gap could not be measured."""
    if len(gaps) != len(step_ticks):
        raise ValueError(f"the gaps and the ticks need one entry per physics step, got {len(gaps)} and {len(step_ticks)}")
    d = np.array([float(g[0]) for g in gaps], dtype=float)
    finite = np.isfinite(d)
    rec = {"basis": {"method": "ExactClearance: the exact convex distance between each arm's hull and the other arm's hull; the hull is the union "
                               "of the collider and the visible mesh; the knife on T_G_knife of Gripper_Base_v1_1; the gripper angles are the "
                               "measured jaw joints",
                     "shape": shape, "hulls_file": "collider_hulls.npz", "hulls_sha256": hulls_sha256},
           "steps": int(len(d)), "elapsed_s": round(float(elapsed_s), 3), "hull_fallbacks": int(fallbacks),
           "steps_failed": int(steps_failed), "first_error": first_error}
    if not finite.any():
        return {**rec, "min_mm": None, "tick": None, "right_part": None, "left_part": None, "steps_below_10mm": 0}
    i = int(np.argmin(np.where(finite, d, np.inf)))
    below = finite & (d * 1000.0 < PAIR_GAP_BELOW_MM)
    return {**rec, "min_mm": round(float(d[i]) * 1000.0, 4), "tick": int(step_ticks[i]), "right_part": gaps[i][1], "left_part": gaps[i][2],
            "steps_below_10mm": int(below.sum())}


def step_motion_by_step(exact, left_by_step, right_by_step):
    """The largest move (mm) between each physics step and the one before, as ExactClearance.relative_step_motion_mm bounds it: how much any
    left-to-right distance can change in that step, at most. The first step has none, so it is NaN."""
    motion = [float("nan")]
    for k in range(1, len(left_by_step)):
        motion.append(float(exact.relative_step_motion_mm(left_by_step[k - 1], left_by_step[k], right_by_step[k - 1], right_by_step[k])))
    return motion


def step_motion_record(motion_mm, step_ticks):
    """json step_motion: the largest step motion over the run and its tick, half of it, and whether that half is below
    STEP_MOTION_HALF_LIMIT_MM."""
    m = np.asarray(motion_mm, dtype=float)
    finite = np.isfinite(m)
    if not finite.any():
        return {"max_mm": None, "tick": None, "half_mm": None, "half_below_2mm": None, "limit_mm": STEP_MOTION_HALF_LIMIT_MM}
    i = int(np.argmax(np.where(finite, m, -np.inf)))
    half = float(m[i]) / 2.0
    return {"max_mm": round(float(m[i]), 4), "tick": int(step_ticks[i]), "half_mm": round(half, 4),
            "half_below_2mm": bool(half < STEP_MOTION_HALF_LIMIT_MM), "limit_mm": STEP_MOTION_HALF_LIMIT_MM}


def piece_pose_rows(poses_by_name, names, rows=2):
    """One tick's pose rows of the cut pieces: a (rows, 7) array of position and quaternion (xyzw) for the first rows names, in the names' order.
    A piece that is not in the scene, or not yet cut (no name), is NaN."""
    out = np.full((rows, 7), np.nan)
    for k, name in enumerate(list(names)[:rows]):
        pose = poses_by_name.get(name)
        if pose is not None:
            out[k] = np.asarray(pose, dtype=float).reshape(7)
    return out


def pressing_piece(names, volumes_m3):
    """The largest piece of the last cut by volume (the pressing piece, design 5.2): its name, or None when there is no piece or the lists do not
    line up."""
    if not names or not volumes_m3 or len(names) != len(volumes_m3):
        return None
    return str(names[int(np.argmax(np.asarray(volumes_m3, dtype=float)))])


def grip_piece_record(step_reports, jaw_links, piece_names):
    """The piece the left hand grips: over the run, the jaws' box reports with a positive impulse, counted per piece by the piece's name in the
    report's bodies. step_reports holds each physics step's reports (dicts with link, body0, body1 and impulse). Returns the piece with the most
    reports (None when no report names a piece) and the count for every piece."""
    counts = {str(name): 0 for name in piece_names}
    for reports in step_reports:
        for r in reports:
            impulse = np.asarray(r.get("impulse", [0.0, 0.0, 0.0]), dtype=float)
            if r.get("link") not in jaw_links or float(np.linalg.norm(impulse)) <= 0.0:
                continue
            bodies = f"{r.get('body0', '')} {r.get('body1', '')}"
            for name in counts:
                if name in bodies:
                    counts[name] += 1
    best = max(counts, key=counts.get) if counts and max(counts.values()) > 0 else None
    return {"left_grip_piece": best, "reports_by_piece": counts}


# The knife, the board and the tofu through their contact reports (the code lead's (a2), 2026-11-14). A body's path carries its name: the knife's
# bodies contain "knife", the board's contain "board", and the tofu's contain "tofu_box" (the box) or "half_tofu_box" (a piece).
KNIFE_MARK = "knife"
BOARD_MARK = "board"
TOFU_MARKS = ("tofu_box", "half_tofu_box")
BLADE_MARK = "blade"


def contact_dicts(raw):
    """A contact list of OmniGibson (rows with time, dt, body0, body1, position, normal, impulse) as plain dicts, for the records."""
    return [{"body0": str(c.body0), "body1": str(c.body1), "dt": float(c.dt), "position": [float(v) for v in c.position],
             "normal": [float(v) for v in c.normal], "impulse": [float(v) for v in c.impulse]} for c in raw]


def _has(path, marks):
    return any(m in str(path) for m in marks)


def board_forces_by_step(board_reports_by_step):
    """Per physics step, the board's normal force [N] as (total, knife share, tofu share): the sum of |n·J|/dt over the board's contacts (the
    press's definition, press_checks.normal_force_N), split by the other body of each contact. A contact with neither the knife nor the tofu
    counts in the total only."""
    out = np.zeros((len(board_reports_by_step), 3))
    for s, reports in enumerate(board_reports_by_step):
        for r in reports:
            other = r["body1"] if _has(r["body0"], (BOARD_MARK,)) else r["body0"]
            f = press_checks.normal_force_N([r["normal"]], [r["impulse"]], r["dt"])
            out[s, 0] += f
            if _has(other, (KNIFE_MARK,)):
                out[s, 1] += f
            elif _has(other, TOFU_MARKS):
                out[s, 2] += f
    return out


def board_reaction_record(forces, steps_per_tick, active_ticks):
    """The board's reaction over the active ticks (R3b to R4). Returns (per_step, per_tick): per_step is (T, steps_per_tick, 3) in N, the columns
    [total, knife share, tofu share], NaN where a tick is not active or its steps are missing; per_tick is (T, 2), the mean and the maximum of the
    total over the tick's steps, NaN where not active. forces is board_forces_by_step's (S, 3), with S = T * steps_per_tick."""
    T = len(active_ticks)
    per_step = np.full((T, steps_per_tick, 3), np.nan)
    per_tick = np.full((T, 2), np.nan)
    for t in range(T):
        if not active_ticks[t]:
            continue
        block = np.asarray(forces[t * steps_per_tick:(t + 1) * steps_per_tick], dtype=float).reshape(-1, 3)
        per_step[t, :len(block)] = block
        if len(block):
            per_tick[t] = [float(block[:, 0].mean()), float(block[:, 0].max())]
    return per_step, per_tick


def knife_touch_record(knife_reports_by_step):
    """The knife's contacts with the tofu over the run: the first physics step at which a knife body pushes on a tofu body (a contact with a
    positive impulse), the knife bodies that touched the tofu, and every knife body seen in any contact. first_step is None when nothing touched."""
    first, touching, seen = None, set(), set()
    for s, reports in enumerate(knife_reports_by_step):
        for r in reports:
            b0, b1 = str(r["body0"]), str(r["body1"])
            knife_body = b0 if _has(b0, (KNIFE_MARK,)) else (b1 if _has(b1, (KNIFE_MARK,)) else None)
            if knife_body is None:
                continue
            seen.add(knife_body)
            other = b1 if knife_body == b0 else b0
            if _has(other, TOFU_MARKS) and float(np.linalg.norm(r["impulse"])) > 0.0:
                touching.add(knife_body)
                if first is None:
                    first = s
    return {"first_step": first, "touch_bodies": sorted(touching), "knife_bodies": sorted(seen)}


def knife_mount_drift_record(knife_mats, gripper_mats, mount, step_ticks, step_phases):
    """json knife_mount_drift (the code lead's spec, section 4). Per physics step where both poses are known: the knife's pose relative to the
    right Gripper_Base, compared with the mount (T_G_knife, orthonormal): the translation difference [mm] and the rotation angle [deg]. The
    largest of each over the run, with its step, tick and phase; the step of the largest angle is kept beside them (deg_step, deg_tick, deg_phase)."""
    M = np.asarray(mount, dtype=float)
    best_mm, best_deg, n = (-np.inf, None), (-np.inf, None), 0
    for s, (K, G) in enumerate(zip(knife_mats, gripper_mats)):
        if K is None or G is None:
            continue
        n += 1
        rel = np.linalg.inv(np.asarray(G, dtype=float)) @ np.asarray(K, dtype=float)
        mm = 1000.0 * float(np.linalg.norm(rel[:3, 3] - M[:3, 3]))
        dR = M[:3, :3].T @ rel[:3, :3]
        skew = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / 2.0
        deg = float(np.degrees(np.arctan2(np.linalg.norm(skew), (np.trace(dR) - 1.0) / 2.0)))  # atan2 of the skew part: no acos noise floor
        if mm > best_mm[0]:
            best_mm = (mm, s)
        if deg > best_deg[0]:
            best_deg = (deg, s)
    if best_mm[1] is None:
        return {"max_mm": None, "max_deg": None, "step": None, "tick": None, "phase": None, "steps": 0,
                "deg_step": None, "deg_tick": None, "deg_phase": None}
    sm, sd = best_mm[1], best_deg[1]
    return {"max_mm": round(best_mm[0], 4), "max_deg": round(best_deg[0], 4), "step": int(sm), "tick": int(step_ticks[sm]),
            "phase": step_phases[sm], "steps": n, "deg_step": int(sd), "deg_tick": int(step_ticks[sd]), "deg_phase": step_phases[sd]}


def bolster_record(first_step, steps_per_tick, knife_pose_at_step, tofu_pose_at_tick, tofu_size_m, face_x_m, cut_x_m, knife_bodies,
                   touch_bodies):
    """json bolster (the code lead's spec, sections 4 and 5.24). The first touch of a knife body with the tofu, the clearance to the bolster face
    at that step (tofu_bolster: the tofu's corners in the knife frame), and the blade-axis offset of the tofu's centre (recorded only). other_shape_touch
    is True when a knife body that is not the blade touched the tofu, None when the blade is not a separate body (the contact names cannot tell it
    from the rest), and False when no non-blade body touched. clearance_mm is None when nothing touched or the tofu's pose is unknown then."""
    blade_bodies = [b for b in knife_bodies if _has(b, (BLADE_MARK,))]
    if not touch_bodies:
        other = False
    elif not blade_bodies:
        other = None
    else:
        other = any(not _has(b, (BLADE_MARK,)) for b in touch_bodies)
    rec = {"first_touch_step": None, "first_touch_tick": None, "clearance_mm": None, "axis_offset_mm": None,
           "other_shape_touch": other, "touch_names": list(touch_bodies), "blade_bodies": list(blade_bodies),
           "knife_bodies": list(knife_bodies)}
    if first_step is None or knife_pose_at_step is None:
        return rec
    rec["first_touch_step"] = int(first_step)
    rec["first_touch_tick"] = int(first_step) // int(steps_per_tick)
    knife = np.asarray(knife_pose_at_step, dtype=float).reshape(7)
    tofu = np.asarray(tofu_pose_at_tick, dtype=float).reshape(-1) if tofu_pose_at_tick is not None else np.array([np.nan])
    if tofu.size != 7 or not np.all(np.isfinite(tofu)) or not np.all(np.isfinite(knife)):
        return rec
    K = np.eye(4)
    K[:3, :3] = Rot.from_quat(knife[3:7]).as_matrix()
    K[:3, 3] = knife[:3]
    if face_x_m is not None:
        corners = tofu_bolster.tofu_vertices_world(tofu[:3], tofu[3:7], tofu_size_m)
        rec["clearance_mm"] = round(float(tofu_bolster.bolster_clearance_mm(tofu_bolster.to_knife_frame(corners, K), face_x_m)), 4)
    if cut_x_m is not None:
        rec["axis_offset_mm"] = round(float(tofu_checks.blade_axis_offset_mm(knife[:3], knife[3:7], tofu[:3], cut_x_m)), 4)
    return rec


# --- visual penetration (the code lead's (b): design 5.24 and 5.25) -----------------------------------------------------------------------------
# The arms' visible meshes (the STL shells, the knife left out) against the tofu: the exact distance from each arm's link hulls to the tofu's
# bodies, at every physics step from the press's P2b tick to the end. The arms are the measured joints' forward kinematics, the same poses the
# actual gap uses (5.25: the planned rows put the left jaws below the top face on purpose, so a planned measure would call the press a hit).

def _finite_pose(M):
    """A 4x4 pose as a float array; ValueError when it is not finite (the step is then unmeasured, never a NaN body)."""
    M = np.asarray(M, dtype=float).reshape(4, 4)
    if not np.all(np.isfinite(M)):
        raise ValueError("a tofu pose that is not finite")
    return M


def box_points_world(M, size_m):
    """The eight corners of the tofu box at its world pose M (a 4x4 matrix), (8, 3) m."""
    M = _finite_pose(M)
    return tofu_bolster.tofu_vertices_world(M[:3, 3], Rot.from_matrix(M[:3, :3]).as_quat(), size_m)


def clip_points(points, origin, normal, offset_m, side):
    """The part of a convex point set on one side of a slab: the points with side * (x - origin) . normal >= offset_m, as a point set whose
    hull is the clipped piece. It holds the kept input points and the point where each pair of inputs with opposite signs crosses the plane;
    such a crossing lies on a segment between two input points, so it is inside their hull and cannot change the piece's hull. Returns (k, 3)."""
    P = np.asarray(points, dtype=float).reshape(-1, 3)
    n = np.asarray(normal, dtype=float).reshape(3)
    n = n / np.linalg.norm(n)
    o = np.asarray(origin, dtype=float).reshape(3)
    f = float(side) * ((P - o) @ n) - float(offset_m)
    out = [P[f >= 0.0]]
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            if (f[i] > 0.0 and f[j] < 0.0) or (f[i] < 0.0 and f[j] > 0.0):
                t = f[i] / (f[i] - f[j])
                out.append((P[i] + t * (P[j] - P[i]))[None, :])
    return np.vstack(out) if sum(len(x) for x in out) else np.zeros((0, 3))


def cut_pose_matrix(cut):
    """The box's pose in a cut record (parent_pos, parent_quat xyzw) as a 4x4 matrix: the pose the two pieces were created at."""
    M = np.eye(4)
    M[:3, :3] = Rot.from_quat(np.asarray(cut["parent_quat"], dtype=float)).as_matrix()
    M[:3, 3] = np.asarray(cut["parent_pos"], dtype=float)
    return M


def piece_points_at_cut(cut, size_m):
    """The two pieces of an accepted cut as world points at the moment of the cut: the box at the record's pose, clipped by the cut plane with
    its slab (half_gap_m on each side). The order is the record's: the +normal side first, as the record names the pieces.

    Raises:
        ValueError: when the box was scaled (the record's parent_scale is not 1), since size_m is the box's own size.
    """
    scale = np.asarray(cut.get("parent_scale", [1.0, 1.0, 1.0]), dtype=float)
    if not np.allclose(scale, 1.0):
        raise ValueError(f"the cut's box has scale {scale.tolist()}; the visual record measures a box of scale 1")
    corners = tofu_bolster.tofu_vertices_world(cut["parent_pos"], cut["parent_quat"], size_m)
    origin, normal, half = cut["plane_origin"], cut["plane_normal"], float(cut["half_gap_m"])
    return [clip_points(corners, origin, normal, half, +1.0), clip_points(corners, origin, normal, half, -1.0)]


def visual_bodies_by_step(tofu_states, cut, size_m):
    """The tofu's bodies at each physics step, as (label, world points) pairs, for the visual record; None where the step is not measured.

    tofu_states[s] is None (not read), {"box": M} (the box, before a cut), or {"pieces": names, "mats": [M0, M1], "cut_count": k} (the pieces
    after the cut, M0 and M1 their world poses). A piece is the cut's piece points moved by the piece's own rigid motion since the cut:
    M_now @ inv(M_cut), where M_cut is the box's record pose the pieces were created at. A later cut (cut_count != 1) has a parent that is a
    piece, whose shape this record does not hold, so its steps are not measured (None), and so is a step whose pose is not finite.
    """
    at_cut = inv_cut = None
    if cut is not None:
        at_cut = piece_points_at_cut(cut, size_m)
        inv_cut = np.linalg.inv(cut_pose_matrix(cut))
    out = []
    for st in tofu_states:
        bodies = None
        try:
            if st is None:
                bodies = None
            elif "box" in st:
                bodies = [("tofu box", box_points_world(st["box"], size_m))]
            elif cut is not None and st.get("cut_count") == 1 and len(st.get("mats", [])) == 2:
                bodies = []
                for k, (name, M) in enumerate(zip(st["pieces"], st["mats"])):
                    T = _finite_pose(M) @ inv_cut
                    P = at_cut[k]
                    if len(P):
                        bodies.append((str(name), P @ T[:3, :3].T + T[:3, 3]))
        except ValueError:  # a pose that is not finite: the step is unmeasured, and the record counts it
            bodies = None
        out.append(bodies if bodies else None)
    return out


def visual_gap_by_step(visual, left_by_step, right_by_step, bodies_by_step, steps):
    """The exact distance (m) from the arms' STL links to the tofu bodies, at the physics steps in steps; the knife is not measured.

    Args:
        visual: exact_clearance.ExactClearance with shape "stl".
        left_by_step, right_by_step: each arm's link poses, one dict per physics step (only the steps in steps are read).
        bodies_by_step: visual_bodies_by_step's list, one entry per physics step.
        steps: the physics steps to measure.

    Returns:
        (gaps, parts, unmeasured, failed, first_error): gaps is an array over the physics steps, the smallest distance over both arms and every
        body at each measured step (NaN elsewhere); parts[s] is (arm, link, body label) of that distance, or None. unmeasured counts the steps
        whose tofu or arm is not read; failed counts the steps whose distance GJK and its hull fallback could not measure, first_error names
        the first. Any other exception propagates to the record guard.
    """
    n = len(left_by_step)
    if len(right_by_step) != n or len(bodies_by_step) != n:
        raise ValueError(f"the arms and the tofu need one entry per physics step, got {n}, {len(right_by_step)} and {len(bodies_by_step)}")
    gaps = np.full(n, np.nan)
    parts = [None] * n
    unmeasured, failed, first = 0, 0, None
    for s in steps:
        bodies = bodies_by_step[s]
        if bodies is None:
            unmeasured += 1
            continue
        best, where = np.inf, None
        try:
            for arm, poses in (("left", left_by_step[s]), ("right", right_by_step[s])):
                for label, points in bodies:
                    d, link, _ = visual.distance_to_convex(poses, points)
                    if d < best:
                        best, where = float(d), (arm, str(link), label)
        except RuntimeError as err:
            failed += 1
            first = first or _first_line(err)
            continue
        if where is None:  # no link of either arm is placed at this step
            unmeasured += 1
            continue
        gaps[s], parts[s] = best, where
    return gaps, parts, unmeasured, failed, first


def visual_window_end(tofu_states, window, steps_per_tick):
    """The visual window cut at its end event (OUTCOME spec 2): the first step of the window at which the tofu holds a second accepted cut
    (cut_count >= 2) ends the window before it. The tofu's body after a second cut is a piece of a piece, which this record holds no shape for
    (visual_bodies_by_step leaves those steps unmeasured), so the steps from the end on are not reached, not unmeasured. A step with no record
    counts as no cut here; a missing record that the kept window reads is still unmeasured, as before.

    Args:
        tofu_states: the per-physics-step tofu records, indexed like the physics steps (None, {"box": M}, or
            {"pieces", "mats", "cut_count"}).
        window: the physics steps of the visual window, in order.
        steps_per_tick: the physics steps per tick, for the end event's tick.

    Returns:
        (kept, window_ended_by, steps_not_reached): kept is the window before the end event (the whole window when there is none);
        window_ended_by is {"event": "second_cut", "step": s, "tick": t} or None; steps_not_reached is the number of window steps from the end on.
    """
    def cut_count(s):
        st = tofu_states[s] if s < len(tofu_states) else None
        return int(st.get("cut_count", 0) or 0) if isinstance(st, dict) else 0

    end = next((s for s in window if cut_count(s) >= 2), None)
    if end is None:
        return list(window), None, 0
    kept = [s for s in window if s < end]
    return kept, {"event": "second_cut", "step": int(end), "tick": int(end) // int(steps_per_tick)}, len(window) - len(kept)


def visual_penetration_record(gaps_m, parts, window, step_ticks, tick_labels, unmeasured, failed, first_error, planned_min_mm=None,
                              planned_failed=0, window_ended_by=None, steps_not_reached=0):
    """json visual_penetration, and the per-tick arrays (npz visual_gap_mm, visual_gap_link) that the same minimum gives.

    min_mm is the least distance (mm) over the window's measured steps. steps counts those measured steps, so it is 0 when the press never
    reached P2b or no window step was measured; min_mm is None then, and also when any window step is unmeasured or failed, since a minimum
    over the rest would not be the minimum of the episode (the evaluator then leaves the kind unchecked). window_steps is the window's size, after the end event if there is one; window_ended_by and steps_not_reached are that end event
    (visual_window_end: None and 0 when the window runs to the end). part names the arm, its link and the body that give it; phase is the label of its tick: the
    press stage (P2b, P3, P4) inside the press, else the phase name. Distances are not rounded here.

    Returns:
        (record, per_tick_mm, per_tick_link): record is the json dict; per_tick_mm is (T,) with NaN where a tick has no measured window step,
        per_tick_link is (T,) strings ("" there).
    """
    T = len(tick_labels)
    per_tick_mm = np.full(T, np.nan)
    per_tick_link = [""] * T
    best = None  # (distance m, step)
    for s in window:
        d = gaps_m[s]
        if not np.isfinite(d):
            continue
        t = int(step_ticks[s])
        label = f"{parts[s][0]}:{parts[s][1]} vs {parts[s][2]}"
        if not np.isfinite(per_tick_mm[t]) or d < per_tick_mm[t] / 1000.0:
            per_tick_mm[t] = d * 1000.0
            per_tick_link[t] = label
        if best is None or d < best[0]:
            best = (float(d), s)
    measured = sum(1 for s in window if np.isfinite(gaps_m[s]))
    rec = {"min_mm": None, "steps": int(measured), "window_steps": int(len(window)), "tick": None, "part": None, "phase": None,
           "planned_min_mm": planned_min_mm, "unmeasured_steps": int(unmeasured), "failed_steps": int(failed),
           "planned_failed_steps": int(planned_failed), "first_error": first_error,
           "window_first_tick": None if not window else int(step_ticks[window[0]]),
           "window_ended_by": window_ended_by, "steps_not_reached": int(steps_not_reached)}
    if best is not None and not unmeasured and not failed:
        d, s = best
        t = int(step_ticks[s])
        rec.update(min_mm=d * 1000.0, tick=t, part=f"{parts[s][0]}:{parts[s][1]} vs {parts[s][2]}", phase=str(tick_labels[t]))
    return rec, per_tick_mm, per_tick_link


# --- the bolster path (the code lead's (c), records row 8) ------------------------------------------------------------------------------------
# The tofu's bodies against the layout's bolster and handle boxes (knife frame), at each R3b and R4 tick: the path the knife's edge takes past
# the tofu. Planned and actual use the same boxes; the planned knife is the top variant's planned row, the actual knife the tick's own pose.

def bolster_path_series(knife_mats, bodies_per_index, boxes_knife_m):
    """The exact distance (mm) from the tofu's bodies to the bolster and handle boxes at each index of a series: the least over the bodies, with the
    box that gives it and the body's label. None where the index has no knife pose or no body. Each body is measured by
    tofu_bolster.bolster_path_gap_mm, which takes any point set (the box, or a piece)."""
    out = []
    for T, bodies in zip(knife_mats, bodies_per_index):
        if T is None or not bodies:
            out.append(None)
            continue
        best = None
        for label, points in bodies:
            r = tofu_bolster.bolster_path_gap_mm([T], points, boxes_knife_m)
            cand = (float(r["min_mm"]), str(r["part"][0]), str(label))
            if best is None or cand[0] < best[0]:
                best = cand
        out.append(best)
    return out


def bolster_path_record(series, ticks, phases):
    """json bolster_path for one side: the least distance over the measured indices, with its tick, phase, box and body; the counts measured and
    unmeasured. series, ticks and phases are aligned lists: the bolster_path_series entries, the episode tick of each index, its phase."""
    measured = [(v[0], k) for k, v in enumerate(series) if v is not None]
    rec = {"min_mm": None, "tick": None, "phase": None, "part": None, "body": None, "measured": len(measured),
           "unmeasured": len(series) - len(measured)}
    if measured:
        mm, k = min(measured)
        rec.update(min_mm=float(mm), tick=int(ticks[k]), phase=str(phases[k]), part=series[k][1], body=series[k][2])
    return rec


def bolster_clearance_at(corners_world, knife_T_world, face_x_m):
    """The bolster clearance (mm) of a body at a knife pose, as bolster_record gives it for the actual first touch: 1000 x (the smallest knife-frame
    x of its corners - the bolster face's x)."""
    return float(tofu_bolster.bolster_clearance_mm(tofu_bolster.to_knife_frame(corners_world, knife_T_world), face_x_m))


def blade_axis_record(planned_mats, actual_mats, axis_world, ticks, phases):
    """json blade_axis_deviation: the largest deviation (mm) of the actual knife's position from the planned one along the blade's axis, with its
    tick and phase (tofu_bolster.blade_axis_deviation_mm). None while the two series differ in length or any index has no pose."""
    if not planned_mats or len(planned_mats) != len(actual_mats) or any(M is None for M in list(planned_mats) + list(actual_mats)):
        return None
    P = np.array([np.asarray(M, dtype=float).reshape(4, 4)[:3, 3] for M in planned_mats])
    A = np.array([np.asarray(M, dtype=float).reshape(4, 4)[:3, 3] for M in actual_mats])
    mm, k = tofu_bolster.blade_axis_deviation_mm(P, A, axis_world)
    return {"max_mm": float(mm), "tick": int(ticks[k]), "phase": str(phases[k])}


def press_force_1b_window(force_1b_steps, gate_steps):
    """The 1b measure's window numbers (the code lead's C7 note): mean and maximum of the physics steps' sums of |impulse| / dt over the jaws'
    contacts, over the gate's window. Recorded beside the normal-component sum; the gate and the controller do not use it."""
    f = np.asarray(force_1b_steps, dtype=float).reshape(-1)[-int(gate_steps):]
    if f.size == 0:
        return {"mean_N": None, "max_N": None, "samples": 0}
    return {"mean_N": round(float(f.mean()), 4), "max_N": round(float(f.max()), 4), "samples": int(f.size)}


# --- the outcome's facts (OUTCOME spec 4 and 8; the code lead's GO 12, coder 2, 2026-11-14) -------------------------------------------------------
# The evaluator (tofu_outcome.evaluate_outcome) reads one facts dict. These helpers make the facts that the runner's records do not hold: the push
# after the gate, the torque at the cap, the board's move and the blade's lowest sample. Each raises ValueError on input it cannot use, and the
# runner guards each one, so a failure leaves that fact None: the kind that needs it is then unchecked and named in record_errors.


def after_gate_record(ee_left_rows, stand_in_rows, first_tick):
    """The tofu's push in the left hand's frame after the gate (tofu_checks.after_gate_push). The window runs from first_tick to the last tick of
    the unbroken run of finite stand-in records from first_tick: the stand-in turns NaN once the tofu is cut, so the window ends before the cut.

    Args:
        ee_left_rows: (T, 7) the left end-effector per tick, position then quaternion (xyzw): the record's ee_left.
        stand_in_rows: (T, 7) the tofu body per tick in the same form: the record's stand_in.
        first_tick: the first tick after the press, the reference of the push.

    Returns:
        dict: max_push_mm, max_push_deg, first_tick, last_tick, ticks (tofu_checks.after_gate_push).

    Raises:
        ValueError: when the records differ in length, first_tick is not a tick, or the tofu is not finite at first_tick.
    """
    E = np.asarray(ee_left_rows, dtype=float).reshape(-1, 7)
    S = np.asarray(stand_in_rows, dtype=float).reshape(-1, 7)
    if len(E) != len(S):
        raise ValueError(f"after_gate_record: {len(E)} end-effector records and {len(S)} stand-in records")
    first = int(first_tick)
    if not 0 <= first < len(S):
        raise ValueError(f"after_gate_record: first_tick {first} is not a tick of the {len(S)} the record holds")
    last = first
    while last + 1 < len(S) and np.all(np.isfinite(S[last + 1])):
        last += 1
    return tofu_checks.after_gate_push(E[:, :3], E[:, 3:7], S[:, :3], S[:, 3:7], first, last)


def torque_at_cap_record(demand_steps, stage_of_step, first_step=0):
    """The longest run of physics steps in which one joint's torque demand stays at the cap, over the episode's steps (tofu_checks.torque_at_cap_runs).
    An episode with no physics step has no run: max_run_steps is 0.

    Args:
        demand_steps: (S, 14) the joints' torque demand per physics step (the record's torque_demand_steps).
        stage_of_step: S stage names, one per physics step.
        first_step: the physics step number of row 0.
    """
    D = np.asarray(demand_steps, dtype=float)
    if D.size == 0:
        D = np.zeros((0, 14))
    return tofu_checks.torque_at_cap_runs(D, list(stage_of_step), first_step=first_step)


def board_record(board_pose_rows):
    """The board's largest move and turn from its first tick (tofu_checks.board_displacement). The rows are the board's pose per tick: position,
    then quaternion (xyzw). A row that is not finite raises, because the board's pose was not read at that tick."""
    B = np.asarray(board_pose_rows, dtype=float).reshape(-1, 7)
    return tofu_checks.board_displacement(B[:, :3], B[:, 3:7])


def lowest_blade_sample_mm(edge_step_rows):
    """The lowest blade sample above the board over the run (the record's knife_edge_step_mm: KNIFE_STEPS_PER_TICK samples a tick), NaN ignored.
    None when no sample is finite: the evaluator then leaves board_dig unchecked."""
    V = np.asarray(edge_step_rows, dtype=float).reshape(-1)
    finite = V[np.isfinite(V)]
    return None if finite.size == 0 else float(finite.min())


CAMERA_FRAME_BLOCK = 32  # frames per block of float32 copies: a whole episode's copy would be four times the size of its uint8 frames


def camera_frame_stats(images, *, black_mean, flat_std, occluded_channel_max, occluded_fraction):
    """The frame record of each camera (the coordinator's camera rule, with research 3's v2_accept.py condition 9 and its arithmetic).

    Per frame: the mean and the standard deviation (numpy's, ddof 0) of the pixel values, as float32 over the three channels together; and the
    share of nearly black pixels, those whose largest channel is below occluded_channel_max, as the float64 mean of a boolean mask. A frame is
    bad when its mean is below black_mean, its standard deviation below flat_std, or its nearly black share above occluded_fraction. Every
    comparison is strict: a value exactly at a limit is not bad.

    The frames are read in blocks of CAMERA_FRAME_BLOCK; each frame's numbers do not depend on the block size.

    Args:
        images: {camera name: uint8 array (T, H, W, 3)}. The runner gives front, wrist_left and wrist_right.
        black_mean: a frame whose mean is below this is black.
        flat_std: a frame whose standard deviation is below this is nearly one colour.
        occluded_channel_max: a pixel whose three channels are all below this is nearly black.
        occluded_fraction: a frame whose nearly black share is above this is occluded.

    Returns:
        {camera: {"frames", "black", "flat", "occluded", "bad_frames", "first_bad_tick", "last_bad_tick", "max_dark_fraction"}}. The three
        counts each apply one test; bad_frames counts a frame once when any test fails. The ticks are None when no frame is bad.
        max_dark_fraction is the largest nearly black share, to four places.

    Raises:
        ValueError: when a camera's frames are not shaped (T, H, W, 3).
    """
    stats = {}
    for name, frames in images.items():
        I = np.asarray(frames)
        if I.ndim != 4 or I.shape[3] != 3:
            raise ValueError(f"{name}: the frames must be shaped (T, H, W, 3), not {I.shape}")
        T = I.shape[0]
        bad = np.zeros(T, dtype=bool)
        black = flat = occluded = 0
        dark_max = 0.0
        for start in range(0, T, CAMERA_FRAME_BLOCK):
            block = I[start:start + CAMERA_FRAME_BLOCK]
            n = block.shape[0]
            values = block.reshape(n, -1).astype(np.float32)
            mean, std = values.mean(axis=1), values.std(axis=1)
            dark = (block.max(axis=3) < occluded_channel_max).reshape(n, -1).mean(axis=1)
            is_black, is_flat, is_occluded = mean < black_mean, std < flat_std, dark > occluded_fraction
            black += int(is_black.sum())
            flat += int(is_flat.sum())
            occluded += int(is_occluded.sum())
            bad[start:start + n] = is_black | is_flat | is_occluded
            dark_max = max(dark_max, float(dark.max()))
        hits = np.flatnonzero(bad)
        stats[name] = {"frames": int(T), "black": black, "flat": flat, "occluded": occluded, "bad_frames": int(bad.sum()),
                       "first_bad_tick": int(hits[0]) if hits.size else None, "last_bad_tick": int(hits[-1]) if hits.size else None,
                       "max_dark_fraction": round(dark_max, 4)}
    return stats


#: The two levels of the window's force that research 3's condition 3 counts (v2_accept.py, design 5.30): the condition needs no window step
#: above the high level and none below the low one.
FORCE_HIGH_N = 0.8
FORCE_LOW_N = 0.05
#: The runner's contact-row layout (episode.json's press_contacts.columns), and the columns press_step_record reads from it.
PRESS_CONTACT_COLUMNS = ("tick", "step_in_tick", "link_index", "px", "py", "pz", "nx", "ny", "nz", "impulse_normal_Ns", "impulse_norm_Ns",
                         "dt_s")
PRESS_READ_COLUMNS = ("tick", "step_in_tick", "link_index", "px", "py", "pz", "impulse_normal_Ns", "impulse_norm_Ns", "dt_s")


def press_step_record(press_stage, press_contacts, columns, link_index, *, jaws=("Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1"),
                      steps_per_tick=12, window_steps=60, f_lo_n=0.2, f_hi_n=0.5, hop_mm=0.02):
    """The fingers' contacts per physics step, and the numbers of research 3's conditions 2 to 4 (design 5.30) that the runner records.

    The definition is research 3's press_kp20_analysis/press_table.py (contacts, per_step) and v2_accept.py (judge), copied as they read:
    a row is a contact when its impulse_norm_Ns is positive and its link is one of the two fingers. The step of a row is
    tick * steps_per_tick + step_in_tick - 1, its force is |impulse_normal_Ns| / dt_s, and the force of a step is the sum over its rows.
    A step's position is the last such row's (px, py, pz), in row order. The window is window_steps steps from
    steps_per_tick * p4 - 1, where p4 is the first tick in stage P4. first is the first step with a force; the span is the steps with a force
    from first to the window's end; hops are the jumps of the span's positions above hop_mm; drift is the planar distance from its first
    position to its last.

    Args:
        press_stage: the stage name of each tick ('' outside the press).
        press_contacts: the runner's (N, len(columns)) contact rows.
        columns: the names of press_contacts' columns (episode.json's press_contacts.columns).
        link_index: {link name: number} (episode.json's press_contacts.link_index).
        jaws: the two finger links.
        steps_per_tick: physics steps per tick (12).
        window_steps: the window's length in steps (60).
        f_lo_n, f_hi_n: the force band of in_range (N).
        hop_mm: a jump above this is a hop (the key hops_gt_0p02mm keeps its default name).

    Returns:
        {"available": False, "reason"} when no tick is in P4, the window starts before the record, or it runs past the record's last step.
        Otherwise window_first_step, window_steps, first_contact_step (None when no step has a force), contact_steps_in_span, force_window
        (mean, std (ddof 0), min, max, in_range (the share of the window's steps in [f_lo_n, f_hi_n]), steps_gt_0p8, steps_lt_0p05),
        hops_gt_0p02mm, hop_max_mm (None with fewer than two span steps), drift_planar_mm (None with no span step), and definition.
        The numbers are not rounded.

    Raises:
        ValueError: when a column is missing, a finger is not in link_index, or a contact row names a step outside the record.
    """
    stage = np.asarray(press_stage)
    C = np.asarray(press_contacts, dtype=float)
    names = list(columns)
    if C.ndim != 2 or C.shape[1] != len(names):
        raise ValueError(f"the contact rows must be (N, {len(names)}), not {C.shape}")
    missing = [n for n in PRESS_READ_COLUMNS if n not in names]
    if missing:
        raise ValueError(f"the contact columns lack {missing}")
    absent = [j for j in jaws if j not in link_index]
    if absent:
        raise ValueError(f"the links {absent} are not in link_index")
    col = {n: C[:, i] for i, n in enumerate(names)}
    finger_links = sorted({int(link_index[j]) for j in jaws})
    n_steps = len(stage) * steps_per_tick
    p4 = np.flatnonzero(stage == "P4")
    if not p4.size:
        return {"available": False, "reason": "no tick is in stage P4: the press did not reach the window"}
    w0 = steps_per_tick * int(p4[0]) - 1
    if w0 < 0:
        return {"available": False, "reason": "the window starts before the record: P4 is at tick 0"}
    w_end = w0 + window_steps  # exclusive
    if w_end > n_steps:
        return {"available": False, "reason": f"the {window_steps}-step window ends at step {w_end - 1}, past the record's last step "
                                              f"{n_steps - 1}"}
    keep = (col["impulse_norm_Ns"] > 0) & np.isin(col["link_index"].astype(int), finger_links)
    steps = (col["tick"] * steps_per_tick + col["step_in_tick"] - 1).astype(int)
    F = np.zeros(n_steps)
    pos = np.full((n_steps, 3), np.nan)
    for k in np.flatnonzero(keep):  # row order, as per_step reads it: the last row of a step sets its position
        s = int(steps[k])
        if not 0 <= s < n_steps:
            raise ValueError(f"a contact row names step {s}, outside the record's {n_steps} steps")
        F[s] += abs(col["impulse_normal_Ns"][k]) / col["dt_s"][k]
        pos[s] = [col["px"][k], col["py"][k], col["pz"][k]]
    contact = np.flatnonzero(F > 0)
    first = int(contact[0]) if contact.size else None
    span = contact[(contact >= first) & (contact <= w_end - 1)] if first is not None else contact
    P = pos[span] * 1000.0
    jumps = np.linalg.norm(np.diff(P, axis=0), axis=1) if len(P) > 1 else np.zeros(0)
    x = F[w0:w_end]
    return {"available": True, "window_first_step": w0, "window_steps": window_steps, "first_contact_step": first,
            "contact_steps_in_span": int(span.size),
            "force_window": {"mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()), "max": float(x.max()),
                             "in_range": float(((x >= f_lo_n) & (x <= f_hi_n)).mean()),
                             "steps_gt_0p8": int((x > FORCE_HIGH_N).sum()), "steps_lt_0p05": int((x < FORCE_LOW_N).sum())},
            "hops_gt_0p02mm": int((jumps > hop_mm).sum()),
            "hop_max_mm": float(jumps.max()) if jumps.size else None,
            "drift_planar_mm": float(np.linalg.norm(P[-1, :2] - P[0, :2])) if len(P) else None,
            "definition": f"v2_accept.py conditions 2-4 (design 5.30), steps s = {steps_per_tick} tick + step - 1"}


def outcome_facts(*, stopped, stop_source, press_stage_reached, phases_run, gate, after_gate, arm_collision, visual_penetration,
                  knife_mount_drift, bolster, torque_at_cap, joint_limit, cut_log, pieces_in_scene_at_end, tofu_size_m,
                  slice_thickness_mm, knife_not_down, blade_edge_min_mm, board, record_errors, camera_frames=None):
    """The facts the outcome evaluator reads (OUTCOME spec 4), one key each. A fact the runner did not get is None, and the evaluator leaves the
    kind that needs it unchecked. The arguments are keyword-only, so no two facts can trade places."""
    return {"stopped": stopped, "stop_source": stop_source, "press_stage_reached": press_stage_reached, "phases_run": phases_run,
            "gate": gate, "after_gate": after_gate, "arm_collision": arm_collision, "visual_penetration": visual_penetration,
            "knife_mount_drift": knife_mount_drift, "bolster": bolster, "torque_at_cap": torque_at_cap, "joint_limit": joint_limit,
            "cut_log": cut_log, "pieces_in_scene_at_end": pieces_in_scene_at_end, "tofu_size_m": tofu_size_m,
            "slice_thickness_mm": slice_thickness_mm, "knife_not_down": knife_not_down, "blade_edge_min_mm": blade_edge_min_mm,
            "board": board, "record_errors": record_errors, "camera_frames": camera_frames}
