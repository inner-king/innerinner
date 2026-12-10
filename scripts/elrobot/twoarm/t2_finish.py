# SPDX-License-Identifier: Apache-2.0
"""The end of a T2 run in one call: the readings, the facts, the RunState and the episode files (t2_finish, 2026-11-15).

The copy's record block calls ``finish`` once. It reads what the run left behind (the loop's result, the coupler's records, the cameras' frames, the
MPM solver, the cut rule's log, the coupling, the scene reading), turns the readings into the RunState's facts (t2_run_facts), joins them with the
loop's values (t2_run_assemble), builds the record (t2_record.build_episode_record) and writes episode.json and episode.npz. Nothing here judges the
run: the verdict is a post-run report's, read from the two files.

A reading that raises is absorbed, not a stop: its first error and count go to record_errors under the reading's name, and what it feeds is
measured-nothing (a NaN in an array, a NaN count, or a key left out of an optional field). The guards (t2_run_readings.GuardError) are not caught
here. A required scalar that is not measured is still a RunState error (its kind is ``req``): such a run stops at assembly until the field is ``opt``
(t2_run_state.py, coder 1's file). That is the one case where a reading failure stops the run, and the tests say so.
"""

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

import t2_record as REC
import t2_run_assemble as A
import t2_run_facts as F
import t2_run_readings as R

STEPS_PER_TICK = F.STEPS_PER_TICK

#: The RunState fields the finish computes from the run (the cut plane and the board geometry): never taken from the setup.
FINISH_COMPUTED = ("cut_plane_solver_y_m", "cut_plane_from_plus_v_mm", "cut_plane_angle_deg", "cut_plane_plan_solver_y_m",
                   "board_geometry")

#: The record of a reading the run does not take from any source in T1 (recorded only, not judged): named, not an exception.
NOT_READ = "no source in T1 (G1): recorded as not measured"


@dataclass
class FinishInputs:
    """What the run leaves behind, as the finish reads it.

    loop: the LoopResult of t2_episode_loop.run_episode_loop (steps, records, step_readings, tick_names ...).
    setup: the runner's RunState fields that are not readings (identity, the solver's record, the sha256s, the pins ...), by name.
    coupler_records: the step coupler's records (t, physics_step, pos, quat ...); the record of step s is at index s - 1.
    solver: the MPM solver after the run (positions, pieces, piece_groups, connected_pieces, ligament_height, n_cuts, _cut_frames).
        n_cuts is the solver's count of the cuts it accepted (mpm.py begin_cut). The PhysX cut rule's log is not an input: T2's food is
        MPM particles, so the rule never refreshes and its log stays empty; the notes keep that log, the record never reads it.
    coupling: the coupling after the run (its blown_reasons).
    board_plane_mpm_mm, board_top_rig_m, slice_thickness_mm: the plan's values, in the units the RunState names.
    robot: the kinematic robot (elrobot_kin.Robot, not the simulator's articulation), required: the knife's drift takes its gripper forward
        kinematics. Any other kind, None included, stops the finish (t2_run_readings.ReadingError: a wiring error, never absorbed). The drift is
        not measured without per-step joints (named, absorbed).
    mount: the knife mount T_G_knife, 4x4.
    board_physx_top: () -> float, the board's PhysX top in mm (t2_run_readings.board_physx_top_mm), or None (not measured).
    camera_limits: the keyword limits of tofu_record.camera_frame_stats (black_mean, flat_std, occluded_channel_max, occluded_fraction).
    scene: the scene reading (t2_scene_apply.place_robots: background_collider, errors), or None when the run has no scene reading.
    plan_kitchen: the kitchen plan (t2_kitchen.kitchen_plan): its tofu's centre_kitchen and yaw_deg (the tofu footprint of the board geometry).
    blade_kframe: the knife's blade samples in the knife frame (knife_blade.load_blade_samples); board_shape: t2_scene_calls.load_board_shape()
    (collision_points, hull, in the board's frame); bracket_boxes: bracket_boxes_of(layout), the knife's bolster and handle boxes.
    bracket_plan_mm: the plan's bracket clearance (recorded beside the run's; None leaves its key out).
    cut_plan: the plan inputs of the cut plane's planned y (rig, robot, T_knife, rows, names), or None (the planned y is left out).
    """

    loop: Any
    setup: dict
    coupler_records: list
    solver: Any
    coupling: Any
    board_plane_mpm_mm: float
    board_top_rig_m: float
    slice_thickness_mm: float
    robot: Any = None
    mount: Any = None
    board_physx_top: Optional[Callable[[], float]] = None
    camera_limits: Optional[dict] = None
    scene: Optional[dict] = None
    plan_kitchen: Optional[dict] = None
    blade_kframe: Optional[Any] = None
    board_shape: Optional[dict] = None
    bracket_boxes: Optional[dict] = None
    bracket_plan_mm: Optional[float] = None
    cut_plan: Optional[dict] = None
    record_errors: Optional[dict] = None  # the copy's own named errors (a block not in T2 yet): kept in the record
    rig_kitchen: Optional[Any] = None  # the rig placed in the kitchen (t2_runtime.RigKitchen): the kinematic wrist (the rig frame) goes to the kitchen with it before the knife drift and the board-plane record; None leaves those out, named


def _not_given(what):
    """A reading whose source the caller did not give: it raises, so it is absorbed and named (never a silent zero)."""
    def fail():
        raise ValueError(f"{what} was not given to the finish")
    return fail


def _knife_pose_rows(records, n):
    """The knife body's position (n, 3) and xyzw quaternion (n, 4) at each step, from the coupler's records; NaN where a step has no finite record."""
    pos, quat = np.full((n, 3), np.nan), np.full((n, 4), np.nan)
    for i in range(n):
        rec = records[i] if i < len(records) else None
        if rec is None:
            continue
        p, q = np.asarray(rec["pos"], dtype=float), np.asarray(rec["quat"], dtype=float)
        if np.isfinite(p).all() and np.isfinite(q).all():
            pos[i], quat[i] = p, q
    return pos, quat


def _port_rows(port, n):
    """The loop's per-step readings as a list of n entries: a dict, or None where the step was skipped or its reading raised. Without the port
    (the run had no readings port) it raises: the reading is then not measured, named in record_errors."""
    if not port:
        raise ValueError("the run has no per-step readings port (Ports.step_readings was not attached)")
    if len(port) != n:
        raise ValueError(f"the loop kept {len(port)} per-step readings for {n} steps")
    return list(port)


def _column(rows, key, errors, name):
    """One key of the per-step readings as floats. A step whose row is None (skipped, or its reading raised: the loop named it) is NaN. A row
    that lacks the key, a value that is None, or a value that is not a number is NaN for that step only, and named in errors[name] with its count;
    the rest of this key and the other keys are unchanged."""
    out = np.full(len(rows), np.nan)
    for i, row in enumerate(rows):
        if row is None:
            continue
        try:
            out[i] = float(row[key])
        except (KeyError, TypeError, ValueError) as exc:
            entry = errors.setdefault(name, {"first_error": f"physics step {i + 1}: {type(exc).__name__}: {exc}", "count": 0})
            entry["count"] += 1
    return out


def _gripper_mats(loop, robot, n, rig_kitchen):
    """The right Gripper_Base's pose at each step, in the kitchen frame, from the steps' joints (q16; the loop's q16 port); None where a step has no
    joints. The forward kinematics are in the rig frame (gripper_mats_fk); they go to the kitchen by the rig, the knife's record's frame."""
    q16 = [getattr(s, "q16", None) for s in loop.steps]
    if all(q is None for q in q16):
        raise ValueError("no per-step joints (the loop's q16 port is not attached): the knife's drift is not measured")
    if robot is None:
        raise ValueError("no robot for the gripper's forward kinematics")
    if rig_kitchen is None:
        raise ValueError("no rig placement (FinishInputs.rig_kitchen): the kinematic wrist is in the rig frame, the knife's record in the kitchen's")
    mats = [None] * n
    present = [i for i in range(n) if q16[i] is not None]
    for i, M in zip(present, R.gripper_mats_fk([q16[i] for i in present], robot)):
        mats[i] = R.rig_pose_to_kitchen(M, rig_kitchen)
    return mats


def _q16_steps(loop, n):
    """Each physics step's joints (the loop's q16 port) as an (n, 16) array; a NaN row where a step has none. The record keeps them so the knife's
    drift can be recomputed from the file (the 347.484 mm of the slot 2 run could not be, without them)."""
    out = np.full((n, 16), np.nan)
    for i, s in enumerate(loop.steps[:n]):
        q = getattr(s, "q16", None)
        if q is not None:
            out[i] = np.asarray(q, dtype=float).reshape(16)
    return out


def _loop_extra_facts(inp):
    """The RunState fields that the loop and the coupling give beyond the readings (coder 1's schema: optional, record-only).

    q16_step: each physics step's joints, (N, 16), for the knife's drift to be recomputed from the file; left out when no step has joints.
    solver_warnings: the solver's messages (MPMCuttingSim.warnings); [] is a run with no warning.
    coupling_blown, blown_reasons, coupling_blown_first: the coupling's blow-up. A blown coupling is a blown episode (sim_blown True, which the judge's
    item 2 reads): the schema refuses a first blow that the run does not count as blown, so the two are set together.
    """
    extra = {"solver_warnings": [str(m) for m in inp.solver.warnings]}
    q16 = _q16_steps(inp.loop, len(inp.loop.steps))
    if np.isfinite(q16).any():
        extra["q16_step"] = q16
    reasons = [str(x) for x in inp.coupling.blown_reasons]
    first = inp.coupling.blown_first
    if first is not None or reasons:
        extra["coupling_blown"] = True
    if reasons:
        extra["blown_reasons"] = reasons
    if first is not None:
        extra["coupling_blown_first"] = dict(first)
    return extra


def _knife_drift(inp, n):
    knife = R.knife_mats_from_records(inp.coupler_records, n)
    gripper = _gripper_mats(inp.loop, inp.robot, n, inp.rig_kitchen)
    tick_of_step = np.arange(n) // STEPS_PER_TICK
    return F.knife_drift_per_tick(knife, gripper, inp.mount, tick_of_step, n // STEPS_PER_TICK)


def _cut_frame(solver):
    frames = getattr(solver, "_cut_frames", [])
    return frames[0] if len(frames) else None


def _camera_stats(inp):
    if inp.camera_limits is None:
        raise ValueError("no camera limits were given to the finish")
    return R.camera_counts(R.camera_frames_of(inp.loop.records), inp.camera_limits)


def compute_readings(inp, timing=None):
    """The readings the facts take (t2_run_facts.facts_from_readings) and the record errors of every reading that raised or was not measured.

    Each reading is taken through t2_run_readings.read_guarded: a raise leaves its value None and names it in the errors. A None value is what
    the facts turn into measured-nothing (NaN) or into a key left out of an optional field.

    Args:
        timing: an optional dict; the seconds the board geometry reading took are written to it as "board_geometry" (the finish's own clock).

    Returns:
        (readings, record_errors): readings is the dict facts_from_readings takes; record_errors is the same dict as readings["record_errors"].
    """
    R.check_kinematic_robot(inp.robot)  # a wiring error stops the finish here, before any reading is taken
    errors = {name: dict(entry) for name, entry in dict(inp.record_errors or {}).items()}
    guard = lambda name, fn: R.read_guarded(errors, name, fn)  # noqa: E731 - one name, one reading
    n = len(inp.loop.steps)
    records = list(inp.coupler_records)

    step = {"step_t_s": guard("step_t_s", lambda: R.step_times_of(records, n))}
    pose = guard("knife_pose_steps", lambda: _knife_pose_rows(records, n))
    step["knife_pos_m"], step["knife_quat_xyzw"] = (None, None) if pose is None else pose
    rows = guard("step_readings_port", lambda: _port_rows(inp.loop.step_readings, n))
    for key in ("blade_low_mm", "arm_collision", "arm_scene_contact", "knife_background_hits"):
        step[key] = None if rows is None else _column(rows, key, errors, f"step_reading_{key}")

    tick = {}
    drift = guard("knife_drift", lambda: _knife_drift(inp, n))
    tick["knife_drift_mm"], tick["knife_drift_deg"] = (None, None) if drift is None else drift
    tick["force_balance_residual_N"] = None
    errors["force_balance_residual_N"] = {"first_error": NOT_READ, "count": 0}

    board = {"top_rig_m": inp.board_top_rig_m, "plane_mpm_mm": inp.board_plane_mpm_mm,
             "physx_top_mm": guard("board_physx_top_mm", inp.board_physx_top or _not_given("the board's PhysX top"))}

    # the solver's accepted cuts (mpm.py begin_cut counts each one): the value the 4b judge reads. Not the PhysX rule's cut log, which is empty
    # in T2 (the MPM food has no PhysX cuttable), so a real cut would be recorded as zero. Compare the record test with a solver of 0, 1, 2.
    cut = {"n_cuts": guard("n_cuts", lambda: int(inp.solver.n_cuts)),
           "slice_thickness_mm": inp.slice_thickness_mm,
           "wall_region_hits": guard("wall_region_hits", lambda: R.wall_region_hits_of(inp.coupling))}
    pieces = guard("piece_facts", lambda: R.piece_facts(inp.solver, _cut_frame(inp.solver)))
    for key in ("ligament_mm", "connected_pieces", "smallest_piece_frac", "small_piece_thickness_mm",
                "small_piece_pca_thickness_mm", "small_piece_pca_axis_vs_ev_deg"):
        cut[key] = None if pieces is None else pieces[key]

    scene = None
    if inp.scene is not None:
        scene = {"background_collider": inp.scene.get("background_collider")}
        for name, entry in dict(inp.scene.get("errors", {})).items():
            errors.setdefault(name, entry)

    # the keys the finish computes are its own: a value the setup carries for them would survive a reading that gives nothing (no cut)
    given = {k: v for k, v in dict(inp.setup).items() if k not in FINISH_COMPUTED}
    t0 = time.perf_counter()
    board_fields = _board_geometry_field(inp, guard)
    if timing is not None:
        timing["board_geometry"] = time.perf_counter() - t0
    setup = {**given, **_cut_plane_fields(inp, guard), **board_fields}
    # the block's height along z (11판 3h, item 8g): the solver's own block, in mm; an unread height is absent from the record, never a constant
    block = {"height_mm": guard("block_height_mm", lambda: 1e3 * float(inp.solver.block_max[2] - inp.solver.block_min[2]))}
    readings = {"n_steps": n, "setup": setup,
                "camera_stats": guard("camera_stats", lambda: _camera_stats(inp)), "board": board, "cut": cut, "step": step,
                "tick": tick, "record_errors": errors, "scene": scene, "block": block}
    return readings, errors


def _window_steps(tick_names):
    """The physics steps (1-based) of the R3b and R4 ticks: the cut and the retreat, consecutive in the plan (the board geometry's path)."""
    ticks = [i for i, name in enumerate(tick_names) if name in ("R3b", "R4")]
    if not ticks or ticks != list(range(min(ticks), max(ticks) + 1)):
        raise ValueError("the R3b and R4 ticks are missing or not consecutive in the run's tick names")
    return list(range(STEPS_PER_TICK * min(ticks) + 1, STEPS_PER_TICK * (max(ticks) + 1) + 1))


def _cut_plane_fields(inp, guard):
    """The cut plane's RunState fields, taken at the run's first observed cut step: the solver-frame y and the plane's distance from the +v face
    (R.cut_plane_at_step), the blade's angle (R.blade_angle_at_step), and the plan's y (R.cut_plane_plan_at_start, a diagnostic). A run with no
    cut has none of them; each reading that fails leaves its own key out (named in record_errors)."""
    steps = inp.loop.begin_cut_observed_steps
    if not steps:
        return {}
    step, fields = steps[0], {}
    cut = guard("cut_plane", lambda: R.cut_plane_at_step(inp.coupler_records, step, inp.coupling, inp.solver.block_min, inp.solver.block_max))
    if cut is not None:
        fields["cut_plane_solver_y_m"], fields["cut_plane_from_plus_v_mm"] = float(cut[0]), float(cut[1])
    angle = guard("cut_plane_angle_deg", lambda: R.blade_angle_at_step(inp.coupler_records, step, inp.coupling))
    if angle is not None:
        fields["cut_plane_angle_deg"] = float(angle)
    if inp.cut_plan is not None:
        cp = inp.cut_plan
        plan_y = guard("cut_plane_plan_solver_y_m", lambda: R.cut_plane_plan_at_start(
            inp.coupling, cp["rig"], cp["robot"], cp["T_knife"], cp["rows"], cp["names"], inp.solver.block_min, inp.solver.block_max))
        if plan_y is not None:
            fields["cut_plane_plan_solver_y_m"] = float(plan_y)
    return fields


def _six_c_window(names):
    """The physics steps (1-based, both ends) of the 6c path: from the first step of R3b to the last step of R4 in the plan's tick names."""
    import t2_knife_path as KP
    return KP.phase_steps(names, "R3b")[0], KP.phase_steps(names, "R4")[1]


def _blade_points_kitchen(M, blade, rig):
    """The blade's samples at one knife pose, in the kitchen frame: the pose's rotation and origin (the plan's knife pose, in the rig frame), then
    the rig's translation to the kitchen."""
    return np.asarray(rig.point((M[:3, :3] @ blade.T).T + M[:3, 3]), dtype=float)


def _plan_pose(poses, step):
    """The knife pose of physics step ``step`` (1-based) in a (ticks, steps per tick, 4, 4) array: tick (step - 1) // steps per tick, and the step
    within it, (step - 1) % steps per tick."""
    ti, si = divmod(step - 1, poses.shape[1])
    return poses[ti, si]


def _path_xy(poses, blade, rig, first, last):
    """The blade's kitchen xy over physics steps ``first`` to ``last`` (both ends) of a plan's knife poses."""
    return np.vstack([_blade_points_kitchen(_plan_pose(poses, step), blade, rig)[:, :2] for step in range(first, last + 1)])


def _path_footprint(cut_plan, blade, first, last):
    """The footprint of the blade over the plan's knife path from physics step ``first`` to ``last`` (both ends): the plan's knife poses at the plan's
    rows (knife_link_poses, the runner's interpolation), in the kitchen frame by the rig. The rule's F is the plan's path, not the recorded poses."""
    import t2_board_check as BC
    import t2_knife_path as KP

    poses = KP.knife_link_poses(cut_plan["robot"], cut_plan["T_knife"], np.asarray(cut_plan["rows"], dtype=float)[:, 8:15])["step"]
    return BC.footprint(_path_xy(poses, blade, cut_plan["rig"], first, last))


def _tofu_footprint_xy(plan_kitchen):
    """The tofu's footprint: its block (u by v, t2_mpm_tofu.TOFU_BLOCK_UVH_M, full sizes) at the plan's centre, turned by the plan's yaw (degrees)."""
    import t2_board_check as BC
    import t2_mpm_tofu

    u, v, _h = t2_mpm_tofu.TOFU_BLOCK_UVH_M
    tofu = plan_kitchen["tofu"]
    return BC.rect_footprint(np.asarray(tofu["centre_kitchen"], dtype=float)[:2], np.radians(float(tofu["yaw_deg"])), u / 2, v / 2)


def _bracket_clearance(inp, collider):
    """The knife's bracket clearance to the collider (recorded, not judged): the least distance between the knife's bolster and handle boxes and
    the collider, over the run's R3b and R4 steps (the recorded knife poses). Raises when the run has no R3b or R4 ticks, or a window step has no
    record: the caller names it and leaves the clearance out."""
    import t2_board_check as BC
    from scipy.spatial.transform import Rotation as Rot

    records = {int(r["physics_step"]): r for r in inp.coupler_records}
    poses = []
    for step in _window_steps(inp.loop.tick_names):
        rec = records.get(step)
        if rec is None:
            raise ValueError(f"no coupler record for physics step {step} of the R3b and R4 window")
        poses.append((Rot.from_quat(np.asarray(rec["quat"], dtype=float)).as_matrix(), np.asarray(rec["pos"], dtype=float)))
    best = np.inf
    for name in ("bolster", "handle"):
        lo, hi = inp.bracket_boxes[name]
        corners = BC.box_corners(lo, hi)
        for Rk, pos in poses:
            best = BC.least_bracket_distance_mm([(Rk @ corners.T).T + pos], collider, best_so_far=best)
    return float(best) if np.isfinite(best) else None


def _board_geometry(inp, guard):
    """The board geometry of the run (coder 1's keys, t2_board_check.board_geometry; the 7판 3e절 rule for the 6c value): the footprint of the blade
    over the plan's R3b and R4 path (_path_footprint), the tofu's footprint (_tofu_footprint_xy), and the board's collider and visual mesh at its first
    tick's pose (read before the first physics step: one board for the run, the same for the 6c value and the bracket). The bracket clearance is
    read by its own guard (_bracket_clearance): a failure there leaves that key out and names it, and the 6c keys stay. Without the plan's path
    (cut_plan) there is no 6c value: nothing stands in for it from the record."""
    import t2_board_check as BC
    from scipy.spatial.transform import Rotation as Rot

    for name, value in (("blade_kframe", inp.blade_kframe), ("board_shape", inp.board_shape), ("plan_kitchen", inp.plan_kitchen),
                        ("bracket_boxes", inp.bracket_boxes), ("cut_plan", inp.cut_plan)):
        if value is None:
            raise ValueError(f"the board geometry needs {name}, which the finish was not given (the 6c path is the plan's; no record stands in)")
    blade = np.asarray(inp.blade_kframe, dtype=float).reshape(-1, 3)
    footprint_path = _path_footprint(inp.cut_plan, blade, *_six_c_window(inp.cut_plan["names"]))
    footprint_tofu = _tofu_footprint_xy(inp.plan_kitchen)
    board = np.asarray(inp.loop.records[0]["board"], dtype=float).reshape(7)
    Rb = Rot.from_quat(board[3:]).as_matrix()
    collider = (Rb @ np.asarray(inp.board_shape["collision_points"], dtype=float).reshape(-1, 3).T).T + board[:3]
    visual = (Rb @ np.asarray(inp.board_shape["hull"], dtype=float).reshape(-1, 3).T).T + board[:3]
    plane_m = float(inp.board_plane_mpm_mm) / 1e3
    bracket = guard("bracket_clearance", lambda: _bracket_clearance(inp, collider))
    geo = BC.board_geometry(footprint_path, footprint_tofu, collider, visual, plane_m,
                            bracket_clearance_mm=bracket, bracket_plan_mm=inp.bracket_plan_mm)
    # the live path (record-only): the same 6c rule over the knife's recorded poses, so the report can show the difference from the plan's path
    live = guard("live_path_6c", lambda: _live_six_c(inp, blade, footprint_tofu, collider, visual, plane_m))
    if live is not None:
        geo["collider_above_plane_under_live_path_max_mm"] = live
    return geo


def _recorded_footprint(inp, blade):
    """The footprint of the blade over the knife's recorded poses of the run's R3b and R4 steps (the coupler's records, which are world poses, so
    the kitchen frame): the same window as _window_steps. A window step with no record raises; the caller names it."""
    import t2_board_check as BC
    from scipy.spatial.transform import Rotation as Rot

    records = {int(r["physics_step"]): r for r in inp.coupler_records}
    xy = []
    for step in _window_steps(inp.loop.tick_names):
        rec = records.get(step)
        if rec is None:
            raise ValueError(f"no coupler record for physics step {step} of the R3b and R4 window")
        Rk = Rot.from_quat(np.asarray(rec["quat"], dtype=float)).as_matrix()
        xy.append(((Rk @ blade.T).T + np.asarray(rec["pos"], dtype=float))[:, :2])
    return BC.footprint(np.vstack(xy))


def _live_six_c(inp, blade, footprint_tofu, collider, visual, plane_m):
    """The 6c value of the live path (the recorded footprint), with the same tofu footprint, collider and plane as the judged value; None when the
    rule gives no value over it."""
    import t2_board_check as BC

    value = BC.board_geometry(_recorded_footprint(inp, blade), footprint_tofu, collider, visual, plane_m)
    return value.get("collider_above_plane_under_path_max_mm")


def _board_geometry_field(inp, guard):
    geo = guard("board_geometry", lambda: _board_geometry(inp, guard))
    return {} if geo is None else {"board_geometry": dict(geo)}


def bracket_boxes_of(layout):
    """The knife's bolster and handle boxes in the knife frame, as (lo, hi) corners (the layout's knife entries, m)."""
    def corners(box):
        return np.array([box["x"][0], box["y"][0], box["z"][0]], dtype=float), np.array([box["x"][1], box["y"][1], box["z"][1]], dtype=float)
    knife = layout["knife"]
    return {"bolster": corners(knife["bolster_box_knife_m"]), "handle": corners(knife["handle_box_knife_m"])}


def input_record_of(asset_guard, environ=None):
    """The run's input record (RunState input_record): the asset guard's record, the python version, and the data path: its value and the place
    it points to. A variable that is not set is written as "not set" (not left out), so the record says it was absent."""
    env = os.environ if environ is None else environ
    data = env.get("OMNIGIBSON_DATA_PATH")
    return {"asset_identity": asset_guard, "input_environment": {
        "python": sys.version.split()[0],
        "OMNIGIBSON_DATA_PATH": data if data is not None else "not set",
        "OMNIGIBSON_DATA_PATH_realpath": os.path.realpath(data) if data is not None else "not set"}}


def camera_limits():
    """The camera rule's limits (tofu_record.camera_frame_stats), T1's thresholds (episode_tofu.py 2225–2228): the same four keys."""
    import tofu_thresholds as TT
    T = TT.THRESHOLDS
    return {"black_mean": T["camera_black_mean"], "flat_std": T["camera_flat_std"],
            "occluded_channel_max": T["camera_occluded_channel_max"], "occluded_fraction": T["camera_occluded_fraction"]}


def board_plane_mpm_mm():
    """The MPM solver's board plane in mm: the kitchen's board top (t2_runtime.BOARD_TOP_P3_KITCHEN_M, the solver's plane)."""
    import t2_runtime as RT
    return 1e3 * RT.BOARD_TOP_P3_KITCHEN_M


def board_top_rig_m():
    """The board's top in the rig frame, m (t2_run_readings.BOARD_TOP_Z: T1's BOARD_TOP_Z, episode_tofu.py 470)."""
    return R.BOARD_TOP_Z


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON: {type(value).__name__}")


def finish(inp, out_dir):
    """The run's episode files: episode.json and episode.npz in the T2 record's format, in ``out_dir``.

    Args:
        inp: the FinishInputs.
        out_dir: the episode's folder (created when missing).

    Returns:
        dict with the written paths: "episode_json" and "episode_npz".

    Raises:
        t2_run_facts.ReadingError: a reading has the wrong shape, type or keys (not an absorbed reading: a bug in the caller).
        t2_run_state.RunStateError: a required field is missing (a required scalar was not measured; see the module's docstring).
    """
    clock, timing = time.perf_counter(), {}
    readings, _errors = compute_readings(inp, timing)
    facts = {**F.facts_from_readings(readings), **_loop_extra_facts(inp)}
    run = A.assemble_run_state(inp.loop, facts)
    rig_z_m = None if inp.rig_kitchen is None else float(inp.rig_kitchen.t[2])
    episode, arrays = REC.build_episode_record(run, rig_z_m=rig_z_m)
    # the finish's own clock, in the record beside the run (not a RunState field): the readings (board geometry included) and the whole finish
    timing["readings_and_record"] = time.perf_counter() - clock
    episode["finish_timing_s"] = {key: round(float(value), 3) for key, value in timing.items()}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "episode.json"
    json_path.write_text(json.dumps(episode, indent=1, default=_json_default), encoding="utf-8")
    npz_path = out / "episode.npz"
    np.savez_compressed(npz_path, **arrays)
    return {"episode_json": json_path, "episode_npz": npz_path}
