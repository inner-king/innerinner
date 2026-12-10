# SPDX-License-Identifier: Apache-2.0
"""The simulator readings of the T2 episode record (block 91), each one the T1 expression it follows (2026-11-15).

A reader here does what the T1 line named in READ_MAP does, on the same kind of object, with the attributes T1 reads (the fakes in the tests give
only those). Where T2 reads the same quantity from another source (the coupler's records instead of the knife's body, the kinematics instead of the
gripper's body), the reader says so and the value is named in the note, so the first GPU run can check the difference.

The values that no T1 line reads, or that the T2 path cannot yet give, are not made up here: they are in G1_FIELDS with the reason (the first GPU
run's check list).

Two paths (the coordinator's scope, 2026-11-15): a reading that raises is absorbed by read_guarded into record_errors (its item INCONCLUSIVE);
a guard (GuardError: asset identity, plane assertion, stale keys, knife/config/coupling identity, sha pins) stops the run before it starts.
pose_error stays sim_blown.
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation as Rot

import arm_poses
import elrobot_kin  # the kinematic robot (its limits and fk): the gripper's forward kinematics take it, not the simulator's articulation
import knife_blade  # T1 module, unchanged
import time_base  # T1 module, unchanged
import tofu_checks  # T1 module, unchanged (its torque_at_cap_runs is the 8b rule)
import tofu_record  # T1 module, unchanged (its pure statistics)
import t2_knife_path as KP  # the plan's kinematic knife poses (the plan-start diagnostic)
from arm_ik import BASE_WORLD_M, GRIPPER_LINK  # the same base and link as the two-arm gap

ARM_CONTACT_N = 0.5  # T1's ARM_CONTACT_N (episode_tofu.py 511): an arm contact above this force is an arm collision
BOARD_TOP_Z = -0.06  # T1's BOARD_TOP_Z (episode_tofu.py 470), the board's top in the rig frame

#: The T1 line each reader follows: (reader, file, line, text that line must contain). A test reads the T1 file and checks each line.
READ_MAP = (
    ("mat", "episode_tofu.py", 569, "def mat(pos, quat_xyzw):"),
    ("knife_pose_body", "episode_tofu.py", 1538, "p, q = knife.root_link.get_position_orientation()"),
    ("gripper_pose_body", "episode_tofu.py", 1640, 'lambda: pose_matrix(right.links["Gripper_Base_v1_1"])'),
    ("blade_low", "episode_tofu.py", 1550, "knife_blade.lowest_above_board_mm(KNIFE_BLADE_KFRAME, mat(p, q), BOARD_TOP_Z)"),
    ("arm_contact_links", "episode_tofu.py", 1426, "for lname, link in left.links.items():"),
    ("arm_contact_reports", "episode_tofu.py", 1427, "for c in link.contact_list():"),
    ("arm_contact_dt", "episode_tofu.py", 1431, "dt = time_base.contact_dt(float(c.dt), time_base_rec[\"physics_dt_s\"])"),
    ("arm_contact_force", "episode_tofu.py", 1432, "f = float(np.linalg.norm([float(v) for v in c.impulse])) / dt"),
    ("arm_contact_threshold", "episode_tofu.py", 1433, "if f > ARM_CONTACT_N:"),
    ("arm_hits", "episode_tofu.py", 1489, "arm_hits.append("),
    ("cut_accepted", "episode_tofu.py", 1613, 'accepted = [r for r in cut_rule.cut_log if "refused" not in r]'),
    ("camera_frame_front", "episode_tofu.py", 1811, 'rec["front"].append(imgs["front"])'),
    ("board_pose_tick", "episode_tofu.py", 1822, "pose7(board)"),
)

#: The RunState fields the readers below fill (the simulator's reading side of the facts).
READER_FIELDS = frozenset({
    "knife_pos_m", "knife_quat_xyzw", "blade_min_z_mm", "arm_collision_flag_steps", "n_cuts", "step_t_s",
    "camera_stats", "knife_drift_tick_mm", "knife_drift_tick_deg",
    "connected_pieces", "smallest_piece_frac", "ligament_mm", "small_piece_thickness_mm", "wall_region_hits",
    "small_piece_pca_thickness_mm", "small_piece_pca_axis_vs_ev_deg",
    "arm_scene_contact_steps", "board_physx_top_mm", "knife_background_hits_steps", "background_collider",
})

#: The sources of the readings that are not T1 lines: the P3 judge's piece code, the solver's and the coupling's, the T1 camera rule and the T1
#: knife box. Each line must say what the reading follows (a test reads the file). Paths are relative to the repository root.
SOURCE_MAP = (
    ("piece groups", "scripts/cutting/tofu_policy_episodes.py", 723, "groups = sim.piece_groups()[sim.pieces()]"),
    ("smallest piece share", "scripts/cutting/tofu_policy_episodes.py", 726, "smallest = float(counts.min() / counts.sum())"),
    ("connected pieces", "scripts/cutting/tofu_policy_episodes.py", 729, '"connected_pieces": int(sim.connected_pieces()),'),
    ("ligament", "scripts/cutting/tofu_policy_episodes.py", 732, "sim.ligament_height(0, sim.positions())"),
    ("cut frame (blade normal e_v)", "simfoundry/cutting/mpm.py", 1905, "self._cut_frames.append((o, e_u, e_v, e_w))"),
    ("camera frame rule", "scripts/elrobot/twoarm/tofu_record.py", 836, "is_black, is_flat, is_occluded = mean < black_mean, std < flat_std, dark > occluded_fraction"),
    ("wall band blow", "simfoundry/cutting/two_tool_cosim.py", 432, 'self._blow("wall_band")'),
    ("background category", "simfoundry/pipeline/background_usd.py", 367, "category=BACKGROUND_CATEGORY,"),
    ("knife box aabb (the board's pattern)", "scripts/elrobot/twoarm/episode_tofu.py", 1164, "knife_lo, knife_hi = knife.root_link.aabb"),
)

#: The fields that come from the T2 setup and the plan, not from a simulator read here, with their source (checked by the coverage test).
T2_SOURCE_FIELDS = {
    "block_height_mm": "the solver block's height along z, mm: 1e3 × (block_max[2] − block_min[2]) (t2_finish compute_readings; an unread height is absent)",
    "board_plane_mpm_mm": "the solver's board plane sim.board_z (t2_runtime.solver_frame; the copy's solver), in mm",
    "board_top_rig_m": "the layout's t2_candidate.board_top_z_rig_m (-0.06, t2_runtime 131), the rig frame",
    "slice_thickness_mm": "the plan corner's args[3] in mm (t2_slice.plan_corner_thickness_mm; the cut plane check, t2_slice.cut_plane_check)",
}

#: The RunState fields no reader here fills, with the reason: the first GPU run's check list (G1). Nothing is guessed for them.
G1_FIELDS = {
    "force_balance_residual_tick_N": "no T1 line reads a force-balance residual (not found in episode_tofu.py); recorded only, not judged",
}


class GuardError(RuntimeError):
    """A guard failed: the run stops before it starts. Guards are never absorbed (see the module docstring)."""


class ReadingError(GuardError):
    """A reading was given an input of the wrong kind: a wiring error, which is a code bug and not a measurement that did not happen. It is a
    GuardError, so read_guarded never absorbs it: the run stops instead of writing an INCONCLUSIVE item."""


def check_kinematic_robot(robot):
    """The robot a reading takes for its forward kinematics must be elrobot_kin.Robot (its limits and fk). The simulator's articulation has
    neither and is refused, and so is None: the finish's robot is required, so a missing one is a wiring error too."""
    if not isinstance(robot, elrobot_kin.Robot):
        raise ReadingError(f"the gripper's forward kinematics need elrobot_kin.Robot, got {type(robot).__name__}")


def guard(condition, message):
    """Raises GuardError(message) when the condition is false. Used for the checks that must stop the run before it starts."""
    if not condition:
        raise GuardError(message)


def nearest_aabb_distance_m(point, aabbs):
    """The distance in metres from ``point`` to the nearest of the boxes ``aabbs`` (each a (lo, hi) pair of corners), 0 inside a box, inf for none.

    A box is its axis-aligned bound, and a body lies inside its box, so this is a lower bound on the distance to every body in the boxes: a point
    at least this far from every box is at least that far from every body. The knife's park point is checked this way before the knife rests there.
    """
    p = np.asarray(point, dtype=float).reshape(3)
    best = math.inf
    for lo, hi in aabbs:
        lo = np.asarray(lo, dtype=float).reshape(3)
        hi = np.asarray(hi, dtype=float).reshape(3)
        gap = np.maximum(np.maximum(lo - p, 0.0), p - hi)
        best = min(best, float(np.linalg.norm(gap)))
    return best


def park_check_bodies(objects, knife_name):
    """The collision bodies the knife's park point is checked against: every object of the scene that is not visual-only and is not the knife,
    each once by name, in scene order, with its AABB.

    The knife is excluded because it is the body the point is for (it is in the scene before the park). The background is visual-only, which
    place_robots' start guard enforces (R.background_guard), so it holds no collider here; the collision prims under it are recorded in the
    background_collider reading, not refused. The robots are objects of the scene too.

    Returns:
        (names, aabbs): the object names, and each one's (lo, hi) corners.
    """
    names, aabbs, seen = [], [], set()
    for obj in objects:
        name = str(obj.name)
        if name in seen or name == knife_name or bool(getattr(obj, "visual_only", False)):
            continue
        seen.add(name)
        names.append(name)
        aabbs.append(obj.aabb)
    return names, aabbs


def park_refusal(names, aabbs, point, min_m):
    """The refusal message when the nearest body (its name and AABB) is closer than ``min_m`` metres to ``point``, else None."""
    nearest_m, nearest_name = math.inf, None
    for name, box in zip(names, aabbs):
        d = nearest_aabb_distance_m(point, [box])
        if d < nearest_m:
            nearest_m, nearest_name = d, name
    if nearest_m < min_m:
        return f"refused: the knife's park point is {nearest_m:.3f} m from {nearest_name} (at least {min_m} m)"
    return None


#: The drive's torque cap in N m and the tolerance below it, as T1's torque_at_cap_runs takes them (design 3). A cap-reached step is one whose
#: |demand| is at least the cap less the tolerance.
TORQUE_CAP_NM = 2.94
TORQUE_CAP_EPS_NM = 1e-6
STEPS_PER_TICK = 12


class TorqueCapError(ValueError):
    """The demand rows, the skip flags and the run's steps do not agree in length: no torque cells. Nothing is trimmed to make them agree."""


def apply_then_model(apply_targets, model_step):
    """The loop's apply_targets with the drive model of the same step: the targets are applied, then model_step(target) takes the step's demand.

    That is T1's physics_step order (apply, model, then the step, which is the loop's own call). Settle steps keep calling T1's physics_step closure,
    which applies its targets directly, so a settle step is not counted twice.
    """

    def apply(target):
        apply_targets(target)
        model_step(target)

    return apply


def torque_cap_cells(demand_rows, skipped, tick_names):
    """The run's torque-cap cells (RunState torque_cap_steps, torque_cap_arm, torque_cap_joint), from the drive model's demand per physics step.

    T2의 토크는 T1의 드라이브 모델(model_step)이 만든 모델 값이다: 명령 목표와 q, qdot, 중력 · 칼 피드포워드로 계산한 요구(demand)를 상한 2.94 N·m와 견준다.
    시뮬레이터가 측정한 힘이 아니다(측정은 드라이브 출력을 안 보여서 T1도 안 썼다: j2_sweep 근거). 판정 8b는 그래서 목표 기반 모델 포화다.

    The rule is T1's (tofu_checks.torque_at_cap_runs): the judge's 8b takes the longest run of consecutive steps in which one joint's demand is at
    the cap. A skipped step's demand is NaN, which is not at the cap, so the run breaks there. The run's joint and arm are the cells' (the record
    takes the flags of that joint); with no joint at the cap the cells are all zeros and name no joint.

    Args:
        demand_rows: (n, 14) the demand per physics step, columns 0-6 the left arm's joints 1 to 7 and 7-13 the right arm's, one row per step.
        skipped: n flags, true where the coupler skipped the step (its demand is then NaN).
        tick_names: the run's tick names; a step belongs to the tick of its 12-step block.

    Returns:
        dict: torque_cap_steps (n floats, 1 where the chosen joint is at the cap), and torque_cap_arm and torque_cap_joint (str) when a joint is at
        the cap.

    Raises:
        TorqueCapError: the rows are not (n, 14), or the flags are not n, with n = 12 physics steps for each tick name.
    """
    n = STEPS_PER_TICK * len(tick_names)
    D = np.asarray(demand_rows, dtype=float)
    if D.ndim != 2 or D.shape != (n, 14):
        raise TorqueCapError(f"demand rows {D.shape} for {n} physics steps ({len(tick_names)} ticks of {STEPS_PER_TICK})")
    if len(skipped) != n:
        raise TorqueCapError(f"{len(skipped)} skip flags for {n} physics steps")
    gone = np.asarray([bool(s) for s in skipped], dtype=bool)
    D = np.where(gone[:, None], np.nan, D)  # the skipped steps: NaN demand
    pred = np.where(np.isnan(D), 0.0, D)  # NaN is not at the cap; the run finder takes finite rows, and a 0 is below the cap
    stages = [tick_names[i // STEPS_PER_TICK] for i in range(n)]
    run = tofu_checks.torque_at_cap_runs(pred, stages, first_step=1, cap_Nm=TORQUE_CAP_NM, eps=TORQUE_CAP_EPS_NM)
    if run["arm"] is None:
        return {"torque_cap_steps": np.zeros(n)}
    col = (0 if run["arm"] == "left" else 7) + int(run["joint"]) - 1
    at = np.abs(pred[:, col]) >= TORQUE_CAP_NM - TORQUE_CAP_EPS_NM
    return {"torque_cap_steps": at.astype(float), "torque_cap_arm": str(run["arm"]), "torque_cap_joint": str(run["joint"])}


def run_setup_values(gap_run, visual_run, joint_failed, torque_cells=None):
    """The RunState cells the run's own computations give, for run_setup (after the run, before finish): the two-arm gap (V1 item 5a), the
    visual shell (5e), the joint limit's failure per arm (8c), and the torque cap (8b: torque_cap_cells' dict, see its docstring for the source).

    A computation that gave no value (None: it raised, and its error is in record_errors under its name) leaves its keys out, so the record
    holds no key that was not measured. The window is a pair of 1-based steps; the part names are one per step. The keys are written literally
    here, so the reachability gate reads them from this function.
    """
    out = {}
    if gap_run is not None:
        out["two_arm_gap_step_mm"] = np.asarray(gap_run["measured_mm"], dtype=float)
        out["two_arm_gap_planned_step_mm"] = np.asarray(gap_run["planned_mm"], dtype=float)
    if visual_run is not None:
        out["vis_shell_min_step_mm"] = np.asarray(visual_run["vis_shell_min_step_mm"], dtype=float)
        if visual_run.get("visual_window") is not None:
            out["visual_window"] = tuple(int(v) for v in visual_run["visual_window"])
        out["vis_part_step"] = np.asarray(visual_run["vis_part_step"], dtype=str)
    if joint_failed is not None:
        out["joint_limit_failed"] = {side: bool(joint_failed[side]) for side in ("left", "right")}
    if torque_cells is not None:
        out["torque_cap_steps"] = np.asarray(torque_cells["torque_cap_steps"], dtype=float)
        if "torque_cap_arm" in torque_cells:  # a run with a joint at the cap names it; no cap names none
            out["torque_cap_arm"] = str(torque_cells["torque_cap_arm"])
            out["torque_cap_joint"] = str(torque_cells["torque_cap_joint"])
    return out


def g1_record(errors, readings):
    """The run's G1 items (run_notes.json "g1"): each (name, fn) is read, and its value is kept, or None when it raised.

    A raised item is absorbed like any reading: its first error and count go to ``errors`` under "g1 <name>", and its name is printed, so the run
    goes on and the file shows which item is missing. The numbers are plain floats (mm or m), the robot count an int and park_checked_objects a
    list of names; the run notes are
    written after the run, so no item here can stop it.
    """
    out = {}
    for name, fn in readings:
        value = read_guarded(errors, "g1 " + name, fn)
        out[name] = value
        if value is None:
            print("g1 item not read:", name, flush=True)
    return out


def read_guarded(record_errors, name, fn):
    """A reading during or after the run: its value, or None when it raised. A raised reading is not a stop: its first error sentence and its
    count go to record_errors[name], and the key it feeds is left out (the verdict item is then INCONCLUSIVE, with its reason). A GuardError is
    not absorbed here: it propagates, because a guard stops the run."""
    try:
        return fn()
    except GuardError:
        raise
    except Exception as exc:  # the reading's failure is the record's to name, not the run's to stop on
        entry = record_errors.setdefault(name, {"first_error": f"{type(exc).__name__}: {exc}", "count": 0})
        entry["count"] += 1
        return None


def mat(pos, quat_xyzw):
    """A 4x4 pose from a position and an xyzw quaternion: T1's mat (episode_tofu.py 569–573)."""
    M = np.eye(4)
    M[:3, :3] = Rot.from_quat(quat_xyzw).as_matrix()
    M[:3, 3] = pos
    return M


def knife_mats_from_records(records, n_steps):
    """The knife body's 4x4 pose at each physics step, from the coupler's records (the pose it was given: 'pos' and 'quat', xyzw).

    T1 reads the knife body directly (knife_pose, episode_tofu.py 1538: knife.root_link.get_position_orientation()). The coupler gives the same
    pose to the solver each step, so its record is the same quantity; the record's index is the step (records are drained per episode).
    A missing or non-finite record is None (not measured).
    """
    out = []
    for i in range(n_steps):
        rec = records[i] if i < len(records) else None
        if rec is None or not np.isfinite(np.asarray(rec["pos"], dtype=float)).all() or not np.isfinite(np.asarray(rec["quat"], dtype=float)).all():
            out.append(None)
            continue
        out.append(mat(np.asarray(rec["pos"], dtype=float), np.asarray(rec["quat"], dtype=float)))
    return out


def blade_low_series(knife_mats, blade_kframe, board_top_z=BOARD_TOP_Z):
    """The lowest blade sample above the board top at each step [mm], from the knife's pose at that step (T1: episode_tofu.py 1547–1550,
    knife_blade.lowest_above_board_mm on the knife's world matrix). A step without a knife pose is NaN."""
    return np.array([np.nan if K is None else knife_blade.lowest_above_board_mm(blade_kframe, K, board_top_z) for K in knife_mats], dtype=float)


def arm_contacts_of(left_links, phys_dt_s, threshold_n=ARM_CONTACT_N):
    """The left arm's contacts with the right arm or the knife in one step (T1: episode_tofu.py 1423–1435, arm_contacts).

    Args:
        left_links: a mapping of link name to a link with contact_list() (the simulator's contact reports: body0, body1, impulse, dt).
        phys_dt_s: the physics step [s] (time_base_rec["physics_dt_s"] in T1).
        threshold_n: the force above which a contact is an arm collision [N].

    Returns:
        list of (left link, the other body's name, force [N]) above the threshold, as T1 gives them.
    """
    hits = []
    for lname, link in left_links.items():
        for c in link.contact_list():
            s0, s1 = str(c.body0), str(c.body1)
            other = s1 if "left_arm" in s0 else s0
            if "right_arm" in other or "knife" in other:
                dt = time_base.contact_dt(float(c.dt), phys_dt_s)
                f = float(np.linalg.norm([float(v) for v in c.impulse])) / dt
                if f > threshold_n:
                    hits.append(("L:" + lname, other.split("/")[-1], f))
    return hits


def camera_frames_of(records, cams=("front", "wrist_left", "wrist_right")):
    """Each camera's frames, one per loop tick, from the loop's records (each tick's capture: T1 episode_tofu.py 1811–1813 appends imgs[cam])."""
    return {cam: [rec["capture"][cam] for rec in records] for cam in cams}


def camera_bad_flags(frames, *, black_mean, flat_std, occluded_channel_max, occluded_fraction):
    """Each frame's bad flag, one per tick (RunState bad_tick_flags): the rule of tofu_record.camera_frame_stats, frame by frame. A frame is bad when
    its mean is below black_mean, its standard deviation below flat_std, or its nearly black share above occluded_fraction (all strict; the same
    arithmetic: float32 mean and standard deviation over the three channels, and the nearly black share of pixels whose largest channel is below
    occluded_channel_max). The test checks the counts of camera_frame_stats against these flags.

    Args:
        frames: uint8 array (T, H, W, 3), one frame per tick.

    Returns:
        a bool array of length T.

    Raises:
        ValueError: the frames are not shaped (T, H, W, 3).
    """
    I = np.asarray(frames)
    if I.ndim != 4 or I.shape[3] != 3:
        raise ValueError(f"the frames must be shaped (T, H, W, 3), not {I.shape}")
    T = I.shape[0]
    if T == 0:
        return np.zeros(0, dtype=bool)
    values = I.reshape(T, -1).astype(np.float32)
    mean, std = values.mean(axis=1), values.std(axis=1)
    dark = (I.max(axis=3) < occluded_channel_max).reshape(T, -1).mean(axis=1)
    return (mean < black_mean) | (std < flat_std) | (dark > occluded_fraction)


def camera_counts(frames_by_cam, limits):
    """Each camera's frame counts, largest dark share and per-tick bad flags, in RunState's keys: the counts through T1's statistics
    (tofu_record.camera_frame_stats), the flags through camera_bad_flags (the same rule, frame by frame)."""
    stats = {}
    for cam, frames in frames_by_cam.items():
        imgs = np.stack(frames) if frames else np.zeros((0, 1, 1, 3), dtype=np.uint8)
        s = tofu_record.camera_frame_stats({cam: imgs}, **limits)[cam]
        stats[cam] = {"frames": s["frames"], "black": s["black"], "flat": s["flat"], "occluded": s["occluded"],
                      "max_dark_fraction": s["max_dark_fraction"], "bad_tick_flags": camera_bad_flags(imgs, **limits)}
    return stats


def cut_accepted_count(cut_log):
    """The cuts the rule accepted: the entries of the cut log without "refused" (T1: episode_tofu.py 1613). RunState n_cuts."""
    return len([r for r in cut_log if "refused" not in r])


def gripper_mats_fk(q16_rows, robot):
    """The right Gripper_Base's 4x4 pose at each step from the joints by forward kinematics (the two-arm gap's kinematics, t2_knife_path).

    T1 reads the gripper body (episode_tofu.py 1640: pose_matrix(right.links["Gripper_Base_v1_1"])). T2 uses the kinematics, the same quantity
    up to the model's error: the first GPU run compares the two on one run (G1 note for the drift item 8a).
    """
    out = []
    for q in q16_rows:
        q = np.asarray(q, dtype=float).reshape(16)
        if not np.isfinite(q).all():
            out.append(None)
            continue
        out.append(arm_poses.arm_link_poses(robot, q[8:15], q[15], BASE_WORLD_M["right"])[GRIPPER_LINK])
    return out


def step_times_of(records, n_steps):
    """The physics time of each step [s] from the coupler's records (their 't': the simulator's clock, og.sim.current_time); NaN where missing."""
    return np.array([float(records[i]["t"]) if i < len(records) else np.nan for i in range(n_steps)], dtype=float)


def cut_plane_at_block(knife_coupling, knife_pos, knife_quat_xyzw, block_min, block_max):
    """The cut plane at the block's centre x, from the knife body's world pose: the solver-frame y, and the distance from the +v (y-max) face.

    The formula of the research script r2_plane_real.py (plane() and y_at_centre): the blade's axis u through the knife's origin, taken where it
    crosses x = the block's centre x, and the y of that point. The knife pose is the coupling's own (knife_pose maps a world pose to the solver's
    frame, as each step does). Checked on corner 64 at the first R3b step (1105), with the same inputs as r2: y 0.1223147 m, which is r2's 72.315 mm
    above the block minimum, and 23.985 mm from the +v face (the nominal 24 mm, short by the blade's pose at the centre line).

    Args:
        knife_coupling: the run's KnifeCoupling (its knife_pose maps the world pose to the solver frame).
        knife_pos: the knife body's world position [m] (the coupler's record 'pos').
        knife_quat_xyzw: its world orientation, xyzw (the record 'quat').
        block_min: the solver's block minimum corner [m] (MPMCuttingSim.block_min).
        block_max: the solver's block maximum corner [m] (MPMCuttingSim.block_max).

    Returns:
        (y_m, from_plus_v_mm): y in the solver frame [m] and the distance of the plane from the +v face [mm], both Python floats, not rounded:
        the research script takes y by its repr as --plane-y, so a rounded value would move the plane.

    Raises:
        ValueError: the blade's axis does not cross the block's centre plane (u_x about 0): there is no y at the centre.
    """
    p = knife_coupling.knife_pose(np.asarray(knife_pos, dtype=float), np.asarray(knife_quat_xyzw, dtype=float))
    origin = np.asarray(p.origin, dtype=float)
    u = np.asarray(p.axes()[0], dtype=float)
    if abs(u[0]) <= 1e-9:
        raise ValueError(f"the blade's axis has u_x = {u[0]:.3g}: it does not cross the block's centre plane")
    cx = 0.5 * (float(block_min[0]) + float(block_max[0]))
    a = (cx - origin[0]) / u[0]
    y = float((origin + a * u)[1])
    return y, (float(block_max[1]) - y) * 1000.0


def _record_pose(records, step):
    """The knife body's world pose (pos, quat) of one physics step, from the coupler's records: the record whose 'physics_step' is that step
    (1-based, the numbering of begin_cut_observed_step). Found by its number, not its index, since a step the coupling skipped has no record."""
    rec = next((r for r in records if int(r["physics_step"]) == int(step)), None)
    if rec is None:
        raise ValueError(f"no coupler record for physics step {step}")
    return rec["pos"], rec["quat"]


def cut_plane_at_step(records, step, knife_coupling, block_min, block_max):
    """cut_plane_at_block for one physics step's knife pose (the record of begin_cut_observed_step)."""
    pos, quat = _record_pose(records, step)
    return cut_plane_at_block(knife_coupling, pos, quat, block_min, block_max)


def blade_angle_deg(knife_coupling, knife_pos, knife_quat_xyzw):
    """The blade's axis against the solver's x axis [deg], signed as r2_plane_real.py's blade_axis_vs_solver_x_deg: atan2(u_y, u_x) of the blade's
    axis u (the knife pose's e_u, from the same knife_pose as the cut plane). A blade along -x reads near +-180, and which side it lands on is the
    sign of the rounding in u_y there, so compare such angles modulo 360. A double, not rounded."""
    p = knife_coupling.knife_pose(np.asarray(knife_pos, dtype=float), np.asarray(knife_quat_xyzw, dtype=float))
    u = np.asarray(p.axes()[0], dtype=float)
    return float(math.degrees(math.atan2(u[1], u[0])))


def blade_angle_at_step(records, step, knife_coupling):
    """blade_angle_deg for one physics step's knife pose (the record of begin_cut_observed_step)."""
    pos, quat = _record_pose(records, step)
    return blade_angle_deg(knife_coupling, pos, quat)


def cut_plane_plan_at_start(knife_coupling, rig, robot, T_knife, rows, names, block_min, block_max):
    """The plane's solver y at the plan's own first R3b step: the knife's kinematic pose, the ideal the plan asks the knife to track (KP.knife_link_poses,
    as r2_plane_real.py takes it), in the rig frame, taken to the world by rig.point. A diagnostic only: V1's measured y minus this is the PhysX
    following error's share of the plane. A double, not rounded.

    Args:
        knife_coupling: the run's KnifeCoupling (the solver frame).
        rig: the kitchen rig (RigKitchen; its point maps the rig frame to the world).
        robot: the elrobot kinematics (elrobot_kin.Robot()).
        T_knife: the knife mount (KP.load_t_knife()).
        rows: the plan's rows, one row of joints per step.
        names: the rows' names (KP.phase_steps finds R3b in them).
        block_min, block_max: the solver's block corners [m].

    Returns:
        y_m: the plane's solver y at the block's centre x [m].
    """
    poses = KP.knife_link_poses(robot, T_knife, np.asarray(rows, dtype=float)[:, 8:15])["step"]
    first, _last = KP.phase_steps(names, "R3b")
    ti, si = divmod(first - 1, poses.shape[1])
    M = poses[ti, si]
    quat = Rot.from_matrix(M[:3, :3]).as_quat()
    return cut_plane_at_block(knife_coupling, rig.point(M[:3, 3]), quat, block_min, block_max)[0]


def piece_facts(sim, cut_frame):
    """The piece facts of the MPM solver's state after the run: connected_pieces, smallest_piece_frac, ligament_mm and small_piece_thickness_mm.

    The same computations as the P3 judge (scripts/cutting/tofu_policy_episodes.py judge(), 527–536): the particles' physical piece groups
    (sim.piece_groups() of sim.pieces()), the smallest group's share of the particles (0 with fewer than two groups), connected_pieces, and the
    ligament height of cut 0 (None when no cut was made). The small piece's thickness (design row 18) is the extent of its particles along the blade
    normal of cut 0 (the cut frame's e_v; simfoundry/cutting/mpm.py _cut_frames), in mm; None with fewer than two groups or no cut. This e_v extent
    is recorded only (11판 3h): a tilted piece reads thicker along e_v than it is.

    The 11판 3h judged value is the piece's thickness along its own thinnest axis: the mean-centred population covariance (divided by n) of the
    smallest group's particles, its smallest eigenvector, and the extent along that axis, in mm (the same definition as research 2's
    analyze_8g.py, 44–50). Recorded with the angle between that axis and e_v, in degrees (0–90, by |dot|); both None when the e_v one is.

    Args:
        sim: the MPM solver after the run (positions, pieces, piece_groups, connected_pieces, ligament_height, n_cuts).
        cut_frame: cut 0's frame (origin, e_u, e_v, e_w), the solver's _cut_frames[0]; None when no cut was made.

    Returns:
        a dict of the six facts (ints and floats, not rounded; the two PCA facts are None with the e_v one).
    """
    x = np.asarray(sim.positions(), dtype=float)
    groups = np.asarray(sim.piece_groups())[np.asarray(sim.pieces())]
    values, counts = np.unique(groups, return_counts=True)
    several = len(counts) >= 2
    out = {"connected_pieces": int(sim.connected_pieces()),
           "smallest_piece_frac": float(counts.min() / counts.sum()) if several else 0.0,
           "ligament_mm": 1e3 * float(sim.ligament_height(0, x)) if sim.n_cuts else None,
           "small_piece_thickness_mm": None,
           "small_piece_pca_thickness_mm": None,
           "small_piece_pca_axis_vs_ev_deg": None}
    if several and sim.n_cuts and cut_frame is not None:
        small = values[int(np.argmin(counts))]
        o, _e_u, e_v, _e_w = cut_frame
        e_v = np.asarray(e_v, dtype=float)
        p = x[groups == small]
        t = (p - np.asarray(o, dtype=float)) @ e_v
        out["small_piece_thickness_mm"] = 1e3 * float(t.max() - t.min())
        c = p - p.mean(axis=0)
        _w, V = np.linalg.eigh(c.T @ c / len(p))  # ascending eigenvalues: column 0 is the thinnest direction
        axis = V[:, 0]
        along = c @ axis
        out["small_piece_pca_thickness_mm"] = 1e3 * float(np.max(along) - np.min(along))
        out["small_piece_pca_axis_vs_ev_deg"] = float(np.degrees(np.arccos(min(1.0, abs(float(axis @ e_v))))))
    return out


ARMS = ("left_arm", "right_arm")


def arm_scene_contacts_of(arm_links, arm, phys_dt_s, threshold_n=ARM_CONTACT_N):
    """One arm's contacts with the kitchen's geometry (the 'scene' source) in one step, above the threshold. The scene is any body that is neither
    arm nor the knife; the arm's own body is the one named by arm ("left_arm" or "right_arm", the prefix of its body names), and the other body of
    a contact is the one that is not the arm's own, as T1 takes it (episode_tofu.py 1426–1433) with the arm named rather than fixed to the left.
    The force rule is T1's (ARM_CONTACT_N, above it only).

    Args:
        arm_links: the arm's links, a mapping of link name to a link with contact_list() (the simulator's contact reports).
        arm: "left_arm" or "right_arm".
        phys_dt_s: the physics step [s].
        threshold_n: the force above which a contact counts [N].

    Returns:
        list of ("L:" or "R:" and the link name, the other body's name, force [N]) above the threshold.

    Raises:
        ValueError: arm is not one of the two arms.
    """
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, not {arm!r}")
    label = "L:" if arm == "left_arm" else "R:"
    hits = []
    for lname, link in arm_links.items():
        for c in link.contact_list():
            s0, s1 = str(c.body0), str(c.body1)
            other = s1 if arm in s0 else s0
            if any(name in other for name in ARMS + ("knife",)):
                continue  # the arms against each other, and either arm against the knife, are not the scene
            dt = time_base.contact_dt(float(c.dt), phys_dt_s)
            f = float(np.linalg.norm([float(v) for v in c.impulse])) / dt
            if f > threshold_n:
                hits.append((label + lname, other.split("/")[-1], f))
    return hits


def knife_background_contacts_of(knife_link, phys_dt_s, background_names, threshold_n=ARM_CONTACT_N):
    """The knife's contacts with the background bodies in one step, above the threshold (the force rule of T1's arm contacts).

    The background's body names come from the scene file (background_names_of), so a call without them is refused: the reading is then absorbed
    and the item is INCONCLUSIVE, never 0. The knife and the board are not the background (the board's contact is the board_dig item's).

    Returns:
        list of (the other body's name, force [N]) above the threshold.

    Raises:
        ValueError: no background names were given.
    """
    if not background_names:
        raise ValueError("no background body names given (G1: the first GPU run lists the scene's bodies)")
    hits = []
    for c in knife_link.contact_list():
        s0, s1 = str(c.body0), str(c.body1)
        if "knife" not in s0 and "knife" not in s1:
            continue
        other = s1 if "knife" in s0 else s0
        if not any(name in other for name in background_names):
            continue
        dt = time_base.contact_dt(float(c.dt), phys_dt_s)
        f = float(np.linalg.norm([float(v) for v in c.impulse])) / dt
        if f > threshold_n:
            hits.append((other.split("/")[-1], f))
    return hits


def background_names_of(scene):
    """The background bodies of a scene, from its own JSON (objects_info.init_info): name -> visual_only, for the objects whose category is
    'mesh_background' (the pipeline's category, simfoundry/pipeline/background_usd.py 367). The kitchen's scene names its one background
    'mesh_background_0' (s14_og/reconstructed_og_scene.json, visual_only true). Read from the file, so no name is typed here."""
    init = scene["objects_info"]["init_info"]
    return {name: bool(e["args"].get("visual_only", False))
            for name, e in init.items() if e.get("args", {}).get("category") == "mesh_background"}


def arm_scene_contact_at_step(left_links, right_links, phys_dt_s, threshold_n=ARM_CONTACT_N):
    """One physics step's arm-to-scene flag (audit 5c, the coordinator's rule: the PhysX contacts of either arm with a body that is neither arm nor
    the knife, above the threshold; the table, the pedestals, the board and the cart's band are such bodies). It feeds arm_scene_contact_steps."""
    return bool(arm_scene_contacts_of(left_links, "left_arm", phys_dt_s, threshold_n)
                or arm_scene_contacts_of(right_links, "right_arm", phys_dt_s, threshold_n))


def collision_prims_under(prim, has_collision):
    """The number of collision prims in a prim's subtree, the prim itself included: has_collision(prim) is the schema test (the runner passes
    prim.HasAPI(UsdPhysics.CollisionAPI); this module does not import pxr)."""
    n, stack = 0, [prim]
    while stack:
        p = stack.pop()
        if has_collision(p):
            n += 1
        stack.extend(p.GetChildren())
    return n


def background_collider_of(stage, obj, has_collision):
    """The background's collider facts, read once right after the scene is built (the record's background_collider, schema T2_RECORD §기록 키):
    visual_only from the object, and collision_prims, the collision prims under the object's prim (its prim_path on the stage).

    Raises:
        ValueError: the object has no prim on the stage (the background is not in the scene); the reading is then absorbed.
    """
    prim = stage.GetPrimAtPath(obj.prim_path)
    if not prim.IsValid():
        raise ValueError(f"no prim at {obj.prim_path}: the background is not in the scene")
    return {"visual_only": bool(obj.visual_only), "collision_prims": collision_prims_under(prim, has_collision)}


def background_guard(background_present):
    """The start guard (the coordinator's rule, audit 5d): the scene must hold the kitchen background before physics starts. A scene without it
    stops the run (GuardError); it is not an INCONCLUSIVE item."""
    guard(bool(background_present), "the scene has no kitchen background (mesh_background_0): build the T2 scene with it before physics starts")


def wall_region_hits_of(coupling):
    """The wall-band hits of the run, from the coupling's blown reasons: a wall-band hit on a step blows the coupling with 'wall_band'
    (simfoundry/cutting/two_tool_cosim.py, the first one kept), so 1 means at least one hit and 0 none. The number of steps is not kept by the
    coupling (G1, the step count); the judge's item 4e needs only 0 or not."""
    return 1 if "wall_band" in coupling.blown_reasons else 0


def board_physx_top_mm(board_root_link):
    """The board's PhysX top in the kitchen (world) frame [mm]: the upper z of the board's root link aabb, the same quantity the start guard
    (t2_step_loop.assert_board_plane) reads in metres. The plane is the MPM plane in the same frame (board_plane_mpm_mm), so the record's
    highest point is this minus the plane, both in kitchen millimetres. The reading is taken at the start (after the board is placed and settled,
    before the first physics step): the run's end value would show a board that moved, which the 8f item judges."""
    _lo, hi = (np.asarray(v, dtype=float) for v in board_root_link.aabb)
    return 1e3 * float(hi[2])


def make_step_readings(*, left_links, right_links, knife_link, knife_pose_fn, phys_dt_s, background_names, blade_kframe, board_top_z):
    """The readings port of one physics step (the loop calls it right after the step's result; t2_episode_loop.Ports.step_readings).

    Returns a callable (step, result) -> dict with, for the step:
      arm_collision: the left arm against the right arm or the knife, above ARM_CONTACT_N (T1 1423–1433, the arm_contacts rule);
      arm_scene_contact: either arm against the kitchen's bodies (arm_scene_contact_at_step, the 5c rule);
      knife_background_hits: the knife's contacts with the background bodies above the threshold (knife_background_contacts_of, 5d);
      blade_low_mm: the blade's lowest sample above the board top at this step's knife pose (T1 1547–1550).
    A call that raises is the loop's to absorb (the step is unmeasured and its error recorded there).

    Args:
        left_links, right_links: the arms' links, a mapping of name to a link with contact_list() (the simulator's contact reports).
        knife_link: the knife's root link (contact_list()).
        knife_pose_fn: () -> (pos, quat xyzw) of the knife body (the loop's knife_pose port).
        phys_dt_s: the physics step [s]. background_names: the scene's background bodies (background_names_of).
        blade_kframe: the blade samples in the knife frame (KNIFE_BLADE_KFRAME).
        board_top_z: the board's top in the kitchen (world) frame [m], the frame of knife_pose_fn's pose (the draft passes
            BOARD_TOP_P3_KITCHEN_M). Required, with no default: the rig value BOARD_TOP_Z (-0.06) would be taken silently in the kitchen's
            world, where the blade's low point is measured against the wrong plane.
    """
    import knife_blade as KB  # the blade's lowest point (T1's function)

    def readings(step, result):
        hits_arm = arm_contacts_of(left_links, phys_dt_s)
        p, q = knife_pose_fn()
        blade = KB.lowest_above_board_mm(blade_kframe, mat(np.asarray(p, dtype=float), np.asarray(q, dtype=float)), board_top_z)
        return {
            "arm_collision": bool(hits_arm),
            "arm_scene_contact": bool(arm_scene_contact_at_step(left_links, right_links, phys_dt_s)),
            "knife_background_hits": int(len(knife_background_contacts_of(knife_link, phys_dt_s, background_names))),
            "blade_low_mm": float(blade),
        }

    return readings


def first_tick_note(readings_port, coupler, steps_per_tick):
    """The readings port, with one log line after the first tick: the coupler's record count, when the first tick's last physics step is read.

    The record count is steps_per_tick (12) when the coupler's post-step callback has run for every step of the tick, that is, when start() has
    subscribed it (og_cosim.py 322-328). Zero there means the subscription is missing, or the steps did not reach the callback: the two are
    told apart by the subscription count the draft prints at start (t2-phase: coupler started (subscriptions=n)). The line changes nothing: the
    readings are returned as the port returns them.

    Args:
        readings_port: the port make_step_readings returns: (step, result) -> dict.
        coupler: the step coupler (its records list).
        steps_per_tick: the physics steps of a tick (the loop's STEPS_PER_TICK).
    """

    def port(step, result):
        out = readings_port(step, result)
        if step == steps_per_tick:  # the loop numbers the steps of tick t as t * steps_per_tick + s, s from 1: step 12 is the first tick's last
            print(f"t2-notes: coupler records after first tick = {len(coupler.records)}", flush=True)
        return out

    return port


def rig_pose_to_kitchen(M, rig):
    """A 4x4 pose from the rig frame to the kitchen frame: the rig has no turn (t2_runtime.RigKitchen), so the rotation is unchanged and the origin
    moves by the rig's shift (kitchen = rig + t). The kinematic wrist (gripper_mats_fk) is in the rig frame; the knife's record is in the kitchen
    (the simulator's world). The drift compares the two only after this step: without it the difference is the rig's shift (347.48 mm, the
    slot 2 run's 8a item)."""
    out = np.array(M, dtype=float, copy=True)
    out[:3, 3] = rig.point(out[:3, 3])
    return out
