# SPDX-License-Identifier: Apache-2.0
"""The runner's facts of one T2 run, mapped from the simple readings the simulator gives (2026-11-15).

The copy's reading code (the thin part that touches OmniGibson and the solver) reads plain values: lists, numbers and strings, one entry per
physics step or per tick. ``facts_from_readings`` turns them into the dict of RunState fields that t2_run_assemble.assemble_run_state takes
as ``facts``. It maps names, checks the shape and the type of each reading, and raises on anything it does not know. It defines no value: what
counts as black, bad or in contact is decided where the reading is taken, not here.

The fields the loop gives (t2_run_assemble.LOOP_FIELDS) are not in the readings; a reading of one of them is an error here, as it is in the
assembly.
"""

import dataclasses

import numpy as np

import t2_run_assemble as A
import t2_run_state as RS

STEPS_PER_TICK = RS.STEPS_PER_TICK

#: Per-step readings: the RunState field each one fills, and the number of columns (1 for a vector of scalars).
STEP_READINGS = {
    "step_t_s": ("step_t_s", 1),
    "blade_low_mm": ("blade_min_z_mm", 1),
    "knife_pos_m": ("knife_pos_m", 3),
    "knife_quat_xyzw": ("knife_quat_xyzw", 4),
    "arm_collision": ("arm_collision_flag_steps", 1),
    "arm_scene_contact": ("arm_scene_contact_steps", 1),
    "knife_background_hits": ("knife_background_hits_steps", 1),
}
#: Per-tick readings: the RunState field each one fills.
TICK_READINGS = {
    "knife_drift_mm": ("knife_drift_tick_mm", 1),
    "knife_drift_deg": ("knife_drift_tick_deg", 1),
    "force_balance_residual_N": ("force_balance_residual_tick_N", 1),
}
#: Board readings (one value each).
BOARD_READINGS = {"top_rig_m": "board_top_rig_m", "plane_mpm_mm": "board_plane_mpm_mm", "physx_top_mm": "board_physx_top_mm"}
#: Cut readings: the RunState field and its type (int or float).
CUT_READINGS = {"n_cuts": ("n_cuts", int), "ligament_mm": ("ligament_mm", float), "connected_pieces": ("connected_pieces", int),
                "smallest_piece_frac": ("smallest_piece_frac", float), "small_piece_thickness_mm": ("small_piece_thickness_mm", float),
                "slice_thickness_mm": ("slice_thickness_mm", float), "wall_region_hits": ("wall_region_hits", int),
                # 11판 3h: the principal-axis thickness (judged) and its angle to e_v (record only); None when not read (NaN, as the others)
                "small_piece_pca_thickness_mm": ("small_piece_pca_thickness_mm", float),
                "small_piece_pca_axis_vs_ev_deg": ("small_piece_pca_axis_vs_ev_deg", float)}
#: The optional block reading (11판 3h): the solver block's height along z, mm. Absent when not read (8g then says block_height_not_measured).
BLOCK_READINGS = {"height_mm": ("block_height_mm", float)}
#: The fields the readings fill (the rest of the non-loop fields are the runner's setup, taken as they are).
READING_FIELDS = (frozenset(v[0] for v in STEP_READINGS.values()) | frozenset(v[0] for v in TICK_READINGS.values())
                  | frozenset(BOARD_READINGS.values()) | frozenset(v[0] for v in CUT_READINGS.values())
                  | frozenset(v[0] for v in BLOCK_READINGS.values())
                  | {"camera_stats", "record_errors", "background_collider"})
_ALL_FIELDS = [f.name for f in dataclasses.fields(RS.RunState)]
#: The runner's setup fields: every RunState field that is neither a loop field nor a reading.
SETUP_FIELDS = frozenset(name for name in _ALL_FIELDS if name not in A.LOOP_FIELDS and name not in READING_FIELDS)
#: The top-level keys of the readings.
TOP_KEYS = frozenset({"n_steps", "setup", "camera_stats", "board", "cut", "step", "tick"})
#: The optional top-level keys: the record errors of the absorbed readings (name -> {first_error, count}; read_guarded fills them), and the scene
#: reading (the background's collider facts, read once after the scene is built; a reading that raised leaves its key out, so its item is INCONCLUSIVE).
OPTIONAL_TOP_KEYS = frozenset({"record_errors", "scene", "block"})


class ReadingError(ValueError):
    """A reading is missing, of the wrong shape or type, or not a reading this module knows."""


def _array(name, value, rows, cols):
    """A reading as an array of rows (x cols when cols > 1); a reading of the wrong length or width is an error."""
    arr = np.asarray(value, dtype=float)
    want = (rows,) if cols == 1 else (rows, cols)
    if arr.shape != want:
        raise ReadingError(f"reading {name} has shape {arr.shape}, want {want}")
    return arr


def _flags(name, value, rows):
    """A per-step flag reading (True / False, or NaN for a step not read) as floats: 1.0, 0.0, NaN."""
    arr = np.asarray(value, dtype=float)
    if arr.shape != (rows,):
        raise ReadingError(f"reading {name} has shape {arr.shape}, want {(rows,)}")
    return arr


def _exact_keys(group, given, expected):
    """A reading group has exactly its expected keys: an unknown key (a typo) or a missing one is an error, never a silent drop."""
    unknown, missing = sorted(set(given) - set(expected)), sorted(set(expected) - set(given))
    if unknown or missing:
        raise ReadingError(f"{group}: unknown keys {unknown}, missing keys {missing}")


def _check_camera(name, stats, ticks):
    keys = set(RS.CAMERA_KEYS)
    if set(stats) != keys:
        raise ReadingError(f"camera {name} has keys {sorted(stats)}, want {sorted(keys)}")
    flags = np.asarray(stats["bad_tick_flags"], dtype=bool)
    if flags.shape != (ticks,):
        raise ReadingError(f"camera {name} bad_tick_flags has shape {flags.shape}, want {(ticks,)}")
    return dict(stats, bad_tick_flags=flags)


def _check_background(value):
    """The background's collider facts: exactly visual_only (a bool) and collision_prims (a count, 0 or more)."""
    if set(value) != {"visual_only", "collision_prims"}:
        raise ReadingError(f"background_collider has keys {sorted(value)}, want ['collision_prims', 'visual_only']")
    if not isinstance(value["visual_only"], (bool, np.bool_)):
        raise ReadingError(f"background_collider visual_only must be a bool, not {value['visual_only']!r}")
    n = value["collision_prims"]
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ReadingError(f"background_collider collision_prims must be a count of 0 or more, not {n!r}")
    return {"visual_only": bool(value["visual_only"]), "collision_prims": int(n)}


def _unmeasured_camera(ticks):
    """One camera's statistics when its reading was absorbed: every count NaN, and the flags NaN floats. Not bool: NaN cast to bool is True (bad)."""
    stats = {key: float("nan") for key in RS.CAMERA_KEYS if key != "bad_tick_flags"}
    stats["bad_tick_flags"] = np.full((ticks,), np.nan)
    return stats


def facts_from_readings(readings):
    """The RunState facts of a run from its readings.

    Args:
        readings: a dict with the keys TOP_KEYS: ``n_steps`` (the run's physics steps, a multiple of 12); ``setup`` (the runner's setup
            fields, by RunState name); ``camera_stats`` (per camera, the record's six keys, bad_tick_flags per tick); ``board`` (top_rig_m,
            plane_mpm_mm, physx_top_mm); ``cut`` (n_cuts, ligament_mm, connected_pieces, smallest_piece_frac, small_piece_thickness_mm,
            slice_thickness_mm, wall_region_hits); ``step`` (per step: step_t_s, blade_low_mm, knife_pos_m, knife_quat_xyzw, arm_collision,
            arm_scene_contact, knife_background_hits); ``tick`` (per tick: knife_drift_mm, knife_drift_deg, force_balance_residual_N).

    Returns:
        dict of RunState fields (for t2_run_assemble.assemble_run_state's ``facts``): nothing the loop gives, no unknown key.

    Raises:
        ReadingError: a key is missing or unknown, or a reading has the wrong shape or type.
    """
    unknown = sorted(set(readings) - TOP_KEYS - OPTIONAL_TOP_KEYS)
    if unknown:
        raise ReadingError(f"unknown readings {unknown}")
    missing = sorted(TOP_KEYS - set(readings))
    if missing:
        raise ReadingError(f"missing readings {missing}")
    n = int(readings["n_steps"])
    if n <= 0 or n % STEPS_PER_TICK:
        raise ReadingError(f"n_steps must be a positive multiple of {STEPS_PER_TICK}, not {n}")
    t = n // STEPS_PER_TICK
    facts = {}
    setup = dict(readings["setup"])
    unknown_setup = sorted(set(setup) - SETUP_FIELDS)
    if unknown_setup:
        raise ReadingError(f"setup names that are not RunState setup fields: {unknown_setup}")
    facts.update(setup)
    facts["record_errors"] = dict(readings.get("record_errors", {}))  # the absorbed readings' errors: the record names them
    scene = readings.get("scene")
    if scene is not None and scene.get("background_collider") is not None:  # an absorbed scene reading leaves its key out (INCONCLUSIVE)
        facts["background_collider"] = _check_background(scene["background_collider"])
    cameras = readings["camera_stats"]
    if cameras is None:  # an absorbed camera reading: RunState requires the keys, so each count and flag is measured-nothing (NaN); its item is INCONCLUSIVE
        facts["camera_stats"] = {cam: _unmeasured_camera(t) for cam in RS.CAMERAS}
    else:
        if set(cameras) != set(RS.CAMERAS):
            raise ReadingError(f"camera_stats has cameras {sorted(cameras)}, want {sorted(RS.CAMERAS)}")
        facts["camera_stats"] = {cam: _check_camera(cam, stats, t) for cam, stats in cameras.items()}
    board = readings["board"]
    _exact_keys("board", board, BOARD_READINGS)
    for key, field in BOARD_READINGS.items():
        facts[field] = float("nan") if board[key] is None else float(board[key])  # an absorbed reading is NaN: measured nothing
    cut = readings["cut"]
    _exact_keys("cut", cut, CUT_READINGS)
    for key, (field, kind) in CUT_READINGS.items():
        if cut[key] is None:  # an absorbed reading: NaN for a float field; an int field has no NaN, so it stays unset (RunState refuses it)
            if kind is float:
                facts[field] = float("nan")
            continue
        facts[field] = kind(cut[key])
    block = readings.get("block")  # optional (11판 3h): an unread height leaves its key out, not NaN, so the judge says block_height_not_measured
    if block is not None:
        _exact_keys("block", block, BLOCK_READINGS)
        for key, (field, kind) in BLOCK_READINGS.items():
            if block[key] is not None:
                facts[field] = kind(block[key])
    step = readings["step"]
    _exact_keys("step", step, STEP_READINGS)
    for key, (field, cols) in STEP_READINGS.items():
        if step[key] is None:  # an absorbed reading: every step is measured-nothing (NaN), the schema's encoding of a value not read
            shape = (n,) if cols == 1 else (n, cols)
            facts[field] = np.full(shape, np.nan)
            continue
        if key in ("arm_collision", "arm_scene_contact", "knife_background_hits"):
            facts[field] = _flags(key, step[key], n)
        else:
            facts[field] = _array(key, step[key], n, cols)
    tick = readings["tick"]
    _exact_keys("tick", tick, TICK_READINGS)
    for key, (field, cols) in TICK_READINGS.items():
        if tick[key] is None:
            facts[field] = np.full((t,) if cols == 1 else (t, cols), np.nan)
            continue
        facts[field] = _array(key, tick[key], t, cols)
    return facts


def pose_matrix(pos, quat_xyzw):
    """A 4x4 pose from a position [m] and a quaternion in the x, y, z, w order (the RunState's knife pose)."""
    from scipy.spatial.transform import Rotation as Rot

    M = np.eye(4)
    M[:3, :3] = Rot.from_quat(np.asarray(quat_xyzw, dtype=float)).as_matrix()
    M[:3, 3] = np.asarray(pos, dtype=float)
    return M


def knife_drift_per_tick(knife_mats, gripper_mats, mount, tick_of_step, n_ticks):
    """The knife's mount drift per tick, for RunState knife_drift_tick_mm and knife_drift_tick_deg: the same per-step values as
    tofu_record.knife_mount_drift_record (the knife's pose relative to the right Gripper_Base against the mount: the translation difference [mm]
    and the rotation angle [deg], atan2 of the skew part), reduced by tick to the largest of each. A tick with no known step is NaN.

    Args:
        knife_mats, gripper_mats: per physics step, the knife body's and the right Gripper_Base's 4x4 world poses (None where unknown).
        mount: the knife mount T_G_knife (4x4, orthonormal).
        tick_of_step: the tick of each physics step (the steps counted from 0, the ticks from 0).
        n_ticks: the run's tick count.

    Returns:
        (mm (n_ticks,), deg (n_ticks,)): per tick, the largest translation [mm] and rotation [deg] (NaN where no step of the tick is known).
    """
    M = np.asarray(mount, dtype=float)
    mm_t = np.full(n_ticks, np.nan)
    deg_t = np.full(n_ticks, np.nan)
    for s, (K, G) in enumerate(zip(knife_mats, gripper_mats)):
        if K is None or G is None:
            continue
        rel = np.linalg.inv(np.asarray(G, dtype=float)) @ np.asarray(K, dtype=float)
        mm = 1000.0 * float(np.linalg.norm(rel[:3, 3] - M[:3, 3]))
        dR = M[:3, :3].T @ rel[:3, :3]
        skew = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / 2.0
        deg = float(np.degrees(np.arctan2(np.linalg.norm(skew), (np.trace(dR) - 1.0) / 2.0)))
        t = int(tick_of_step[s])
        mm_t[t] = mm if np.isnan(mm_t[t]) else max(mm_t[t], mm)
        deg_t[t] = deg if np.isnan(deg_t[t]) else max(deg_t[t], deg)
    return mm_t, deg_t
