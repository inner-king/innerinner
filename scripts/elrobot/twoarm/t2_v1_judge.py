# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The V1 force verdict (V1_JUDGE_PREREG_ko.md, 4판, sha256 앞 16자 7342211722b40c64, §3 and §5; coder 1, 2026-11-15).

Pure: no simulator. The verdict reads one number per episode, the median of |F| over the R3b descent window (physics steps counted from
1, both ends included, the knife's force before the cap: knife_force_meas_N). The reference is the solver-only CPU descent of the same
knife, block, motion and speed; its values are read from its result file at run time, and the file's whole sha256 is pinned here. The
record's knife, solver config, coupling and plate are checked before the force is read: a mismatch is FAIL. Everything the prereg
records only (the window maximum, the tip-depth peaks, the knife's measured tilt, the P3 band) is returned beside the verdict and does not
decide it.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

import t2_knife_geometry as K
import t2_record as R
import tofu_outcome_t2 as judge

#: The force prereg (V1_JUDGE_PREREG_ko.md, outside the repository) editions this module accepts, by the first 16 hex digits of the file's
#: sha256. Each edition has a frozen copy beside the live file in the review folder (its name is the entry's). 4.4 is 4.3 plus a title line
#: and section 2c (V1 attempt 1's reference, fixed 2026-11-16 09:22:50); the rule lines are the same, and the tests check that. The attempt-1
#: verdict was computed under the 4.3 pin; the 4.4 entry is a label added after the fact. An edition whose rule lines change is not added by a
#: table line alone: it needs a reviewed reason in rule_change_review (the tests refuse it otherwise).
PREREG_EDITIONS = {
    "4.3": {"sha16": "415190d0f88a3797", "copy": "V1_JUDGE_PREREG_ko.v4.3final_415190d0.md", "rule_change_review": None},
    "4.4": {"sha16": "16c19f24c669caeb", "copy": "V1_JUDGE_PREREG_ko.v4.4_16c19f24.md", "rule_change_review": None},
}
#: The pin the attempt-1 verdict was computed under (4.3), under its old name.
PREREG_SHA256_16 = PREREG_EDITIONS["4.3"]["sha16"]
#: The scope prereg editions this module accepts, by the first 16 hex digits of the file's sha256 (V1_SCOPE_VERDICT_PREREG_ko.md, and the
#: frozen copies beside it in the review folder; the copy's name is the entry's). 10 is the baseline: 9 plus 3g (n_cuts is the MPM solver's
#: accepted count; the 4b threshold is unchanged). 11 is 10 plus the two sections it names: 3h (8g judged on the principal-axis thickness)
#: and 3i (sim_blown follows the coupling's blow). Its rule body, without those sections, is the 10 body byte for byte (scope tests). The
#: attempt-1 verdict was computed under 10; the 11 entry is a label added after the fact. An edition that adds a section not named in
#: added_sections, or changes a rule line, is refused whatever its review says; a named addition needs a reviewed reason in rule_change_review.
SCOPE_PREREG_EDITIONS = {
    "10": {"sha16": "16cf8c6e0f43c061", "copy": "V1_SCOPE_VERDICT_PREREG_ko.v10_16cf8c6e.md", "rule_change_review": None, "added_sections": ()},
    "11": {"sha16": "620cd4183d505680", "copy": "V1_SCOPE_VERDICT_PREREG_ko.v11_620cd418.md",
           "rule_change_review": "사용자 결정 DECISIONS 2026-11-16 12:54:36 (8g를 주축 두께로 판정, 기울기는 기록만); 11판 동결 DECISIONS "
                                 "2026-11-16 13:03:32; 3i는 적용상의 결함 고침",
           "added_sections": ("3h", "3i")},
}
#: The pin the attempt-1 verdict was computed under (10), under its old name. The 9판 (2d3f21841dd475c2) and the 8판 (d511ddedd0efd331) are
#: kept as records (V1_SCOPE_VERDICT_PREREG_ko.v9_2d3f2184.md and ...v8_d511dded.md).
SCOPE_PREREG_SHA256_16 = SCOPE_PREREG_EDITIONS["10"]["sha16"]
#: The pass band of the ratio r_med = F_med / ref_med, both ends included (hand-set: prereg §3 "(손)").
PASS_LOW = 0.5
PASS_HIGH = 2.0
#: The old P3 band, recorded only (prereg §4).
P3_BAND_N = (0.028, 0.235)
#: The 22 mm reference files, by commanded speed, with their whole sha256: under their record name only. Since 4.2판 the force verdict does not
#: read them. The verdict's reference is a run on the V1 cut plane (4.3판 §2b): the caller passes it, loaded with its pinned sha256.
REFERENCE_PINS_T22_RECORD = {
    0.075: {"file": "tofu/knife_ratio_research2/runs_b8e7413/t2_ref_1.json",
            "sha256": "72a466305b6024378930f1db2fa6b81d395aaddc92b48b317108c35ba5484631"},
    0.03: {"file": "tofu/knife_ratio_research2/runs_b8e7413/t2_ref_v030.json",
           "sha256": "78d71b7d22f01b8c558bb90e38dea6dabc8c1a3ab7121825e53d4da82ddbd9d2"},
}
#: The verdicts, and the reasons they carry.
PASS, FAIL, INCONCLUSIVE = "PASS", "FAIL", "INCONCLUSIVE"
R_WRONG_KNIFE, R_WRONG_CONFIG = "wrong knife", "wrong solver config"
R_NOT_MEASURED, R_NO_REFERENCE, R_RATIO = "not_measured", "no_reference", "ratio_out_of_range"
R_REFERENCE_PLANE_PENDING = "reference_plane_pending"


class ReferenceError(ValueError):
    """A reference file does not match its pin, or its own numbers disagree: the verdict is not run (an error, not INCONCLUSIVE)."""


def speed_key(speed_m_s):
    """The key of a commanded speed in the references: rounded to 1e-6 m/s, so 0.075 and 0.0750000001 are one speed."""
    return round(float(speed_m_s), 6)


def _magnitudes(force_N):
    f = np.asarray(force_N, dtype=float)
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError(f"the knife force is (N, 3) per physics step, got shape {f.shape}")
    return np.linalg.norm(f, axis=1)


def _window(mags, first, last):
    if not (1 <= first <= last <= mags.size):
        raise ValueError(f"the window {first}..{last} is not inside the {mags.size} physics steps 1..{mags.size}")
    return mags[first - 1:last]  # physics steps first..last, counted from 1, both ends included


def window_median_force(force_N, first, last):
    """The median of |F| over the window (prereg §1 F_med), or None when a step of the window is not measured (NaN)."""
    part = _window(_magnitudes(force_N), first, last)
    if np.isnan(part).any():
        return None
    return float(np.median(part))


def window_max_force(force_N, first, last):
    """The largest |F| over the window (F_max, recorded only), or None when a step of the window is not measured."""
    return R.window_max_force(force_N, first, last)


def reference_from_result(result, speed_m_s):
    """The reference values (ref_med, ref_max, window) of one reference result (the file's fields, as a dict).

    The file's own numbers are checked against the window: the speed, the window's maximum step (1-based) and its maximum. A reading one
    step off (counted from 0, or the window to last + 1) gives a different median and fails here, because the maximum step would not be
    the file's.

    Raises:
        ReferenceError: when the speed differs, or the window's maximum is not at the file's step, or not the file's value.
    """
    if speed_key(result["speed_m_s"]) != speed_key(speed_m_s):
        raise ReferenceError(f"the reference is for {result['speed_m_s']} m/s, not {speed_m_s} m/s")
    first, last = (int(v) for v in result["window_steps"])
    force = result["force_N"]
    mags = _magnitudes(force)
    part = _window(mags, first, last)
    if np.isnan(part).any():
        raise ReferenceError("the reference window has a step that is not measured")
    step = first + int(np.argmax(part))  # 1-based
    if step != int(result["window_max_step"]):
        raise ReferenceError(f"the window's maximum is at step {step}; the file says {result['window_max_step']} (1-based)")
    ref_max = float(part.max())
    if abs(ref_max - float(result["window_max_N"])) > 1e-9:
        raise ReferenceError(f"the window's maximum {ref_max!r} is not the file's {result['window_max_N']!r}")
    plane = result.get("plane_y_arg_m")  # the --plane-y value the run was made with (4.3판 §2b); None when the file does not carry it
    return {"ref_med": float(np.median(part)), "ref_max": ref_max, "window_steps": [first, last], "speed_m_s": speed_key(speed_m_s),
            "plane_y_arg_m": None if plane is None else float(plane)}


def load_reference(path, speed_m_s, pinned_sha256):
    """The reference values from its result file, after the file's whole sha256 is checked against the pin (a different hash is an
    error: the reference was not the file the verdict was pinned to)."""
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != pinned_sha256:
        raise ReferenceError(f"{path}: sha256 {digest} is not the pinned {pinned_sha256}")
    return reference_from_result(json.loads(raw), speed_m_s)


def solver_mismatches(solver, expected):
    """The solver block's keys that differ from the expected constants (knife, config, coupling and plate; the knife carries its
    knife_in_link and usd_sha256). An empty list when every one is the same."""
    return [key for key in ("knife", "config", "coupling", "plate") if solver.get(key) != expected[key]]


def _verdict(verdict, reason, **details):
    return dict(verdict=verdict, reason=reason, **details)


def force_part(episode, arrays, references, expected):
    """The force part of one episode's verdict (prereg §3).

    The knife and the solver's settings are checked first, and a mismatch is FAIL whatever the force is (the force is then not read). The episode's
    cut plane must be measured (not_measured otherwise). Then the median: none measured is INCONCLUSIVE (not_measured); a speed without a reference
    is INCONCLUSIVE (no_reference); a reference run on another cut plane or another speed is INCONCLUSIVE (reference_plane_pending), since the
    plane and the speed must be the episode's exactly (4.3판 §2b, no tolerance). Otherwise PASS when PASS_LOW <= F_med / ref_med <= PASS_HIGH
    (both ends included), FAIL outside it.

    Args:
        episode (dict): the episode record's episode.json (its ``r3b``, ``v_cut_m_s`` and ``solver``).
        arrays (dict): the record's arrays (``knife_force_meas_N``).
        references (dict): speed_key -> the reference values (reference_from_result or load_reference).
        expected (dict): the expected knife, config, coupling and plate (expected_constants).
    """
    solver = episode.get("solver", {})
    if solver.get("knife") != expected["knife"]:
        return _verdict(FAIL, R_WRONG_KNIFE)
    bad = solver_mismatches(solver, expected)
    if bad:
        return _verdict(FAIL, R_WRONG_CONFIG, differing=[k for k in bad if k != "knife"])
    window = episode.get("r3b")
    if not isinstance(window, dict) or "first_step" not in window or "last_step" not in window:
        return _verdict(INCONCLUSIVE, R_NOT_MEASURED, why="no R3b window")
    first, last = int(window["first_step"]), int(window["last_step"])
    plane = episode.get("cut_plane_solver_y_m")
    if not _finite(plane):
        return _verdict(INCONCLUSIVE, R_NOT_MEASURED, why="cut plane not measured")
    med = window_median_force(arrays["knife_force_meas_N"], first, last)
    if med is None:
        return _verdict(INCONCLUSIVE, R_NOT_MEASURED, window=[first, last])
    speed = speed_key(episode["v_cut_m_s"])
    ref = references.get(speed)
    if ref is None:
        return _verdict(INCONCLUSIVE, R_NO_REFERENCE, speed_m_s=speed)
    if ref.get("plane_y_arg_m") is None or ref["plane_y_arg_m"] != float(plane) or ref["speed_m_s"] != speed:
        return _verdict(INCONCLUSIVE, R_REFERENCE_PLANE_PENDING, cut_plane_solver_y_m=float(plane),
                        reference_plane_y_m=ref.get("plane_y_arg_m"), reference_speed_m_s=ref["speed_m_s"])
    ratio = med / ref["ref_med"]
    if PASS_LOW <= ratio <= PASS_HIGH:
        return _verdict(PASS, None, ratio=ratio, F_med_N=med, ref_med_N=ref["ref_med"])
    return _verdict(FAIL, R_RATIO, ratio=ratio, F_med_N=med, ref_med_N=ref["ref_med"])


# -- the scope verdict (V1_SCOPE_VERDICT_PREREG_ko.md, 3판; sha256 16 chars 7a88aeb58b7eb888, §2–§4 and 8a–8h) ---------------------

#: The thresholds the V1 items read, pinned to the prereg's numbers (not read from tofu_thresholds_t2: a later edit there does not move the
#: V1 line). Passed to evaluate_outcome_t2; the judge's other thresholds are not used by these items.
#: The judge's numbers the V1 items read: tofu_thresholds_t2.THRESHOLDS_T2 as it stood at 3판, copied here so a later edit there does not move
#: the V1 line (the test pins each value). Passed whole to evaluate_outcome_t2, which evaluates every kind with it.
V1_THRESHOLDS = {
    "knife_not_down_mm": 2.0, "board_dig_mm": -1.0, "board_moved_mm": 2.0, "knife_mount_drift_mm": 0.5, "knife_mount_drift_deg": 0.5,
    "press_slip_centroid_mm": 1.0, "press_slip_turn_deg": 1.0, "piece_fraction_min": 0.20, "thickness_tol_mm": 2.0,
    "ligament_max_mm": 0.0, "n_cuts_required": 1, "connected_pieces_required": 2, "visual_shell_mm": 0.0, "visual_particle_mm": 0.0,
    "bolster_clearance_mm": 0.0, "torque_at_cap_run_steps": 12, "camera_bad_frames_max": 0,
}
#: The rules with no judge kind: 6a the MPM step time's mean over the advanced steps (ms, 72.0 passes; 5판), 6c the board plane minus PhysX top (mm, below 1.0 passes),
#: 5e the shell's minimum (mm, above 0.0 passes; T1's rule, the particle probe is not in V1).
MPM_STEP_MS_MAX = 72.0
SHELL_MIN_MM = 0.0
#: The items of the scope (prereg §2), in order: the first decisive one gives the verdict's reason.
ITEM_ORDER = ("1", "2", "3", "4a", "4b", "4c", "4d", "4e", "5a", "5b", "5c", "5d", "5e", "6a", "6b", "6c", "7a", "7b",
              "8a", "8b", "8c", "8d", "8e", "8f", "8g", "8h")
#: The judge kinds the items read (the others are out of scope: recorded, and listed on the report when FAIL or UNCHECKED). The eight
#: last are the coordinator's additions (3판, 8a–8h).
V1_KINDS = ("sim_blown", "cut_incomplete", "extra_cut", "wrong_piece_count", "piece_fraction_low", "arm_collision", "knife_not_down",
            "bolster_risk", "camera_invalid", "knife_mount_drift", "torque_saturation", "joint_limit", "ik_residual", "time_out",
            "board_moved", "thickness_out_of_range", "board_dig")
#: The kinds of the judge that are out of scope: the five press kinds, which are recorded and never decide (visual_penetration is read for its
#: shell only, in 5e).
OUT_OF_SCOPE_KINDS = tuple(k for k in judge.KINDS_T2 if k not in V1_KINDS and k != "visual_penetration")


def _kind_state(result, kind):
    """(state, reason) of one kind in an evaluate_outcome_t2 result: FAIL, OK, NOT_REACHED or UNCHECKED, with the judge's reason."""
    if kind in result["failures"]:
        return "FAIL", result["failure_where"].get(kind) or kind
    if kind in result["judged"]:
        return "OK", None
    if kind in result["not_reached"]:
        return "NOT_REACHED", result["not_reached"][kind]
    return "UNCHECKED", result["unchecked"].get(kind, "not judged")


def _item(item, key, value, threshold, status, reason=None):
    return {"item": item, "key": key, "value": value, "threshold": threshold, "status": status, "reason": reason}


def _from_kind(item, key, kind, result, value, threshold):
    """An item read from a judge kind: OK is PASS, FAIL is FAIL, and anything else (UNCHECKED, NOT_REACHED) is INCONCLUSIVE."""
    state, why = _kind_state(result, kind)
    if state == "OK":
        return _item(item, key, value, threshold, PASS)
    if state == "FAIL":
        return _item(item, key, value, threshold, FAIL, why)
    return _item(item, key, value, threshold, INCONCLUSIVE, f"{kind} {state.lower()}: {why}")


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _setting_item(episode, expected):
    solver = episode.get("solver", {})
    if solver.get("knife") != expected["knife"]:
        return _item("1", "solver.knife", "differs", "expected knife", FAIL, R_WRONG_KNIFE)
    bad = solver_mismatches(solver, expected)
    if bad:
        return _item("1", "solver " + ", ".join(bad), "differs", "expected constants", FAIL, R_WRONG_CONFIG)
    return _item("1", "solver.knife, config, coupling, plate", "match", "expected constants", PASS)


def _force_item(episode, arrays, references, expected, setting):
    if setting["status"] == FAIL:  # the force is not read when the settings fail; the item says so
        return _item("3", "knife_force_meas_N window median ratio", None, [PASS_LOW, PASS_HIGH], FAIL,
                     f"not read: {setting['reason']}")
    force = force_part(episode, arrays, references, expected)
    status = {PASS: PASS, FAIL: FAIL}.get(force["verdict"], INCONCLUSIVE)
    return _item("3", "knife_force_meas_N window median ratio", force.get("ratio"), [PASS_LOW, PASS_HIGH], status, force.get("reason"))


def _shell_item(rec):
    vp = rec.get("visual_penetration") if isinstance(rec.get("visual_penetration"), dict) else {}
    shell, unmeasured = vp.get("shell_min_mm"), vp.get("shell_unmeasured_steps")
    if not _finite(shell):
        return _item("5e", "visual_penetration.shell_min_mm", None, f"> {SHELL_MIN_MM}", INCONCLUSIVE, "no shell value")
    if not isinstance(unmeasured, int) or unmeasured > 0:
        return _item("5e", "visual_penetration.shell_min_mm", shell, f"> {SHELL_MIN_MM}", INCONCLUSIVE,
                     f"shell unmeasured steps: {unmeasured}")
    if shell <= SHELL_MIN_MM:
        return _item("5e", "visual_penetration.shell_min_mm", shell, f"> {SHELL_MIN_MM}", FAIL, "shell at or below zero")
    return _item("5e", "visual_penetration.shell_min_mm", shell, f"> {SHELL_MIN_MM}", PASS)


def _is_count(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _background_item(rec):
    """Item 5d (6판 3d절): the knife against the background, read with the background's collider, by this table top to bottom: no
    background_collider record is background_not_read (INCONCLUSIVE); a collidable background (collision_prims > 0) fails the run; a background
    that is not visual_only fails the scene; no knife-contact count is not_measured (INCONCLUSIVE); a count above zero fails; otherwise it
    passes. The background's presence in the scene is a guard before the run, not this item."""
    key = "background_collider + knife_background_contact.count"
    bc = rec.get("background_collider") if isinstance(rec.get("background_collider"), dict) else None
    prims = bc.get("collision_prims") if bc is not None else None
    if bc is None or not _is_count(prims):
        return _item("5d", key, None, "collision_prims 0", INCONCLUSIVE, "background_not_read")
    if prims > 0:
        return _item("5d", key, prims, "collision_prims 0", FAIL, "background_collidable")
    visual = bc.get("visual_only")
    if visual is not True:
        return _item("5d", key, visual, "visual_only true", FAIL, "background_not_visual_only")
    background = rec.get("knife_background_contact") if isinstance(rec.get("knife_background_contact"), dict) else {}
    count = background.get("count")
    if not _is_count(count):
        return _item("5d", key, None, "count 0", INCONCLUSIVE, "not_measured")
    if count > 0:
        return _item("5d", key, count, "count 0", FAIL, "knife_background_contact")
    return _item("5d", key, count, "count 0", PASS)


def _board_item(rec):
    """Item 6c (7판 3e절): the PhysX board's collider, over the knife's path F, does not rise above the MPM plane. The record's largest height of
    the collider above the plane (mm; positive is above) fails above 0.0 and passes at 0.0 or below; no value is board_collider_not_read. The
    AABB highest point is recorded and never read here."""
    board = rec.get("board") if isinstance(rec.get("board"), dict) else {}
    value = board.get("collider_above_plane_under_path_max_mm")
    key = "board.collider_above_plane_under_path_max_mm"
    if not _finite(value):
        return _item("6c", key, None, "<= 0.0 mm", INCONCLUSIVE, "board_collider_not_read")
    if value > 0.0:
        return _item("6c", key, value, "<= 0.0 mm", FAIL, "board_above_plane_under_path")
    return _item("6c", key, value, "<= 0.0 mm", PASS)


def _rule_items(rec):
    """The items with no judge kind (4e, 5c, 5d, 6a, 6c), each from its record key. 5c is the PhysX contact flag (6판 3d절): the geometric
    distance of the arms to the kitchen is recorded and never read here."""
    wall = rec.get("wall_region_hits")
    arm_scene = rec.get("arm_scene_contact")
    step_ms = (rec.get("mpm_step_ms") or {}).get("mean") if isinstance(rec.get("mpm_step_ms"), dict) else None
    items = []
    if isinstance(wall, int) and not isinstance(wall, bool):
        items.append(_item("4e", "wall_region_hits", wall, 0, PASS if wall == 0 else FAIL, None if wall == 0 else "wall region hit"))
    else:
        items.append(_item("4e", "wall_region_hits", None, 0, INCONCLUSIVE, "no value"))
    if isinstance(arm_scene, bool):
        items.append(_item("5c", "arm_scene_contact", arm_scene, False, FAIL if arm_scene else PASS,
                           "arm touches a collider that is neither arm nor knife (PhysX)" if arm_scene else None))
    else:
        items.append(_item("5c", "arm_scene_contact", None, False, INCONCLUSIVE, "no value"))
    items.append(_background_item(rec))
    if _finite(step_ms):
        items.append(_item("6a", "mpm_step_ms.mean", step_ms, f"<= {MPM_STEP_MS_MAX}", PASS if step_ms <= MPM_STEP_MS_MAX else FAIL,
                           None if step_ms <= MPM_STEP_MS_MAX else "step time above the limit"))
    else:
        items.append(_item("6a", "mpm_step_ms.mean", None, f"<= {MPM_STEP_MS_MAX}", INCONCLUSIVE, "no value"))
    items.append(_board_item(rec))
    return items


# 4a and 4b read the record's values directly and not the judge kind's state, on purpose: a press-stopped episode never cut, so its no-cut is
# a FAIL here (n_cuts 0) and not NOT_REACHED; and a blown solve's values are read too, which item 2 (sim_blown) already decides.
def _cut_items(rec):
    """4a (the ligament, as cut_incomplete reads it: tofu_outcome_t2._r_cut_incomplete) and 4b (n_cuts exactly one, as cut_incomplete's no-cut
    branch and extra_cut read it)."""
    lig, n = rec.get("ligament_mm"), rec.get("n_cuts")
    items = []
    if _finite(lig):
        items.append(_item("4a", "ligament_mm (cut_incomplete)", lig, f"<= {V1_THRESHOLDS['ligament_max_mm']}",
                           PASS if lig <= V1_THRESHOLDS["ligament_max_mm"] else FAIL,
                           None if lig <= V1_THRESHOLDS["ligament_max_mm"] else "ligament"))
    else:
        items.append(_item("4a", "ligament_mm (cut_incomplete)", None, f"<= {V1_THRESHOLDS['ligament_max_mm']}", INCONCLUSIVE, "no value"))
    if isinstance(n, int) and not isinstance(n, bool):
        ok = n == V1_THRESHOLDS["n_cuts_required"]
        items.append(_item("4b", "n_cuts (cut_incomplete, extra_cut)", n, f"== {V1_THRESHOLDS['n_cuts_required']}", PASS if ok else FAIL,
                           None if ok else ("no_cut" if n < V1_THRESHOLDS["n_cuts_required"] else "extra_cut")))
    else:
        items.append(_item("4b", "n_cuts (cut_incomplete, extra_cut)", None, f"== {V1_THRESHOLDS['n_cuts_required']}", INCONCLUSIVE,
                           "no value"))
    return items


#: The note on the two stop kinds that cannot fire in V1 (the coordinator, 11-15): their judge reads the press controller's stop, and V1 has no
#: press controller, so their rows are OK by construction. The row says so, so OK is not read as a safety guarantee.
NO_CONTROLLER_NOTE = "V1에서 발동 불가(누름 제어기 없음)"


def _tick_place(step, tick_names):
    """The phase and tick of a 1-based physics step, from the record's tick names (the tick counted from 0, (step - 1) // 12); 틱 기록 없음
    when the record has no such step."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        return "틱 기록 없음"
    tick = (step - 1) // R.STEPS_PER_TICK
    names = tick_names if isinstance(tick_names, list) else []
    phase = names[tick] if tick < len(names) else None
    return f"{phase or '단계 기록 없음'}, tick {tick}"


def _km_place(phase, tick):
    """The phase and tick of a knife-mount-drift maximum, as the record holds them (the tick counted from 0)."""
    if not isinstance(phase, str):
        return "틱 기록 없음"
    if isinstance(tick, bool) or not isinstance(tick, int):
        return f"{phase}, 틱 기록 없음"
    return f"{phase}, tick {tick}"


def _kind_row(item, key, kind, result, value, threshold, fail_text=None, note=None):
    """The row of one judge kind: its state (PASS, FAIL, INCONCLUSIVE). A FAIL reason is ``fail_text`` when given (the place it fired), else
    the judge's own; a note is added beside the reason whatever the state."""
    row = _from_kind(item, key, kind, result, value, threshold)
    if row["status"] == FAIL and fail_text is not None:
        row["reason"] = fail_text
    if note is not None:
        row["reason"] = note if row["reason"] is None else f"{row['reason']}; {note}"
    return row


def _stop_row(item, kind, result, rec):
    """The row of a stop kind (8d ik_residual, 8e time_out): the stop's own state, with the stage it stopped at and the note of V1."""
    _state, why = _kind_state(result, kind)
    fail = f"{why}; 정지 단계 {rec.get('press_stage_reached')}; 틱 기록 없음"
    return _kind_row(item, f"stopped ({kind})", kind, result, rec.get("stopped"), f"not {kind}", fail_text=fail, note=NO_CONTROLLER_NOTE)


def _bolster_item(rec):
    """Item 7a (the request's 12, with its 2026-11-15 addendum): the least distance of the bolster and handle boxes to the particles over the
    whole episode. No clearance is not_measured. A least value below the limit fails, whatever the unmeasured steps, since a fact is a fact;
    otherwise an unmeasured step makes it inconclusive, and a count that is missing too. Zero or more passes. The R3b minimum is not read here."""
    bl = rec.get("bolster") if isinstance(rec.get("bolster"), dict) else {}
    clear, unmeasured = bl.get("clearance_mm"), bl.get("unmeasured_steps")
    limit = V1_THRESHOLDS["bolster_clearance_mm"]
    key, threshold = "bolster.clearance_mm (whole episode)", f">= {limit}"
    if not _finite(clear):
        return _item("7a", key, None, threshold, INCONCLUSIVE, R_NOT_MEASURED)
    if clear < limit:
        return _item("7a", key, clear, threshold, FAIL, "clearance")
    if isinstance(unmeasured, bool) or not isinstance(unmeasured, int):
        return _item("7a", key, clear, threshold, INCONCLUSIVE, "unmeasured steps not recorded")
    if unmeasured > 0:
        return _item("7a", key, clear, threshold, INCONCLUSIVE, f"bolster_unmeasured: {unmeasured} steps")
    return _item("7a", key, clear, threshold, PASS)


def _thickness_read(rec):
    """The value item 8g judges (11판 3h): the small piece's thickness along its own thinnest axis, in mm, as (value, None); or (None, reason)
    when it is not read. The reasons are pca_thickness_not_measured (no principal-axis value), block_height_not_measured (no block height) and
    thickness_axis_ambiguous (the slice is as thick as the block or thicker, so the thinnest axis is the block's own height). Nothing is put in
    their place: the e_v thickness is not used."""
    pca = rec.get("small_piece_pca_thickness_mm")
    if not _finite(pca):
        return None, "pca_thickness_not_measured"
    height = rec.get("block_height_mm")
    if not _finite(height):
        return None, "block_height_not_measured"
    if _finite(rec.get("slice_thickness_mm")) and float(rec["slice_thickness_mm"]) >= float(height):
        return None, "thickness_axis_ambiguous"
    return float(pca), None


def _facts_with_thickness(facts, thickness):
    """The judge's small-piece fact is the principal-axis value, or absent when it is not read: the judge's thickness rule then gives unchecked
    and item 8g gives the reason. The record's e_v thickness never reaches the judge (11판 3h; tofu_outcome_t2 is not changed)."""
    value, _why = thickness
    if value is None:
        facts.pop("small_piece_thickness_mm", None)
    else:
        facts["small_piece_thickness_mm"] = value
    return facts


def _shown(x):
    return "없음" if x is None else f"{float(x):.3f}"


def _thickness_item(rec, result, thickness):
    """Item 8g (11판 3h): the principal-axis thickness against the plan's t, within the 2.0 mm tolerance; the judge's thickness kind decides it,
    fed the same value. The key carries the two recorded numbers beside it (record only): the e_v extent and the angle of the thinnest axis to
    e_v. With no cut there is no small piece, and the judge's own OK stands."""
    value, not_read = thickness
    t = rec.get("slice_thickness_mm")
    err = abs(value - float(t)) if value is not None and _finite(t) else None
    key = ("small_piece_pca_thickness_mm vs slice_thickness_mm (기록 전용: e_v 폭 "
           f"{_shown(rec.get('small_piece_thickness_mm'))} mm, 주축과 e_v 사이 {_shown(rec.get('small_piece_pca_axis_vs_ev_deg'))}°)")
    threshold = f"|error| <= {V1_THRESHOLDS['thickness_tol_mm']} mm"
    state, why = _kind_state(result, "thickness_out_of_range")
    if state == "OK":
        return _item("8g", key, err, threshold, PASS)
    if state == "FAIL":
        return _item("8g", key, err, threshold, FAIL, f"error {err} mm (주축 두께 {value} mm, t {t} mm); 틱 없음, 자른 뒤 측정")
    reason = not_read if (state == "UNCHECKED" and not_read) else f"thickness_out_of_range {state.lower()}: {why}"
    return _item("8g", key, err, threshold, INCONCLUSIVE, reason)


def _kind_items(rec, result, thickness):
    """The items 8a–8h (3판): the judge kinds the coordinator added to the scope, each row with the place a fired one reports. The place is the
    record's own: the knife's mount maxima and the joint limit's first step carry their phase and tick; a kind with no tick says 틱 기록 없음."""
    tick_names = rec.get("tick_names")
    km = rec.get("knife_mount_drift") if isinstance(rec.get("knife_mount_drift"), dict) else {}
    tq = rec.get("torque_at_cap") if isinstance(rec.get("torque_at_cap"), dict) else {}
    jl = rec.get("joint_limit") if isinstance(rec.get("joint_limit"), dict) else {}
    bd = rec.get("board") if isinstance(rec.get("board"), dict) else {}
    blade = rec.get("blade_edge_min_mm")
    mm, deg = km.get("max_mm"), km.get("max_deg")
    km_fired = []
    if _finite(mm) and mm > V1_THRESHOLDS["knife_mount_drift_mm"]:
        km_fired.append(f"mm {mm} at {_km_place(km.get('phase'), km.get('tick'))}")
    if _finite(deg) and deg > V1_THRESHOLDS["knife_mount_drift_deg"]:
        km_fired.append(f"deg {deg} at {_km_place(km.get('deg_phase'), km.get('deg_tick'))}")
    sides = ("left", "right")
    failed = {side: (jl.get(side) or {}).get("failed") for side in sides}
    jl_fail = "; ".join(f"{side} {_tick_place((jl.get(side) or {}).get('longest_run_first_step'), tick_names)}"
                        for side in sides if failed[side] is True)
    return [
        _kind_row("8a", "knife_mount_drift (max_mm, max_deg)", "knife_mount_drift", result, [mm, deg],
                  f"<= {V1_THRESHOLDS['knife_mount_drift_mm']} mm and <= {V1_THRESHOLDS['knife_mount_drift_deg']} deg",
                  fail_text="; ".join(km_fired) or None),
        _kind_row("8b", "torque_at_cap.max_run_steps", "torque_saturation", result, tq.get("max_run_steps"),
                  f"<= {V1_THRESHOLDS['torque_at_cap_run_steps']} steps",
                  fail_text=f"{tq.get('arm')}{tq.get('joint')} {tq.get('start_stage')}->{tq.get('end_stage')}, "
                            f"first step {tq.get('first_step')}"),
        _kind_row("8c", "joint_limit (left, right failed)", "joint_limit", result, failed,
                  "not failed (a run longer than the run limit)", fail_text=jl_fail or None),
        _stop_row("8d", "ik_residual", result, rec),
        _stop_row("8e", "time_out", result, rec),
        _kind_row("8f", "board.max_move_mm", "board_moved", result, bd.get("max_move_mm"),
                  f"<= {V1_THRESHOLDS['board_moved_mm']} mm",
                  fail_text=f"max move {bd.get('max_move_mm')} mm at {_tick_place(bd.get('max_move_step'), tick_names)}"),
        _thickness_item(rec, result, thickness),
        _kind_row("8h", "blade_edge_min_mm", "board_dig", result, blade, f">= {V1_THRESHOLDS['board_dig_mm']} mm",
                  fail_text=f"blade lowest {blade} mm; 틱 없음, 전체 실행의 최솟값"),
    ]


def _out_of_scope(result, rec):
    """The out-of-scope rows that are FAIL or UNCHECKED (the prereg §3): recorded, never decisive. The particle probe row is included."""
    rows = []
    for kind in OUT_OF_SCOPE_KINDS:
        state, why = _kind_state(result, kind)
        if state in ("FAIL", "UNCHECKED"):
            rows.append({"kind": kind, "state": state, "reason": why})
    vp = rec.get("visual_penetration") if isinstance(rec.get("visual_penetration"), dict) else {}
    particle = vp.get("particle_min_mm")
    if not _finite(particle):
        rows.append({"kind": "visual_penetration (particle)", "state": "UNCHECKED", "reason": "no particle probe in V1"})
    elif particle <= 0.0:
        rows.append({"kind": "visual_penetration (particle)", "state": "FAIL", "reason": "particle at or below zero", "value": particle})
    return rows


def _decide(items):
    """(verdict, reason, item) of a list of item rows: FAIL if one fails, else INCONCLUSIVE if one is; the first in item order."""
    for status in (FAIL, INCONCLUSIVE):
        for row in items:
            if row["status"] == status:
                return status, row["reason"] or row["key"], row["item"]
    return PASS, None, None


def episode_verdict(episode, arrays, references, expected, expected_steps):
    """One episode's V1 verdict over the scope's items 1–7 (V1_SCOPE_VERDICT_PREREG §4): the episode's record is read here, and the judge's
    outcome is evaluated on it directly (evaluate_outcome_t2 with the pinned V1_THRESHOLDS).

    Args:
        episode (dict): the episode record's episode.json.
        arrays (dict): the record's arrays (the knife force).
        references (dict): speed_key -> reference values.
        expected (dict): expected_constants(...).
        expected_steps (int): the plan's physics steps, required (the record does not give it).

    Returns:
        dict: ``verdict``, ``reason`` and ``item`` (the first decisive item's reason and number), ``items`` (one row per item of the scope:
        item, key, value, threshold, status PASS / FAIL / INCONCLUSIVE, reason) and ``out_of_scope`` (the out-of-scope rows that are FAIL or
        UNCHECKED, which never decide).
    """
    thickness = _thickness_read(episode)
    result = judge.evaluate_outcome_t2(_facts_with_thickness(R.facts_from_record(episode), thickness), V1_THRESHOLDS)
    setting = _setting_item(episode, expected)
    rec = episode
    gap = v1_gap_verdict(episode.get("two_arm_gap"), expected_steps)
    sim_blown = rec.get("sim_blown")
    rows = {
        "1": setting,
        "2": _from_kind("2", "sim_blown", "sim_blown", result, sim_blown, "False"),
        "3": _force_item(episode, arrays, references, expected, setting),
        "5a": _item("5a", "two_arm_gap.min_mm", gap.get("min_mm"), f">= {GAP_LIMIT_MM}", gap["verdict"], gap["reason"]),
        "5b": _from_kind("5b", "arm_collision", "arm_collision", result, rec.get("arm_collision"), "False"),
        "5e": _shell_item(rec),
        "6b": _from_kind("6b", "knife_not_down.min_mm", "knife_not_down", result,
                         (rec.get("knife_not_down") or {}).get("min_mm") if isinstance(rec.get("knife_not_down"), dict) else None,
                         f"<= {V1_THRESHOLDS['knife_not_down_mm']}"),
        "7a": _bolster_item(rec),
        "7b": _from_kind("7b", "camera_frames (bad frames)", "camera_invalid", result, None,
                         f"<= {V1_THRESHOLDS['camera_bad_frames_max']}"),
    }
    rows["4c"] = _from_kind("4c", "connected_pieces (wrong_piece_count)", "wrong_piece_count", result, rec.get("connected_pieces"),
                            f"== {V1_THRESHOLDS['connected_pieces_required']}")
    rows["4d"] = _from_kind("4d", "smallest_piece_frac (piece_fraction_low)", "piece_fraction_low", result, rec.get("smallest_piece_frac"),
                            f">= {V1_THRESHOLDS['piece_fraction_min']}")
    for row in _cut_items(rec) + _rule_items(rec) + _kind_items(rec, result, thickness):
        rows[row["item"]] = row
    items = [rows[item] for item in ITEM_ORDER]
    verdict, reason, item = _decide(items)
    return {"verdict": verdict, "reason": reason, "item": item, "items": items, "out_of_scope": _out_of_scope(result, rec)}


def _steps_of(expected_steps):
    """The expected steps of an episode: the one number given, or the mapping's value for the episode's speed (the plan's row count at that speed
    differs per speed, so the report takes each from the plan)."""
    if not isinstance(expected_steps, dict):
        return lambda ep: expected_steps
    table = {speed_key(speed): steps for speed, steps in expected_steps.items()}

    def steps(ep):
        key = speed_key(ep["v_cut_m_s"])
        if key not in table:
            raise ValueError(f"no expected steps for the cut speed {key} m/s")
        return table[key]

    return steps


def v1_verdict(episodes, references, expected, expected_steps):
    """The V1 verdict of a group of episodes (the pair): each episode's verdict over the scope's items, then FAIL if any episode fails, else
    INCONCLUSIVE if any is inconclusive, else PASS. The reason and the item are the first decisive episode's. The out-of-scope rows of every
    episode are listed with the episode's number; they do not decide.

    Args:
        episodes (list): (episode.json dict, arrays dict) pairs.
        references (dict): speed_key -> reference values.
        expected (dict): expected_constants(...).
        expected_steps (int or dict): the plan's physics steps, required: one number for every episode, or a mapping speed -> steps for
            episodes at different speeds (each takes its own speed's; a speed missing from the mapping is an error).

    Returns:
        dict: ``verdict``, ``reason``, ``item``, ``episodes`` (each episode's verdict) and ``out_of_scope``.
    """
    if not episodes:
        raise ValueError("a verdict needs at least one episode")
    steps_of = _steps_of(expected_steps)
    rows = [episode_verdict(ep, arr, references, expected, steps_of(ep)) for ep, arr in episodes]
    verdict, reason, item = _decide([{"status": r["verdict"], "reason": r["reason"], "key": "episode", "item": r["item"] or ""}
                                     for r in rows])
    out_of_scope = [dict(row, episode=index) for index, r in enumerate(rows) for row in r["out_of_scope"]]
    return {"verdict": verdict, "reason": reason, "item": item, "episodes": rows, "out_of_scope": out_of_scope}


def expected_constants(plate):
    """The expected knife, config, coupling and plate: the T2 knife's record, and the solver and coupling constants of t2_mpm_tofu.

    ``plate`` is the expected plate record (None when the solver has no plate). The modules are imported here, so the verdict itself
    does not import the simulator.
    """
    import dataclasses

    import t2_mpm_tofu as M

    return {"knife": K.as_record(), "config": dataclasses.asdict(M.SIM_CONFIG), "coupling": dict(M.COUPLING_PARAMS), "plate": plate}


# -- the recorded values (prereg §4; they do not decide the verdict) ----------------------------------------------


#: One physics step: 1/120 s (the tick is 12 steps, 0.1 s; t2_record.STEPS_PER_TICK).
PHYSICS_STEP_S = 1.0 / 120.0


def commanded_depth_mm(step, first, speed_m_s, h30_m=0.030):
    """The commanded depth above the board [mm] at the end of physics step ``step`` of the R3b descent.

    The descent starts at the start of the window's first step (``first``) from h30, and goes down at ``speed_m_s``:
    depth = h30 - v (step - first + 1) / 120. The reference file's own timing is the same: its descent starts at 46/120 s, the start of
    step 47, its first step (test_elrobot_t2_v1_judge.py).
    """
    return 1e3 * (h30_m - speed_m_s * (step - first + 1) * PHYSICS_STEP_S)


def tip_depth_peaks(force_N, first, last, speed_m_s, h30_m=0.030):
    """The commanded depth above the board [mm] of each local peak of |F| in the window that is at least half the window's maximum.

    A peak is a step at least as large as its neighbours within the window. Recorded only (prereg §4: where the grid crossings fall).
    """
    mags = _window(_magnitudes(force_N), first, last)
    if np.isnan(mags).any():
        return None
    top = float(mags.max())
    peaks = []
    for i in range(mags.size):
        left = mags[i - 1] if i > 0 else -math.inf
        right = mags[i + 1] if i + 1 < mags.size else -math.inf
        if mags[i] >= left and mags[i] >= right and mags[i] >= 0.5 * top:
            step = first + i
            peaks.append({"step": step, "F_N": float(mags[i]), "depth_mm": commanded_depth_mm(step, first, speed_m_s, h30_m)})
    return peaks


def _quat_to_matrix(q):
    """The rotation matrix of a quaternion in XYZW order (normalised first)."""
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _stats(values):
    if any(v is None for v in values):
        return None
    a = np.asarray(values, dtype=float)
    return {"min": float(a.min()), "median": float(np.median(a)), "max": float(a.max())}


def edge_tilt_record(knife_quat_xyzw, solver_from_world, first, last):
    """The knife's measured tilt in the solver's frame, over the window, for each physics step (recorded only; prereg §4).

    The knife's quaternion (XYZW, the kitchen frame) is turned into the solver's frame by the z rotation of ``solver_from_world`` (it must
    turn about z only). The blade's edge runs along the knife's x axis and its normal along y. ``edge_pitch_deg`` is the angle the edge
    makes with the solver's horizontal plane; ``plane_tilt_deg`` the angle the blade's plane makes with the vertical. Each is the
    minimum, the median and the maximum over the window's steps; a step not measured leaves its statistic None.
    """
    S = np.asarray(solver_from_world, dtype=float)
    Rz = S[:3, :3]
    if abs(Rz[2, 2] - 1.0) > 1e-9 or abs(Rz[2, 0]) > 1e-9 or abs(Rz[2, 1]) > 1e-9:
        raise ValueError("the solver frame must turn about z only to tilt the knife's edge in it")
    quats = np.asarray(knife_quat_xyzw, dtype=float)
    pitch, tilt = [], []
    for i in range(first - 1, last):
        if not np.isfinite(quats[i]).all():
            pitch.append(None)
            tilt.append(None)
            continue
        R = Rz @ _quat_to_matrix(quats[i])
        edge, normal = R[:, 0], R[:, 1]
        pitch.append(math.degrees(math.asin(min(1.0, abs(edge[2])))))
        tilt.append(math.degrees(math.asin(min(1.0, abs(normal[2])))))
    return {"edge_pitch_deg": _stats(pitch), "plane_tilt_deg": _stats(tilt)}


# -- the two-arm gap rule (V1_GAP_RULE_PREREG_ko.md, sha256 16 chars d81be1089f8f7ed7) -----------------------------

#: The limit of the two arms' exact gap, per physics step [mm] (hand-set, the prereg's "(손)"): a measured minimum below it fails; at it,
#: it passes (the rule is >= 10.0).
GAP_LIMIT_MM = 10.0
R_GAP_BELOW, R_STEPS_FAILED, R_STEPS_MISSING = "gap_below_10mm", "steps_failed", "steps_missing"


def v1_gap_verdict(two_arm_gap, expected_steps):
    """The two arms' gap verdict for one episode (the prereg's rule, top to bottom, the first line that holds).

    1. The record has no ``two_arm_gap``, or no measured minimum (``min_mm``): INCONCLUSIVE, not_measured.
    2. The measured minimum is below GAP_LIMIT_MM: FAIL, gap_below_10mm (even when some steps failed: a measured step below is a fact).
    3. Some steps failed to count: INCONCLUSIVE, steps_failed (a failed step could be below the limit).
    4. The steps counted plus the steps failed are not the plan's steps: INCONCLUSIVE, steps_missing (an episode that ended early).
    5. Otherwise PASS. The limit itself passes.

    The planned values are not read. ``expected_steps`` is the plan's steps (its tick rows times 12); the record does not give it, so it has
    no default. A record whose counts are missing is steps_missing (the steps cannot be checked).

    Args:
        two_arm_gap (dict or None): the record's ``two_arm_gap``.
        expected_steps (int): the plan's physics steps, required.

    Returns:
        dict: ``verdict`` and ``reason`` (as the force verdict), with the measured minimum where there is one.
    """
    if isinstance(expected_steps, bool) or not isinstance(expected_steps, int) or expected_steps < 0:
        raise ValueError(f"expected_steps is the plan's steps (ticks x 12), a non-negative int; got {expected_steps!r}")
    if not isinstance(two_arm_gap, dict) or two_arm_gap.get("min_mm") is None:
        return _verdict(INCONCLUSIVE, R_NOT_MEASURED)
    min_mm = float(two_arm_gap["min_mm"])
    if not math.isfinite(min_mm):
        return _verdict(INCONCLUSIVE, R_NOT_MEASURED)
    if min_mm < GAP_LIMIT_MM:
        return _verdict(FAIL, R_GAP_BELOW, min_mm=min_mm, step=two_arm_gap.get("step"))
    measured, failed = two_arm_gap.get("steps_measured"), two_arm_gap.get("steps_failed")
    if measured is None or failed is None:
        return _verdict(INCONCLUSIVE, R_STEPS_MISSING, min_mm=min_mm)
    if failed > 0:
        return _verdict(INCONCLUSIVE, R_STEPS_FAILED, min_mm=min_mm, steps_failed=failed)
    if measured + failed != expected_steps:
        return _verdict(INCONCLUSIVE, R_STEPS_MISSING, min_mm=min_mm, steps_measured=measured, expected_steps=expected_steps)
    return _verdict(PASS, None, min_mm=min_mm)
