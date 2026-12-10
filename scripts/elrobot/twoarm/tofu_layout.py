# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tofu layout of research 1 (layout_tofu.json), read and checked (coder 2, 2026-11-14).

Pure: no Isaac, no OmniGibson. The tofu runner calls load_layout(), which raises LayoutError when a key is missing or a check
fails, and records the file's sha256 in the episode's json. The key names are research 1's and nothing is renamed here. No value
of the file is written into this module or its tests: the cut position, the bands, the order rule and the sha256 are all read
from the file, because research 1 moves them.

check_layout(): the required keys; the tofu's yaw lies inside the validated yaw band; the blade's normal is parallel to the
tofu's long side within that band, at the nominal yaw and at both band edges (the long side is the asset's local x, turned by
spec_values_for_tofu_spec.asset_yaw_deg); the press point agrees with the placement and its offset; the two-arm clearances are at
least CLEARANCE_MIN_MM; every left approach under that threshold is a forbidden clause of order_rule, and every approach the rule
quotes as allowed is at least that threshold (check_left_approach_rule).

judge_order(): an ordered plan of arm moves is judged against clearance.left_approach. The left arm's approach from its zero pose
through the pre-press point to the press is the motion that meets the right arm, so each approach is looked up by its route
(direct, or through the 100 mm waypoint) and by the right arm's pose at that moment. A pose the table does not cover is
unverified. require_allowed_order() refuses a forbidden or unverified plan.
"""

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

REQUIRED_TOP = ("frame", "tofu", "knife", "left_press", "right_gripper_gear", "right_poses", "randomisation", "clearance",
                "spec_values_for_tofu_spec", "order_rule")
REQUIRED_TOFU = ("centre_world_m", "yaw_deg", "size_m", "top_z_m")
REQUIRED_SIZE = ("u_along_blade", "v_along_slices", "z")
REQUIRED_KNIFE = ("cut_lines_world", "tofu_centre_at_knife_x_m")
REQUIRED_LEFT = ("press_point_world_m", "q_left_press", "q_left_prepress_20mm", "q_left_high_100mm")
REQUIRED_BANDS = ("slice_t_mm", "press_d_mm", "press_lateral_mm", "du_mm", "dv_mm", "yaw_deg")
# Every validated band is a [lo, hi] interval (research 1's layout of 2026-11-14, the 'definition B' bands): the draws are uniform in them.
INTERVAL_BANDS = ("slice_t_mm", "press_d_mm", "press_lateral_mm", "du_mm", "dv_mm", "yaw_deg")
POSE_STEPS = ("h60", "h30", "h0", "h30_up", "h60_up")  # the layout's five right poses of each slice, in the order the episode uses them
REQUIRED_CLEARANCE = ("two_arm_min_pose_mm", "two_arm_min_path_mm", "left_approach")
REQUIRED_APPROACH = ("two_arm_min_mm", "at")
REQUIRED_SPEC_VALUES = ("placement_centre_xy_m", "asset_yaw_deg", "press_point_xy_offset_from_centre_m",
                        "overpress_m_for_force_N", "section_width_mm")
CLEARANCE_MIN_MM = 10.0  # research 1's clearance threshold (its corners_below_10mm count)
ALIGN_TOL_DEG = 0.05  # numerical slack on the blade-normal check
PLACEMENT_TOL_M = 0.0005  # the layout's centre, press point and placement agree within this
#: The left arm's named poses an approach may pass, in the order it visits them (research 1's left_press keys, without q_left_).
ORDER_LEFT_POINTS = ("high_100mm", "prepress_20mm", "press")


class LayoutError(ValueError):
    """The layout is missing a key, or a check on it fails: the runner refuses the episode."""


def file_sha256(path):
    """The sha256 of the file's bytes, as hex."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _need(d, keys, where):
    if not isinstance(d, dict):
        raise LayoutError(f"missing key: {where[:-1] or 'the layout'} is not an object")
    for k in keys:
        if k not in d:
            raise LayoutError(f"missing key: {where}{k}")


def blade_normal_xy(d):
    """The blade's normal in the board plane: perpendicular to the first cut line's direction on the board (the cut line
    runs along the edge)."""
    (x1, y1, _), (x2, y2, _) = d["knife"]["cut_lines_world"][0]["endpoints_on_board_m"]
    n = np.array([-(y2 - y1), x2 - x1], dtype=float)
    return n / np.linalg.norm(n)


def long_side_xy(d, yaw_deg):
    """The tofu's 96.3 mm side (the asset's local x) at a yaw, in the board plane."""
    th = math.radians(float(d["spec_values_for_tofu_spec"]["asset_yaw_deg"]) + float(yaw_deg))
    return np.array([math.cos(th), math.sin(th)], dtype=float)


def misalignment_deg(d, yaw_deg):
    """The angle between the blade's normal and the tofu's long side as lines, in degrees (0 when parallel)."""
    c = abs(float(blade_normal_xy(d) @ long_side_xy(d, yaw_deg)))
    return math.degrees(math.acos(min(1.0, c)))


def worst_misalignment_deg(d, yaw_band):
    """The largest misalignment over the validated yaw band: at its two edges and at the nominal yaw (0). The draws take the yaw itself from
    the band (tofu_random), so the band's edges are absolute yaws, not offsets from the layout's tofu yaw."""
    lo, hi = (float(v) for v in yaw_band)
    return max(misalignment_deg(d, s) for s in (lo, 0.0, hi))


def band_interval(bands, key):
    """The validated band [lo, hi] of one key, as two floats with lo < hi; LayoutError when the key is not such an interval."""
    v = bands.get(key) if isinstance(bands, dict) else None
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise LayoutError(f"validated band {key} is not a [lo, hi] interval: {v!r}")
    lo, hi = float(v[0]), float(v[1])
    if not hi > lo:
        raise LayoutError(f"validated band {key} is not an interval with lo < hi: {v!r}")
    return lo, hi


def _norm(text):
    """Lower case, single spaces, and no spaces around '->': the rule's wording and the table's labels differ only in these."""
    return " ".join(str(text).lower().split()).replace(" -> ", "->").replace("-> ", "->").replace(" ->", "->")


def order_clauses(text):
    """The clauses of the order rule: its text split at ';', each with single spaces."""
    return [" ".join(part.split()) for part in str(text).split(";") if part.strip()]


def _quoted(clause):
    """The single-quoted phrases of a clause, which the rule uses to name table entries: 'direct, right at zero pose'."""
    return re.findall(r"'([^']+)'", clause)


def _motion_word(label):
    """'zero->pre-press' from the table's label 'left zero->pre-press' (or 'left zero->high (tips 100 mm above)')."""
    s = _norm(label)
    if s.startswith("left "):
        s = s[len("left "):]
    return s.split(" (")[0].strip()


def _state_word(key):
    """'hover' from 'direct, right at hover (first pose)', and 'zero' from 'direct, right at zero pose'."""
    return _norm(key).split("right at ", 1)[-1].split()[0].strip("(),")


def check_left_approach_rule(d):
    """Raises LayoutError unless order_rule agrees with clearance.left_approach: every approach under CLEARANCE_MIN_MM has a
    forbidden clause that names its motion and the right arm's state, and every approach the rule quotes as allowed is at least
    CLEARANCE_MIN_MM."""
    table = d["clearance"]["left_approach"]
    if not isinstance(table, dict) or not table:
        raise LayoutError("clearance.left_approach is empty or not an object")
    clauses = order_clauses(d["order_rule"])
    forbidden = [_norm(c) for c in clauses if c.lower().startswith("forbidden")]
    for key, entry in table.items():
        mm = float(entry["two_arm_min_mm"])
        if mm >= CLEARANCE_MIN_MM:
            continue
        motion, state = _motion_word(entry["at"][0]), _state_word(key)
        if not any(motion in c and state in c for c in forbidden):
            raise LayoutError(f"left approach '{key}' is {mm} mm (under {CLEARANCE_MIN_MM} mm), but order_rule has no forbidden "
                              f"clause naming '{motion}' with the right arm at '{state}'")
    for clause in clauses:
        if not clause.lower().startswith("allowed"):
            continue
        for phrase in _quoted(clause):
            if phrase in table and float(table[phrase]["two_arm_min_mm"]) < CLEARANCE_MIN_MM:
                raise LayoutError(f"order_rule allows '{phrase}', but that approach is {table[phrase]['two_arm_min_mm']} mm "
                                  f"(under {CLEARANCE_MIN_MM} mm)")


def check_layout(d):
    """Raises LayoutError at the first missing key or failed check."""
    _need(d, REQUIRED_TOP, "")
    _need(d["tofu"], REQUIRED_TOFU, "tofu.")
    _need(d["tofu"]["size_m"], REQUIRED_SIZE, "tofu.size_m.")
    _need(d["knife"], REQUIRED_KNIFE, "knife.")
    if not d["knife"]["cut_lines_world"]:
        raise LayoutError("knife.cut_lines_world is empty")
    for i, line in enumerate(d["knife"]["cut_lines_world"]):
        _need(line, ("endpoints_on_board_m",), f"knife.cut_lines_world[{i}].")
    _need(d["left_press"], REQUIRED_LEFT, "left_press.")
    _need(d["randomisation"], ("validated_bands",), "randomisation.")
    _need(d["randomisation"]["validated_bands"], REQUIRED_BANDS, "randomisation.validated_bands.")
    _need(d["clearance"], REQUIRED_CLEARANCE, "clearance.")
    if not isinstance(d["clearance"]["left_approach"], dict):
        raise LayoutError("clearance.left_approach is not an object")
    for key, entry in d["clearance"]["left_approach"].items():
        _need(entry, REQUIRED_APPROACH, f"clearance.left_approach[{key}].")
    _need(d["spec_values_for_tofu_spec"], REQUIRED_SPEC_VALUES, "spec_values_for_tofu_spec.")
    if not d["right_poses"]:
        raise LayoutError("right_poses is empty")
    for i, pose in enumerate(d["right_poses"]):
        _need(pose, ("step", "q_right"), f"right_poses[{i}].")
        if len(pose["q_right"]) != 7:
            raise LayoutError(f"right_poses[{i}].q_right has {len(pose['q_right'])} values, not 7")
    for name in ("q_left_press", "q_left_prepress_20mm", "q_left_high_100mm"):
        if len(d["left_press"][name]) != 7:
            raise LayoutError(f"left_press.{name} has {len(d['left_press'][name])} values, not 7")
    for key in INTERVAL_BANDS:
        band_interval(d["randomisation"]["validated_bands"], key)  # every band is a [lo, hi] interval (LayoutError otherwise)
    yaw_lo, yaw_hi = band_interval(d["randomisation"]["validated_bands"], "yaw_deg")
    yaw = float(d["tofu"]["yaw_deg"])
    if not yaw_lo <= yaw <= yaw_hi:
        raise LayoutError(f"tofu yaw {yaw} deg is outside the validated yaw band [{yaw_lo}, {yaw_hi}] deg")
    band = max(abs(yaw_lo), abs(yaw_hi))
    mis = worst_misalignment_deg(d, (yaw_lo, yaw_hi))
    if mis > band + ALIGN_TOL_DEG:
        raise LayoutError(f"the blade normal and the tofu's long side differ by up to {mis:.2f} deg over the validated yaw "
                          f"band [{yaw_lo}, {yaw_hi}] deg (limit {band} deg): the knife does not cut along the long side")
    clear = min(float(d["clearance"]["two_arm_min_pose_mm"]), float(d["clearance"]["two_arm_min_path_mm"]))
    if clear < CLEARANCE_MIN_MM:
        raise LayoutError(f"two-arm clearance {clear} mm is below {CLEARANCE_MIN_MM} mm")
    check_left_approach_rule(d)
    spec = d["spec_values_for_tofu_spec"]
    centre = np.asarray(d["tofu"]["centre_world_m"], dtype=float)
    if np.linalg.norm(centre[:2] - np.asarray(spec["placement_centre_xy_m"], dtype=float)) > PLACEMENT_TOL_M:
        raise LayoutError("tofu centre and spec placement_centre_xy_m disagree")
    th = math.radians(yaw)
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    expect = centre[:2] + rot @ np.asarray(spec["press_point_xy_offset_from_centre_m"], dtype=float)
    press = np.asarray(d["left_press"]["press_point_world_m"], dtype=float)
    if np.linalg.norm(press[:2] - expect) > PLACEMENT_TOL_M:
        raise LayoutError("the press point is not the tofu centre plus the spec offset")


def load_layout(path):
    """Reads and checks the layout at path (the runner's spec gives it; there is no default, because research 1 moves the
    file). Returns (data, sha256 of the file's bytes)."""
    raw = Path(path).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    check_layout(data)
    return data, hashlib.sha256(raw).hexdigest()


def pin_record(expected_sha256, actual_sha256):
    """Whether the layout file is the one the batch pins (the coordinator's GO names the sha256; the batch command sets LAYOUT_SHA256).

    Args:
        expected_sha256: the pinned sha256, or None or blank when the batch pins nothing.
        actual_sha256: the layout file's sha256, as load_layout returns it.

    Returns:
        True when a pin is given and equals the file's sha256 (case and surrounding space ignored); False when no pin is given, and the json
        records layout_pinned false.

    Raises:
        LayoutError: when a pin is given and differs from the file: the batch does not start, and the message names both hashes.
    """
    if expected_sha256 is None or not str(expected_sha256).strip():
        return False
    want = str(expected_sha256).strip().lower()
    have = str(actual_sha256).strip().lower()
    if want != have:
        raise LayoutError(f"the layout file's sha256 is {have}, but the batch pins {want} (LAYOUT_SHA256): the batch does not start")
    return True


def check_band_inside_validated(requested, validated):
    """Raises LayoutError if a requested randomisation range leaves the validated band. requested and validated both have the keys of
    INTERVAL_BANDS, each a [lo, hi] interval."""
    for key in INTERVAL_BANDS:
        lo, hi = requested[key]
        vlo, vhi = validated[key]
        if lo < vlo or hi > vhi:
            raise LayoutError(f"requested {key} [{lo}, {hi}] is outside the validated band [{vlo}, {vhi}]")


def tofu_pose(d, yaw_deg=None):
    """The tofu's centre (m), its yaw (deg) and the asset's orientation at that yaw (xyzw; the asset is turned by asset_yaw_deg)."""
    yaw = float(d["tofu"]["yaw_deg"]) if yaw_deg is None else float(yaw_deg)
    th = math.radians(float(d["spec_values_for_tofu_spec"]["asset_yaw_deg"]) + yaw)
    return {"centre_m": list(d["tofu"]["centre_world_m"]), "yaw_deg": yaw,
            "asset_quat_xyzw": [0.0, 0.0, math.sin(th / 2.0), math.cos(th / 2.0)]}


def asset_size_m(d):
    """The asset's local extents (m): x is the 96.3 mm side (v_along_slices), y the 91.8 mm side (u_along_blade), z the thickness.
    tofu.asset in the layout says the 96.3 mm side is the local x."""
    s = d["tofu"]["size_m"]
    return (float(s["v_along_slices"]), float(s["u_along_blade"]), float(s["z"]))


def cut_point_knife_x_m(d):
    """The knife-frame x (m) of the tofu's centre on the blade: the cut point the blade-axis check measures from. It is the file's
    knife.tofu_centre_at_knife_x_m (research 1 gives the same point per right pose as tofu_centre_on_edge_world_m)."""
    return float(d["knife"]["tofu_centre_at_knife_x_m"])


def bolster_face_knife_x_m(d):
    """The knife-frame x (m) of the bolster's face, or None while the layout does not give it. Research 1 is asked for the key
    knife.bolster_face_knife_x_m; no value is assumed here."""
    v = d["knife"].get("bolster_face_knife_x_m")
    return None if v is None else float(v)


def right_pose_list(d):
    """The right arm's poses in order: (step, slice_thickness_mm, q_right as an array of 7)."""
    return [(p["step"], p.get("slice_thickness_mm"), np.asarray(p["q_right"], dtype=float)) for p in d["right_poses"]]


def right_poses_by_slice(d):
    """The right arm's poses grouped by slice thickness: {slice_mm (float): {step: q_right (7,)}}, the slices in ascending order. A pose with
    no thickness is left out. The thicknesses are the file's own: the episode interpolates between them, so they need not be whole millimetres."""
    out = {}
    for step, t, q in right_pose_list(d):
        if t is not None:
            out.setdefault(float(t), {})[step] = q
    return dict(sorted(out.items()))


def interpolation_slices(by_slice, band_mm):
    """The two slices the episode's slice thickness interpolates between: the smallest and the largest slice that has all five poses and
    lies in the band (the code lead's rule, 2026-11-14). Only these two are used; the slices between them are a record (family check).

    The band's ends must be those two slices, so that every draw lies between them and no draw needs a pose the file does not give.

    Args:
        by_slice: right_poses_by_slice(layout): {slice_mm: {step: q}}.
        band_mm: the layout's slice_t_mm interval [lo, hi].

    Returns:
        (t_lo, t_hi) as floats.

    Raises:
        LayoutError: when fewer than two complete slices lie in the band, or the band's ends are not those slices.
    """
    lo, hi = float(band_mm[0]), float(band_mm[1])
    complete = [t for t in sorted(by_slice) if all(s in by_slice[t] for s in POSE_STEPS)]
    inside = [t for t in complete if lo <= t <= hi]
    if len(inside) < 2:
        raise LayoutError(f"fewer than two slices with all five poses lie in slice_t_mm [{lo}, {hi}] (the complete slices: {complete})")
    t_lo, t_hi = inside[0], inside[-1]
    if abs(t_lo - lo) > 1e-9 or abs(t_hi - hi) > 1e-9:
        raise LayoutError(f"slice_t_mm [{lo}, {hi}] does not end at the complete slices {t_lo} and {t_hi}: a draw would reach beyond "
                          f"the poses the file gives")
    return t_lo, t_hi


def left_press_q(d):
    """The left arm's press pose and its pre-press pose (20 mm above), 7 joints each."""
    return (np.asarray(d["left_press"]["q_left_press"], dtype=float),
            np.asarray(d["left_press"]["q_left_prepress_20mm"], dtype=float))


def _valid_approach(points):
    """True if points is an approach from the zero pose to the press: named points, in ORDER_LEFT_POINTS order, ending at the press
    and passing the pre-press point (the 100 mm waypoint is optional)."""
    if not points or points[-1] != "press" or "prepress_20mm" not in points:
        return False
    if any(p not in ORDER_LEFT_POINTS for p in points):
        return False
    idx = [ORDER_LEFT_POINTS.index(p) for p in points]
    return all(a < b for a, b in zip(idx, idx[1:]))


def _right_label(pose):
    """The table's name for the right arm's pose: 'zero pose', or 'hover (first pose)' for right_poses[0]. None for any other pose,
    which the table does not cover."""
    if pose == "zero":
        return "zero pose"
    if isinstance(pose, int) and not isinstance(pose, bool) and pose == 0:
        return "hover (first pose)"
    return None


def _verdict(verdict, reason, checks):
    return {"verdict": verdict, "reason": reason, "checks": checks}


def judge_order(d, plan):
    """Judges an ordered plan of arm moves against clearance.left_approach.

    A plan is a list of steps, each either ("right", pose) with pose "zero" or an index into right_poses, or ("left", points) with
    points an ordered subset of ORDER_LEFT_POINTS that runs from the zero pose to the press. The right arm's pose is the one it holds
    when the left arm makes its approach (the first left move). Right moves after the press are covered by the layout's global
    clearances (clearance.two_arm_min_pose_mm and two_arm_min_path_mm, both checked to be at least CLEARANCE_MIN_MM).

    Args:
        d (dict): the layout, as load_layout returns it
        plan (list): the steps, in order

    Returns:
        dict: verdict ('allowed', 'forbidden' or 'unverified'), reason, and checks (one per approach: step, table key, mm)
    """
    n_right = len(d["right_poses"])
    table = d["clearance"]["left_approach"]
    right = "zero"
    pressed = False
    checks = []
    for i, step in enumerate(plan):
        kind = step[0]
        if kind == "right":
            pose = step[1]
            valid = pose == "zero" or (isinstance(pose, int) and not isinstance(pose, bool) and 0 <= pose < n_right)
            if not valid:
                return _verdict("unverified", f"step {i}: the right pose {pose!r} is neither 'zero' nor an index of right_poses",
                                checks)
            right = pose
        elif kind == "left":
            points = tuple(step[1])
            if pressed:
                return _verdict("unverified", f"step {i}: a second left move after the press; the layout checks the approach only",
                                checks)
            if not _valid_approach(points):
                return _verdict("unverified", f"step {i}: {list(points)} is not an approach from the zero pose through the "
                                "pre-press point to the press", checks)
            label = _right_label(right)
            if label is None:
                return _verdict("unverified", f"step {i}: the right arm is at pose {right} while the left approaches; the layout "
                                "checks the zero pose and the first hover pose only", checks)
            route = "via high" if "high_100mm" in points else "direct"
            key = f"{route}, right at {label}"
            if key not in table:
                return _verdict("unverified", f"step {i}: the table has no entry '{key}'", checks)
            mm = float(table[key]["two_arm_min_mm"])
            checks.append({"step": i, "key": key, "two_arm_min_mm": mm})
            if mm < CLEARANCE_MIN_MM:
                return _verdict("forbidden", f"step {i}: '{key}' is {mm:g} mm, under {CLEARANCE_MIN_MM:g} mm: the left approach "
                                "meets the right arm", checks)
            pressed = True
        else:
            return _verdict("unverified", f"step {i}: unknown step {kind!r}", checks)
    if not pressed:
        return _verdict("unverified", "the plan never presses: it has no left approach", checks)
    return _verdict("allowed", "every left approach is at least "
                    f"{CLEARANCE_MIN_MM:g} mm in the table for the right arm's pose at that moment", checks)


def require_allowed_order(d, plan):
    """The judge's verdict for plan, or LayoutError unless it is 'allowed'."""
    v = judge_order(d, plan)
    if v["verdict"] != "allowed":
        raise LayoutError(f"order refused ({v['verdict']}): {v['reason']}")
    return v
