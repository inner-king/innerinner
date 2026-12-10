# SPDX-License-Identifier: Apache-2.0
"""The T2 layout: the values the T2 runner takes from the kitchen layout, without reading the stale T1 keys.

The layout file (stage2_board80_y0102_20261115/…/layout.json, pinned by its sha256) keeps the T1 values under
t2_candidate.stale_t1_keys. The T2 runner must not read them. Here:
  * spec_values_for_tofu_spec is derived from the layout's own T2 keys (tofu.centre_world_m, left_press.press_point_world_m,
    tofu.section_width_for_the_rule_mm, the +90 deg of tofu.asset). overpress_m_for_force_N is the T1 force loop's value
    and the T2 build has a depth loop instead, so it is not carried over (left out on purpose).
  * two_arm_min_pose_mm and two_arm_min_path_mm both take the batch's own check: checks/two_arm_both.json (sha256 pinned),
    summary.top.merged_min_mm. The merged minimum is no larger than the pose or path minimum alone, so the >= 10 mm test on
    these keys is conservative.
  * The left-approach table (clearance.left_approach) is neither built nor read. The order is fixed by the layout's order_rule
    (the left arm presses first while the right arm is at its zero pose, then the right arm goes to its hover pose). The
    runner checks that order on its own plan (plan_order_check) and copies the press legs' two-arm minima, with the source
    sha256, into the record (two_arm_evidence). Those minima are evidence only; the >= 10 mm test is the two-arm one above.
    The numbers in order_rule's text (44.0, 0.2, 21.1 mm: the T1 table) are never read.
"""

import copy, os
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import tofu_layout as TL  # the T1 helpers this module reuses (band_interval, worst_misalignment_deg); T1 is not changed

LAYOUT = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout_kitchen/stage2_board80_y0102_20261115/y0102_D020_psi180_lat30_lean20_d22/layout.json'
))
LAYOUT_SHA256 = "f81b6610aecea2f3c205b97753ab510417412b73ef205578601bbe3fb1fba3c6"
TWO_ARM_BOTH = LAYOUT.parent / "checks" / "two_arm_both.json"
TWO_ARM_BOTH_SHA256 = "5ae504630b891eb770fccf6e3c81718e1b096bdc089c7a6ce105b267268162b1"
PLAN_BOTH = LAYOUT.parent / "checks" / "plans" / "plan_both.json"
PLAN_BOTH_SHA256 = "46193842320f2f8984b841b3ad50aed1892176d802e40e3e7a04a830e8393782"
ASSET_YAW_TEXT = "+90 deg about z"  # the layout's tofu.asset text names the turn of the 96.3 mm side
ORDER_ALLOWED = "the left arm presses first while the right arm is at its zero pose"  # the order_rule phrase read as a key
PRESS_LEGS = ("P1", "P2a", "P2s", "P2b", "P4")  # the left arm's legs to the press in the plan (zero -> pre-press -> press)
RIGHT_JOINTS = slice(8, 15)  # the plan rows: 0-6 the left arm, 7 the left gear, 8-14 the right arm, 15 the right gear
TWO_ARM_PRESS_LEGS = ("P1", "P2a", "P2s", "P2b", "P4")


class T2LayoutError(ValueError):
    """The layout or one of its sources is not the pinned file, or a value the T2 runner needs is missing."""


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_pinned_layout(path=LAYOUT, sha256=LAYOUT_SHA256):
    """The layout as a dict, after the sha256 pin. The dict still holds the stale keys: the caller must not read them."""
    got = _sha256(path)
    if got != sha256:
        raise T2LayoutError(f"the layout {path} has sha256 {got}, pinned {sha256}: the run does not start")
    with open(path, encoding="utf-8") as f:
        return json.load(f), got


def derive_spec(layout):
    """The spec values the T2 runner uses, from the layout's own T2 keys. Each value's source is named in the result."""
    tofu, press = layout["tofu"], layout["left_press"]
    centre = [float(v) for v in tofu["centre_world_m"][:2]]
    press_xy = [float(v) for v in press["press_point_world_m"][:2]]
    asset = str(tofu.get("asset", ""))
    if ASSET_YAW_TEXT not in asset:
        raise T2LayoutError("tofu.asset does not name the +90 deg turn: the spec's asset yaw is not derived")
    return {
        "placement_centre_xy_m": centre,
        "press_point_xy_offset_from_centre_m": [press_xy[0] - centre[0], press_xy[1] - centre[1]],
        "section_width_mm": float(tofu["section_width_for_the_rule_mm"]),
        "asset_yaw_deg": 90.0,
        "sources": {
            "placement_centre_xy_m": "tofu.centre_world_m[:2]",
            "press_point_xy_offset_from_centre_m": "left_press.press_point_world_m[:2] - tofu.centre_world_m[:2]",
            "section_width_mm": "tofu.section_width_for_the_rule_mm",
            "asset_yaw_deg": "tofu.asset: '" + ASSET_YAW_TEXT + "'",
            "not_carried_over": "overpress_m_for_force_N (the T1 force loop; the T2 build has a depth loop)",
        },
    }


def two_arm_clearance(path=TWO_ARM_BOTH, sha256=TWO_ARM_BOTH_SHA256):
    """The batch's two-arm minimum from its own check file, for both two_arm_min_pose_mm and two_arm_min_path_mm."""
    got = _sha256(path)
    if got != sha256:
        raise T2LayoutError(f"the two-arm check {path} has sha256 {got}, pinned {sha256}: the run does not start")
    with open(path, encoding="utf-8") as f:
        merged = float(json.load(f)["summary"]["top"]["merged_min_mm"])
    return {"two_arm_min_pose_mm": merged, "two_arm_min_path_mm": merged, "merged_min_mm": merged,
            "source": str(path), "sha256": got, "note": "summary.top.merged_min_mm (97 corners); the merged minimum is no "
            "larger than either the pose or the path minimum, so the >= 10 mm test is conservative"}


def order_rule_allows_press_first(layout):
    """The order_rule text must state the allowed order (the left arm presses first, the right arm at zero); its numbers are not read."""
    text = str(layout.get("order_rule", ""))
    if ORDER_ALLOWED not in text:
        raise T2LayoutError("order_rule does not state the allowed order: the runner refuses the layout")
    return True


def plan_order_check(plan_path=PLAN_BOTH, sha256=PLAN_BOTH_SHA256):
    """The plan's press legs (PRESS_LEGS) must have the right arm at zero, and the right arm must first move after the last
    press row. Checked for every corner and variant of the plan; returns the counts. Raises T2LayoutError on a violation."""
    got = _sha256(plan_path)
    if got != sha256:
        raise T2LayoutError(f"the plan {plan_path} has sha256 {got}, pinned {sha256}: the run does not start")
    with open(plan_path, encoding="utf-8") as f:
        plan = json.load(f)
    variants, legs_checked = 0, 0
    for corner in plan:
        for name, var in corner["variants"].items():
            rows, names = var.get("rows") or [], var.get("names") or var.get("sub") or []
            if not rows:
                continue
            variants += 1
            press = [i for i, nm in enumerate(names) if nm in PRESS_LEGS]
            legs_checked += len(press)
            for i in press:
                if any(abs(x) > 1e-12 for x in rows[i][RIGHT_JOINTS]):
                    raise T2LayoutError(f"corner {corner['corner']} {name}: the right arm moves in a press leg (row {i})")
            moved = [i for i, r in enumerate(rows) if any(abs(x) > 1e-12 for x in r[RIGHT_JOINTS])]
            if moved and press and moved[0] <= max(press):
                raise T2LayoutError(f"corner {corner['corner']} {name}: the right arm moves before the last press row")
    return {"plan": str(plan_path), "sha256": got, "variants": variants, "press_rows": legs_checked, "ok": True}


PLAN_VARIANTS = ("top", "bound")
PLAN_CORNERS = 97  # the pinned plan's corners (dump.json's 97)
PLAN_COLUMNS = 16  # the joints of a row: 0-6 left arm, 7 left gear, 8-14 right arm, 15 right gear


#: The column of the left jaws' gear in a plan row (the command's 16 entries: left arm 0-6, left gear 7, right arm 8-14, right gear 15).
LEFT_GEAR_COLUMN = 7


def left_gear_of_rows(rows):
    """The left jaws' gear of a plan: column 7 of its rows, which must be one value on every tick.

    T1's LEFT_GEAR is the left jaws' closed gear from the first tick (tofu_plan.left_gear: the layout's press gear, C6). In the T2 plan the
    same entry is the left gear of every row, so the plan gives it. A plan whose rows disagree on it is refused (the first tick and the
    others would not close the jaws alike), and the row where the value changes is named.

    Args:
        rows: (T, 16) the plan's command rows (load_plan_rows).

    Returns:
        float: the one left gear value.

    Raises:
        ValueError: the rows are not (T, 16) with T >= 1, or a row's left gear differs from the first row's.
    """
    arr = np.asarray(rows, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 16 or arr.shape[0] < 1:
        raise ValueError(f"the plan rows must be (T, 16) with T >= 1, not {arr.shape}")
    gear = arr[:, LEFT_GEAR_COLUMN]
    if not np.isfinite(gear).all():
        raise ValueError(f"the left gear is not finite at ticks {np.nonzero(~np.isfinite(gear))[0].tolist()}")
    differ = np.nonzero(gear != gear[0])[0]
    if differ.size:
        raise ValueError(f"the plan's left gear changes: tick {int(differ[0])} is {gear[differ[0]]!r}, tick 0 is {gear[0]!r}")
    return float(gear[0])


def load_plan_rows(corner, variant="top", plan_path=PLAN_BOTH, sha256=PLAN_BOTH_SHA256):
    """The pinned plan's rows of one corner and variant: (rows (T, 16), names (T,)).

    The rows are the plan_both file's: each tick's 16 joints, and the phase name of each tick (R1, R2, ..., L5). The file is checked against
    its pinned sha256 and must hold PLAN_CORNERS corners; the corner index and the variant must be in range; each row has PLAN_COLUMNS joints
    and there is one name per row. Any other file, index or shape raises T2LayoutError.
    """
    if variant not in PLAN_VARIANTS:
        raise T2LayoutError(f"the plan variant must be one of {PLAN_VARIANTS}, not {variant!r}")
    got = _sha256(plan_path)
    if got != sha256:
        raise T2LayoutError(f"the plan {plan_path} has sha256 {got}, pinned {sha256}: the run does not start")
    with open(plan_path, encoding="utf-8") as f:
        plan = json.load(f)
    if len(plan) != PLAN_CORNERS:
        raise T2LayoutError(f"the plan has {len(plan)} corners, pinned {PLAN_CORNERS}")
    if not 0 <= int(corner) < len(plan):
        raise T2LayoutError(f"corner {corner} is not in the plan (0 to {len(plan) - 1})")
    var = plan[int(corner)]["variants"][variant]
    rows = np.asarray(var["rows"], dtype=float)
    names = list(var["names"])
    if rows.ndim != 2 or rows.shape[1] != PLAN_COLUMNS:
        raise T2LayoutError(f"corner {corner} {variant}: the rows are {rows.shape}, not (T, {PLAN_COLUMNS})")
    if len(names) != rows.shape[0]:
        raise T2LayoutError(f"corner {corner} {variant}: {len(names)} names for {rows.shape[0]} rows")
    return rows, names


def two_arm_evidence(path=TWO_ARM_BOTH, sha256=TWO_ARM_BOTH_SHA256):
    """The press legs' two-arm minima of this batch, copied into the record (evidence only; not a verdict)."""
    got = _sha256(path)
    if got != sha256:
        raise T2LayoutError(f"the two-arm check {path} has sha256 {got}, pinned {sha256}: the run does not start")
    with open(path, encoding="utf-8") as f:
        per_phase = json.load(f)["summary"]["top"]["per_phase"]
    legs = {k: per_phase[k]["merged_min_mm"] for k in TWO_ARM_PRESS_LEGS if k in per_phase}
    return {"source": str(path), "sha256": got, "press_legs_merged_min_mm": legs, "evidence_only": True}


class StaleKeyRead(T2LayoutError):
    """The T2 runner read a stale T1 value, which layout.json keeps under t2_candidate.stale_t1_keys."""


class _Forbidden:
    """Stands in for a stale T1 value: any read of it raises StaleKeyRead, so a read is a failed test or a refused run."""

    def __init__(self, path):
        object.__setattr__(self, "_path", path)

    def _raise(self, *args, **kwargs):
        raise StaleKeyRead(f"the T2 runner read the stale T1 value {self._path}")

    __getitem__ = __contains__ = __iter__ = __len__ = get = keys = items = values = _raise
    __bool__ = __eq__ = __hash__ = None

    def __getattr__(self, name):
        raise StaleKeyRead(f"the T2 runner read the stale T1 value {self._path}")


def stale_paths(layout):
    """The stale T1 keys named by the layout itself (t2_candidate.stale_t1_keys), as dotted paths."""
    return list(layout["t2_candidate"]["stale_t1_keys"])


def forbid_stale(layout):
    """A copy of the layout where every stale T1 key is a _Forbidden: reading one raises StaleKeyRead."""
    out = copy.deepcopy(layout)
    for path in stale_paths(layout):
        parts = path.split(".")
        parent = out
        for part in parts[:-1]:
            parent = parent[part]
        if parts[-1] not in parent:
            raise T2LayoutError(f"stale key {path} is not in the layout: the layout does not match its stale list")
        parent[parts[-1]] = _Forbidden(path)
    return out


T2_REQUIRED_TOP = ("frame", "tofu", "knife", "left_press", "right_gripper_gear", "right_poses", "randomisation", "order_rule")


def _misalignment_t2(d, yaw_deg, asset_yaw_deg):
    """T1's misalignment_deg, with the asset yaw given: the angle between the blade normal and the tofu's long side (degrees)."""
    th = math.radians(float(asset_yaw_deg) + float(yaw_deg))
    long_side = np.array([math.cos(th), math.sin(th)], dtype=float)
    c = abs(float(TL.blade_normal_xy(d) @ long_side))
    return math.degrees(math.acos(min(1.0, c)))


def check_t2(d, two_arm):
    """The T2 layout check: the T1 structure checks on the keys the T2 runner may read, the yaw band, the blade's alignment
    over that band, the two-arm minimum from the batch's own check (>= TL.CLEARANCE_MIN_MM), and the order rule. It reads
    no stale key (d is the forbidden view). Raises T2LayoutError at the first failure."""
    TL._need(d, T2_REQUIRED_TOP, "")
    TL._need(d["tofu"], TL.REQUIRED_TOFU, "tofu.")
    TL._need(d["tofu"]["size_m"], TL.REQUIRED_SIZE, "tofu.size_m.")
    TL._need(d["knife"], TL.REQUIRED_KNIFE, "knife.")
    if not d["knife"]["cut_lines_world"]:
        raise T2LayoutError("knife.cut_lines_world is empty")
    for i, line in enumerate(d["knife"]["cut_lines_world"]):
        TL._need(line, ("endpoints_on_board_m",), f"knife.cut_lines_world[{i}].")
    TL._need(d["left_press"], TL.REQUIRED_LEFT, "left_press.")
    for name in ("q_left_press", "q_left_prepress_20mm", "q_left_high_100mm"):
        if len(d["left_press"][name]) != 7:
            raise T2LayoutError(f"left_press.{name} has {len(d['left_press'][name])} values, not 7")
    if not d["right_poses"]:
        raise T2LayoutError("right_poses is empty")
    for i, pose in enumerate(d["right_poses"]):
        TL._need(pose, ("step", "q_right"), f"right_poses[{i}].")
        if len(pose["q_right"]) != 7:
            raise T2LayoutError(f"right_poses[{i}].q_right has {len(pose['q_right'])} values, not 7")
    TL._need(d["randomisation"], ("validated_bands",), "randomisation.")
    TL._need(d["randomisation"]["validated_bands"], TL.REQUIRED_BANDS, "randomisation.validated_bands.")
    for key in TL.INTERVAL_BANDS:
        TL.band_interval(d["randomisation"]["validated_bands"], key)
    yaw_lo, yaw_hi = TL.band_interval(d["randomisation"]["validated_bands"], "yaw_deg")
    yaw = float(d["tofu"]["yaw_deg"])
    if not yaw_lo <= yaw <= yaw_hi:
        raise T2LayoutError(f"tofu yaw {yaw} deg is outside the validated yaw band [{yaw_lo}, {yaw_hi}] deg")
    band = max(abs(yaw_lo), abs(yaw_hi))
    asset_yaw = derive_spec(d)["asset_yaw_deg"]  # T1's misalignment reads the stale spec's yaw; this is the derived one
    mis = max(_misalignment_t2(d, s, asset_yaw) for s in (yaw_lo, 0.0, yaw_hi))
    if mis > band + TL.ALIGN_TOL_DEG:
        raise T2LayoutError(f"the blade normal and the tofu's long side differ by up to {mis:.2f} deg over the band (limit {band})")
    clear = min(float(two_arm["two_arm_min_pose_mm"]), float(two_arm["two_arm_min_path_mm"]))
    if clear < TL.CLEARANCE_MIN_MM:
        raise T2LayoutError(f"two-arm clearance {clear} mm (this batch's own check) is below {TL.CLEARANCE_MIN_MM} mm")
    order_rule_allows_press_first(d)
    return True


def load_t2_layout(path=LAYOUT, sha256=LAYOUT_SHA256, two_arm_path=TWO_ARM_BOTH, two_arm_sha256=TWO_ARM_BOTH_SHA256,
                   plan_path=PLAN_BOTH, plan_sha256=PLAN_BOTH_SHA256):
    """The T2 layout for the runner: the pinned file, the stale keys forbidden, the spec derived, the two-arm minimum from
    the batch's check, the plan's order checked, and the evidence recorded. Raises T2LayoutError at the first failure."""
    layout, sha = load_pinned_layout(path, sha256)
    guarded = forbid_stale(layout)
    two = two_arm_clearance(two_arm_path, two_arm_sha256)
    check_t2(guarded, two)
    return {"layout": guarded, "layout_sha256": sha, "spec": derive_spec(guarded), "two_arm": two,
            "order": plan_order_check(plan_path, plan_sha256), "evidence": two_arm_evidence(two_arm_path, two_arm_sha256),
            "forbidden_stale_keys": stale_paths(layout)}
