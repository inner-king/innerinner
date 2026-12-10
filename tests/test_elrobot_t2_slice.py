# SPDX-License-Identifier: Apache-2.0
"""The slice thickness of a T2 run (scripts/elrobot/twoarm/t2_slice.py, the code lead's rule): the plan corner's args[3] in mm, cross-checked by the
geometry (the cut plane the plan's R3b start pose sets lies that far from a tofu face, within 0.1 mm), and the nearest layout pose as a reference.

On the pinned files: corner 64 gives 24.0 mm and the cut plane lies 24 mm from the far (+v) face (the near face is 72 mm away): the geometry used is the
far face, which the layout's own cut lines also state (their y is 24 mm from the far face for the 24 mm line). Skipped when the files are not here.
Synthetic plans check the refusals.
"""

import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_slice as S  # noqa: E402


def _real():
    import json

    import t2_layout as L
    try:
        plan = S.load_plan_json()
        layout = json.loads(L.LAYOUT.read_text(encoding="utf-8"))
        rows, names = L.load_plan_rows(64, "top")
    except (OSError, FileNotFoundError) as exc:
        pytest.skip(f"the pinned plan or layout is not on this machine: {exc}")
    return plan, layout, rows, names


def test_corner_64_is_24_mm_and_corner_0_is_22_mm_from_the_plan_s_args():
    plan, _layout, _rows, _names = _real()
    assert S.plan_corner_thickness_mm(plan, 64) == pytest.approx(24.0, abs=1e-9)
    assert S.plan_corner_thickness_mm(plan, 0) == pytest.approx(22.0, abs=1e-9)


def test_a_corner_without_args_or_with_fewer_than_four_is_refused():
    plan = [{"corner": 1, "args": None}, {"corner": 2, "args": [0.0, 0.0, 0.0]}, {"corner": 3, "args": [0.0, 0.0, 0.0, 0.025]}]
    with pytest.raises(S.SliceError, match="no thickness"):
        S.plan_corner_thickness_mm(plan, 1)
    with pytest.raises(S.SliceError, match="no thickness"):
        S.plan_corner_thickness_mm(plan, 2)
    assert S.plan_corner_thickness_mm(plan, 3) == pytest.approx(25.0)  # the fourth entry is the thickness


def test_a_corner_missing_from_the_plan_is_refused():
    with pytest.raises(S.SliceError, match="entries for corner 99"):
        S.plan_corner_thickness_mm([{"corner": 0, "args": [0, 0, 0, 0.022]}], 99)


def test_the_plan_s_cut_plane_is_the_thickness_from_the_far_face_for_corner_64():
    plan, layout, rows, names = _real()
    import elrobot_kin as ek
    import t2_knife_path as K
    try:
        T = K.load_t_knife()
    except (OSError, FileNotFoundError, K.KnifePathError) as exc:
        pytest.skip(f"the knife frame is not on this machine: {exc}")
    thickness = S.plan_corner_thickness_mm(plan, 64)
    face, offset = S.cut_plane_check(rows, names, layout, thickness, ek.Robot(), T)
    assert face == "far" and abs(offset) <= S.PLANE_TOL_M
    with pytest.raises(S.SliceError, match="not 22.0 mm from either tofu face"):
        S.cut_plane_check(rows, names, layout, 22.0, ek.Robot(), T)  # the same plan at another thickness: refused


def test_an_offset_exactly_at_the_tolerance_matches_and_just_over_it_does_not():
    """cut_plane_check matches a face when |offset| <= tol_m (inclusive): the boundary is a match, a hair inside it is not. The offset is the real
    plan's own (the same call twice gives the same number), so tol_m is set to it exactly."""
    plan, layout, rows, names = _real()
    import elrobot_kin as ek
    import t2_knife_path as K
    try:
        T = K.load_t_knife()
    except (OSError, FileNotFoundError, K.KnifePathError) as exc:
        pytest.skip(f"the knife frame is not on this machine: {exc}")
    thickness = S.plan_corner_thickness_mm(plan, 64)
    _face, offset = S.cut_plane_check(rows, names, layout, thickness, ek.Robot(), T)
    tol = abs(offset)
    face, _again = S.cut_plane_check(rows, names, layout, thickness, ek.Robot(), T, tol_m=tol)
    assert face == "far"  # |offset| == tol: a match
    with pytest.raises(S.SliceError):
        S.cut_plane_check(rows, names, layout, thickness, ek.Robot(), T, tol_m=tol * (1.0 - 1e-9))  # just under: refused


def test_the_nearest_layout_pose_has_the_same_thickness_as_a_reference():
    plan, layout, rows, names = _real()
    thickness, index = S.nearest_layout_pose_thickness(rows, names, layout)
    assert thickness == int(round(S.plan_corner_thickness_mm(plan, 64)))  # 24 mm, the reference only
    assert index == 6
