# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The solver's knife for T2 against the v4 knife (scripts/elrobot/twoarm/t2_knife_geometry.py, W7, coder 1, 2026-11-15).

The D1 test reads the curve file (tests/data/t2_knife_edge_curve.json, the reading of the pinned USD), and re-reads the USD when it is
on this machine. CPU only: no pxr here (the optional pxr cross-check runs where pxr is).
"""

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_knife_geometry as K  # noqa: E402
from simfoundry.cutting.knife import KnifeGeometry  # noqa: E402

CURVE = Path(__file__).resolve().parent / "data" / "t2_knife_edge_curve.json"
PINNED_SHA = "a9800a3b276a5cb531f032becb570bd8052212e3090475fd2de1f6d55ffd1071"  # t2_asset_guard's knife_usd pin, in full
needs_usd = pytest.mark.skipif(not K.USD_PATH.exists(), reason="the v4 knife USD is not on this machine")


def _curve():
    return json.loads(CURVE.read_text())


def _rows(curve):
    return curve["rows"]


# -- the solver's knife --------------------------------------------------------------------------


def test_the_request_knife_is_the_three_numbers_with_the_defaults_kept():
    g = K.T2_KNIFE_REQUEST
    assert (g.half_length, g.belly_length, g.tip_rise) == (0.08, 0.064, 0.016)
    assert g.height == 0.045 and g.edge_thickness == 0.3e-3 and g.spine_thickness == 2.0e-3
    assert g.bevel_height == 0.02 and g.handle_length == 0.11 and g.spine_taper is None


def test_the_solver_knife_keeps_the_request_s_edge_numbers_and_takes_the_usd_thicknesses():
    g = K.T2_KNIFE
    assert (g.half_length, g.belly_length, g.tip_rise) == (0.08, 0.064, 0.016)
    assert g.height == 0.045 and g.bevel_height == 0.045 and g.handle_length == 0.11
    assert g.spine_taper == 0.101807  # the best one-parameter fit, adopted by the coordinator after the fact (see the module)


def test_the_thicknesses_are_the_usd_means_within_0_005_mm():
    rows = _rows(_curve())
    straight = [r["edge_thickness"] for r in rows if r["x"] <= 0.096 + 1e-9]  # the edge is straight to u = 0.016 (x = 0.096)
    heel = [r["spine_thickness"] for r in rows if r["x"] <= 0.08 + 1e-9]  # the heel half (u <= 0)
    assert abs(1e3 * K.T2_KNIFE.edge_thickness - 1e3 * float(np.mean(straight))) <= 0.005
    assert abs(1e3 * K.T2_KNIFE.spine_thickness - 1e3 * float(np.mean(heel))) <= 0.005


def test_the_solver_bevel_is_the_blade_height_as_the_coordinator_decided():
    assert K.T2_KNIFE.bevel_height == 0.045 == K.T2_KNIFE.height  # the USD wedge is straight over the whole height (coordinator, 11-15)
    assert K.T2_KNIFE_REQUEST.bevel_height == 0.02  # the request's knife keeps the default


def test_the_thickness_tolerance_is_0_05_mm_and_its_boundary_is_exact():
    assert K.THICK_TOL_MM == 0.05 and K.BEVEL_Z_MAX_MM == 30.0
    assert K.within_thickness_tolerance(0.05) and K.within_thickness_tolerance(-0.05)
    assert not K.within_thickness_tolerance(0.0500001) and not K.within_thickness_tolerance(-0.0500001)


def test_the_thickness_fit_for_the_three_bevels_is_pinned_with_its_u_and_z():
    fits = K.bevel_candidates(_rows(_curve()))
    f20, fm, f45 = fits["default_20mm"], fits["measured_usd_heel"], fits["decided_T2_KNIFE"]
    assert fm["bevel_height_mm"] == pytest.approx(43.4394, abs=5e-4)
    assert f20["max_model_minus_usd_mm"] == pytest.approx(0.9844, abs=5e-4)
    assert (f20["max_u_mm"], f20["max_z_mm"]) == pytest.approx((20.0, 20.0), abs=1e-6)
    assert f20["min_model_minus_usd_mm"] == pytest.approx(-0.1731, abs=5e-4)
    assert fm["max_model_minus_usd_mm"] == pytest.approx(0.2868, abs=5e-4)
    assert (fm["max_u_mm"], fm["max_z_mm"]) == pytest.approx((20.0, 30.0), abs=1e-6)
    assert fm["min_model_minus_usd_mm"] == pytest.approx(-0.3610, abs=5e-4)
    assert f45["max_model_minus_usd_mm"] == pytest.approx(0.2516, abs=5e-4)
    assert (f45["max_u_mm"], f45["max_z_mm"]) == pytest.approx((20.0, 30.0), abs=1e-6)
    assert f45["min_model_minus_usd_mm"] == pytest.approx(-0.3665, abs=5e-4)
    assert (f45["min_u_mm"], f45["min_z_mm"]) == pytest.approx((75.0, 4.7362), abs=5e-4)  # the tip rows: the USD blade is 4.7 mm tall


def test_the_thickness_miss_at_the_decided_bevel_is_pinned_not_hidden():
    f45 = K.bevel_candidates(_rows(_curve()))["decided_T2_KNIFE"]
    assert f45["tol_mm"] == 0.05 and f45["within_tol"] is False
    assert f45["max_abs_mm"] == pytest.approx(0.3665, abs=5e-4)


def test_the_thickness_fit_is_taken_over_z_up_to_30_mm_and_not_45():
    rows = _rows(_curve())
    f30 = K.thickness_fit(rows, K.T2_KNIFE, z_max_mm=30.0)
    f45 = K.thickness_fit(rows, K.T2_KNIFE, z_max_mm=45.0)
    assert f30["max_model_minus_usd_mm"] == pytest.approx(0.2516, abs=5e-4)
    assert f45["max_model_minus_usd_mm"] == pytest.approx(0.3490, abs=5e-4)
    assert f45["max_z_mm"] == pytest.approx(43.0574, abs=5e-3)


def test_the_wedge_half_angles_are_0_94_for_the_usd_and_the_decided_bevel_and_2_1_for_20_mm():
    fits = K.bevel_candidates(_rows(_curve()))
    assert fits["decided_T2_KNIFE"]["half_angle_deg"] == pytest.approx(math.degrees(math.atan(0.735 / 45.0)), abs=1e-9)
    assert fits["decided_T2_KNIFE"]["half_angle_deg"] == pytest.approx(0.9358, abs=5e-4)
    assert fits["default_20mm"]["half_angle_deg"] == pytest.approx(2.1047, abs=5e-4)
    assert _curve()["knife_differences"]["wedge_half_angle_usd_deg"] == pytest.approx(0.9358, abs=5e-4)


def test_the_bevel_height_usd_is_recorded_in_mm_next_to_the_default():
    diffs = _curve()["knife_differences"]
    assert math.isfinite(diffs["bevel_height_usd_mm"]) and diffs["bevel_height_default_mm"] == 20.0
    row = _rows(_curve())[5]
    assert K.bevel_height_usd_m(row) == pytest.approx(
        (row["z_spine"] - row["z_edge"]) * (row["spine_thickness"] - 0.05e-3 - row["edge_thickness"])
        / (row["spine_thickness"] - row["edge_thickness"]))


def test_knife_in_link_is_a_translation_of_0_08_with_no_turn():
    K_ = K.KNIFE_IN_LINK
    assert np.allclose(K_[:3, :3], np.eye(3), atol=0.0)
    assert np.allclose(K_[:3, 3], [0.08, 0.0, 0.0], atol=0.0)
    assert np.allclose(K_[3], [0.0, 0.0, 0.0, 1.0])


def test_the_pinned_hash_is_the_guard_s_and_the_curve_file_carries_it():
    assert K.USD_SHA256 == PINNED_SHA
    assert _curve()["usd_sha256"] == PINNED_SHA


@needs_usd
def test_the_pinned_usd_is_the_file_on_this_machine():
    assert K.file_sha256(K.USD_PATH) == PINNED_SHA


@needs_usd
def test_the_curve_file_is_the_reading_of_the_usd_it_names():
    fresh = K.extract_curve()
    assert len(fresh["rows"]) == len(_rows(_curve())) == 33
    for a, b in zip(fresh["rows"], _rows(_curve())):
        for key in ("x", "z_edge", "y_edge", "edge_thickness", "z_spine", "spine_thickness"):
            assert a[key] == pytest.approx(b[key], abs=1e-12), (key, a["x"])
    assert fresh["vertices_per_x"] == _curve()["vertices_per_x"]


def test_a_usd_that_is_not_the_pinned_one_is_refused(tmp_path):
    copied = tmp_path / "knife_wrist.usda"
    if K.USD_PATH.exists():
        shutil.copy(K.USD_PATH, copied)
    else:
        copied.write_text(CURVE.read_text())  # any file: its hash is not the pinned one
    with copied.open("a") as f:
        f.write("\n# one more line\n")
    with pytest.raises(ValueError, match="not the pinned knife USD"):
        K.extract_curve(copied)


def test_the_curve_file_s_numbers_are_the_ones_its_rows_give():
    curve = _curve()
    dev = K.edge_deviation(K.T2_KNIFE, _rows(curve), K.KNIFE_IN_LINK)
    assert dev["max_vertex_mm"] == pytest.approx(curve["deviation"]["max_vertex_mm"], abs=1e-9)
    assert dev["max_midpoint_mm"] == pytest.approx(curve["deviation"]["max_midpoint_mm"], abs=1e-9)
    assert sum(curve["vertices_per_x"]) == 780  # the visuals' blade has 780 vertices


# -- D1: the edge against the USD's edge ----------------------------------------------------------


def test_the_tolerance_is_a_single_0_1_mm_and_its_boundary_is_exact():
    assert K.EDGE_TOL_MM == 0.1
    assert K.within_tolerance(0.09) and K.within_tolerance(0.1) and K.within_tolerance(-0.1)
    assert not K.within_tolerance(0.1000001) and not K.within_tolerance(-0.11)


def test_the_solver_edge_agrees_with_the_usd_edge_within_0_1_mm_at_the_vertices_and_between_them():
    dev = K.edge_deviation(K.T2_KNIFE, _rows(_curve()), K.KNIFE_IN_LINK)
    assert K.within_tolerance(dev["max_vertex_mm"]), dev
    assert K.within_tolerance(dev["max_midpoint_mm"]), dev


def test_a_tip_rise_a_hair_off_is_outside_the_tolerance_and_a_smaller_one_inside():
    rows = _rows(_curve())
    near = KnifeGeometry(half_length=0.08, belly_length=0.064, tip_rise=0.01605)  # 0.05 mm at the tip
    far = KnifeGeometry(half_length=0.08, belly_length=0.064, tip_rise=0.0162)  # 0.2 mm at the tip
    assert K.within_tolerance(K.edge_deviation(near, rows)["max_midpoint_mm"])
    assert not K.within_tolerance(K.edge_deviation(far, rows)["max_midpoint_mm"])


def test_the_belly_and_the_half_length_are_checked_too():
    rows = _rows(_curve())
    assert not K.within_tolerance(K.edge_deviation(KnifeGeometry(half_length=0.08, belly_length=0.060, tip_rise=0.016),
                                                   rows)["max_midpoint_mm"])
    assert not K.within_tolerance(K.edge_deviation(KnifeGeometry(half_length=0.081, belly_length=0.064, tip_rise=0.016),
                                                   rows)["max_vertex_mm"])


def test_the_edge_is_straight_on_y_and_z_zero_through_the_origin():
    rows = _rows(_curve())
    at = next(r for r in rows if abs(r["x"] - 0.08) < 1e-9)
    assert K.within_tolerance(1e3 * at["z_edge"]) and K.within_tolerance(1e3 * at["y_edge"])
    straight = [r for r in rows if r["x"] <= 0.09 + 1e-9]
    assert all(abs(r["z_edge"]) < 1e-9 for r in straight)


def test_the_tip_is_on_plus_x_and_stands_the_tip_rise_above_the_edge():
    rows = _rows(_curve())
    tip = max(rows, key=lambda r: r["z_edge"])
    assert tip["x"] == pytest.approx(0.16, abs=1e-9)
    assert K.within_tolerance(1e3 * (tip["z_edge"] - K.T2_KNIFE.tip_rise))


# -- the numbers that are recorded and not judged ----------------------------------------------------


def test_the_knife_differences_are_finite_numbers_for_every_key():
    diffs = _curve()["knife_differences"]
    for key in ("height_usd_mm", "height_default_mm", "edge_thickness_usd_mm", "edge_thickness_default_mm",
                "spine_thickness_usd_mm", "spine_thickness_default_mm", "spine_taper_request_mm", "spine_taper_solver_mm",
                "spine_line_max_dev_mm",
                "spine_line_dev_u_m"):
        assert math.isfinite(diffs[key]), key
    assert diffs["height_usd_mm"] == pytest.approx(diffs["height_default_mm"], abs=1e-6)


def test_as_record_gives_the_schema_s_knife_slot():
    rec = K.as_record()
    for key in ("half_length", "belly_length", "tip_rise", "height", "edge_thickness", "spine_thickness", "bevel_height",
                "handle_length", "spine_taper", "knife_in_link", "usd_sha256"):
        assert key in rec, key
    assert rec["usd_sha256"] == PINNED_SHA and rec["half_length"] == 0.08
    assert np.allclose(np.array(rec["knife_in_link"]), K.KNIFE_IN_LINK)
    json.dumps(rec, allow_nan=False)


# -- the optional pxr cross-check (where pxr is) ------------------------------------------------------


@needs_usd
def test_pxr_reads_the_same_edge_as_the_text_reading_where_pxr_is():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(K.USD_PATH))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/knife/knife_wrist_link/visuals/blade"))
    pts = np.array([list(p) for p in mesh.GetPointsAttr().Get()], dtype=float)
    rows = K.blade_profile(pts)
    text_rows = _curve()["rows"]
    for a, b in zip(rows, text_rows):
        # USD stores points as float32: 10 nm is the precision the two readings can share
        assert a["z_edge"] == pytest.approx(b["z_edge"], abs=1e-8)


# -- the identity check of the reading (refuses a transformed link or mesh) ---------------------------


def _usd_text(link_translate="(0, 0, 0)", blade_translate="(0, 0, 0)"):
    """A minimal knife USD text: a link with its transform, a visuals scope with a blade mesh and its transform."""
    return f'''#usda 1.0
def Xform "knife"
{{
    def Xform "knife_wrist_link"
    {{
        double3 xformOp:translate = {link_translate}
        quatd xformOp:orient = (1, 0, 0, 0)
        double3 xformOp:scale = (1, 1, 1)

        def Xform "visuals"
        {{
            def Mesh "blade"
            {{
                point3f[] points = [(0, 0, 0), (0.1, 0, 0), (0, 0, 0.04)]
                double3 xformOp:translate = {blade_translate}
                quatd xformOp:orient = (1, 0, 0, 0)
                double3 xformOp:scale = (1, 1, 1)
            }}
        }}

        def Xform "collisions"
        {{
        }}
    }}
}}
'''


def test_the_reading_takes_the_points_of_an_untransformed_link_and_mesh():
    pts = K.mesh_points(_usd_text(), "visuals")
    assert pts.shape == (3, 3)


def test_the_reading_refuses_a_link_with_a_translation(tmp_path):
    with pytest.raises(ValueError, match="knife_wrist_link"):
        K.mesh_points(_usd_text(link_translate="(0.1, 0, 0)"), "visuals")


def test_the_reading_refuses_a_blade_mesh_with_a_translation():
    with pytest.raises(ValueError, match="mesh blade"):
        K.mesh_points(_usd_text(blade_translate="(0.1, 0, 0)"), "visuals")


def test_the_reading_refuses_a_mesh_with_a_turn():
    text = _usd_text().replace("quatd xformOp:orient = (1, 0, 0, 0)\n                double3 xformOp:scale = (1, 1, 1)\n            }",
                               "quatd xformOp:orient = (0.7071, 0.7071, 0, 0)\n                double3 xformOp:scale = (1, 1, 1)\n            }")
    with pytest.raises(ValueError, match="mesh blade"):
        K.mesh_points(text, "visuals")


def test_the_recorded_thickness_means_use_the_straight_edge_and_the_heel_half_of_the_rows():
    rows = _rows(_curve())
    diffs = K.knife_differences(rows)  # the module's own measurement, on the curve file's rows
    straight = [r["edge_thickness"] for r in rows if r["x"] <= 0.096 + 1e-9]
    heel = [r["spine_thickness"] for r in rows if r["x"] <= 0.08 + 1e-9]
    assert diffs["edge_thickness_usd_mm"] == pytest.approx(1e3 * float(np.mean(straight)), abs=1e-9)
    assert diffs["spine_thickness_usd_mm"] == pytest.approx(1e3 * float(np.mean(heel)), abs=1e-9)


# -- the spine fit (adopted, misses its tolerance) and the tofu's clearance -----------------------------


def test_the_spine_fit_is_recorded_as_missing_its_1_mm_tolerance_at_1_331_mm():
    fit = K.spine_fit(_rows(_curve()), K.T2_KNIFE, K.KNIFE_IN_LINK)
    assert fit["max_abs_mm"] == pytest.approx(1.3306, abs=5e-4)
    assert fit["tol_mm"] == 1.0 and fit["within_tol"] is False  # the miss is pinned, not hidden


def test_the_spine_residual_has_two_equal_and_opposite_extremes_at_u_0_and_0_0525():
    rows = _rows(_curve())
    x = np.array([r["x"] for r in rows])
    z = np.array([r["z_spine"] for r in rows])
    at = np.array([0.08, 0.08 + 0.0525])  # u = 0 (the heel) and u = 0.0525 m
    resid_mm = 1e3 * (K.model_spine_z(K.T2_KNIFE, at, K.KNIFE_IN_LINK) - np.interp(at, x, z))
    assert resid_mm[0] == pytest.approx(-1.3306, abs=5e-4)  # model low at the heel
    assert resid_mm[1] == pytest.approx(+1.3306, abs=5e-4)  # model high at u = 0.0525


def test_the_recorded_tapers_are_the_request_s_default_and_the_solver_s_fit():
    diffs = _curve()["knife_differences"]
    assert diffs["spine_taper_request_mm"] == pytest.approx(60.8, abs=1e-9)
    assert diffs["spine_taper_solver_mm"] == pytest.approx(101.807, abs=1e-9)


def test_the_spine_tolerance_boundary_is_inclusive_at_1_mm():
    assert K.SPINE_TOL_MM == 1.0
    assert K.within_spine_tolerance(1.0) and K.within_spine_tolerance(-1.0)
    assert not K.within_spine_tolerance(1.0000001) and not K.within_spine_tolerance(-1.0000001)


def test_the_adopted_taper_is_the_best_one_in_its_neighbourhood():
    rows = _rows(_curve())
    best = K.spine_fit(rows, K.T2_KNIFE, K.KNIFE_IN_LINK)["max_abs_mm"]
    for dt in (-2e-3, 2e-3):  # a taper 2 mm off is worse
        g = KnifeGeometry(half_length=0.08, belly_length=0.064, tip_rise=0.016, spine_taper=0.101807 + dt)
        assert K.spine_fit(rows, g, K.KNIFE_IN_LINK)["max_abs_mm"] > best + 0.01


def test_the_tofu_clearance_over_the_planned_u_range_is_pinned_with_its_signed_difference():
    c = K.tofu_clearance(_rows(_curve()), K.T2_KNIFE, K.KNIFE_IN_LINK)
    assert c["u_range_mm"] == [-76.913, 28.948] and c["top_above_edge_mm"] == 30.0
    assert c["usd_min_clearance_mm"] == pytest.approx(7.2569, abs=5e-4)
    assert c["usd_min_clearance_u_mm"] == pytest.approx(28.948, abs=1e-6)
    assert c["model_min_clearance_mm"] == pytest.approx(7.7922, abs=5e-4)
    assert c["max_model_minus_usd_mm"] == pytest.approx(0.5353, abs=5e-4)  # the solver keeps 0.54 mm more room at the +u end
    assert c["max_model_minus_usd_u_mm"] == pytest.approx(28.948, abs=1e-6)
