# SPDX-License-Identifier: Apache-2.0
"""Tests of scripts/cutting/bg_placement (BG_PLACEMENT_RULE_coder1_ko.md, v1.2): the transform, the geometry helpers, the
class mapping, and the positive control against BG_PLAN §3 (skipped where the background files are not on this machine).
"""

import inspect, os
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "cutting" / "bg_placement"))

import placement as P  # noqa: E402
import control  # noqa: E402

POSE_V1 = control.POSE_V1
POSE_V2 = control.POSE_V2


def _direct(p, psi_deg, t_bg, R_bg, cstar, cg, dz):
    """p_world = c_g3 + Rz(-psi)(T_bg p - c*3) + dz e_z, the xy and z form of BG_PLACEMENT_RULE §1."""
    Rz = Rot.from_euler("z", -np.radians(psi_deg))
    T = R_bg @ p.T + np.asarray(t_bg)[:, None]
    out = Rz.apply((T - np.r_[cstar, 0.0][:, None]).T) + np.r_[cg, 0.0] + np.array([0.0, 0.0, dz])
    return out


@pytest.mark.parametrize("pose", [None, POSE_V1, POSE_V2], ids=["identity", "droid_v1_norobot", "droid_v2"])
@pytest.mark.parametrize("psi", [0.0, 90.0, 180.0, 270.0])
def test_the_two_forms_of_the_transform_agree_on_arbitrary_points(pose, psi):
    rng = np.random.default_rng(1)
    if pose is None:
        t_bg, R_bg = np.zeros(3), np.eye(3)
    else:
        t_bg, R_bg = np.array(pose[:3]), P.quat_xyzw_to_mat(pose[3:])
    cstar, cg, dz = rng.uniform(-0.5, 0.5, 2), np.array([-0.1986, 0.0099]), rng.uniform(-0.03, 0.03)
    p = rng.uniform(-2, 2, (500, 3))
    R_new, t_new = P.background_pose(psi, R_bg, t_bg, cstar, cg, dz)
    form_b = (R_new @ p.T).T + t_new
    form_a = _direct(p, psi, t_bg, R_bg, cstar, cg, dz)
    assert np.abs(form_a - form_b).max() < 1e-12


def test_the_v1_1_translation_was_wrong_for_the_droid_poses():
    """The v1.1 translation (c_g - Rz(-psi) c*) misses t_bg and dz; for the DROID poses it is about a metre off (v1.2 §1)."""
    rng = np.random.default_rng(2)
    t_bg, R_bg = np.array(POSE_V1[:3]), P.quat_xyzw_to_mat(POSE_V1[3:])
    cstar, cg = rng.uniform(-0.3, 0.3, 2), np.array([-0.1986, 0.0099])
    p = rng.uniform(-1, 1, (100, 3))
    Rz = Rot.from_euler("z", -np.radians(270.0))
    v11 = Rz.apply((R_bg @ p.T).T) + np.r_[cg - Rz.apply(np.r_[cstar, 0.0])[:2], 0.0]
    right = _direct(p, 270.0, t_bg, R_bg, cstar, cg, 0.0)
    assert np.abs(v11 - right).max() > 0.5


def test_the_footprint_turns_with_psi_and_keeps_its_size():
    c = np.array([0.1, -0.2])
    for psi in (0.0, 90.0, 180.0, 270.0):
        corners = P.board_corners(c, psi)
        long_vec = corners[0] - corners[1]  # the long side (corners ordered around the rectangle)
        short_vec = corners[1] - corners[2]
        assert np.linalg.norm(long_vec) == pytest.approx(P.BOARD_LONG)
        assert np.linalg.norm(short_vec) == pytest.approx(P.BOARD_SHORT)
        assert np.allclose(corners.mean(0), c)
        angle = np.arctan2(long_vec[1], long_vec[0])
        # the long side stands 0.0326 rad past psi: written as numbers, not with the module's constant or its formula
        expected = {0.0: 0.0326, 90.0: 1.6033963267949, 180.0: 3.1741926535898, 270.0: 4.7449889803847}[psi]
        assert np.sin(angle - expected) == pytest.approx(0.0, abs=1e-9)  # equal modulo pi


# The corners of the 0.3292 x 0.2272 m board turned by 0.0326 rad about its centre, solved apart from numpy (Taylor series
# in decimal: cos 0.0326 = 0.999468667059, sin 0.0326 = 0.032594225975; half sides 0.1646 and 0.1136), in the order
# (+long, +short), (-long, +short), (-long, -short), (+long, -short). At psi 90 each point (x, y) becomes (-y, x).
_CORNERS_PSI0 = [(0.160809838527, 0.118904650174), (-0.168215246669, 0.108174630982),
                 (-0.160809838527, -0.118904650174), (0.168215246669, -0.108174630982)]
_CORNERS_PSI90 = [(-0.118904650174, 0.160809838527), (-0.108174630982, -0.168215246669),
                  (0.118904650174, -0.160809838527), (0.108174630982, 0.168215246669)]


@pytest.mark.parametrize("psi, want", [(0.0, _CORNERS_PSI0), (90.0, _CORNERS_PSI90)])
def test_the_board_corners_are_the_hand_solved_points(psi, want):
    centre = (0.1, -0.2)
    assert np.abs(P.board_corners(centre, psi) - (np.asarray(want) + centre)).max() < 1e-9


def test_convex_inside_gives_the_same_answer_for_either_orientation():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    pts = np.array([[0.5, 0.5], [1.5, 0.5], [-0.1, 0.2], [0.99, 0.99]])
    assert P.convex_inside(pts, square).tolist() == [True, False, False, True]
    assert P.convex_inside(pts, square[::-1]).tolist() == [True, False, False, True]


def test_the_five_columns_add_up_to_one_hundred():
    cls = np.array(["surface", "other_h", "raised_1-5cm", "lower_1-5cm", "raised_>5cm", "lower_>5cm", "no_mesh", "surface"],
                   dtype=object)
    five = P.five_classes(cls)
    assert abs(sum(five.values()) - 100.0) < 1e-9
    assert five["counter"] == pytest.approx(3 / 8 * 100)


def test_the_arm_box_grows_by_the_expansion_and_counts_rays_inside():
    cluster = {"x": [0.0, 0.1], "y": [-0.3, -0.2], "height": 0.25}
    (box,) = P.arm_boxes_from_clusters([cluster], expand=0.01)
    assert box == pytest.approx((-0.01, 0.11, -0.31, -0.19, -0.01, 0.26))
    hit = np.array([[0.05, -0.25, 0.1], [0.5, 0.5, 0.1], [np.nan, np.nan, np.nan]])
    assert P.arm_ray_count(hit, [box], 0.0) == 1


@pytest.mark.skipif(not (Path(control.MAILBOX).exists() and Path(control.CAMERA).exists()),
                    reason="the inventory's background files are not on this machine")
def test_the_positive_control_reproduces_bg_plan_within_a_tenth_of_a_point():
    pytest.importorskip("pxr")
    res = control.run()
    assert res["pass"], res
    assert res["largest_difference_pp"] <= control.TOLERANCE_PP
    arm = [r for r in res["rows"] if "arm_rays" in r]
    assert arm and arm[0]["arm_rays"] == 0


def _write_plane_with_block(path, block):
    """A 2 m x 2 m plane at z 0, and optionally a raised block's top (x0, x1, y0, y1, z) above it, as a USD stage."""
    from pxr import Gf, Usd, UsdGeom, Vt

    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())

    def quad(name, pts):
        m = UsdGeom.Mesh.Define(stage, f"/World/{name}")
        m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
        m.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))

    quad("plane", [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    if block is not None:
        x0, x1, y0, y1, z = block
        quad("block", [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
    stage.Save()


@pytest.mark.skipif(not Path(control.CAMERA).exists(), reason="the camera file is not on this machine")
def test_the_conditions_run_on_a_plane_and_fail_v_for_a_block_in_the_work_volume(tmp_path):
    pytest.importorskip("pxr")
    cam = control.CAMERA
    plane = tmp_path / "plane.usda"
    _write_plane_with_block(plane, None)
    bg = P.Background.measure(str(plane), cam, ref_xy=(0.0, 0.0), yaw_deg=0.0, board=(0.0, 0.0))
    ok = P.conditions(bg, (0.0, 0.0), 0.0)
    assert ok["V_bad_cells"] == 0 and ok["C3_blocked_rays"] == 0 and ok["C2_arm_rays"] == 0
    assert ok["S_bad_cells"] == 0
    assert ok["C1_no_mesh_share"] <= P.C1_MAX
    assert ok["pass"]

    # a block 0.05 m beyond the board's long edge: inside the work volume's margin, outside the footprint
    blocked = tmp_path / "blocked.usda"
    _write_plane_with_block(blocked, (0.20, 0.26, -0.05, 0.05, 0.20))
    bg2 = P.Background.measure(str(blocked), cam, ref_xy=(0.0, 0.0), yaw_deg=0.0, board=(0.0, 0.0))
    bad = P.conditions(bg2, (0.0, 0.0), 0.0)
    assert bad["V_bad_cells"] > 0
    assert not bad["pass"]


# ---- the base JSON's counter_support (BG_PLACEMENT_RULE v1.3 §0) ----
_POS = (0.30, -0.20)
_YAW = 0.30
_FOOT = [(-0.05, -0.0107), (0.05, -0.0107), (0.05, 0.0566), (-0.05, 0.0566)]  # counter-clockwise, 0.10 x 0.0673 m
_ON = [(-0.05, 0.02), (0.05, 0.02), (0.05, 0.0566), (-0.05, 0.0566)]  # the +y part, counter-clockwise


def _world(pt):
    c, s = np.cos(_YAW), np.sin(_YAW)
    return (_POS[0] + c * pt[0] - s * pt[1], _POS[1] + s * pt[0] + c * pt[1])


def _area(poly):
    p = np.asarray(poly, float)
    return 0.5 * abs(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def _base_json(tmp_path, **changes):
    share = _area(_ON) / _area(_FOOT)
    cs = {"frame": "robot_base", "footprint_xy_m": [list(p) for p in _FOOT], "on_counter_xy_m": [list(p) for p in _ON],
          "r": 0.3, "on_counter_share": share, "edge_estimated": False, "rule": "test",
          "check_world": {"scene_json_sha256": P.BOARDFIT_SCENE_SHA,
                          "footprint_xy_m": [list(_world(p)) for p in _FOOT],
                          "on_counter_xy_m": [list(_world(p)) for p in _ON]}}
    doc = {"pos_m": [_POS[0], _POS[1], 0.0], "yaw_rad": _YAW, "counter_support": cs}
    for key, value in changes.items():
        if key in cs:
            cs[key] = value
        elif key == "check_world_sha":
            cs["check_world"]["scene_json_sha256"] = value
        elif key == "pos_m":
            doc["pos_m"] = value
    path = tmp_path / "base.json"
    path.write_text(json.dumps(doc))
    return path


def test_a_valid_counter_support_gives_the_support_in_the_background_frame(tmp_path):
    support = P.base_counter_support(_base_json(tmp_path), centre=(0.0, 0.0), psi_deg=0.0, c_g=_POS)
    # with c* = (0, 0), psi = 0 and c_g = the base position, the pedestal is the base footprint shifted by its own rotation
    assert support.pedestal.shape == (4, 2) and support.on_top.shape == (4, 2)
    assert support.share == pytest.approx(_area(_ON) / _area(_FOOT))
    assert support.r == 0.3


@pytest.mark.parametrize("change, message", [
    ({"footprint_xy_m": [list(p) for p in _FOOT[::-1]]}, "counter-clockwise"),
    ({"on_counter_xy_m": [[0.2, 0.02], [0.3, 0.02], [0.3, 0.05]]}, "outside the footprint"),
    ({"on_counter_share": 0.9}, "differs"),
    ({"r": 0.95}, "below r"),
    ({"check_world_sha": "0" * 64}, "not the boardfit scene"),
    ({"frame": "scene_world"}, "robot_base"),
])
def test_a_bad_counter_support_is_rejected(tmp_path, change, message):
    with pytest.raises(P.BaseRejected, match=message):
        P.base_counter_support(_base_json(tmp_path, **change), centre=(0.0, 0.0), psi_deg=0.0, c_g=_POS)


@pytest.mark.parametrize("name", ["footprint_xy_m", "on_counter_xy_m"])
def test_a_transform_off_by_two_millimetres_is_rejected(tmp_path, name):
    path = _base_json(tmp_path)
    doc = json.loads(path.read_text())
    doc["counter_support"]["check_world"][name][0][0] += 0.002
    path.write_text(json.dumps(doc))
    with pytest.raises(P.BaseRejected, match=f"misses check_world {name}"):
        P.base_counter_support(path, centre=(0.0, 0.0), psi_deg=0.0, c_g=_POS)


def test_the_scene_file_must_be_the_boardfit_scene(tmp_path):
    scene = tmp_path / "scene.json"
    scene.write_text("{}")
    with pytest.raises(P.BaseRejected, match="sha256 is not the boardfit"):
        P.base_counter_support(_base_json(tmp_path), centre=(0.0, 0.0), psi_deg=0.0, c_g=_POS, scene_json=scene)


# ---- exact triangle-cell clipping (BG_PLACEMENT_RULE v1.3 §2, §3) ----
def _grid(n, cell):
    return -0.5, -0.5, n, n, cell


def test_the_exact_area_of_a_square_is_its_area_and_the_cells_inside_get_their_full_share():
    sq = np.array([[[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.2, 0.0]], [[0.0, 0.0, 0.0], [0.2, 0.2, 0.0], [0.0, 0.2, 0.0]]])
    x0, y0, nx, ny, cell = -0.05, -0.05, 6, 6, 0.05
    _, area = P.exact_cell_fields(sq, cell, x0, y0, nx, ny)
    assert area.sum() == pytest.approx(0.04, abs=1e-12)
    assert area[1, 1] == pytest.approx(cell * cell, abs=1e-12)  # the cell [0, 0.05] x [0, 0.05] lies inside


def test_the_exact_maximum_of_a_flat_triangle_is_its_height_and_a_wall_top_is_found():
    flat = np.array([[[0.0, 0.0, 0.3], [0.2, 0.0, 0.3], [0.0, 0.2, 0.3]]])
    zmax, _ = P.exact_cell_fields(flat, 0.05, -0.05, -0.05, 6, 6, need_area=False)
    assert zmax[1, 1] == pytest.approx(0.3)
    assert np.isinf(zmax[5, 5]) and zmax[5, 5] < 0  # no triangle reaches that cell
    # a vertical wall at x = 0.03 from z 0 to 0.2 (its top vertex inside the cell [0.025, 0.05] x [0.0, 0.05])
    wall = np.array([[[0.03, 0.01, 0.0], [0.03, 0.04, 0.0], [0.03, 0.02, 0.2]]])
    zmax_w, _ = P.exact_cell_fields(wall, 0.05, -0.05, -0.05, 6, 6, need_area=False)
    assert zmax_w[1, 1] == pytest.approx(0.2)


def test_the_exact_maximum_is_the_highest_point_of_a_tilted_triangle_inside_the_cell():
    # z = 0.5 x over the triangle (0,0), (0.2,0), (0.2,0.2). The cell [0.15, 0.2] x [0, 0.05] lies in it; its highest point
    # is the corner at x = 0.2, so z = 0.1 there (not at x = 0.15).
    tri = np.array([[[0.0, 0.0, 0.0], [0.2, 0.0, 0.1], [0.2, 0.2, 0.1]]])
    zmax, _ = P.exact_cell_fields(tri, 0.05, 0.0, 0.0, 6, 6, need_area=False)
    assert zmax[3, 0] == pytest.approx(0.1, abs=1e-9)


def _area_in_box(tri_xy, x0, y0, x1, y1):
    """The area of a triangle inside a box, by clipping the polygon against the box's four sides one at a time
    (Sutherland-Hodgman) and the shoelace formula: a reference apart from the module's candidate-vertex method."""
    poly = [tuple(p) for p in tri_xy]
    for axis, limit, sign in ((0, x0, 1), (0, x1, -1), (1, y0, 1), (1, y1, -1)):
        out = []
        for p, q in zip(poly, poly[1:] + poly[:1]):
            dp, dq = sign * (p[axis] - limit), sign * (q[axis] - limit)
            if dp >= 0:
                out.append(p)
            if (dp >= 0) != (dq >= 0):
                t = dp / (dp - dq)
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        poly = out
        if not poly:
            return 0.0
    return 0.5 * abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + poly[:1])))


def test_the_exact_area_equals_the_polygon_intersection_with_each_cell():
    assert _area_in_box([(0, 0), (2, 0), (0, 2)], 0, 0, 1, 1) == pytest.approx(1.0)  # the reference's own checks
    assert _area_in_box([(0, 0), (1, 0), (0, 1)], 0, 0, 1, 1) == pytest.approx(0.5)
    rng = np.random.default_rng(3)
    T = rng.uniform(0.0, 0.3, (40, 3, 3))
    T[:, :, 2] = 0.0
    x0, y0, cell = -0.02, -0.02, 0.05
    nx = ny = 8
    _, exact = P.exact_cell_fields(T, cell, x0, y0, nx, ny)
    ref = np.zeros((nx, ny))
    for tri in T:
        for ix in range(nx):
            for iy in range(ny):
                ref[ix, iy] += _area_in_box(tri[:, :2], x0 + ix * cell, y0 + iy * cell,
                                            x0 + (ix + 1) * cell, y0 + (iy + 1) * cell)
    assert ref.sum() > 0.1 and np.abs(exact - ref).max() < 1e-12


def test_the_exact_fields_are_the_same_on_every_run():
    rng = np.random.default_rng(4)
    T = rng.uniform(0.0, 0.3, (60, 3, 3))
    a = P.exact_cell_fields(T, 0.01, 0.0, 0.0, 40, 40)
    b = P.exact_cell_fields(T, 0.01, 0.0, 0.0, 40, 40)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


# ---- the work volume's band (h + 5 mm, h + 0.40] (V), on synthetic triangles, h = 0 ----
def _quad(a, b, c, d):
    return [[a, b, c], [a, c, d]]


def _plate(z, xy=(0.20, 0.26, -0.05, 0.05)):
    """A flat plate at height z. At the default xy it lies off the board's footprint (x up to 0.168) and inside the work
    volume's 0.10 m margin, so only V tells the cases apart."""
    x0, x1, y0, y1 = xy
    return _quad((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))


def _solid(z0, z1, xy=(0.20, 0.26, -0.05, 0.05)):
    """A box with its top and four side faces, from z0 to z1."""
    x0, x1, y0, y1 = xy
    tris = _plate(z1, xy)
    ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]):
        tris += _quad((ax, ay, z0), (bx, by, z0), (bx, by, z1), (ax, ay, z1))
    return tris


def _v_bad(monkeypatch, extra, w_top=None):
    """V_bad_cells at the board centre (0, 0) on a 2 m floor at z 0 with ``extra`` triangles added."""
    T = np.array(_quad((-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)) + list(extra), dtype=float)
    monkeypatch.setattr(P, "load_triangles", lambda usd, pose=None: (T, None, 0))
    bg = P.Background.measure("synthetic", control.CAMERA, ref_xy=(0.0, 0.0), yaw_deg=0.0, board=(0.0, 0.0),
                              **({} if w_top is None else {"w_top": w_top}))
    assert abs(bg.surf.h) < 1e-4  # the floor is the surface
    return P.conditions(bg, (0.0, 0.0), 0.0)["V_bad_cells"]


needs_camera = pytest.mark.skipif(not Path(control.CAMERA).exists(), reason="the camera file is not on this machine")


@needs_camera
def test_v_is_clear_on_the_bare_floor(monkeypatch):
    assert _v_bad(monkeypatch, []) == 0


@needs_camera
@pytest.mark.parametrize("top", [0.20, 0.39, 0.41, 1.0])
def test_v_a_solid_standing_on_the_floor_fails_even_when_its_top_is_above_the_band(monkeypatch, top):
    assert _v_bad(monkeypatch, _solid(0.0, top)) > 0  # its sides cross the band


@needs_camera
def test_v_band_lower_end_is_open_plate_4mm_passes_6mm_fails(monkeypatch):
    assert _v_bad(monkeypatch, _plate(0.004)) == 0
    assert _v_bad(monkeypatch, _plate(0.006)) > 0


def test_v_band_lower_end_is_open_the_value_at_exactly_5mm_does_not_count():
    h = 0.123
    assert P.raised_cells(np.array([h + P.RAISED]), h) == 0
    assert P.raised_cells(np.array([np.nextafter(h + P.RAISED, np.inf)]), h) == 1
    assert P.RAISED == 0.005 and P.W_HEIGHT == 0.40  # W_HEIGHT is the default work top (v1.4: the least)
    assert inspect.signature(P.Background.measure).parameters["w_top"].default == P.W_HEIGHT


@needs_camera
def test_v_band_upper_end_is_closed_plate_bottom_039_fails_041_passes(monkeypatch):
    # a floating shelf: its bottom face is the part nearest the floor
    assert _v_bad(monkeypatch, _solid(0.39, 0.55)) > 0
    assert _v_bad(monkeypatch, _solid(0.41, 0.55)) == 0


@needs_camera
def test_v_band_upper_end_is_closed_a_plate_at_exactly_040_fails(monkeypatch):
    assert _v_bad(monkeypatch, _plate(0.40)) > 0


@needs_camera
@pytest.mark.parametrize("w_top", [None, 0.40], ids=["default", "w_top_040"])
@pytest.mark.parametrize("extra", [_solid(0.45, 0.60), _plate(1.0)], ids=["shelf_045_060", "plate_1m"])
def test_v_a_surface_only_above_the_band_passes(monkeypatch, extra, w_top):
    assert _v_bad(monkeypatch, extra, w_top) == 0


# ---- the work top of rule v1.4: max(0.40, the arm's top + 0.05) ----

@needs_camera
def test_v_a_shelf_over_040_fails_once_the_work_top_reaches_it(monkeypatch):
    shelf = _solid(0.42, 0.60)
    assert _v_bad(monkeypatch, shelf, 0.40) == 0
    assert _v_bad(monkeypatch, shelf, 0.45) > 0
    assert _v_bad(monkeypatch, _plate(0.45), 0.45) > 0, "the upper end is closed at the new top too"
    assert _v_bad(monkeypatch, _plate(0.451), 0.45) == 0


@pytest.mark.parametrize("arm, want", [(0.42, 0.47), (0.35, 0.40), (0.30, 0.40), (0.351, 0.401), (0.999, 1.049)])
def test_the_work_top_is_the_arms_top_and_5_cm_or_040(arm, want):
    w_top, source, key = P.work_top({"arm_top_z_above_counter_m": arm})
    assert w_top == pytest.approx(want, abs=1e-12) and source == "arm_top_z_above_counter_m + 0.05" and key == arm


def test_without_the_key_the_work_top_is_040_and_says_so():
    assert P.work_top({"pos_m": [0, 0, 0]}) == (0.40, "기본값(키 없음)", None)


@pytest.mark.parametrize("value", [-1.0, 0.0, float("nan"), float("inf"), 1.0, 1.2, "0.4", True, None, [0.4]])
def test_a_bad_arm_top_rejects_the_base(value):
    with pytest.raises(P.BaseRejected, match="arm_top_z_above_counter_m"):
        P.work_top({"arm_top_z_above_counter_m": value})


def test_the_cell_maximum_of_a_triangle_across_the_limit_is_the_hand_value():
    # z = x over the triangle (0,0), (1,0), (0,1), cut at z 0.42. Cells of 0.05 along y in [0, 0.05]:
    # [0.35, 0.40] reaches x = 0.40, so z 0.40; [0.40, 0.45] holds the cut, so z 0.42 (its corners at x 0.45 are above);
    # [0.45, 0.50] and beyond have no surface at or below the limit.
    tri = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]])
    zmax, _ = P.exact_cell_fields(tri, 0.05, 0.0, 0.0, 20, 20, zlimit=0.42, need_area=False)
    assert zmax[7, 0] == pytest.approx(0.40, abs=1e-12)
    assert zmax[8, 0] == pytest.approx(0.42, abs=1e-12)
    assert np.isneginf(zmax[9, 0]) and np.isneginf(zmax[15, 0])


def test_clipping_keeps_the_part_below_the_limit():
    # the triangle (0,0,0), (1,0,0), (0,1,1) cut at z 0.5 keeps y <= 0.5: a trapezium of xy area 0.375
    T = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]])
    C = P.clip_below(T, 0.5)
    area = sum(0.5 * abs((t[1, 0] - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[2, 0] - t[0, 0]) * (t[1, 1] - t[0, 1])) for t in C)
    assert C[:, :, 2].max() == pytest.approx(0.5, abs=1e-12) and area == pytest.approx(0.375, abs=1e-12)
    assert np.array_equal(P.clip_below(T, 2.0), T) and len(P.clip_below(T, -1.0)) == 0


# ---- the on-counter polygon on the footprint's edge: research 1's base v9b3 ----
V9B3 = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/placement/v9b3_robot_base_20261130_220854.json'))
# the values of that file that the loader reads (a copy, so that the test runs where the file is not)
_V9B3_COPY = {
    "pos_m": [-0.2759613481424469, -0.17957445768112706, 0.0853], "yaw_rad": -0.18364014726046474,
    "counter_support": {
        "frame": "robot_base", "r": 0.5, "on_counter_share": 0.706529626715023, "edge_estimated": True,
        "footprint_xy_m": [[-0.05, -0.0107], [0.05, -0.0107], [0.05, 0.0566], [-0.05, 0.0566]],
        "on_counter_xy_m": [[-0.05000000000000002, 0.0566], [-0.049999999999999954, -0.002062055439280867],
                            [0.05, 0.02016316768343876], [0.05000000000000001, 0.05659999999999999]],
        "check_world": {
            "scene_json_sha256": "b9173cb056106e9a35c0f31db1f185b7c34e12034e6748e311898c60d4b82d9b",
            "footprint_xy_m": [[-0.32707454619267406, -0.1809640565722642], [-0.2287559979998515, -0.199225028103254],
                               [-0.21646636415949536, -0.13305664516948437], [-0.314784912352318, -0.11479567363849458]],
            "on_counter_xy_m": [[-0.314784912352318, -0.11479567363849458], [-0.32549717359557845, -0.17247135488646426],
                                [-0.2231200837356171, -0.1688808097105806], [-0.21646636415949536, -0.13305664516948437]]}}}


def _v9b3_path(tmp_path):
    if V9B3.exists():
        doc = json.loads(V9B3.read_text())
        for key in ("pos_m", "yaw_rad"):
            assert doc[key] == _V9B3_COPY[key]
        for key, value in _V9B3_COPY["counter_support"].items():
            assert doc["counter_support"][key] == value, key
        return V9B3
    path = tmp_path / "v9b3_copy.json"
    path.write_text(json.dumps(_V9B3_COPY))
    return path


def test_research_1s_base_v9b3_with_points_on_the_footprint_edge_is_accepted(tmp_path):
    support = P.base_counter_support(_v9b3_path(tmp_path), centre=(0.0, 0.0), psi_deg=0.0)
    assert support.share == pytest.approx(0.706529626715023, abs=1e-9)


def _shifted_base(tmp_path, dx):
    """The synthetic base with the on-counter polygon's left side moved to x = -0.05 - dx (outside the footprint by dx)."""
    on = [(-0.05 - dx, 0.02), _ON[1], _ON[2], (-0.05 - dx, 0.0566)]
    path = _base_json(tmp_path, on_counter_xy_m=[list(p) for p in on], on_counter_share=_area(on) / _area(_FOOT))
    doc = json.loads(path.read_text())
    doc["counter_support"]["check_world"]["on_counter_xy_m"] = [list(_world(p)) for p in on]
    path.write_text(json.dumps(doc))
    return path


def test_a_point_1e_16_m_outside_the_footprint_is_on_its_edge_and_accepted(tmp_path):
    assert -0.05 - 1e-16 < -0.05  # the shift survives the float
    P.base_counter_support(_shifted_base(tmp_path, 1e-16), centre=(0.0, 0.0), psi_deg=0.0, c_g=_POS)


def test_a_point_1_mm_outside_the_footprint_is_rejected(tmp_path):
    with pytest.raises(P.BaseRejected, match="outside the footprint"):
        P.base_counter_support(_shifted_base(tmp_path, 0.001), centre=(0.0, 0.0), psi_deg=0.0, c_g=_POS)


def test_a_straight_vertex_on_an_edge_of_the_on_counter_polygon_is_accepted(tmp_path):
    on = [_ON[0], (0.0, 0.02), _ON[1], _ON[2], _ON[3]]  # a fifth point on the straight lower side
    path = _base_json(tmp_path, on_counter_xy_m=[list(p) for p in on])
    doc = json.loads(path.read_text())
    doc["counter_support"]["check_world"]["on_counter_xy_m"] = [list(_world(p)) for p in on]
    path.write_text(json.dumps(doc))
    P.base_counter_support(path, centre=(0.0, 0.0), psi_deg=0.0, c_g=_POS)


# ---- the support's place in the background frame, taken back to the world by the other route ----
@pytest.mark.parametrize("psi", [0.0, 90.0, 180.0, 270.0])
@pytest.mark.parametrize("cstar", [(0.0, 0.0), (0.35, -0.20)])
def test_the_support_goes_back_to_the_bases_world_points_through_the_background_pose(tmp_path, psi, cstar):
    # background_pose is the pose the placed background gets (p_world = R_new p + t_new), written apart from
    # base_counter_support: the pedestal and the on-top polygon, found in the background frame for the board at c*, must
    # land on the base file's own world points, in the same order.
    path = _v9b3_path(tmp_path)
    check = json.loads(path.read_text())["counter_support"]["check_world"]
    support = P.base_counter_support(path, centre=cstar, psi_deg=psi)
    R_new, t_new = P.background_pose(psi, np.eye(3), np.zeros(3), np.asarray(cstar), np.asarray(P.BOARDFIT_C_G), 0.0)
    for points, key in ((support.pedestal, "footprint_xy_m"), (support.on_top, "on_counter_xy_m")):
        p = np.c_[points, np.zeros(len(points))]
        world = (p @ R_new.T + t_new)[:, :2]
        assert np.abs(world - np.asarray(check[key])).max() < 1e-9, key
