# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the scene's static surfaces (scripts/elrobot/twoarm/scene_surfaces.py; coder 1, 2026-11-14). The pure
tests (the outside approximations of the round primitives, numpy only) run anywhere. The stage tests use in-memory USD
stages and need pxr: they skip where pxr is absent and run in simfoundry-editor. They cover the world coordinates, the
instance proxies, visibility and purpose, the excluded subtrees, metres per unit, the unsupported gprims, the record's
keys and aabb_m, and its json."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import scene_surfaces as ss  # noqa: E402

COS32 = math.cos(math.pi / ss.SEGMENTS)


def _planes_distance(tris):
    """The distance from the origin of every triangle's plane (unsigned), for triangles given as (n, 3, 3)."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    return np.abs(np.einsum("ij,ij->i", n, tris[:, 0]))


# ------------------------------------------------------------------------------- the outside approximations (pure, numpy only)
def test_the_sphere_factor_puts_every_triangle_plane_at_least_the_radius_from_the_centre():
    T, factor = ss._unit_sphere()
    assert np.all(_planes_distance(T) * factor >= 1.0 - 1e-12)
    assert factor > 1.0 / COS32  # the 32-gon rule alone is not enough for a lat-long sphere: its triangles span more than one azimuth step


def test_a_sphere_is_outside_its_radius_at_every_vertex():
    tris = ss._sphere(2.0)
    assert len(tris) == 960  # 16 x 32 x 2 less the 64 degenerate half quads at the poles
    assert np.all(np.linalg.norm(tris.reshape(-1, 3), axis=1) >= 2.0)


def test_a_cylinder_side_is_outside_its_radius_and_its_caps_are_at_half_its_height():
    r, h = 0.3, 1.2
    tris = np.asarray(ss._cylinder(r, h), dtype=float).reshape(-1, 3, 3)
    flat = tris.reshape(-1, 3)
    assert flat[:, 2].max() == pytest.approx(h / 2) and flat[:, 2].min() == pytest.approx(-h / 2)
    sides = tris[np.ptp(tris[:, :, 2], axis=1) > 1e-9]
    assert len(sides) == 2 * ss.SEGMENTS
    for t in sides:  # a side plane is vertical: its distance from the axis is its distance from the origin in the xy plane
        n = np.cross(t[1] - t[0], t[2] - t[0])
        assert abs(n[2]) < 1e-12
        assert abs(np.dot(n[:2], t[0][:2])) / np.linalg.norm(n[:2]) >= r - 1e-12


def test_a_cone_has_its_base_at_minus_half_height_and_its_apex_at_plus_half_height():
    r, h = 0.3, 1.2
    flat = np.asarray(ss._cone(r, h), dtype=float).reshape(-1, 3)
    assert flat[:, 2].min() == pytest.approx(-h / 2) and flat[:, 2].max() == pytest.approx(h / 2)
    base = flat[np.isclose(flat[:, 2], -h / 2)]
    corners = base[np.linalg.norm(base[:, :2], axis=1) > 1e-9]  # the base cap's fan centre is on the axis; its corners are the polygon
    assert np.all(np.linalg.norm(corners[:, :2], axis=1) >= r - 1e-12)  # the base polygon's corners are outside the base circle


def test_a_capsule_reaches_its_cylinder_half_height_plus_the_caps_and_stays_outside_the_radius():
    r, h = 0.3, 1.2
    _, factor = ss._unit_sphere()
    flat = np.asarray(ss._capsule(r, h), dtype=float).reshape(-1, 3)
    assert flat[:, 2].max() == pytest.approx(h / 2 + r * factor, abs=1e-9)
    assert flat[:, 2].min() == pytest.approx(-(h / 2 + r * factor), abs=1e-9)
    assert r * factor * COS32 >= r  # the prism's edges lie outside the cylinder
    prism = flat[np.abs(flat[:, 2]) <= h / 2 + 1e-12]
    assert np.all(np.linalg.norm(prism[:, :2], axis=1) >= r * factor * COS32 - 1e-12)  # the prism's corners are at its circumradius
    caps = flat[np.abs(flat[:, 2]) > h / 2 + 1e-12]
    centres = np.stack([np.zeros(len(caps)), np.zeros(len(caps)), np.sign(caps[:, 2]) * h / 2], axis=1)
    assert np.all(np.linalg.norm(caps - centres, axis=1) >= r - 1e-12)  # each cap point is outside the sphere about its own centre


def test_the_axis_turns_a_primitive_so_that_its_height_follows_the_usd_axis():
    tris = ss._cylinder(0.3, 1.2)
    for axis, index in (("X", 0), ("Y", 1), ("Z", 2)):
        moved = ss._along(axis, tris).reshape(-1, 3)
        assert moved[:, index].max() == pytest.approx(0.6) and moved[:, index].min() == pytest.approx(-0.6)


# ------------------------------------------------------------------------------------------ the stage tests (pxr, in-memory stages)
@pytest.fixture
def pxr_modules():
    pytest.importorskip("pxr")
    from pxr import Gf, Sdf, Usd, UsdGeom
    return Gf, Sdf, Usd, UsdGeom


def _stage(modules, metres=1.0):
    _, _, Usd, UsdGeom = modules
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, metres)
    UsdGeom.Xform.Define(stage, "/World")
    return stage


def _entry(record, path):
    return next(item for item in record["read"] if item["path"] == path)


def test_a_scaled_cube_is_read_at_its_world_coordinates_and_its_aabb_is_its_vertices_extremes(pxr_modules):
    Gf, _, _, UsdGeom = pxr_modules
    stage = _stage(pxr_modules)
    cube = UsdGeom.Cube.Define(stage, "/World/cube")
    cube.GetSizeAttr().Set(2.0)
    UsdGeom.Xformable(cube.GetPrim()).AddScaleOp().Set(Gf.Vec3f(2, 1, 1))
    soups, record = ss.read_surfaces(stage, "/World")
    verts = soups["/World/cube"].reshape(-1, 3)
    assert np.allclose(verts.min(axis=0), [-2, -1, -1]) and np.allclose(verts.max(axis=0), [2, 1, 1])
    item = _entry(record, "/World/cube")
    assert np.allclose(item["aabb_m"][0], verts.min(axis=0)) and np.allclose(item["aabb_m"][1], verts.max(axis=0))  # the review's line
    assert item["triangles"] == 12 and item["closed"] is True and item["type"] == "Cube"


def test_a_translated_closed_box_mesh_is_read_where_it_stands_and_is_watertight(pxr_modules):
    Gf, _, _, UsdGeom = pxr_modules
    stage = _stage(pxr_modules)
    mesh = UsdGeom.Mesh.Define(stage, "/World/box")
    pts = [(sx * 0.5, sy * 0.5, sz * 0.5) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    mesh.GetPointsAttr().Set(pts)
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh.GetFaceVertexCountsAttr().Set([4] * 6)
    mesh.GetFaceVertexIndicesAttr().Set([i for f in faces for i in f])
    UsdGeom.Xformable(mesh.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(1, 2, 3))
    soups, record = ss.read_surfaces(stage, "/World")
    item = _entry(record, "/World/box")
    assert item["aabb_m"] == [[0.5, 1.5, 2.5], [1.5, 2.5, 3.5]] and item["triangles"] == 12 and item["closed"] is True


def test_an_open_mesh_is_not_watertight_and_a_plane_is_not_closed(pxr_modules):
    _, _, _, UsdGeom = pxr_modules
    stage = _stage(pxr_modules)
    quad = UsdGeom.Mesh.Define(stage, "/World/quad")
    quad.GetPointsAttr().Set([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    quad.GetFaceVertexCountsAttr().Set([4])
    quad.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
    UsdGeom.Plane.Define(stage, "/World/plane")
    _, record = ss.read_surfaces(stage, "/World")
    assert _entry(record, "/World/quad")["triangles"] == 2 and _entry(record, "/World/quad")["closed"] is False  # a quad is split in two
    assert _entry(record, "/World/plane")["triangles"] == 2 and _entry(record, "/World/plane")["closed"] is False


def test_an_instanceable_reference_is_read_through_its_instance_proxies(pxr_modules):
    _, Sdf, Usd, UsdGeom = pxr_modules
    stage = _stage(pxr_modules)
    UsdGeom.Xform.Define(stage, "/Asset")
    UsdGeom.Cube.Define(stage, "/Asset/c").GetSizeAttr().Set(1.0)
    inst = UsdGeom.Xform.Define(stage, "/World/inst")
    inst.GetPrim().GetReferences().AddInternalReference(Sdf.Path("/Asset"))
    inst.GetPrim().SetInstanceable(True)
    soups, record = ss.read_surfaces(stage, "/World")
    assert "/World/inst/c" in soups
    plain = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath("/World")) if p.IsA(UsdGeom.Gprim)]
    assert "/World/inst/c" not in plain  # a plain traversal does not see inside an instance: that is why the reader follows the proxies


def test_an_invisible_prim_and_a_prim_under_an_invisible_group_are_not_read(pxr_modules):
    _, _, _, UsdGeom = pxr_modules
    stage = _stage(pxr_modules)
    hidden = UsdGeom.Cube.Define(stage, "/World/hidden")
    hidden.GetVisibilityAttr().Set("invisible")
    group = UsdGeom.Xform.Define(stage, "/World/group")
    group.GetVisibilityAttr().Set("invisible")
    UsdGeom.Cube.Define(stage, "/World/group/child")
    UsdGeom.Cube.Define(stage, "/World/shown")
    soups, _ = ss.read_surfaces(stage, "/World")
    assert set(soups) == {"/World/shown"}


def test_a_guide_purpose_is_not_read_unless_it_is_asked_for(pxr_modules):
    _, _, _, UsdGeom = pxr_modules
    stage = _stage(pxr_modules)
    UsdGeom.Imageable(UsdGeom.Cube.Define(stage, "/World/guide").GetPrim()).GetPurposeAttr().Set("guide")
    UsdGeom.Cube.Define(stage, "/World/plain")
    assert set(ss.read_surfaces(stage, "/World")[0]) == {"/World/plain"}
    assert set(ss.read_surfaces(stage, "/World", purposes=("default", "render", "guide"))[0]) == {"/World/plain", "/World/guide"}


def test_an_excluded_subtree_is_left_out_and_a_sibling_that_only_starts_the_same_is_not(pxr_modules):
    _, _, _, UsdGeom = pxr_modules
    stage = _stage(pxr_modules)
    UsdGeom.Xform.Define(stage, "/World/robot")
    UsdGeom.Cube.Define(stage, "/World/robot/link")
    UsdGeom.Cube.Define(stage, "/World/robotX")
    soups, record = ss.read_surfaces(stage, "/World", exclude_prefixes=("/World/robot",))
    assert set(soups) == {"/World/robotX"}
    assert record["exclude_prefixes"] == ["/World/robot"]


def test_metres_per_unit_scale_the_triangles_and_the_record_says_so(pxr_modules):
    _, _, _, UsdGeom = pxr_modules
    stage = _stage(pxr_modules, metres=0.01)
    UsdGeom.Cube.Define(stage, "/World/cube").GetSizeAttr().Set(2.0)
    soups, record = ss.read_surfaces(stage, "/World")
    assert record["meters_per_unit"] == 0.01
    assert _entry(record, "/World/cube")["aabb_m"] == [[-0.01, -0.01, -0.01], [0.01, 0.01, 0.01]]
    assert np.allclose(soups["/World/cube"].reshape(-1, 3).max(axis=0), 0.01)


def test_an_unsupported_gprim_is_recorded_as_skipped_with_its_type(pxr_modules):
    _, _, _, UsdGeom = pxr_modules
    stage = _stage(pxr_modules)
    UsdGeom.BasisCurves.Define(stage, "/World/curves")
    soups, record = ss.read_surfaces(stage, "/World")
    assert soups == {} and record["read"] == []
    assert record["skipped"] == [{"path": "/World/curves", "reason": "unsupported gprim type BasisCurves"}]


def test_the_round_primitives_are_read_outside_their_radius_on_the_stage(pxr_modules):
    _, _, _, UsdGeom = pxr_modules
    stage = _stage(pxr_modules)
    UsdGeom.Sphere.Define(stage, "/World/sphere").GetRadiusAttr().Set(0.5)
    cyl = UsdGeom.Cylinder.Define(stage, "/World/cyl")
    cyl.GetRadiusAttr().Set(0.3)
    cyl.GetHeightAttr().Set(1.2)
    cap = UsdGeom.Capsule.Define(stage, "/World/cap")
    cap.GetRadiusAttr().Set(0.3)
    cap.GetHeightAttr().Set(1.2)
    cone = UsdGeom.Cone.Define(stage, "/World/cone")
    cone.GetRadiusAttr().Set(0.3)
    cone.GetHeightAttr().Set(1.2)
    cone.GetAxisAttr().Set("X")
    soups, record = ss.read_surfaces(stage, "/World")
    sphere = soups["/World/sphere"].reshape(-1, 3)
    assert np.all(np.linalg.norm(sphere, axis=1) >= 0.5)
    assert _entry(record, "/World/cyl")["aabb_m"][1][2] == pytest.approx(0.6)
    assert _entry(record, "/World/cap")["aabb_m"][1][2] == pytest.approx(0.6 + 0.3 * ss._unit_sphere()[1], abs=1e-9)
    cone_box = np.asarray(_entry(record, "/World/cone")["aabb_m"])
    assert cone_box[0][0] == pytest.approx(-0.6) and cone_box[1][0] == pytest.approx(0.6)  # the axis is X: the height runs along x
    assert _entry(record, "/World/cone")["closed"] is True


def test_the_record_has_the_keys_the_review_reads_and_it_is_plain_json(pxr_modules):
    _, _, _, UsdGeom = pxr_modules
    stage = _stage(pxr_modules)
    UsdGeom.Cube.Define(stage, "/World/cube")
    UsdGeom.BasisCurves.Define(stage, "/World/curves")
    _, record = ss.read_surfaces(stage, "/World", exclude_prefixes=("/World/nothing",))
    assert set(record) == {"read", "skipped", "meters_per_unit", "root_path", "exclude_prefixes"}
    assert set(record["read"][0]) == {"path", "type", "triangles", "closed", "aabb_m"}
    assert record["root_path"] == "/World"
    json.dumps(record)


def test_a_missing_root_is_refused(pxr_modules):
    stage = _stage(pxr_modules)
    with pytest.raises(ValueError, match="no prim at /Nowhere"):
        ss.read_surfaces(stage, "/Nowhere")


def test_every_solid_primitive_is_watertight_as_its_record_says_it_is_closed():
    solids = {"sphere": ss._sphere(0.5), "cylinder": ss._cylinder(0.3, 1.2), "cone": ss._cone(0.3, 1.2),
              "capsule": ss._capsule(0.3, 1.2), "cube": ss._cube(1.0)}
    for name, tris in solids.items():
        assert ss._watertight(np.asarray(tris, dtype=float).reshape(-1, 3, 3)), name  # the caps meet the sides with no open edge


def test_a_gprim_with_no_triangles_is_skipped_with_that_reason_and_never_read(pxr_modules):
    from pxr import Vt

    _, _, _, UsdGeom = pxr_modules
    stage = _stage(pxr_modules)
    empty = UsdGeom.Mesh.Define(stage, "/World/empty")  # no points and no faces
    empty.GetPointsAttr().Set(Vt.Vec3fArray())
    empty.GetFaceVertexCountsAttr().Set(Vt.IntArray())
    empty.GetFaceVertexIndicesAttr().Set(Vt.IntArray())
    UsdGeom.Mesh.Define(stage, "/World/bare")  # nothing authored at all
    UsdGeom.Cube.Define(stage, "/World/cube")
    soups, record = ss.read_surfaces(stage, "/World")
    assert set(soups) == {"/World/cube"}
    assert {"path": "/World/empty", "reason": "no triangles"} in record["skipped"]
    assert {"path": "/World/bare", "reason": "no triangles"} in record["skipped"]
    assert [item["path"] for item in record["read"]] == ["/World/cube"]
