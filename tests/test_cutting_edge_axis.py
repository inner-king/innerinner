# SPDX-License-Identifier: Apache-2.0
"""The edge a cut is measured along (cut_checks.edge_direction): a knife's declared edge_axis is the edge; the longest axis of its blade
vertices is only the fallback, and it is wrong for a blade that narrows toward its tip (CUTTING_ko.md section 1).

The v4 knife's 64 collision vertices tilt their longest axis 6.93 deg below the straight edge. A cut of the 30 mm tofu box along that
tilt measured 94.78 mm across a 91.836 mm side, because the line climbs the box's height. These checks cover the spec's S1 to S4:
S1 the real v4 blade on a 91.836 x 96.315 x 30 mm box at 22, 26 and 30 mm (skipped when the collider file is absent); S2 the box yawed
10 deg either way; S3 a 40 mm cylinder of 24 sides cut across its axis (the cucumber stand-in), which may move only by the polygon's
sagitta; S4 the declared edge against the straight edge of knife_meshes(), and the source of a knife without a declaration."""

import hashlib, os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from simfoundry.cutting import cut_checks, cylinder_asset, geometry as geo, knife_asset

V4_COLLIDERS = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/jaw_colliders_20261114/usd_colliders_right.npz'))
V4_KEY = "knife_wrist_link__col0_points_link"  # the v4 blade's collision vertices, col0 of knife_wrist_link, in its link frame
V4_SHA256_PREFIX = "dd70c0e2a816"
BOX_MM = (96.315, 91.836, 30.0)  # x, y, z: the 91.836 mm side is y, and the knife's straight edge runs along it
TURN_Z_90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # knife link x -> world y; link y (blade normal) -> world -x


def _v4_points():
    """The v4 blade's 64 vertices, or None when the collider file is not on this machine (its sha256 is checked)."""
    if not V4_COLLIDERS.exists():
        return None
    raw = V4_COLLIDERS.read_bytes()
    assert hashlib.sha256(raw).hexdigest().startswith(V4_SHA256_PREFIX), "the collider file is not the one the spec names"
    with np.load(V4_COLLIDERS, allow_pickle=False) as z:
        return np.asarray(z[V4_KEY], dtype=np.float64)


def _box_points(size_mm, yaw_deg=0.0):
    """The eight corners of a box standing on z = 0, with sides size_mm (x, y, z), turned by yaw_deg about z; in metres."""
    s = np.asarray(size_mm, dtype=float) / 1000.0
    corners = np.array([[x, y, z] for x in (-s[0] / 2, s[0] / 2) for y in (-s[1] / 2, s[1] / 2) for z in (0.0, s[2])])
    a = np.radians(yaw_deg)
    R = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    return corners @ R.T


def _width_mm(points, edge_link, normal_link, R, cut_x_m):
    """The section width [mm] of a box (or any hull) by the blade's plane at x = cut_x_m, measured along the edge.

    The knife is placed by R (link frame to world); its blade's mid-plane has the normal R @ normal_link and sits at x = cut_x_m.
    """
    plane = geo.Plane.make(np.array([cut_x_m, 0.0, 0.0]), R @ normal_link)
    return 1000.0 * geo.section_extent([SimpleNamespace(points=points)], plane, R @ edge_link)


# --------------------------------------------------------------------------------------------- the declaration and its validation
def test_the_v4_knife_declares_its_straight_edge_along_its_link_x():
    assert knife_asset.CUTTING_SPEC == {"role": "knife", "blade": "blade", "edge_axis": (1.0, 0.0, 0.0)}


def test_a_declared_edge_is_taken_as_given_normalized_and_keeps_its_sign():
    edge, source = cut_checks.edge_direction(None, declared=[0.0, -2.0, 0.0])
    assert source == "declared" and np.allclose(edge, [0.0, -1.0, 0.0])


@pytest.mark.parametrize("bad", [(0.0, 0.0, 0.0), (1.0, 0.0), (1.0, float("nan"), 0.0), (float("inf"), 0.0, 0.0), "x-axis"])
def test_a_bad_declaration_is_refused(bad):
    with pytest.raises(ValueError):
        cut_checks.edge_direction(np.zeros((4, 3)), declared=bad)


def test_a_knife_without_a_declaration_falls_back_to_the_longest_axis_and_says_pca():
    V, _ = knife_asset.knife_meshes()["blade"]
    edge, source = cut_checks.edge_direction(V)
    assert source == "pca" and np.allclose(edge, cut_checks.blade_edge_direction(V))


# ------------------------------------------------------------------------------------------------------------------------ S1
@pytest.mark.skipif(not V4_COLLIDERS.exists(), reason="the v4 collider file is not on this machine")
@pytest.mark.parametrize("cut_mm", [22.0, 26.0, 30.0])
def test_s1_the_declared_edge_gives_the_box_side_for_the_real_v4_blade_at_three_cut_positions(cut_mm):
    points = _v4_points()
    normal = geo.blade_plane_from_points(points)[0].normal
    box = _box_points(BOX_MM)
    declared, source = cut_checks.edge_direction(points, knife_asset.CUTTING_SPEC["edge_axis"])
    assert source == "declared"
    assert _width_mm(box, declared, normal, TURN_Z_90, cut_mm / 1000.0) == pytest.approx(91.836, abs=0.1)
    # the fallback on the same vertices is the bug: the tilted longest axis reads the box's height into the width (94.78 mm)
    tilted, source = cut_checks.edge_direction(points)
    assert source == "pca"
    assert _width_mm(box, tilted, normal, TURN_Z_90, cut_mm / 1000.0) > 94.7


# ------------------------------------------------------------------------------------------------------------------------ S2
@pytest.mark.parametrize("yaw_deg", [10.0, -10.0])
def test_s2_a_box_yawed_ten_degrees_gives_the_side_over_the_cosine_of_the_yaw(yaw_deg):
    normal = np.array([0.0, 1.0, 0.0])  # the v4 blade's normal in its link frame (see S1)
    width = _width_mm(_box_points(BOX_MM, yaw_deg), np.array([1.0, 0.0, 0.0]), normal, TURN_Z_90, 0.026)
    assert width == pytest.approx(91.836 / np.cos(np.radians(10.0)), abs=0.1)


# ------------------------------------------------------------------------------------------------------------------------ S3
# The knife cuts a cucumber horizontally: its blade normal (link y) is world z, its edge (link x) is world x, its spine (link z) is -y.
KNIFE_TO_HORIZONTAL_CUT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def _cucumber_widths(points):
    """The old (longest axis) and the new (declared) section widths [mm] of a 40 mm cylinder cut across its axis, and the polygon's
    sagitta [mm] (the most a 24-sided section can move with the direction): D * (1 - cos(pi / SEGMENTS))."""
    V, _ = cylinder_asset.cylinder_mesh()
    normal = geo.blade_plane_from_points(points)[0].normal
    plane = geo.Plane.make(np.zeros(3), KNIFE_TO_HORIZONTAL_CUT @ normal)  # the plane across the cylinder's axis (z = 0)
    hulls = [SimpleNamespace(points=V)]
    old_edge, _ = cut_checks.edge_direction(points)
    new_edge, _ = cut_checks.edge_direction(points, knife_asset.CUTTING_SPEC["edge_axis"])
    old = 1000.0 * geo.section_extent(hulls, plane, KNIFE_TO_HORIZONTAL_CUT @ old_edge)
    new = 1000.0 * geo.section_extent(hulls, plane, KNIFE_TO_HORIZONTAL_CUT @ new_edge)
    sagitta = 1000.0 * 2 * cylinder_asset.CUCUMBER_RADIUS * (1 - np.cos(np.pi / cylinder_asset.SEGMENTS))
    return old, new, sagitta


@pytest.mark.skipif(not V4_COLLIDERS.exists(), reason="the v4 collider file is not on this machine")
def test_s3_a_cucumber_section_moves_no_more_than_the_polygon_sagitta_for_the_v4_blade():
    old, new, sagitta = _cucumber_widths(_v4_points())
    assert new == pytest.approx(40.0, abs=1e-6)  # the declared edge is a vertex direction of the 24-gon: the full diameter
    assert 0.0 < abs(old - new) <= sagitta + 1e-9  # the old direction is off the vertex direction, by no more than the sagitta


def test_s3_the_same_bound_holds_for_the_knife_mesh_blade_without_the_collider_file():
    V, _ = knife_asset.knife_meshes()["blade"]
    old, new, sagitta = _cucumber_widths(V)
    assert new == pytest.approx(40.0, abs=1e-6)
    assert abs(old - new) <= sagitta + 1e-9


# ------------------------------------------------------------------------------------------------------------------------ S4
def test_s4_the_declared_edge_is_parallel_to_the_straight_edge_of_knife_meshes_within_a_hundredth_of_a_degree():
    V, _ = knife_asset.knife_meshes()["blade"]
    straight = V[np.abs(V[:, 2]) < 1e-12]  # the edge at z = 0, from the bolster to 60 % of the blade
    assert len(straight) >= 4
    c = straight - straight.mean(axis=0)
    _, vecs = np.linalg.eigh(c.T @ c)
    along = vecs[:, -1]
    declared, source = cut_checks.edge_direction(V, knife_asset.CUTTING_SPEC["edge_axis"])
    assert source == "declared"
    angle = np.degrees(np.arccos(min(1.0, abs(float(along @ declared)))))
    assert angle <= 0.01


# ------------------------------------------------------------------------------------------- the force run before a cut (optional)
def test_force_steps_before_cut_counts_the_positive_run_that_ends_at_the_decision():
    forces = [0.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0]
    assert cut_checks.forces_run_before(forces, 6) == 3
    assert cut_checks.forces_run_before(forces, 4) == 1
    assert cut_checks.forces_run_before(forces, 3) == 0
    assert cut_checks.forces_run_before([1.0, float("nan")], 1) == 0
    with pytest.raises(ValueError):
        cut_checks.forces_run_before(forces, 7)
