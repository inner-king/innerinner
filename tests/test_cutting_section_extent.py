# SPDX-License-Identifier: Apache-2.0
"""section_extent (simfoundry/cutting/geometry.py): the knife-edge width of a convex collider's section.

Each case has a closed-form answer: a cylinder of diameter D cut across its axis, a half cylinder, a block, and a sphere
cut off its centre. Pure numpy/scipy; no USD, OmniGibson or Isaac Sim.
"""

import numpy as np
import pytest

pytest.importorskip("scipy")

from simfoundry.cutting.geometry import Plane, section_extent  # noqa: E402


class _Hull:
    def __init__(self, points):
        self.points = np.asarray(points, np.float64)


def _cylinder_points(radius, length, n=96, y0=0.0, z_min=-np.inf):
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    pts = []
    for y in (y0, y0 + length):
        for a in angles:
            x, z = radius * np.cos(a), radius * np.sin(a)
            if z >= z_min:
                pts.append([x, y, z])
    return np.asarray(pts)


def test_cylinder_cut_across_its_axis_gives_its_diameter():
    # diameter 40 mm, length 200 mm along y; the blade plane crosses it at mid-length (normal y)
    hull = _Hull(_cylinder_points(0.020, 0.200, y0=-0.100))
    plane = Plane.make([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    width = section_extent([hull], plane, [1.0, 0.0, 0.0])
    assert width == pytest.approx(0.040, rel=0.01)


def test_half_cylinder_with_a_flat_face_below_gives_the_full_diameter():
    # the same cylinder cut to its upper half (flat face at z = 0); the section still spans the full 40 mm across the flat
    hull = _Hull(_cylinder_points(0.020, 0.200, y0=-0.100, z_min=0.0))
    plane = Plane.make([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    width = section_extent([hull], plane, [1.0, 0.0, 0.0])
    assert width == pytest.approx(0.040, rel=0.01)


def test_block_gives_its_width():
    cube = np.array([[x, y, z] for x in (-0.015, 0.015) for y in (-0.1, 0.1) for z in (-0.015, 0.015)])
    plane = Plane.make([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert section_extent([_Hull(cube)], plane, [1.0, 0.0, 0.0]) == pytest.approx(0.030, rel=1e-9)


def test_sphere_cut_off_centre_gives_the_chord_of_its_section():
    # radius 30 mm, the plane 20 mm from the centre: a circle of radius sqrt(30^2 - 20^2); the chord through its centre
    # along x is twice that, 44.7 mm
    n = 4000
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    sphere = 0.030 * np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]
    plane = Plane.make([0.0, 0.0, 0.020], [0.0, 0.0, 1.0])
    expected = 2.0 * np.sqrt(0.030 ** 2 - 0.020 ** 2)
    assert section_extent([_Hull(sphere)], plane, [1.0, 0.0, 0.0]) == pytest.approx(expected, rel=0.02)


def test_direction_is_projected_into_the_plane():
    # a block 30 mm wide in x and 20 mm deep in z, cut by y = 0 with the direction (1, 0, 1): its projection is x
    cube = np.array([[x, y, z] for x in (-0.015, 0.015) for y in (-0.1, 0.1) for z in (-0.010, 0.010)])
    plane = Plane.make([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    width = section_extent([_Hull(cube)], plane, [1.0, 0.0, 1.0])
    # the projection of (1, 0, 1) onto the plane (normal y) is itself, d = (1, 0, 1)/sqrt(2); over the 30 x 20 mm rectangle
    # the extent along d is (|x| + |z| corners): 2 * (0.015 + 0.010) / sqrt(2)
    expected = 2 * (0.015 + 0.010) / np.sqrt(2)
    assert width == pytest.approx(expected, rel=1e-6)


def test_plane_missing_the_hulls_gives_zero():
    hull = _Hull(_cylinder_points(0.020, 0.200, y0=-0.100))
    plane = Plane.make([0.0, 0.5, 0.0], [0.0, 1.0, 0.0])
    assert section_extent([hull], plane, [1.0, 0.0, 0.0]) == 0.0


def test_direction_along_the_normal_is_refused():
    plane = Plane.make([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    with pytest.raises(ValueError):
        section_extent([_Hull(_cylinder_points(0.02, 0.2, y0=-0.1))], plane, [0.0, 1.0, 0.0])


def test_a_hull_with_fewer_than_four_points_is_skipped():
    # a triangle straddling the plane y = 0 at x = 0.25 would add x = 0.25 to the section if it were counted; it is skipped
    # before anything else (geometry.py:674-675), so its points on the plane do not count either
    tri = _Hull([[0.25, -0.1, 0.0], [0.25, 0.1, 0.0], [0.25, 0.0, 0.1]])
    plane = Plane.make([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert section_extent([tri], plane, [1.0, 0.0, 0.0]) == 0.0
    cyl = _Hull(_cylinder_points(0.020, 0.200, y0=-0.100))
    assert section_extent([cyl, tri], plane, [1.0, 0.0, 0.0]) == pytest.approx(0.040, rel=0.01)


def test_a_flat_hull_crossing_the_plane_gives_no_section():
    # four coplanar points (in the plane x = 0) cross y = 0 but enclose no volume: ConvexHull raises and the hull is skipped
    # (geometry.py:680-683), so no crossing point is added
    square = _Hull([[0.0, -0.1, -0.01], [0.0, 0.1, -0.01], [0.0, 0.1, 0.01], [0.0, -0.1, 0.01]])
    plane = Plane.make([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert section_extent([square], plane, [1.0, 0.0, 0.0]) == 0.0


def test_a_flat_plate_lying_in_the_plane_still_counts_its_points():
    # the same kind of degenerate hull lying in the cut plane: ConvexHull fails, but its points on the plane were added before
    plate = _Hull([[-0.015, 0.0, -0.01], [0.015, 0.0, -0.01], [0.015, 0.0, 0.01], [-0.015, 0.0, 0.01]])
    plane = Plane.make([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert section_extent([plate], plane, [1.0, 0.0, 0.0]) == pytest.approx(0.030, rel=1e-9)
