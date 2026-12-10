# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the tofu box (simfoundry/cutting/box_asset.py, coder 2, 2026-11-13): geometry, density, section widths.

The USD round trip needs pxr and runs only where it is installed (the simfoundry-editor env has usd-core).
"""

import types

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from simfoundry.cutting import box_asset as ba
from simfoundry.cutting import geometry as geo


def _mesh_volume(V, F):
    """The enclosed volume of a closed, outward-wound triangle mesh (divergence theorem)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def test_box_mesh_is_closed_and_outward():
    V, F, st = ba.box_mesh()
    assert V.shape == (24, 3) and F.shape == (12, 3) and st.shape == (24, 2)
    for t in F:
        a, b, c = V[t]
        normal = np.cross(b - a, c - a)
        centre = (a + b + c) / 3.0
        assert normal @ centre > 0, "a triangle winds inward"


def test_box_volume_and_density_match_the_p3_tofu():
    V, F, _ = ba.box_mesh()
    volume = _mesh_volume(V, F)
    expected = ba.TOFU_SIZE_M[0] * ba.TOFU_SIZE_M[1] * ba.TOFU_SIZE_M[2]
    assert volume == pytest.approx(expected, rel=1e-9)
    assert ba.TOFU_MASS_KG / volume == pytest.approx(ba.TOFU_DENSITY, rel=2e-3)
    assert ba.TOFU_MASS_KG == pytest.approx(0.2812768961665223)


def test_collider_is_the_eight_corners_and_convex():
    pts = ba.box_collider_points()
    assert pts.shape == (8, 3)
    hull = ConvexHull(pts)
    assert hull.volume == pytest.approx(ba.TOFU_SIZE_M[0] * ba.TOFU_SIZE_M[1] * ba.TOFU_SIZE_M[2], rel=1e-9)


def test_section_widths_of_the_box_are_its_sides():
    hulls = [types.SimpleNamespace(points=ba.box_collider_points())]
    # the cut plane through the middle of the box, normal along z: the section is the 96.3 × 91.8 mm top face
    top = geo.Plane(np.zeros(3), np.array([0.0, 0.0, 1.0]))
    assert geo.section_extent(hulls, top, np.array([1.0, 0.0, 0.0])) == pytest.approx(0.09631534906748102, rel=1e-9)
    assert geo.section_extent(hulls, top, np.array([0.0, 1.0, 0.0])) == pytest.approx(0.09183567831794304, rel=1e-9)
    # a vertical cut across the box (normal along y): its width along z is the 30 mm thickness
    across = geo.Plane(np.zeros(3), np.array([0.0, 1.0, 0.0]))
    assert geo.section_extent(hulls, across, np.array([0.0, 0.0, 1.0])) == pytest.approx(0.030, rel=1e-9)
    assert geo.section_extent(hulls, across, np.array([1.0, 0.0, 0.0])) == pytest.approx(0.09631534906748102, rel=1e-9)


def test_write_and_read_back_when_pxr_is_installed(tmp_path):
    pytest.importorskip("pxr")
    from simfoundry.cutting import usd_io

    texture = tmp_path / "src_texture.png"
    texture.write_bytes(b"\x89PNG-test")
    path = ba.write_box_usd(tmp_path / "tofu_box" / "tofu_box.usda", texture_src=texture, look="texture")
    assert (tmp_path / "tofu_box" / ba.TOFU_TEXTURE_NAME).exists()
    source, info = usd_io.read_source(path)
    assert len(source.visuals) == 1 and len(source.hulls) == 1
    hull_volume = ConvexHull(np.asarray(source.hulls[0])).volume
    assert hull_volume == pytest.approx(ba.TOFU_SIZE_M[0] * ba.TOFU_SIZE_M[1] * ba.TOFU_SIZE_M[2], rel=1e-6)
