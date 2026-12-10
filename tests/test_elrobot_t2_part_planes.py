# SPDX-License-Identifier: Apache-2.0
"""The probe's part planes from collider_hulls.npz (scripts/elrobot/twoarm/t2_visual_probe.part_planes_from_hulls), on CPU.

The parts are the source ExactClearance reads with shape="stl": a link's visible mesh, and a knife part's collider (the knife has no mesh). The real
file gives 19 links and 3 knife parts; a synthetic file checks the fallback to the collider for a part with no mesh. A smoke run of the probe on the
real robot checks that the planes, the names and the port's call agree (no GPU)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import exact_clearance as EC  # noqa: E402
import t2_visual_probe as V  # noqa: E402

HULLS = TWOARM / "collider_hulls.npz"


def _cube(half, centre=(0.0, 0.0, 0.0)):
    c = np.asarray(centre, dtype=float)
    return np.array([[sx * half, sy * half, sz * half] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) + c


def _write(path, parts):
    """A small hulls file: parts maps a name to (stl points, collider points)."""
    arrays = {"part_names": np.array(list(parts), dtype=str)}
    for name, (stl, coll) in parts.items():
        arrays[f"{name}__stl_points"] = np.asarray(stl, dtype=float).reshape(-1, 3)
        arrays[f"{name}__points"] = np.asarray(coll, dtype=float).reshape(-1, 3)
    np.savez(path, **arrays)


@pytest.mark.skipif(not HULLS.exists(), reason="collider_hulls.npz is not on this machine")
def test_the_real_file_gives_the_arms_19_links_and_the_knife_3_parts_in_order():
    planes, links, knives = V.part_planes_from_hulls(HULLS)
    assert len(links) == 19 and knives == ["knife_blade", "knife_bolster", "knife_handle"]
    assert len(planes) == len(links) + len(knives) == 22
    with np.load(HULLS) as z:
        for name, plane in zip(links + knives, planes):
            expected = EC._chosen_points(z, name, "stl")
            assert np.array_equal(plane.pts, expected), name
            assert plane.n.shape[1] == 3 and len(plane.d) == len(plane.n) > 0


@pytest.mark.skipif(not HULLS.exists(), reason="collider_hulls.npz is not on this machine")
def test_each_real_part_plane_contains_its_own_centroid():
    planes, links, knives = V.part_planes_from_hulls(HULLS)
    for name, plane in zip(links + knives, planes):
        centre = plane.pts.mean(axis=0)
        assert np.max(plane.n @ centre + plane.d) <= 1e-9, name  # n.x + d <= 0 inside


def test_a_link_with_no_mesh_and_a_knife_part_with_no_mesh_fall_back_to_their_collider(tmp_path):
    path = tmp_path / "hulls.npz"
    _write(path, {"Link_A": (_cube(0.01), _cube(0.02)),      # a mesh: the planes are the mesh's
                  "Link_B": ([], _cube(0.03)),                # no mesh: the collider stands in
                  "knife_blade": ([], _cube(0.004)),          # the knife has no mesh: its collider
                  "knife_bolster": ([], _cube(0.005)),
                  "knife_handle": ([], _cube(0.006))})
    planes, links, knives = V.part_planes_from_hulls(path)
    assert links == ["Link_A", "Link_B"] and knives == ["knife_blade", "knife_bolster", "knife_handle"]
    assert np.allclose(planes[0].pts, _cube(0.01))
    assert np.allclose(planes[1].pts, _cube(0.03))
    assert np.allclose(planes[2].pts, _cube(0.004))


def test_a_file_without_knife_parts_is_refused(tmp_path):
    path = tmp_path / "hulls.npz"
    _write(path, {"Link_A": (_cube(0.01), _cube(0.02))})
    with pytest.raises(ValueError, match="no knife parts"):
        V.part_planes_from_hulls(path)


@pytest.mark.skipif(not HULLS.exists(), reason="collider_hulls.npz is not on this machine")
def test_the_probe_runs_on_the_real_robot_and_reports_a_far_particle_as_far():
    """A smoke run without the GPU: the real robot, the real planes, a zero joint vector and two particles 10 m away. A value is clamped to the
    band (V.BAND_M): a particle at or beyond the band has no part, so the result is the band and the part index is -1 (the probe reads the
    particles and never writes them)."""
    import elrobot_kin as ek
    from arm_ik import BASE_WORLD_M  # noqa: F401  (the probe takes the arms' bases from its own import)
    planes, links, knives = V.part_planes_from_hulls(HULLS)
    robot = ek.Robot()
    particles = np.array([[10.0, 10.0, 10.0], [10.0, -10.0, 10.0]])
    probe = V.make_probe_step(parts_planes=planes, link_names=links, knife_names=knives, robot=robot,
                              T_knife=np.eye(4), read_positions=lambda: particles, rig_from_solver=np.eye(4), cache=V.Cache(),
                              bolster_names=["knife_bolster", "knife_handle"])
    q16 = np.zeros(16)
    out = probe(1, SimpleNamespace(q16=q16, skipped=False))
    min_m, part, _rebuilds = out[0], out[1], out[2]
    assert np.isfinite(min_m) and min_m == pytest.approx(V.BAND_M) and part == -1
