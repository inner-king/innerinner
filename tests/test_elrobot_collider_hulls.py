# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the committed collider_hulls.npz and its builder build_collider_hulls.py (coder 1, 2026-11-14; design 5.20): the parts and
their three point sets, the enclosing spheres, the units and the input hashes, and the rebuild from research 1's extracts, which must give the
same arrays and meta. The rebuild is skipped when the extracts are not on this machine; the other checks read only the committed file."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import ConvexHull

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import build_collider_hulls as bch  # noqa: E402
import exact_clearance as ec  # noqa: E402

HULLS = TWOARM / "collider_hulls.npz"
LEFT_SHA_PREFIX = "490ec093db08"  # research 1's usd_colliders_left.npz, as the lead recorded it
KNIFE_SHA_PREFIX = "dd70c0e2a816"  # research 1's usd_colliders_right.npz
VISUALS_SHA_PREFIX = "5769f1b047cb"  # research 1's usd_visuals_left.npz
GEAR = "Gripper_Gear_v1_1"


def load(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def test_the_file_holds_the_nineteen_links_and_the_three_knife_parts():
    z = load(HULLS)
    names = [str(n) for n in z["part_names"]]
    assert len(names) == 22 and len(set(names)) == 22
    assert set(ec.KNIFE_PARTS) <= set(names)
    links = [n for n in names if n not in ec.KNIFE_PARTS]
    assert len(links) == 19 and GEAR in links


def test_every_part_has_its_three_point_sets_and_they_are_finite():
    z = load(HULLS)
    for n in (str(n) for n in z["part_names"]):
        for suffix in ("usd_points", "stl_points", "points"):
            P = z[f"{n}__{suffix}"]
            assert P.ndim == 2 and P.shape[1] == 3 and np.all(np.isfinite(P)), (n, suffix)
            assert (len(P) == 0 and suffix != "points") or len(P) >= 1, (n, suffix)


def test_the_gear_has_no_collider_and_the_knife_has_no_visible_mesh():
    z = load(HULLS)
    assert len(z[f"{GEAR}__usd_points"]) == 0 and len(z[f"{GEAR}__stl_points"]) >= 4
    for n in ec.KNIFE_PARTS:
        assert len(z[f"{n}__stl_points"]) == 0 and len(z[f"{n}__usd_points"]) >= 4


def test_each_sphere_encloses_its_union_vertices_and_is_their_box_centre():
    z = load(HULLS)
    for n in (str(n) for n in z["part_names"]):
        P, c, r = z[f"{n}__points"], z[f"{n}__center"], float(z[f"{n}__radius"])
        far = float(np.max(np.linalg.norm(P - c, axis=1)))
        assert r == pytest.approx(far, abs=1e-15), n  # the radius is the farthest union vertex from the centre
        assert np.allclose(c, (P.min(axis=0) + P.max(axis=0)) / 2.0, atol=1e-15), n


def test_each_union_hull_holds_its_usd_and_stl_points():
    z = load(HULLS)
    for n in (str(n) for n in z["part_names"]):
        H = ConvexHull(z[f"{n}__points"])
        for suffix in ("usd_points", "stl_points"):
            P = z[f"{n}__{suffix}"]
            if len(P):
                assert np.all(P @ H.equations[:, :3].T + H.equations[:, 3] <= 1e-9), (n, suffix)


def test_the_meta_records_the_units_the_three_inputs_and_the_gear_note():
    meta = json.loads(str(load(HULLS)["meta_json"]))
    assert meta["units"] == "m"
    assert meta["inputs"]["left"]["sha256"].startswith(LEFT_SHA_PREFIX)
    assert meta["inputs"]["knife"]["sha256"].startswith(KNIFE_SHA_PREFIX)
    assert meta["inputs"]["visuals"]["sha256"].startswith(VISUALS_SHA_PREFIX)
    assert len(meta["builder_sha256"]) == 64
    assert GEAR in meta["notes"] and "STL" in meta["notes"][GEAR]
    assert set(meta["vertices"]) == set(str(n) for n in load(HULLS)["part_names"])


def test_the_link_names_are_the_ones_the_sampled_clearance_uses_plus_the_gear():
    names = {str(n) for n in np.load(TWOARM / "clearance_points.npz", allow_pickle=True)["dense_names"]}
    z = load(HULLS)
    assert {str(n) for n in z["part_names"]} - set(ec.KNIFE_PARTS) == names | {GEAR}


@pytest.mark.skipif(not (bch.DEFAULT_LEFT.exists() and bch.DEFAULT_KNIFE.exists() and bch.DEFAULT_VISUALS.exists()),
                    reason="research 1's collider and visible-mesh extracts are not on this machine")
def test_a_rebuild_from_the_extracts_gives_the_committed_arrays_and_meta(tmp_path):
    rebuilt = load(bch.build(bch.DEFAULT_LEFT, bch.DEFAULT_KNIFE, bch.DEFAULT_VISUALS, tmp_path / "rebuilt.npz"))
    committed = load(HULLS)
    assert set(rebuilt) == set(committed)
    for key in committed:
        if key == "meta_json":
            # scrub-induced: builder_sha256 is the hash of the build script, whose file the publish scrub rewrote (the committed meta has the old one)
            assert {k: v for k, v in json.loads(str(rebuilt[key])).items() if k != "builder_sha256"} == \
                   {k: v for k, v in json.loads(str(committed[key])).items() if k != "builder_sha256"}, key
        else:
            assert np.array_equal(rebuilt[key], committed[key]), key
