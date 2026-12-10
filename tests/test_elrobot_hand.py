# SPDX-License-Identifier: Apache-2.0
"""The ElRobot hand's clearance model and its stored points (scripts/cutting/elrobot_hand.py).

The clearance and the sampling order are tested on synthetic inputs, with answers worked by hand. The regeneration of research
3's stored points needs research 3's inputs (background mesh, boardfit scene, collider hulls); that test is skipped when they
are not on this machine.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "cutting")]

import elrobot_hand as H  # noqa: E402

RESEARCH3 = {
    "background": Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/placement/geom/background_mesh.npz')),
    "scene": Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/scenes/lidar_kitchen_full_lidar_boardfit')),
    "hulls": REPO / "scripts" / "elrobot" / "twoarm" / "collider_hulls.npz",
}


def _tr(x=0.0, y=0.0, z=0.0):
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


def _rz(a):
    T = np.eye(4)
    c, s = np.cos(a), np.sin(a)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


class _Knife:
    half_length = 0.10

    def edge_height(self, u):
        return np.zeros_like(np.asarray(u, float))

    def spine_height(self, u):
        return np.full_like(np.asarray(u, float), 0.5)


# ------------------------------------------------------------------------------------------------ rigid links and hand
def test_rigid_links_keep_the_links_that_do_not_move_relative_to_the_knife_and_their_order():
    K_a, K_b = _tr(0.1, 0.0, 0.3), _rz(0.7) @ _tr(0.1, 0.0, 0.3)
    fixed = _tr(0.02, 0.0, 0.01)
    T_a = {"gear": K_a @ fixed, "jaw": K_a @ _rz(0.2) @ _tr(0.0, 0.03, 0.0), "tip": K_a @ _tr(0.0, 0.0, 0.05)}
    T_b = {"gear": K_b @ fixed, "jaw": K_b @ _rz(0.9) @ _tr(0.0, 0.03, 0.0), "tip": K_b @ _tr(0.0, 0.0, 0.05)}
    assert H.rigid_links(["tip", "jaw", "gear"], T_a, T_b, K_a, K_b) == ["tip", "gear"]


def test_the_rigid_set_does_not_change_with_the_posture_pair():
    rng = np.random.default_rng(0)
    fixed = {"gear": _tr(0.02, 0.0, 0.01), "st3215": _tr(0.0, 0.04, 0.02), "bolster_mount": _tr(0.05, 0.0, 0.0)}
    moving = {"upper_arm": _tr(0.0, 0.0, 0.1), "forearm": _tr(0.1, 0.0, 0.0)}
    sets = set()
    for _ in range(20):
        qa, qb = rng.uniform(-np.pi, np.pi, 2)
        K_a, K_b = _rz(qa) @ _tr(0.1, 0.0, 0.3), _rz(qb) @ _tr(0.1, 0.0, 0.3)
        T_a = {n: K_a @ X for n, X in fixed.items()} | {n: K_a @ _rz(qa) @ X for n, X in moving.items()}
        T_b = {n: K_b @ X for n, X in fixed.items()} | {n: K_b @ _rz(qb) @ X for n, X in moving.items()}
        sets.add(tuple(H.rigid_links(list(fixed) + list(moving), T_a, T_b, K_a, K_b)))
    assert sets == {tuple(fixed)}


def test_a_link_that_moves_slightly_is_not_rigid():
    K_a, K_b = _tr(), _tr()
    T_a = {"gear": _tr(0.02, 0.0, 0.0)}
    T_b = {"gear": _tr(0.02 + 1e-6, 0.0, 0.0)}  # a micrometre: beyond the 1e-9 tolerance
    assert H.rigid_links(["gear"], T_a, T_b, K_a, K_b) == []


def test_the_hand_points_are_the_rigid_links_in_the_knife_frame_and_the_knife_parts_without_the_blade():
    rel = {"gear": _tr(0.1, 0.0, 0.0), "tip": _rz(np.pi / 2)}
    parts = {"gear": np.array([[0.0, 0.0, 0.0], [0.0, 0.01, 0.0]]),
             "tip": np.array([[0.02, 0.0, 0.0]]),
             "knife_handle": np.array([[0.0, 0.0, 0.05]]),
             "knife_blade": np.array([[0.0, 0.0, 0.0]])}
    body_to_solver = _tr(0.0, 0.0, 0.2)
    pts, names = H.hand_points(parts, ["gear", "tip"], rel, ["knife_handle", "knife_blade"], body_to_solver)
    assert names == ["gear", "tip", "knife_handle"]
    assert pts.shape == (4, 3)
    assert np.allclose(pts[0], [0.1, 0.0, 0.0]) and np.allclose(pts[1], [0.1, 0.01, 0.0])  # gear: moved by its pose
    assert np.allclose(pts[2], [0.0, 0.02, 0.0])  # tip: Rz(90 deg) turns (0.02, 0, 0) into (0, 0.02, 0)
    assert np.allclose(pts[3], [0.0, 0.0, 0.25])  # handle: lifted by the body-to-solver 0.2 m


def test_the_hand_centre_is_the_mean_of_the_points():
    assert np.allclose(H.hand_centre(np.array([[0.0, 0.0, 0.0], [2.0, 4.0, 6.0]])), [1.0, 2.0, 3.0])


# --------------------------------------------------------------------------------------------- clearance with the hand
def test_the_hand_point_gives_the_gap_to_the_nearest_box():
    # the blade (x in [-0.1, 0.1]) is far from the box at x 0.6..0.7; the hand point at x 0.5 is 0.1 m away
    hand = np.array([[0.5, 0.0, 0.0]])
    obstacles = [("box", np.array([0.6, -0.1, -0.05]), np.array([0.7, 0.1, 0.05]))]
    d = H.clearance_with_hand(np.eye(4), _Knife(), 0.0, (0.0, 0.0), 0.0, 0.0, obstacles, hand)
    assert d == pytest.approx(0.1)


def test_the_blade_counts_when_it_is_nearer_and_the_far_hand_does_not_hide_it():
    hand = np.array([[-1.0, 0.0, 0.0]])
    obstacles = [("box", np.array([0.15, -0.1, -0.05]), np.array([0.2, 0.1, 0.05]))]
    d = H.clearance_with_hand(np.eye(4), _Knife(), 0.0, (0.0, 0.0), 0.0, 0.0, obstacles, hand)
    assert d == pytest.approx(0.05)  # the blade's end at x 0.1 to the box at x 0.15


def test_a_hand_point_inside_a_box_gives_minus_one():
    hand = np.array([[0.65, 0.0, 0.0], [0.0, 0.0, 1.0]])
    obstacles = [("box", np.array([0.6, -0.1, -0.05]), np.array([0.7, 0.1, 0.05]))]
    assert H.clearance_with_hand(np.eye(4), _Knife(), 0.0, (0.0, 0.0), 0.0, 0.0, obstacles, hand) == -1.0


def test_the_blade_inside_a_box_gives_minus_one_even_with_a_far_hand():
    hand = np.array([[-1.0, 0.0, 0.0]])
    obstacles = [("box", np.array([0.05, -0.1, -0.05]), np.array([0.2, 0.1, 0.05]))]  # the blade's end is inside
    assert H.clearance_with_hand(np.eye(4), _Knife(), 0.0, (0.0, 0.0), 0.0, 0.0, obstacles, hand) == -1.0


def test_the_clearance_is_the_smallest_over_the_obstacles_and_infinite_without_any():
    hand = np.array([[0.5, 0.0, 0.0]])
    far = ("far", np.array([2.0, -0.1, -0.05]), np.array([2.1, 0.1, 0.05]))
    near = ("near", np.array([0.62, -0.1, -0.05]), np.array([0.7, 0.1, 0.05]))
    assert H.clearance_with_hand(np.eye(4), _Knife(), 0.0, (0.0, 0.0), 0.0, 0.0, [far, near], hand) == pytest.approx(0.12)
    assert H.clearance_with_hand(np.eye(4), _Knife(), 0.0, (0.0, 0.0), 0.0, 0.0, [], hand) == np.inf


def test_the_model_is_sensitive_to_the_hand_points():
    obstacles = [("box", np.array([0.6, -0.1, -0.05]), np.array([0.7, 0.1, 0.05]))]
    a = H.clearance_with_hand(np.eye(4), _Knife(), 0.0, (0.0, 0.0), 0.0, 0.0, obstacles, np.array([[0.5, 0.0, 0.0]]))
    b = H.clearance_with_hand(np.eye(4), _Knife(), 0.0, (0.0, 0.0), 0.0, 0.0, obstacles, np.array([[0.5, 0.01, 0.0]]))
    assert a == pytest.approx(0.1) and b == pytest.approx(0.1)  # a 1 cm shift in y leaves the x gap
    c = H.clearance_with_hand(np.eye(4), _Knife(), 0.0, (0.0, 0.0), 0.0, 0.0, obstacles, np.array([[0.55, 0.0, 0.0]]))
    assert c == pytest.approx(0.05)  # a 5 cm move in x changes it


def test_the_dice_clearance_closure_reads_the_simulator_fields():
    sim = SimpleNamespace(knife_geometry=_Knife(), board_z=0.0)
    hand = np.array([[0.5, 0.0, 0.0]])
    obstacles = [("box", np.array([0.6, -0.1, -0.05]), np.array([0.7, 0.1, 0.05]))]
    f = H.make_dice_clearance(hand)
    assert f(np.eye(4), sim, (0.0, 0.0), 0.0, 0.0, obstacles) == pytest.approx(0.1)


def test_the_result_is_the_same_on_every_call():
    obstacles = [("box", np.array([0.6, -0.1, -0.05]), np.array([0.7, 0.1, 0.05]))]
    hand = np.array([[0.5, 0.0, 0.0], [0.4, 0.02, 0.1]])
    a = H.clearance_with_hand(np.eye(4), _Knife(), 0.0, (0.0, 0.0), 0.3, 0.02, obstacles, hand)
    b = H.clearance_with_hand(np.eye(4), _Knife(), 0.0, (0.0, 0.0), 0.3, 0.02, obstacles, hand)
    assert a == b


def test_importing_the_module_loads_no_simulator_package():
    code = ("import sys; sys.path.insert(0, %r); import elrobot_hand; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('omnigibson', 'pxr', 'isaacsim', 'torch', 'scipy')))"
            % str(REPO / "scripts" / "cutting"))
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True,
                         env=dict(os.environ, PYTHONPATH=str(REPO))).stdout.strip()
    assert out == "[]"


# ----------------------------------------------------------------------------------- the stored points and the blocks
def test_the_stored_points_file_is_research_3s_file_byte_for_byte():
    assert hashlib.sha256(H.POINTS_FILE.read_bytes()).hexdigest() == H.POINTS_SHA256
    pts, _ = H.load_points()
    assert pts.shape == (5686, 3)


def test_a_points_file_with_other_bytes_is_refused(tmp_path):
    other = tmp_path / "points.npz"
    np.savez(other, hand_points_knife_frame=np.zeros((2, 3)), hand_centroid=np.zeros(3))
    with pytest.raises(ValueError, match="sha256"):
        H.load_points(other)


def test_the_stored_centroid_is_the_mean_of_the_stored_points():
    pts, centre = H.load_points()
    assert np.allclose(H.hand_centre(pts), centre, atol=1e-12)


def test_the_blocks_cover_the_stored_points_in_the_hand_part_order_with_proper_rotations():
    pts, _ = H.load_points()
    blocks = H.load_blocks()
    assert [b["part"] for b in blocks] == list(H.HAND_PARTS)
    start = 0
    for b in blocks:
        assert b["start"] == start and b["count"] > 0
        start += b["count"]
        R = b["rotation"]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)
    assert start == len(pts)


def test_a_block_places_its_samples_by_its_rigid_transform():
    Rz90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    blocks = [{"part": "p", "start": 0, "count": 1, "rotation": Rz90, "translation": np.array([1.0, 0.0, 0.0])}]
    out = H.place_blocks({"p": np.array([[1.0, 0.0, 0.0]])}, blocks)
    assert np.allclose(out, [[1.0, 1.0, 0.0]])  # (1, 0, 0) turns to (0, 1, 0), then moves by (1, 0, 0)


# ------------------------------------------------------------------------------------------- the sampling order
def _square():
    V = np.array([[-0.05, -0.05, 0.0], [0.05, -0.05, 0.0], [0.05, 0.05, 0.0], [-0.05, 0.05, 0.0]])
    F = np.array([[0, 1, 2], [0, 2, 3]])
    return V, F


def test_the_hull_of_fewer_than_four_points_is_kept_and_draws_nothing():
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rng = np.random.default_rng(3)
    before = rng.bit_generator.state
    out = H.hull_surface(pts, H.HULL_SPACING_M, rng)
    assert np.array_equal(out, pts) and rng.bit_generator.state == before


def test_the_hand_samples_depend_on_the_draws_before_them():
    V, F = _square()
    hand_hull = ("knife_handle", np.random.default_rng(5).uniform(-0.01, 0.01, (40, 3)))
    other_hull = ("Link_x", np.random.default_rng(6).uniform(-0.01, 0.01, (40, 3)))
    with_other = H.sample_hand_parts((V, F), [(V, F)], [other_hull, hand_hull])["knife_handle"]
    alone = H.sample_hand_parts((V, F), [(V, F)], [hand_hull])["knife_handle"]
    again = H.sample_hand_parts((V, F), [(V, F)], [other_hull, hand_hull])["knife_handle"]
    assert not np.allclose(with_other, alone)  # the non-hand hull before it advances the stream
    assert np.array_equal(with_other, again)  # and the same inputs give the same samples


def test_the_sampling_returns_only_the_hand_parts_that_have_points():
    V, F = _square()
    hull = np.random.default_rng(7).uniform(-0.01, 0.01, (40, 3))
    got = H.sample_hand_parts((V, F), [(V, F)], [("Link_x", hull), ("knife_bolster", hull), ("knife_blade", hull[:0])])
    assert list(got) == ["knife_bolster"]


# ------------------------------------------------------------------------------- research 3's inputs (skipped if absent)
@pytest.mark.skipif(not all(p.exists() for p in RESEARCH3.values()),
                    reason="research 3's inputs (background mesh, boardfit scene, collider hulls) are not on this machine")
def test_regenerated_hand_points_are_the_stored_points_up_to_the_blocks_rounding():
    from simfoundry.cutting.real2sim import load_reconstruction

    z = np.load(RESEARCH3["background"])
    rec = load_reconstruction(str(RESEARCH3["scene"]))
    props = [(np.asarray(rec.objects[n].mesh.vertices), np.asarray(rec.objects[n].mesh.faces)) for n in H.KEEP_PROPS]
    h = np.load(RESEARCH3["hulls"])
    hulls = [(str(n), h[f"{n}__points"]) for n in h["part_names"]]
    got = H.regenerate_hand_points((z["verts"], z["faces"]), props, hulls, H.load_blocks())
    want, _ = H.load_points()
    assert got.shape == want.shape
    assert np.abs(got - want).max() < 1e-9
