# SPDX-License-Identifier: Apache-2.0
"""The board's collider against the MPM plane under the knife's path (scripts/elrobot/twoarm/t2_board_check.py, 6c, the 7판 3e rule), on CPU.

Synthetic slabs check the rule's cases (the value under F: exact zero passes, a top above the plane under F fails, the footprint and the grid);
the real plan's value is pinned once (skipped when the files are not on this machine). The convex collider is the physics: a high vertex
outside F still raises the collider's top over F, a little and decaying with distance; the test documents that rather than assuming it away.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_board_check as BC  # noqa: E402

PLANE = 0.011044  # the MPM plane in the kitchen: the solver board top, BOARD_TOP_P3_KITCHEN_M


def slab(top, half=0.05, depth=0.005, extra=()):
    """A flat slab's corners: top z at its top face, depth below; extra points (x, y, z) added to it."""
    pts = [[sx * half, sy * half, z] for sx in (-1, 1) for sy in (-1, 1) for z in (top, top - depth)]
    return np.array(pts + [list(p) for p in extra], dtype=float)


ORIGIN = np.array([[0.0, 0.0]])


def test_the_footprint_is_the_union_of_two_millimetre_disks_on_a_half_millimetre_grid():
    F = BC.footprint(ORIGIN)
    r = np.hypot(F[:, 0], F[:, 1])
    assert r.max() <= BC.RADIUS_M + 1e-12
    assert any(abs(x - 0.0015) < 1e-9 and abs(y) < 1e-9 for x, y in F)  # 1.5 mm from the sample: in F
    assert not any(abs(x - 0.0025) < 1e-9 and abs(y) < 1e-9 for x, y in F)  # 2.5 mm: out
    xs = np.unique(np.round(F[:, 0], 9))
    assert np.allclose(np.diff(xs), BC.GRID_M)


def test_the_envelope_is_the_top_of_the_solid_over_xy_and_nan_outside_its_projection():
    env = BC.UpperEnvelope(slab(0.01))
    h = env.heights(np.array([[0.0, 0.0], [0.04, -0.03], [0.2, 0.0]]))
    assert np.allclose(h[:2], 0.01, atol=1e-12)
    assert np.isnan(h[2])


def test_a_top_exactly_at_the_plane_under_f_is_an_exact_zero_that_passes():
    env = BC.UpperEnvelope(slab(PLANE))
    assert BC.top_margin_mm(BC.footprint(ORIGIN), env, PLANE) == 0.0  # the facet noise is rounded away (1 nm)


def test_a_top_one_millimetre_above_the_plane_under_f_fails():
    env = BC.UpperEnvelope(slab(PLANE + 0.001))
    value = BC.top_margin_mm(BC.footprint(ORIGIN), env, PLANE)
    assert value == pytest.approx(1.0, abs=1e-6) and value > 0.0


def test_a_top_below_the_plane_under_f_is_a_negative_margin():
    env = BC.UpperEnvelope(slab(PLANE - 0.0003))
    assert BC.top_margin_mm(BC.footprint(ORIGIN), env, PLANE) == pytest.approx(-0.3, abs=1e-6)


def test_a_high_vertex_under_f_fails_and_the_same_vertex_far_from_f_raises_the_top_over_f_only_a_little():
    """A high vertex (2 mm above the plane) right over F fails. Far from F it still raises the convex top over F, by its convex share, which
    decays with distance: the rule needs the collider's own surface, not the vertex alone."""
    high_near = BC.UpperEnvelope(slab(PLANE, extra=[(0.0, 0.0, PLANE + 0.002)]))
    assert BC.top_margin_mm(BC.footprint(ORIGIN), high_near, PLANE) == pytest.approx(2.0, abs=1e-6)  # inside F: fails
    far = BC.UpperEnvelope(slab(PLANE, extra=[(0.045, 0.045, PLANE + 0.002)]))
    near_edge = BC.UpperEnvelope(slab(PLANE, extra=[(0.02, 0.02, PLANE + 0.002)]))
    v_far = BC.top_margin_mm(BC.footprint(ORIGIN), far, PLANE)
    v_near = BC.top_margin_mm(BC.footprint(ORIGIN), near_edge, PLANE)
    assert 0.0 < v_far < v_near < 2.0  # the convex share decays with distance from F


def test_the_aabb_top_is_above_the_envelope_over_f_on_a_sloped_top():
    """A top that slopes away from F: the highest point of the collider (the AABB top) is above the top over F; the rule reads the top over F."""
    pts = np.array([[-0.05, -0.05, PLANE], [0.05, -0.05, PLANE], [-0.05, 0.05, PLANE], [0.05, 0.05, PLANE + 0.004],
                    [-0.05, -0.05, PLANE - 0.005], [0.05, -0.05, PLANE - 0.005], [-0.05, 0.05, PLANE - 0.005], [0.05, 0.05, PLANE - 0.005]])
    env = BC.UpperEnvelope(pts)
    over_f = BC.top_margin_mm(BC.footprint(ORIGIN), env, PLANE)
    aabb = BC.aabb_top_minus_plane_mm(pts, PLANE)
    assert aabb == pytest.approx(4.0, abs=1e-6) and over_f < aabb


def test_the_gap_is_plane_minus_top_over_the_covered_points_and_none_when_nothing_is_covered():
    env = BC.UpperEnvelope(slab(PLANE - 0.0003))
    lo, med, hi = BC.gap_stats_mm(BC.footprint(ORIGIN), env, PLANE)
    assert lo == pytest.approx(0.3, abs=1e-6) and med == pytest.approx(0.3, abs=1e-6) and hi == pytest.approx(0.3, abs=1e-6)
    far = BC.footprint(np.array([[0.5, 0.5]]))
    assert BC.gap_stats_mm(far, env, PLANE) is None and BC.top_margin_mm(far, env, PLANE) is None


def test_board_geometry_writes_coder_1s_keys_and_leaves_out_the_values_without_a_reading():
    F = BC.footprint(ORIGIN)
    coll = slab(PLANE - 0.0003)
    geo = BC.board_geometry(F, F, coll, coll, PLANE, bracket_clearance_mm=12.5, bracket_plan_mm=12.287)
    assert set(geo) == {"collider_above_plane_under_path_max_mm", "footprint_gap_mm", "path_gap_mm", "visible_footprint_gap_mm",
                        "visible_path_gap_mm", "bolster_handle_clearance_mm", "bolster_handle_plan_mm"}
    assert geo["collider_above_plane_under_path_max_mm"] == pytest.approx(-0.3, abs=1e-6)
    assert set(geo["path_gap_mm"]) == {"min", "median", "max"}
    far = BC.footprint(np.array([[0.5, 0.5]]))
    geo_far = BC.board_geometry(far, far, coll, coll, PLANE, bracket_clearance_mm=float("nan"), bracket_plan_mm=None)
    assert "collider_above_plane_under_path_max_mm" not in geo_far and "footprint_gap_mm" not in geo_far
    assert "bolster_handle_clearance_mm" not in geo_far and "bolster_handle_plan_mm" not in geo_far
    json.dumps(geo)  # the record takes plain numbers


def test_the_bracket_distance_is_the_convex_distance_of_two_boxes():
    a = BC.box_corners([0.0, 0.0, 0.0], [0.01, 0.01, 0.01])
    b = BC.box_corners([0.015, 0.0, 0.0], [0.025, 0.01, 0.01])  # 5 mm apart in x
    assert BC.convex_distance_mm(a, b) == pytest.approx(5.0, abs=1e-4)
    diag = BC.box_corners([0.011, 0.011, 0.0], [0.02, 0.02, 0.01])  # the corner-to-corner gap: 1 mm in x and y
    assert BC.convex_distance_mm(a, diag) == pytest.approx(np.hypot(1.0, 1.0), abs=1e-3)


def test_the_least_bracket_distance_over_steps_is_the_minimum_and_skips_the_far_ones():
    collider = slab(PLANE)
    near = BC.box_corners([0.0, 0.0, PLANE + 0.004], [0.01, 0.01, PLANE + 0.01])  # 4 mm above
    far = BC.box_corners([0.0, 0.0, PLANE + 0.03], [0.01, 0.01, PLANE + 0.04])  # 30 mm above
    assert BC.least_bracket_distance_mm([far, near, far], collider) == pytest.approx(4.0, abs=1e-3)


def test_the_tofu_footprint_is_the_block_turned_by_its_yaw():
    fp = BC.rect_footprint(np.array([0.0, 0.0]), 0.0, 0.0918 / 2, 0.0963 / 2)
    area = (fp[:, 0].max() - fp[:, 0].min()) * (fp[:, 1].max() - fp[:, 1].min())
    assert area == pytest.approx(0.0918 * 0.0963, rel=0.02)
    turned = BC.rect_footprint(np.array([0.0, 0.0]), np.pi / 2, 0.0918 / 2, 0.0963 / 2)
    assert (turned[:, 0].max() - turned[:, 0].min()) == pytest.approx(0.0963, rel=0.02)


def test_the_real_plan_value_is_pinned_under_f_and_is_negative():
    """The value on the real plan (kinematic knife poses, the runner's visually levelled collider, the MPM plane): the collider's top under F is
    below the plane. The number is a measurement of this plan, not a target; skipped when the files are not here."""
    import t2_kitchen as K
    import t2_layout as L
    import t2_scene_calls as SC
    if not (K.CART_FILE.exists() and K.BOARD_RECORD.exists() and K.SCENE_FILE.exists() and L.LAYOUT.exists()):
        pytest.skip("the pinned plan files are not on this machine")
    from scipy.spatial.transform import Rotation as Rot
    layout, _ = L.load_pinned_layout()
    plan = K.kitchen_plan(layout)
    shape = SC.load_board_shape()
    pos, ori = SC.level_board_pose(plan["board"]["pos"], plan["board"]["ori"], shape)
    collider = (Rot.from_quat(ori).as_matrix() @ shape["collision_points"].T).T + pos
    import t2_runtime as RT
    import t2_knife_path as KP
    import elrobot_kin as ek
    import knife_blade as KB
    from t2_layout import load_plan_rows
    rig = RT.RigKitchen.from_cart(json.loads(K.CART_FILE.read_bytes()))
    blade = KB.load_blade_samples(TWOARM / "clearance_points.npz")
    rows, names = load_plan_rows(64, "top")
    rows = np.asarray(rows, dtype=float)
    poses = KP.knife_link_poses(ek.Robot(), KP.load_t_knife(), rows[:, 8:15])["step"]
    xy = []
    for s in range(KP.phase_steps(names, "R3b")[0], KP.phase_steps(names, "R4")[1] + 1):
        ti, si = divmod(s - 1, poses.shape[1])
        M = poses[ti, si]
        xy.append(((M[:3, :3] @ blade.T).T + M[:3, 3] + rig.t)[:, :2])
    F = BC.footprint(np.vstack(xy))
    value = BC.top_margin_mm(F, BC.UpperEnvelope(collider), RT.BOARD_TOP_P3_KITCHEN_M)
    assert value is not None and value < 0.0
    assert value == pytest.approx(-0.236, abs=0.01)


def test_float_noise_below_a_nanometre_is_an_exact_zero_at_the_plane():
    """A top that is the plane up to float noise (0.1 + 0.2 against 0.3: 5.6e-14 mm of noise, and the reverse 0.7 + 0.1 against 0.8) reads as exactly
    0.0: the value is rounded to a nanometre (VALUE_ROUND_MM = 1e-6 mm), so the rule passes it. A finer rounding would turn the noise into a failure."""
    for top, plane in ((0.1 + 0.2, 0.3), (0.7 + 0.1, 0.8)):
        assert BC.top_margin_mm(BC.footprint(ORIGIN), BC.UpperEnvelope(slab(top)), plane) == 0.0
