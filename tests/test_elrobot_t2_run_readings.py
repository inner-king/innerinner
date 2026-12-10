# SPDX-License-Identifier: Apache-2.0
"""The simulator readings of block 91 (scripts/elrobot/twoarm/t2_run_readings.py) on CPU, with fake objects that expose only the attributes the T1
lines read. The checks: every reader's T1 line says what READ_MAP says (the real episode_tofu.py); the readers compute what the T1 expression computes
(on the same inputs); the arm-contact rule (force, the body names, the threshold); the cut count; the camera counts through T1's statistics; and the
coverage: each RunState reading field is filled by a reader or named on G1_FIELDS, with nothing left out.
"""

import dataclasses, os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_run_readings as R  # noqa: E402
import t2_run_state as RS  # noqa: E402
import t2_run_facts as F  # noqa: E402
import tofu_thresholds as TT  # noqa: E402  (the camera limits T1 passes)


def test_each_reader_follows_the_t1_line_it_names():
    lines = (TWOARM / "episode_tofu.py").read_text(encoding="utf-8").split("\n")
    for name, file, line, text in R.READ_MAP:
        assert file == "episode_tofu.py"
        assert text in lines[line - 1], (name, line, lines[line - 1][:120])


def test_the_mat_is_the_t1_pose_matrix():
    pos = np.array([0.1, -0.2, 0.3])
    quat = Rot.from_euler("xyz", [0.2, -0.4, 0.6]).as_quat()
    M = R.mat(pos, quat)
    assert np.allclose(M[:3, :3], Rot.from_quat(quat).as_matrix()) and np.allclose(M[:3, 3], pos) and np.allclose(M[3], [0, 0, 0, 1])


def test_the_knife_pose_comes_from_the_records_and_a_missing_record_is_none():
    recs = [{"pos": [0.0, 0.1, 0.2], "quat": [0.0, 0.0, 0.0, 1.0]}, {"pos": [np.nan, 0, 0], "quat": [0, 0, 0, 1.0]}]
    mats = R.knife_mats_from_records(recs, 3)
    assert np.allclose(mats[0][:3, 3], [0.0, 0.1, 0.2]) and mats[1] is None and mats[2] is None


def test_the_blade_low_is_the_knife_blade_lowest_point_above_the_board_per_step():
    import knife_blade as KB
    samples = KB.load_blade_samples(TWOARM / "clearance_points.npz")
    base = R.mat(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0]))
    up = base.copy()
    up[2, 3] += 0.010  # the knife 10 mm higher: the lowest blade point is 10 mm higher above the board
    low = R.blade_low_series([base, up, None], samples)
    assert np.isfinite(low[0]) and low[1] == pytest.approx(low[0] + 10.0, abs=1e-6)
    assert np.isnan(low[2])


def _knife_coupling(sim_from_world=None, knife_in_link=None):
    """The run's KnifeCoupling with the real knife geometry; the solver map and the knife mount are the identity unless given. Its knife_pose needs
    only the geometry (no solver)."""
    import t2_knife_geometry as KG
    from simfoundry.cutting.cosim import KnifeCoupling
    sim = SimpleNamespace(knife_geometry=KG.T2_KNIFE, block_min=np.array([0.0, 0.05, 0.0]), block_max=np.array([0.2, 0.1463, 0.03]),
                          domain_size=np.array([0.4, 0.4, 0.4]))  # the constructor reads these four only (the box and the food)
    return KnifeCoupling(sim=sim, sim_from_world=np.eye(4) if sim_from_world is None else sim_from_world,
                         knife_in_link=np.eye(4) if knife_in_link is None else knife_in_link)


def _yawed(theta):
    """The knife body's world pose: at (0.2, 0.3, 0.1), turned by theta about z (xyzw)."""
    return np.array([0.2, 0.3, 0.1]), np.array([0.0, 0.0, np.sin(theta / 2), np.cos(theta / 2)])


def test_the_cut_plane_is_the_blade_axis_at_the_block_centre_x_in_the_solver_frame():
    theta = 0.1
    pos, quat = _yawed(theta)
    block_min, block_max = np.array([0.0, 0.05, 0.0]), np.array([0.2, 0.1463, 0.03])  # the block's centre x is 0.1
    y, from_plus_v = R.cut_plane_at_block(_knife_coupling(), pos, quat, block_min, block_max)
    want_y = 0.3 + (0.1 - 0.2) * np.tan(theta)  # the axis from (0.2, 0.3), turned by theta, at x = 0.1
    assert y == pytest.approx(want_y, abs=1e-12)
    assert from_plus_v == pytest.approx((0.1463 - want_y) * 1000.0, abs=1e-9)
    assert type(y) is float and type(from_plus_v) is float  # doubles, not rounded: the research script takes y by its repr


def test_a_plane_24_mm_from_the_plus_v_face_reads_24_mm():
    theta = 0.1
    pos, quat = _yawed(theta)
    y_want = 0.3 - 0.1 * np.tan(theta)
    block_min, block_max = np.array([0.0, 0.05, 0.0]), np.array([0.2, y_want + 0.024, 0.03])
    _y, from_plus_v = R.cut_plane_at_block(_knife_coupling(), pos, quat, block_min, block_max)
    assert from_plus_v == pytest.approx(24.0, abs=1e-9)


def test_a_blade_parallel_to_the_centre_plane_is_refused():
    pos, quat = _yawed(np.pi / 2)  # u = (about 0, 1, 0): the axis never crosses x = the centre
    with pytest.raises(ValueError, match="does not cross"):
        R.cut_plane_at_block(_knife_coupling(), pos, quat, np.zeros(3), np.array([0.2, 0.1, 0.03]))


def test_the_begin_cut_step_is_found_by_its_physics_step_number_and_a_missing_one_is_refused():
    pos_a, quat_a = _yawed(0.1)
    pos_b, quat_b = _yawed(0.2)
    records = [dict(physics_step=5, pos=pos_a.tolist(), quat=quat_a.tolist()), dict(physics_step=7, pos=pos_b.tolist(), quat=quat_b.tolist())]
    kc = _knife_coupling()
    bmin, bmax = np.zeros(3), np.array([0.2, 0.1463, 0.03])
    assert R.cut_plane_at_step(records, 7, kc, bmin, bmax) == R.cut_plane_at_block(kc, pos_b, quat_b, bmin, bmax)  # the record numbered 7
    with pytest.raises(ValueError, match="no coupler record for physics step 6"):
        R.cut_plane_at_step(records, 6, kc, bmin, bmax)


def test_the_blade_angle_is_atan2_of_its_axis_with_the_sign_r2_gives():
    kc = _knife_coupling()
    for theta in (0.1, -0.2):
        pos, quat = _yawed(theta)
        assert R.blade_angle_deg(kc, pos, quat) == pytest.approx(np.degrees(theta), abs=1e-9)  # signed: a turn the other way is negative
    assert type(R.blade_angle_deg(kc, *_yawed(0.1))) is float


def test_the_blade_angle_at_a_step_is_read_from_that_steps_record():
    pos, quat = _yawed(0.2)
    records = [dict(physics_step=7, pos=pos.tolist(), quat=quat.tolist())]
    assert R.blade_angle_at_step(records, 7, _knife_coupling()) == pytest.approx(np.degrees(0.2), abs=1e-9)


def test_the_plan_start_pose_on_corner_64_gives_the_r2_plane_y():
    """The plan's own first R3b pose (kinematic) with the research script's inputs for corner 64: the pinned plan and layout, the cart, RT.solver_frame,
    and the block corners MPMCuttingSim gives for the research block (dx 0.004, read from that run). r2 gives y 0.12231472936454514 m. Skipped when the
    files are not on this machine."""
    import json
    from pathlib import Path

    import elrobot_kin as ek
    import t2_knife_geometry as KG
    import t2_knife_path as K
    import t2_layout as L
    import t2_runtime as RT
    import t2_slice as SL
    cart = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout_kitchen/stage2_board80_20261114/cart_D020.json'))
    try:
        plan = SL.load_plan_json()
        T = K.load_t_knife()
        layout = json.loads(L.LAYOUT.read_text(encoding="utf-8"))
    except (OSError, FileNotFoundError, K.KnifePathError) as exc:
        pytest.skip(f"the pinned plan, knife frame or layout is not on this machine: {exc}")
    if not cart.exists():
        pytest.skip(f"the cart is not on this machine: {cart}")
    rig = RT.RigKitchen.from_cart(str(cart))
    corner = plan[64]
    du, dv, yaw_deg = corner["args"][0], corner["args"][1], corner["args"][2]
    yaw = float(np.radians(yaw_deg))
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    C0 = np.array(layout["tofu"]["centre_world_m"], dtype=float)
    centre_k = rig.point(C0 + Rz @ np.array([du, dv, 0.0]))
    block = (0.0918, 0.0963, 0.030)  # the research block
    block_min = np.array([0.05, 0.05, 0.016])
    block_max = np.array([0.1418, 0.14629999999999999, 0.046])
    S = RT.solver_frame(centre_k, yaw, block, block_min, RT.BOARD_TOP_P3_KITCHEN_M)
    kc = _knife_coupling(sim_from_world=S, knife_in_link=KG.KNIFE_IN_LINK)
    var = corner["variants"]["top"]
    y = R.cut_plane_plan_at_start(kc, rig, ek.Robot(), T, np.asarray(var["rows"], dtype=float), list(var["sub"]), block_min, block_max)
    assert y == pytest.approx(0.12231472936454514, abs=1e-12)
    assert type(y) is float


LIMITS = dict(black_mean=20.0, flat_std=2.0, occluded_channel_max=40, occluded_fraction=0.3)


def _frames(T=12, seed=0):
    """Twelve 8x8 frames: a black one, a flat one and an occluded one planted, the rest ordinary, so each test of the camera rule fires."""
    rng = np.random.default_rng(seed)
    frames = rng.integers(60, 200, size=(T, 8, 8, 3)).astype(np.uint8)
    frames[0] = 5  # black: mean 5 < 20
    frames[1] = 120  # flat: every pixel the same
    frames[2, :4] = 10  # occluded: half the pixels nearly black
    return frames


def test_the_camera_flags_are_the_frame_rule_and_their_counts_are_t1s():
    import tofu_record
    frames = _frames()
    flags = R.camera_bad_flags(frames, **LIMITS)
    s = tofu_record.camera_frame_stats({"front": frames}, **LIMITS)["front"]
    assert flags.dtype == bool and flags.shape == (12,)
    assert int(flags.sum()) == s["bad_frames"]
    hits = np.flatnonzero(flags)
    assert int(hits[0]) == s["first_bad_tick"] and int(hits[-1]) == s["last_bad_tick"]
    assert flags[0] and flags[1] and flags[2] and not flags[3:].any()  # the three planted frames by their three tests, the rest ordinary


def test_a_frame_exactly_at_the_black_limit_is_not_bad_the_rule_is_strict():
    import tofu_record
    at_limit = np.full((1, 8, 8, 3), 20, dtype=np.uint8)  # mean 20.0 == black_mean: not below it
    lim = dict(black_mean=20.0, flat_std=0.0, occluded_channel_max=0, occluded_fraction=0.3)  # flat and occluded never fire here
    assert not R.camera_bad_flags(at_limit, **lim).any()
    assert tofu_record.camera_frame_stats({"front": at_limit}, **lim)["front"]["bad_frames"] == 0


def test_the_camera_counts_carry_the_per_tick_flags_in_runstate_keys():
    frames = _frames()
    out = R.camera_counts({"front": list(frames)}, LIMITS)["front"]
    assert set(out) == {"frames", "black", "flat", "occluded", "max_dark_fraction", "bad_tick_flags"}
    np.testing.assert_array_equal(out["bad_tick_flags"], R.camera_bad_flags(frames, **LIMITS))


class _Sim:
    """The solver's piece reads with fixed values: positions, the grid fields, their physical groups, the ligament and the cut count."""

    def __init__(self, x, field, field_group, ligament=0.0, n_cuts=1):
        self._x, self._field, self._group = np.asarray(x, dtype=float), np.asarray(field), np.asarray(field_group)
        self._lig, self.n_cuts = ligament, n_cuts

    def positions(self):
        return self._x

    def pieces(self):
        return self._field

    def piece_groups(self):
        return self._group

    def connected_pieces(self):
        return int(len(np.unique(self._group[np.unique(self._field)])))

    def ligament_height(self, c, x):
        return self._lig


FRAME = (np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))  # e_v is the blade normal (y)


def test_the_piece_facts_are_the_p3_judge_and_the_small_piece_thickness_along_the_blade_normal():
    rng = np.random.default_rng(1)
    big = np.column_stack([rng.uniform(-0.05, 0.05, 70), rng.uniform(0.2, 0.3, 70), rng.uniform(0.0, 0.05, 70)])
    small = np.column_stack([rng.uniform(-0.05, 0.05, 30), np.linspace(0.100, 0.124, 30), rng.uniform(0.0, 0.05, 30)])
    sim = _Sim(np.vstack([big, small]), [0] * 70 + [1] * 30, [0, 1], ligament=0.0)
    out = R.piece_facts(sim, FRAME)
    assert out["connected_pieces"] == 2
    assert out["smallest_piece_frac"] == pytest.approx(0.3)  # 30 of 100 particles
    assert out["small_piece_thickness_mm"] == pytest.approx(24.0, abs=1e-9)  # the small piece's y extent, 0.100 to 0.124
    assert out["ligament_mm"] == 0.0


def test_one_piece_or_no_cut_gives_no_share_and_no_thickness_and_no_ligament_without_a_cut():
    one = _Sim(np.zeros((5, 3)), [0] * 5, [0], ligament=0.003, n_cuts=1)
    out = R.piece_facts(one, FRAME)
    assert out["smallest_piece_frac"] == 0.0 and out["small_piece_thickness_mm"] is None and out["connected_pieces"] == 1
    assert out["ligament_mm"] == pytest.approx(3.0)
    uncut = _Sim(np.zeros((5, 3)), [0] * 5, [0], n_cuts=0)
    assert R.piece_facts(uncut, FRAME)["ligament_mm"] is None


def test_an_arm_scene_contact_is_a_left_link_with_a_body_that_is_neither_the_arm_the_knife_nor_the_right_arm_above_the_threshold():
    left = {"link_a": SimpleNamespace(contact_list=lambda: [
        _contact("/World/left_arm/link_a", "/World/kitchen/counter", [0.0, 0.0, 2.0], dt=0.0),  # 4 N: a scene contact
        _contact("/World/left_arm/link_a", "/World/right_arm/link_b", [0.0, 0.0, 9.0], dt=0.0),  # the right arm: not the scene
        _contact("/World/left_arm/link_a", "/World/knife/blade", [0.0, 0.0, 9.0], dt=0.0),  # the knife: not the scene
        _contact("/World/left_arm/link_a", "/World/kitchen/counter", [0.0, 0.0, 0.1], dt=0.0),  # below the threshold
    ])}
    hits = R.arm_scene_contacts_of(left, "left_arm", phys_dt_s=0.5)
    assert len(hits) == 1 and hits[0][0] == "L:link_a" and hits[0][1] == "counter" and hits[0][2] == pytest.approx(4.0)


def test_an_arm_scene_contact_at_exactly_the_threshold_is_not_one():
    left = {"l": SimpleNamespace(contact_list=lambda: [_contact("/World/left_arm/x", "/World/counter", [0.0, 0.0, 0.5], dt=1.0)])}
    assert R.arm_scene_contacts_of(left, "left_arm", phys_dt_s=1.0) == []  # 0.5 N is not above 0.5 N
    right = {"r": SimpleNamespace(contact_list=lambda: [_contact("/World/right_arm/x", "/World/counter", [0.0, 0.0, 0.5], dt=1.0)])}
    assert R.arm_scene_contacts_of(right, "right_arm", phys_dt_s=1.0) == []  # the same boundary on the right arm


def test_a_right_arm_link_in_contact_with_the_kitchen_is_a_scene_contact_the_arm_is_its_own_body_not_the_left_arm():
    """Both arms are checked against the kitchen (audit 5c): a right-arm link touching the counter is a hit, named 'R:'. With the arm fixed to the
    left, the right arm's own body would be the 'other' one and the contact dropped."""
    right = {"link_b": SimpleNamespace(contact_list=lambda: [
        _contact("/World/right_arm/link_b", "/World/kitchen/counter", [0.0, 0.0, 2.0], dt=0.0),  # 4 N
    ])}
    hits = R.arm_scene_contacts_of(right, "right_arm", phys_dt_s=0.5)
    assert len(hits) == 1 and hits[0][0] == "R:link_b" and hits[0][1] == "counter" and hits[0][2] == pytest.approx(4.0)


def test_the_arms_against_each_other_and_either_arm_against_the_knife_are_not_scene_contacts():
    right = {"r": SimpleNamespace(contact_list=lambda: [
        _contact("/World/right_arm/r", "/World/left_arm/l", [0.0, 0.0, 9.0], dt=0.0),  # the other arm
        _contact("/World/right_arm/r", "/World/knife/blade", [0.0, 0.0, 9.0], dt=0.0),  # the knife
    ])}
    left = {"l": SimpleNamespace(contact_list=lambda: [
        _contact("/World/left_arm/l", "/World/right_arm/r", [0.0, 0.0, 9.0], dt=0.0),
        _contact("/World/left_arm/l", "/World/knife/blade", [0.0, 0.0, 9.0], dt=0.0),
    ])}
    assert R.arm_scene_contacts_of(right, "right_arm", phys_dt_s=0.5) == []
    assert R.arm_scene_contacts_of(left, "left_arm", phys_dt_s=0.5) == []


def test_an_arm_name_other_than_the_two_arms_is_refused():
    with pytest.raises(ValueError, match="arm must be one of"):
        R.arm_scene_contacts_of({}, "knife", phys_dt_s=0.5)


def test_the_background_bodies_come_from_the_scene_category_and_the_kitchen_scene_names_mesh_background_0():
    scene = {"objects_info": {"init_info": {
        "robot0": {"args": {"name": "robot0"}},
        "iter_1": {"args": {"category": "cutting_board"}},
        "mesh_background_0": {"args": {"category": "mesh_background", "visual_only": True}},
    }}}
    assert R.background_names_of(scene) == {"mesh_background_0": True}
    import json
    from pathlib import Path as P
    kitchen = P((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/lidar_kitchen_full_lidar/s14_og/reconstructed_og_scene.json'))
    if not kitchen.exists():
        pytest.skip(f"the kitchen scene is not on this machine: {kitchen}")
    assert R.background_names_of(json.loads(kitchen.read_text(encoding="utf-8"))) == {"mesh_background_0": True}


def test_a_knife_background_contact_counts_only_the_named_background_bodies_and_is_refused_without_names():
    knife = SimpleNamespace(contact_list=lambda: [
        _contact("/World/knife/blade", "/World/background/wall", [0.0, 0.0, 2.0], dt=0.0),  # 4 N against the background
        _contact("/World/knife/blade", "/World/board", [0.0, 0.0, 9.0], dt=0.0),  # not a background body
        _contact("/World/right_arm/x", "/World/knife/blade", [0.0, 0.0, 9.0], dt=0.0),  # the arm's, not the background's
    ])
    hits = R.knife_background_contacts_of(knife, 0.5, ("background",))
    assert len(hits) == 1 and hits[0][0] == "wall" and hits[0][1] == pytest.approx(4.0)
    with pytest.raises(ValueError, match="no background body names"):
        R.knife_background_contacts_of(knife, 0.5, None)


def test_the_wall_band_count_is_one_when_the_coupling_blew_on_it_and_zero_otherwise():
    assert R.wall_region_hits_of(SimpleNamespace(blown_reasons=[])) == 0
    assert R.wall_region_hits_of(SimpleNamespace(blown_reasons=["force_over_10x_cap"])) == 0
    assert R.wall_region_hits_of(SimpleNamespace(blown_reasons=["force_over_10x_cap", "wall_band"])) == 1


def test_every_source_line_says_what_the_reading_follows():
    root = Path(__file__).resolve().parents[1]
    for name, rel, line, text in R.SOURCE_MAP:
        lines = (root / rel).read_text(encoding="utf-8").splitlines()
        assert text in lines[line - 1], (name, rel, line, lines[line - 1][:120])


def test_the_arm_scene_flag_of_a_step_is_true_when_either_arm_touches_the_scene_above_the_threshold():
    kitchen = _contact("/World/left_arm/l", "/World/table", [0.0, 0.0, 2.0], dt=0.0)  # 4 N against the table
    left = {"l": SimpleNamespace(contact_list=lambda: [kitchen])}
    right = {"r": SimpleNamespace(contact_list=lambda: [_contact("/World/right_arm/r", "/World/pedestal_right", [0.0, 0.0, 2.0], dt=0.0)])}
    none_l = {"l": SimpleNamespace(contact_list=lambda: [_contact("/World/left_arm/l", "/World/right_arm/r", [0.0, 0.0, 9.0], dt=0.0)])}
    none_r = {"r": SimpleNamespace(contact_list=lambda: [_contact("/World/right_arm/r", "/World/knife/blade", [0.0, 0.0, 9.0], dt=0.0)])}
    assert R.arm_scene_contact_at_step(left, {}, phys_dt_s=0.5) is True
    assert R.arm_scene_contact_at_step({}, right, phys_dt_s=0.5) is True
    assert R.arm_scene_contact_at_step(none_l, none_r, phys_dt_s=0.5) is False  # the arms and the knife are not the scene
    at_limit = {"l": SimpleNamespace(contact_list=lambda: [_contact("/World/left_arm/l", "/World/table", [0.0, 0.0, 0.5], dt=1.0)])}
    assert R.arm_scene_contact_at_step(at_limit, {}, phys_dt_s=1.0) is False  # exactly 0.5 N is not above it


class _Prim:
    """A prim of a fake stage: a path, a collision flag, children and validity (the methods the readings use)."""

    def __init__(self, path, collision=False, children=(), valid=True):
        self._path, self._collision, self._children, self._valid = path, collision, list(children), valid

    def IsValid(self):
        return self._valid

    def GetChildren(self):
        return self._children

    def GetPath(self):
        return self._path


def _has_collision(prim):
    return prim._collision


def test_the_collision_prims_are_counted_under_the_prim_itself_included():
    tree = _Prim("/bg", children=[_Prim("/bg/a", collision=True, children=[_Prim("/bg/a/b", collision=True)]), _Prim("/bg/c")])
    assert R.collision_prims_under(tree, _has_collision) == 2
    assert R.collision_prims_under(_Prim("/bg"), _has_collision) == 0  # a visual-only background has none


def test_the_background_collider_reads_visual_only_and_the_count_under_the_object_s_prim():
    stage = _Stage({"/World/mesh_background_0": _Prim("/World/mesh_background_0", children=[_Prim("/World/mesh_background_0/m")])})
    obj = SimpleNamespace(prim_path="/World/mesh_background_0", visual_only=True)
    assert R.background_collider_of(stage, obj, _has_collision) == {"visual_only": True, "collision_prims": 0}
    missing = SimpleNamespace(prim_path="/World/nothing", visual_only=True)
    with pytest.raises(ValueError, match="not in the scene"):
        R.background_collider_of(stage, missing, _has_collision)


class _Stage:
    def __init__(self, prims):
        self._prims = prims

    def GetPrimAtPath(self, path):
        return self._prims.get(path, _Prim(path, valid=False))


def test_the_background_collider_reads_the_object_s_own_visual_only_flag_both_ways():
    """visual_only is read from the object, not fixed: a visible-and-colliding background reads False (its item is FAIL), a visual-only one True."""
    stage = _Stage({"/World/bg": _Prim("/World/bg", collision=True)})
    collider = SimpleNamespace(prim_path="/World/bg", visual_only=False)
    assert R.background_collider_of(stage, collider, _has_collision) == {"visual_only": False, "collision_prims": 1}
    visual = SimpleNamespace(prim_path="/World/bg", visual_only=True)
    assert R.background_collider_of(stage, visual, _has_collision)["visual_only"] is True


def test_the_background_guard_stops_a_scene_without_the_kitchen_background_before_physics():
    R.background_guard(True)  # present: no stop
    with pytest.raises(R.GuardError, match="no kitchen background"):
        R.background_guard(False)


def _contact(body0, body1, impulse, dt=0.0):
    return SimpleNamespace(body0=body0, body1=body1, impulse=impulse, dt=dt)


def test_an_arm_contact_is_a_left_arm_link_with_the_right_arm_or_the_knife_above_the_threshold():
    left = {"link_a": SimpleNamespace(contact_list=lambda: [
        _contact("/World/left_arm/link_a", "/World/right_arm/link_b", [0.0, 0.0, 2.0], dt=0.0),  # force 2/phys_dt
        _contact("/World/left_arm/link_a", "/World/knife/blade", [0.0, 0.0, 0.1], dt=0.0),  # below the threshold
        _contact("/World/left_arm/link_a", "/World/board", [0.0, 0.0, 9.0], dt=0.0),  # not the right arm or the knife
    ])}
    hits = R.arm_contacts_of(left, phys_dt_s=0.5)  # dt 0 -> the physics step: force = 2 / 0.5 = 4 N
    assert len(hits) == 1 and hits[0][0] == "L:link_a" and hits[0][1] == "link_b" and hits[0][2] == pytest.approx(4.0)


def test_the_arm_contact_threshold_is_t1s_half_newton():
    assert R.ARM_CONTACT_N == 0.5
    left = {"l": SimpleNamespace(contact_list=lambda: [_contact("/left_arm/x", "/right_arm/y", [0.0, 0.0, 0.49], dt=1.0)])}
    assert R.arm_contacts_of(left, phys_dt_s=1.0) == []  # 0.49 N: below the 0.5 N threshold
    left = {"l": SimpleNamespace(contact_list=lambda: [_contact("/left_arm/x", "/right_arm/y", [0.0, 0.0, 0.5], dt=1.0)])}
    assert R.arm_contacts_of(left, phys_dt_s=1.0) == []  # exactly 0.5 N is not above it: T1 tests f > ARM_CONTACT_N, so the boundary is out
    left = {"l": SimpleNamespace(contact_list=lambda: [_contact("/left_arm/x", "/right_arm/y", [0.0, 0.0, 0.51], dt=1.0)])}
    assert len(R.arm_contacts_of(left, phys_dt_s=1.0)) == 1  # 0.51 N: above


def test_a_left_arm_link_in_contact_with_the_knife_above_the_threshold_is_an_arm_contact():
    """The knife is one of the two bodies an arm contact counts (T1 1426–1433): a left link on the knife above the threshold is a hit, named by the
    knife's body. Without the knife clause this contact would be dropped, and no other test has a knife contact above the threshold."""
    left = {"link_a": SimpleNamespace(contact_list=lambda: [
        _contact("/World/left_arm/link_a", "/World/knife/blade", [0.0, 0.0, 2.0], dt=0.0),  # force 2 / 0.5 = 4 N
    ])}
    hits = R.arm_contacts_of(left, phys_dt_s=0.5)
    assert len(hits) == 1 and hits[0][0] == "L:link_a" and hits[0][1] == "blade" and hits[0][2] == pytest.approx(4.0)


def test_the_cut_count_is_the_accepted_entries_of_the_cut_log():
    log = [{"piece": 1}, {"refused": "not a cut"}, {"piece": 2}]
    assert R.cut_accepted_count(log) == 2 and R.cut_accepted_count([]) == 0


def test_camera_counts_come_from_t1_s_statistics_and_the_per_tick_flags_are_not_made_up():
    import tofu_record
    limits = {"black_mean": TT.THRESHOLDS["camera_black_mean"], "flat_std": TT.THRESHOLDS["camera_flat_std"],
              "occluded_channel_max": TT.THRESHOLDS["camera_occluded_channel_max"],
              "occluded_fraction": TT.THRESHOLDS["camera_occluded_fraction"]}
    rng = np.random.default_rng(0)
    frames = {"front": [rng.integers(40, 200, size=(16, 16, 3), dtype=np.uint8) for _ in range(3)]}
    stats = R.camera_counts(frames, limits)
    assert stats["front"]["frames"] == 3
    t1 = tofu_record.camera_frame_stats({"front": np.stack(frames["front"])}, **limits)["front"]
    flags = stats["front"]["bad_tick_flags"]
    assert flags.shape == (3,) and int(flags.sum()) == t1["bad_frames"]  # the per-tick flags are T1's rule, frame by frame, not invented


def test_the_gripper_pose_by_kinematics_is_the_gap_s_gripper_link_pose():
    import elrobot_kin as ek
    robot = ek.Robot()
    q = np.array([0.1, -0.2, 0.3, 0.4, -0.1, 0.2, 0.05, 2.0, 0.1, 0.25, -0.15, 0.3, 0.2, -0.1, 0.4, 2.2])
    M = R.gripper_mats_fk([q], robot)[0]
    from arm_poses import arm_link_poses
    from arm_ik import BASE_WORLD_M, GRIPPER_LINK
    assert np.allclose(M, arm_link_poses(robot, q[8:15], q[15], BASE_WORLD_M["right"])[GRIPPER_LINK])


def test_every_reading_field_of_the_facts_is_filled_by_a_reader_or_named_on_g1():
    """Coverage: the facts module's reading fields are each a reader's field or a G1 name (with its reason); the two sets do not overlap; every G1
    name is a RunState field. Nothing is left out silently."""
    import t2_run_facts as F
    all_fields = {f.name for f in dataclasses.fields(RS.RunState)}
    g1_base = {g.split(".")[0] for g in R.G1_FIELDS}
    assert R.READER_FIELDS <= all_fields and g1_base <= all_fields
    assert not (R.READER_FIELDS & g1_base)  # a field is read or open, never both
    for field in F.READING_FIELDS - {"record_errors"}:
        assert field in R.READER_FIELDS or field in g1_base or field in R.T2_SOURCE_FIELDS, field
    assert not (set(R.T2_SOURCE_FIELDS) & (R.READER_FIELDS | g1_base))
    assert set(R.T2_SOURCE_FIELDS) <= all_fields


def test_a_reading_that_raises_is_absorbed_the_run_still_builds_and_only_its_item_is_inconclusive():
    """The reading path: one reading raises during the run; read_guarded absorbs it into record_errors, its key is left out, the RunState builds
    (the field is optional), the record builds, and the verdict's item for that reading is INCONCLUSIVE with its reason. The other items are not
    touched by it."""
    import test_elrobot_t2_run_facts as TF
    import test_elrobot_t2_run_assemble_values as TV
    import t2_record as REC
    import t2_v1_judge as J
    import t2_run_assemble as A
    record_errors = {}

    def contacts_raise():
        raise RuntimeError("the contact reports are gone")

    readings = TF._readings(TF._runner_facts())
    readings["step"]["arm_collision"] = R.read_guarded(record_errors, "arm_collision", contacts_raise)
    readings["record_errors"] = record_errors
    facts = F.facts_from_readings(readings)
    assert np.isnan(facts["arm_collision_flag_steps"]).all() and "arm_collision" in record_errors  # measured nothing, and named
    assert facts["record_errors"]["arm_collision"]["first_error"] == "RuntimeError: the contact reports are gone"
    run = A.assemble_run_state(TV._loop(), facts)  # the run builds without the optional reading
    ep, arr = REC.build_episode_record(run)
    assert "arm_collision" in str(ep.get("record_errors", {}))  # the record names the reading
    out = J.episode_verdict(ep, arr, {J.speed_key(0.03): {"ref_med": 1.0, "ref_max": 2.0, "window_steps": [37, 120], "speed_m_s": J.speed_key(0.03)}},
                            {key: ep["solver"][key] for key in ("knife", "config", "coupling", "plate")}, 144)
    item_5b = next(row for row in out["items"] if row["item"] == "5b")
    assert item_5b["status"] == J.INCONCLUSIVE


def test_a_guard_raises_before_the_run_and_a_reading_never_absorbs_it():
    """The guard path: a guard that fails raises GuardError; read_guarded does not absorb it (the run stops before it starts), while an ordinary
    reading's exception is absorbed. Both paths are checked here together."""
    record_errors = {}
    with pytest.raises(R.GuardError, match="asset identity"):
        R.read_guarded(record_errors, "asset", lambda: R.guard(False, "asset identity does not match the pinned file"))
    assert record_errors == {}  # the guard left no reading error: it stopped the run
    assert R.read_guarded(record_errors, "ok", lambda: 3) == 3 and record_errors == {}
    assert R.read_guarded(record_errors, "bad", lambda: 1 / 0) is None
    assert record_errors["bad"]["first_error"].startswith("ZeroDivisionError") and record_errors["bad"]["count"] == 1


def test_the_board_physx_top_is_the_aabb_upper_z_in_kitchen_millimetres():
    """A board root link whose aabb tops at 0.011044 m (the plane's value) reads 11.044 mm; one whose top is 0.011 m reads 11.0 mm, 0.044 mm below
    the plane, which is the hand count (11.0 - 11.044). The solver frame is not involved: the reader takes no map."""
    import numpy as np
    from types import SimpleNamespace
    import t2_run_readings as R

    board = SimpleNamespace(aabb=(np.array([-0.2, -0.1, 0.0]), np.array([0.3, 0.2, 0.011044])))
    assert R.board_physx_top_mm(board) == pytest.approx(11.044, abs=1e-9)
    lower = SimpleNamespace(aabb=(np.array([-0.2, -0.1, 0.0]), np.array([0.3, 0.2, 0.011])))
    assert R.board_physx_top_mm(lower) - 11.044 == pytest.approx(-0.044, abs=1e-9)


# -- 11판 3h: the small piece's thickness along its own thinnest axis, and the angle of that axis to e_v (record only for the angle) ---------

FIXTURES_8G = Path(__file__).resolve().parent / "fixtures" / "t2_8g"


def _two_groups(small_points):
    """A solver state with the small piece's particles (group 0) and a larger group far from it (group 1: 300 points, so the small one is the
    smallest whatever the small piece's count, as long as it has fewer than 300)."""
    big = np.column_stack([np.full(300, 1.0), np.linspace(0.0, 0.2, 300), np.zeros(300)])
    x = np.vstack([small_points, big])
    return _Sim(x, [0] * len(small_points) + [1] * len(big), [0, 1], ligament=0.0)


def test_a_slab_thin_along_e_v_has_its_e_v_thickness_and_a_zero_angle():
    grid = np.array([[x, y, z] for x in (-0.05, 0.0, 0.05) for y in (0.100, 0.112, 0.124) for z in (0.0, 0.05)])  # diagonal covariance
    out = R.piece_facts(_two_groups(grid), FRAME)
    assert out["small_piece_pca_thickness_mm"] == pytest.approx(24.0, abs=1e-9)
    # arccos of a dot product that is 1 up to rounding: the angle is only known to ~sqrt(machine eps) rad here (about 1e-6 deg), so the
    # tolerance is 1e-5 deg. Record only, and the 8g judge never reads the angle.
    assert out["small_piece_pca_axis_vs_ev_deg"] == pytest.approx(0.0, abs=1e-5)
    assert out["small_piece_thickness_mm"] == pytest.approx(24.0, abs=1e-9)


def test_a_slab_tilted_about_x_reads_its_true_thickness_where_the_e_v_extent_does_not():
    """A 24 mm slab (thin along its local z) tilted 30 degrees about x. The e_v extent is 12 mm + 40 mm × cos 30 = 46.64 mm; the principal
    axis gives the slab's 24 mm, and its angle to e_v is 60 degrees (the thin axis is (0, −sin 30, cos 30), |dot| with e_v is sin 30)."""
    from scipy.spatial.transform import Rotation

    local = np.array([[u, v, w] for u in (-0.025, 0.0, 0.025) for v in (-0.02, 0.0, 0.02) for w in (-0.012, 0.0, 0.012)])
    tilted = Rotation.from_rotvec([np.radians(30.0), 0.0, 0.0]).apply(local)
    out = R.piece_facts(_two_groups(tilted), FRAME)
    assert out["small_piece_pca_thickness_mm"] == pytest.approx(24.0, abs=1e-9)
    assert out["small_piece_pca_axis_vs_ev_deg"] == pytest.approx(60.0, abs=1e-6)
    assert out["small_piece_thickness_mm"] == pytest.approx(46.641016, abs=1e-6)  # the e_v extent: recorded, not judged


def test_fewer_than_two_groups_or_no_cut_leave_the_principal_axis_values_out():
    one = _Sim(np.zeros((5, 3)), [0] * 5, [0], ligament=0.003, n_cuts=1)
    out = R.piece_facts(one, FRAME)
    assert out["small_piece_pca_thickness_mm"] is None and out["small_piece_pca_axis_vs_ev_deg"] is None
    uncut = _Sim(np.zeros((5, 3)), [0] * 5, [0], n_cuts=0)
    out = R.piece_facts(uncut, FRAME)
    assert out["small_piece_pca_thickness_mm"] is None and out["small_piece_pca_axis_vs_ev_deg"] is None


@pytest.mark.parametrize("case, ev_mm, pca_mm, angle_deg", [
    ("v1try1_step1896", 28.744848992886986, 22.96909060995584, 88.89177226902065),
    ("cf_raise8_step1896", 26.607516161539234, 23.739644347137496, 11.363938929005402),
])
def test_the_real_small_piece_of_research_2_gives_the_values_recomputed_from_its_particles(case, ev_mm, pca_mm, angle_deg):
    """Research 2's end-state particles (tests/fixtures/t2_8g, SOURCE.md): the expected values are the ones the .npy files give by the 8g
    definition. The state's other group is a dummy: it only has to be the larger one (24840 particles, as in the fixture)."""
    x_small = np.load(FIXTURES_8G / f"{case}_small_piece_x_m.npy", allow_pickle=False)
    origin = np.load(FIXTURES_8G / f"{case}_origin_m.npy", allow_pickle=False)
    e_v = np.load(FIXTURES_8G / f"{case}_e_v.npy", allow_pickle=False)
    assert x_small.shape == (8280, 3) and x_small.dtype == np.float64
    big = np.zeros((24840, 3))
    sim = _Sim(np.vstack([x_small, big]), [0] * 8280 + [1] * 24840, [0, 1], ligament=0.0)
    out = R.piece_facts(sim, (origin, np.zeros(3), e_v, np.zeros(3)))
    assert out["smallest_piece_frac"] == pytest.approx(0.25)
    assert out["small_piece_thickness_mm"] == pytest.approx(ev_mm, rel=1e-9)
    assert out["small_piece_pca_thickness_mm"] == pytest.approx(pca_mm, rel=1e-9)
    assert out["small_piece_pca_axis_vs_ev_deg"] == pytest.approx(angle_deg, abs=1e-6)


def test_a_slab_turned_about_a_general_axis_reads_its_thickness_and_the_angle_its_normal_makes_with_e_v():
    """The same 24 mm slab turned 40 degrees about the diagonal (1, 1, 1): the thin axis is the rotated z axis, so the principal-axis value is
    24 mm, and the angle is arccos(|R z · e_v|) from the rotation itself (not from the code under test)."""
    from scipy.spatial.transform import Rotation

    local = np.array([[u, v, w] for u in (-0.025, 0.0, 0.025) for v in (-0.02, 0.0, 0.02) for w in (-0.012, 0.0, 0.012)])
    rot = Rotation.from_rotvec(np.radians(40.0) * np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0))
    out = R.piece_facts(_two_groups(rot.apply(local)), FRAME)
    normal = rot.apply(np.array([0.0, 0.0, 1.0]))
    expected_angle = float(np.degrees(np.arccos(min(1.0, abs(float(normal @ np.array([0.0, 1.0, 0.0])))))))
    assert out["small_piece_pca_thickness_mm"] == pytest.approx(24.0, abs=1e-9)
    assert out["small_piece_pca_axis_vs_ev_deg"] == pytest.approx(expected_angle, abs=1e-6)
    assert 0.0 < expected_angle < 90.0  # a real tilt, not a case that any axis would pass
