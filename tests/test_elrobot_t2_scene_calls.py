# SPDX-License-Identifier: Apache-2.0
"""The T2 kitchen scene as an ordered call list (scripts/elrobot/twoarm/t2_scene_calls.py, EPISODE_T2_SCENE_APPLY.md), on CPU.

The plan and the scene JSON are the pinned files (read here; skipped when they are not on this machine). The board's levelling is checked on the
board's shape summary (pinned to its USD) and on a synthetic slab tilted by forty degrees. Nothing here starts a simulator.
"""

import copy, os
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_asset_guard as G  # noqa: E402
import t2_kitchen as K  # noqa: E402
import t2_layout as L  # noqa: E402
import t2_scene_calls as C  # noqa: E402


def _need(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    return pytest.mark.skipif(bool(missing), reason=f"not on this machine: {missing}")


needs_files = _need(K.CART_FILE, K.BOARD_RECORD, K.SCENE_FILE, L.LAYOUT)


@pytest.fixture(scope="module")
def plan():
    layout, _ = L.load_pinned_layout()
    return K.kitchen_plan(layout)


@pytest.fixture(scope="module")
def scene():
    return json.loads(K.SCENE_FILE.read_bytes())


@pytest.fixture(scope="module")
def shape():
    return C.load_board_shape()


def _yaw(q_xyzw):
    R = Rot.from_quat(q_xyzw).as_matrix()
    return math.degrees(math.atan2(R[1, 0], R[0, 0]))


RECORD_POS = np.array([-0.1447, -0.0347, 0.0058])
RECORD_ORI = [0.6594, 0.6106, 0.3305, 0.2883]


def test_the_board_shape_is_pinned_to_its_usd(tmp_path):
    d = json.loads(C.BOARD_SHAPE_FILE.read_text(encoding="utf-8"))
    assert d["usd_sha256"] == C.BOARD_USD_SHA256
    bad = tmp_path / "other.json"
    bad.write_text(json.dumps(dict(d, usd_sha256="0" * 64)), encoding="utf-8")
    with pytest.raises(ValueError, match="extracted from"):
        C.load_board_shape(bad)
    shape = C.load_board_shape()
    assert shape["cov"].shape == (3, 3) and shape["hull"].shape[1] == 3 and len(shape["hull"]) > 3


def test_the_recorded_board_levels_flat_on_the_table(shape):
    p2, q2 = C.level_board_pose(RECORD_POS, RECORD_ORI, shape)
    R = Rot.from_quat(q2).as_matrix()
    thin = R @ np.linalg.eigh(shape["cov"])[1][:, 0]
    assert abs(abs(thin[2]) - 1.0) < 1e-9  # the thin direction is vertical
    zs = (R @ shape["hull"].T)[2] + p2[2]
    assert zs.min() == pytest.approx(0.0, abs=1e-9)  # the bottom on the table
    assert 1e3 * (zs.max() - zs.min()) == pytest.approx(11.044, abs=0.01)  # the visual mesh's own thickness (P3's board top), not scaled
    assert _yaw(RECORD_ORI) == pytest.approx(87.937, abs=0.01)  # the plan's recorded yaw


def test_the_p3_rule_turns_the_board_about_a_tenth_of_a_degree_in_yaw_and_no_more(shape):
    _p, q = C.level_board_pose(RECORD_POS, RECORD_ORI, shape)
    assert _yaw(q) == pytest.approx(88.03, abs=0.01)  # the minimal turn, as P3's level_board gives it
    assert _yaw(q) - _yaw(RECORD_ORI) == pytest.approx(0.09, abs=0.01)  # the record's 87.94 deg moves by this much


def test_the_recorded_board_is_tilted_about_one_degree_and_the_levelled_one_is_not(shape):
    """The record's board normal is 1.19 deg from vertical; the levelled board's is exactly vertical (the flattening's whole change)."""
    n_rec = Rot.from_quat(RECORD_ORI).as_matrix() @ np.linalg.eigh(shape["cov"])[1][:, 0]
    tilt_rec = math.degrees(math.acos(min(1.0, abs(float(n_rec[2])))))
    assert tilt_rec == pytest.approx(1.19, abs=0.02)
    _p, q = C.level_board_pose(RECORD_POS, RECORD_ORI, shape)
    n_new = Rot.from_quat(q).as_matrix() @ np.linalg.eigh(shape["cov"])[1][:, 0]
    assert math.degrees(math.acos(min(1.0, abs(float(n_new[2]))))) == pytest.approx(0.0, abs=1e-6)


def _record_visual():
    z = np.load(RECORD_NPZ, allow_pickle=True)
    info = json.loads(str(z["info"]))
    return z["iter_1__visual_v"], info["objects"]["iter_1"]


RECORD_NPZ = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout_kitchen/board_move_20261114/objects_world_board_minus80mm.npz'))


def _scene_pose():
    """The board's pose in the scene JSON (before the 80 mm move), read from the pinned scene."""
    scene = json.loads(K.SCENE_FILE.read_bytes())
    return K.scene_root_pose(scene, C.BOARD_NAME)


def _nn_mm(points_world, record_vertices):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(record_vertices).query(points_world)
    return d * 1e3


@pytest.mark.skipif(not RECORD_NPZ.exists(), reason="the research 1 board record is not on this machine")
def test_the_record_pose_maps_the_hull_onto_the_record_vertices_except_its_tessellation(shape):
    """The research 1 record's board is the scene's pose moved by 80 mm, with the same orientation (its vertices are that pose applied to the
    asset). The record's visual mesh is not the asset's vertex set: of the visual hull's points, most match within 0.1 mm and a few corners are
    absent (the record has 21,949 vertices, 20,003 of them distinct). The control for the record comparison below."""
    Vrec, obj = _record_visual()
    W = Rot.from_quat(np.asarray(obj["pose_ori"])).as_matrix() @ shape["hull"].T + np.asarray(obj["pose_pos"])[:, None]
    d = _nn_mm(W.T, Vrec)
    assert int((d <= 0.1).sum()) >= 650
    assert float(np.median(d)) < 1e-3


@pytest.mark.skipif(not RECORD_NPZ.exists(), reason="the research 1 board record is not on this machine")
def test_the_levelled_and_moved_board_differs_from_the_record_by_its_tilt_yaw_and_height(shape):
    """The decomposition of the difference, on the same hull: the levelled board against the record's pose moved by 80 mm (the move is the
    plan's; the record's z is 1.045 mm above the scene's). The record's board is not flat: the tilt is what the comparison measures."""
    Vrec, obj = _record_visual()
    scene_pos, _ = _scene_pose()
    p_l, q_l = C.level_board_pose(scene_pos, obj["pose_ori"], shape)
    p_l = p_l + np.array([0.0, -0.08, 0.0])  # the 80 mm move, after the levelling
    rec_bottom, rec_top = float(Vrec[:, 2].min()), float(Vrec[:, 2].max())
    assert rec_bottom * 1e3 == pytest.approx(0.4, abs=0.05)  # the record's lowest vertex
    assert rec_top * 1e3 == pytest.approx(14.2, abs=0.05)  # its highest: 13.8 mm of height from the tilt, not 11.1
    W_l = Rot.from_quat(q_l).as_matrix() @ shape["hull"].T + p_l[:, None]
    d_l = _nn_mm(W_l.T, Vrec)
    # the levelled board's xy is the record's xy (the move), and its yaw differs by 0.09 deg; the tilt is the rest of the difference
    np.testing.assert_allclose(p_l[:2], np.asarray(obj["pose_pos"])[:2], atol=1e-4)
    assert float(np.median(d_l)) > 0.5  # the levelled board is not the record's board: its tilt is a millimetre-scale shift at the corners


@pytest.mark.xfail(strict=True, reason="the levelled and moved board against the record's vertices: the criterion of 0.5 mm (max) is not met, "
                                       "because the record is not flat (its 1.19 deg tilt) and its tessellation misses a few corners; "
                                       "recorded and not changed after the result (coordinator's rule)")
@pytest.mark.skipif(not RECORD_NPZ.exists(), reason="the research 1 board record is not on this machine")
def test_the_levelled_and_moved_board_matches_the_research_record_within_half_a_mm(shape):
    Vrec, obj = _record_visual()
    scene_pos, _ = _scene_pose()
    p_l, q_l = C.level_board_pose(scene_pos, obj["pose_ori"], shape)
    p_l = p_l + np.array([0.0, -0.08, 0.0])
    d = _nn_mm((Rot.from_quat(q_l).as_matrix() @ shape["hull"].T + p_l[:, None]).T, Vrec)
    assert float(d.max()) <= 0.5


#: The replacement criteria: the coordinator's approval after the 0.5 mm maximum-distance criterion failed (xfail above). The numbers are fixed
#: before the result is read again and are not changed after it.
REPLACEMENT_XY_MM = 0.5  # the vertex mean's xy against the research 1 record's vertex mean
REPLACEMENT_YAW_DEG = 0.2  # the yaw against the record's
REPLACEMENT_TOP_MM = 1.0  # the top against the plan's board_top_kitchen_m
REPLACEMENT_TILT_DEG = 0.05  # the normal against the vertical, after the levelling

REPLACEMENT_NOTE = ("코디네이터의 틀린 지표(기록 정점과 최대 거리 ≤ 0.5 mm)가 실패하는 것을 본 뒤에 교체한 사후 기준이다; "
                    "원래 결과(최대 8.58 mm, 기록은 평평하게 하지 않은 도마이고 기울기 1.19°가 원인)는 xfail 시험에 그대로 있다.")


def test_board_top_is_the_highest_point_of_the_board_at_its_pose():
    """board_top is the highest world z of the board's points (the top the replacement criterion 2 reads): a 10 mm slab whose bottom is at
    z 0.4 m has its top at 0.405 m; the lowest point would be 0.395 m. Exact, from a box with a known top."""
    half = np.array([0.1, 0.05, 0.005])
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * half
    shape = {"centroid": np.zeros(3), "cov": np.diag((2 * half) ** 2 / 12.0), "hull": corners}
    assert C.board_top([0.0, 0.0, 0.4], [0.0, 0.0, 0.0, 1.0], shape) == pytest.approx(0.405, abs=1e-12)
    assert C.board_top([0.0, 0.0, 0.4], [0.0, 0.0, 0.0, 1.0], shape) != pytest.approx(0.395, abs=1e-6)


@needs_files
@pytest.mark.skipif(not RECORD_NPZ.exists(), reason="the research 1 board record is not on this machine")
def test_the_levelled_and_moved_board_is_where_the_plan_says_by_vertex_mean_yaw_top_and_tilt(shape, plan):
    """The levelled board moved by 80 mm sits where the plan says, by four measures (the replacement criteria): the vertex mean's xy within 0.5 mm
    of the research 1 record's, the yaw within 0.2 deg of the record's, the top within 1 mm of the plan's board_top_kitchen_m (11.040 mm; P3's setup
    value 11.044 mm is 0.004 mm away from it and passes too), and the normal within 0.05 deg of the vertical.

    코디네이터의 틀린 지표(기록 정점과 최대 거리 ≤ 0.5 mm)가 실패하는 것을 본 뒤에 교체한 사후 기준이다; 원래 결과(최대 8.58 mm, 기록은 평평하게 하지 않은 도마이고 기울기 1.19°가 원인)는 xfail 시험에 그대로 있다.
    """
    Vrec, obj = _record_visual()
    scene_pos, _ = _scene_pose()
    p_l, q_l = C.level_board_pose(scene_pos, obj["pose_ori"], shape)
    p_l = p_l + np.array([0.0, -0.08, 0.0])
    R = Rot.from_quat(q_l).as_matrix()
    mean_ours = p_l + R @ shape["centroid"]  # the centroid of all the asset's vertices, at this pose
    mean_rec = Vrec.mean(axis=0)
    assert float(np.hypot(*(mean_ours[:2] - mean_rec[:2]))) * 1e3 <= REPLACEMENT_XY_MM
    assert abs(_yaw(q_l) - _yaw(obj["pose_ori"])) <= REPLACEMENT_YAW_DEG
    assert abs(C.board_top(p_l, q_l, shape) - plan["board_top_kitchen_m"]) * 1e3 <= REPLACEMENT_TOP_MM
    thin = R @ np.linalg.eigh(shape["cov"])[1][:, 0]
    assert math.degrees(math.acos(min(1.0, abs(float(thin[2]))))) <= REPLACEMENT_TILT_DEG


def test_levelling_keeps_the_centroid_in_x_and_y(shape):
    p2, q2 = C.level_board_pose(RECORD_POS, RECORD_ORI, shape)
    c = shape["centroid"]
    before = RECORD_POS + Rot.from_quat(RECORD_ORI).as_matrix() @ c
    after = p2 + Rot.from_quat(q2).as_matrix() @ c
    np.testing.assert_allclose(after[:2], before[:2], atol=1e-9)


def test_levelling_a_synthetic_slab_tilted_by_forty_degrees_keeps_its_thickness_and_yaw():
    """A 200 x 100 x 10 mm box, its normal turned 40 degrees from the local z. Its shape summary is exact: the covariance of a box is diagonal in
    the box's own frame, and its hull is its eight corners (sampled points would tilt the thin direction by a fraction of a degree)."""
    half = np.array([0.1, 0.05, 0.005])
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * half
    tilt = Rot.from_rotvec(np.radians(40.0) * np.array([1.0, 0.3, 0.0])).as_matrix()
    cov_local = np.diag((2 * half) ** 2 / 12.0)
    shape = {"centroid": np.zeros(3), "cov": tilt @ cov_local @ tilt.T, "hull": corners @ tilt.T}
    ori = Rot.from_rotvec([0.2, -0.1, 0.9]).as_quat()
    pos = np.array([0.3, -0.2, 0.4])
    p2, q2 = C.level_board_pose(pos, ori, shape)
    R = Rot.from_quat(q2).as_matrix()
    zs = (R @ shape["hull"].T)[2] + p2[2]
    assert zs.min() == pytest.approx(0.0, abs=1e-9)
    assert 1e3 * (zs.max() - zs.min()) == pytest.approx(10.0, abs=1e-6)  # the thickness of the slab
    thin = R @ np.linalg.eigh(shape["cov"])[1][:, 0]
    assert abs(abs(thin[2]) - 1.0) < 1e-9
    # the turn is the smallest one: its angle is the angle between the normal and the vertical, as the P3 rule takes it
    R0 = Rot.from_quat(ori).as_matrix()
    n_w = R0 @ np.linalg.eigh(shape["cov"])[1][:, 0]
    if n_w[2] < 0:
        n_w = -n_w
    turn = (R @ R0.T)
    assert math.degrees(Rot.from_matrix(turn).magnitude()) == pytest.approx(math.degrees(math.acos(float(n_w[2]))), abs=1e-6)


@needs_files
def test_the_call_list_is_in_the_documented_order(plan, scene, shape):
    types = [c["op"] for c in C.scene_calls(plan, scene, shape)]
    assert types == (["remove"] * 3 + ["json_board_pose"] + ["scene_object"] * 7 + ["json_fixed_base"] * 6 + ["add_box"] * 3
                     + ["place_robot"] * 2 + ["guard"] * 4)


@needs_files
def test_every_kept_prop_is_fixed_in_memory_at_its_plan_pose_and_the_background_is_not(plan, scene, shape):
    """The props fell 1.0–1.8 m at the camera guard (PROPS_FELL_T2_ko.md): each kept prop except the background has a json_fixed_base call
    (fixed_base True, the plan's pose; the board's levelled one); the background has none."""
    fixed = [c for c in C.scene_calls(plan, scene, shape) if c["op"] == "json_fixed_base"]
    assert [c["name"] for c in fixed] == [n for n in plan["kept"] if n != C.BACKGROUND]
    assert len(fixed) == 6 and all(c["fixed_base"] is True and c["zero_velocity"] is True for c in fixed)
    board_pos, board_ori = C.level_board_pose(plan["board"]["pos"], plan["board"]["ori"], shape)
    for c in fixed:
        pos, ori = (board_pos, board_ori) if c["name"] == C.BOARD_NAME else plan["poses"][c["name"]]
        np.testing.assert_allclose(c["pos"], pos, atol=1e-12)
        np.testing.assert_allclose(c["ori"], ori, atol=1e-12)
    assert C.BACKGROUND not in [c["name"] for c in fixed]


@needs_files
def test_the_removed_objects_are_the_runner_removes_in_scene_order(plan, scene, shape):
    names = [c["name"] for c in C.scene_calls(plan, scene, shape) if c["op"] == "remove"]
    assert names == ["robot0", "iter_4", "iter_0"] == plan["removed"]
    assert set(names) == set(G.RUNNER_REMOVES)


@needs_files
def test_each_kept_object_carries_its_own_collision_flag_from_the_scene_json(plan, scene, shape):
    calls = [c for c in C.scene_calls(plan, scene, shape) if c["op"] == "scene_object"]
    assert [c["name"] for c in calls] == plan["kept"]
    init = scene["objects_info"]["init_info"]
    for c in calls:
        args = init[c["name"]]["args"]
        assert c["visual_only"] == bool(args.get("visual_only", False)), c["name"]
        assert c["collision"] == (not c["visual_only"]), c["name"]  # the scene's flag, nothing decided here
    background = next(c for c in calls if c["name"] == C.BACKGROUND)
    assert background["visual_only"] is True and background["collision"] is False


@needs_files
def test_the_kept_objects_stand_at_the_plan_poses_and_the_board_at_the_levelled_one(plan, scene, shape):
    calls = [c for c in C.scene_calls(plan, scene, shape) if c["op"] == "scene_object"]
    for c in calls:
        if c["name"] == C.BOARD_NAME:
            continue
        pos, ori = plan["poses"][c["name"]]
        np.testing.assert_allclose(c["pos"], pos, atol=1e-12)
        np.testing.assert_allclose(c["ori"], ori, atol=1e-12)
    board = next(c for c in C.scene_calls(plan, scene, shape) if c["op"] == "json_board_pose")
    p2, q2 = C.level_board_pose(plan["board"]["pos"], plan["board"]["ori"], shape)
    np.testing.assert_allclose(board["pos"], p2, atol=1e-12)
    np.testing.assert_allclose(board["ori"], q2, atol=1e-12)


@needs_files
def test_the_board_move_is_the_plan_s_eighty_mm_from_the_scene_and_the_velocities_are_zero(plan, scene, shape):
    board = next(c for c in C.scene_calls(plan, scene, shape) if c["op"] == "json_board_pose")
    pos_scene, _ = K.scene_root_pose(scene, C.BOARD_NAME)
    assert board["moved_by_board_move_m"] == pytest.approx([0.0, -0.08, 0.0])
    np.testing.assert_allclose(plan["board"]["pos"][:2], pos_scene[:2] + np.array([0.0, -0.08]), atol=1e-6)
    assert board["zero_velocity"] is True and board["scale"] == "unchanged"
    assert all(c["zero_velocity"] for c in C.scene_calls(plan, scene, shape) if c["op"] in ("scene_object", "add_box", "place_robot"))


@needs_files
def test_the_boxes_and_the_robot_bases_are_the_plan_s(plan, scene, shape):
    calls = C.scene_calls(plan, scene, shape)
    boxes = [c for c in calls if c["op"] == "add_box"]
    assert [b["name"] for b in boxes] == [b["name"] for b in plan["boxes"]] == ["cart", "pedestal_left", "pedestal_right"]
    for b, want in zip(boxes, plan["boxes"]):
        np.testing.assert_allclose(b["centre"], want["centre_m"], atol=1e-12)
        np.testing.assert_allclose(b["size"], want["size_m"], atol=1e-12)
        assert b["collision"] is True
    robots = [c for c in calls if c["op"] == "place_robot"]
    assert [r["side"] for r in robots] == ["left", "right"]
    for r in robots:
        np.testing.assert_allclose(r["base"], plan["robots"][r["side"]]["base_kitchen"], atol=1e-12)
        assert r["quat_xyzw"] == [0.0, 0.0, 0.0, 1.0]


@needs_files
def test_the_start_guards_are_the_background_the_kept_names_the_removed_names_and_the_robot_bases(plan, scene, shape):
    guards = [c for c in C.scene_calls(plan, scene, shape) if c["op"] == "guard"]
    assert [g["kind"] for g in guards] == ["background", "kept_names", "removed_names", "robot_bases"]
    assert guards[0]["name"] == C.BACKGROUND and guards[0]["visual_only"] is True
    assert guards[1]["names"] == plan["kept"]
    assert guards[2]["names"] == sorted(G.RUNNER_REMOVES)
    assert guards[3]["tolerance_m"] == pytest.approx(1e-4)


@needs_files
def test_the_scene_json_is_not_changed_by_the_call_list(plan, scene, shape):
    before = copy.deepcopy(scene)
    C.scene_calls(plan, scene, shape)
    assert scene == before


@needs_files
def test_a_kept_list_that_disagrees_with_the_scene_is_refused(plan, scene, shape):
    fake = dict(plan, kept=plan["kept"][:-1])
    with pytest.raises(ValueError, match="kept names"):
        C.scene_calls(fake, scene, shape)


COPY = TWOARM / "episode_t2.py"

#: The draft's world-frame literals (EPISODE_T2_SCENE_APPLY.md, section 11), each as the copy writes it: the test checks the copy still has it.
DRAFT_LITERALS = (
    "RIGHT = np.array([0.10, 0.0, 0.0])",
    "LEFT = np.array([-0.10, 0.0, 0.0])",
    "BOARD_TOP_Z = -0.06",
    "BOARD_CENTRE = np.array([0.0, 0.18, -0.06])",
    "PARK_POS = rig.point(np.array([3.0, 3.0, 3.0]))",
    "for x in (-0.15, 0.15) for y in (0.05, 0.31) for z in (BOARD_TOP_Z,)",
    'p_press_cam = np.asarray(lay["layout"]["left_press"]["press_point_world_m"], dtype=float)',
)

#: The white stand-ins the draft no longer has (their table rows are D, EPISODE_T2_BLOCKS.md 120): the test reads them from T1 (episode_tofu.py),
#: where they are, so the pedestal rig values are still checked against the plan's boxes.
T1_STANDIN_LITERALS = (
    "ped_r.set_position_orientation(position=th.tensor([0.10, 0.023, -0.04]",
    "ped_l.set_position_orientation(position=th.tensor([-0.10, 0.023, -0.04]",
    "board.set_position_orientation(position=th.tensor([0.0, 0.18, -0.07]",
)
T1_COPY = TWOARM / "episode_tofu.py"


@needs_files
def test_the_draft_s_world_constants_are_the_rig_values_moved_by_the_cart_transform(plan):
    """The kitchen frame is the sim's world; the rig is the kitchen shifted by RigKitchen.t (no turn). Each constant the draft uses in the world is
    checked against the kitchen plan: a constant the copy writes in the rig becomes rig.point(value), and the plan has its value where it has one.
    The literals are read from the copy, so this table cannot drift from it."""
    import json as _json
    import t2_runtime as RT
    text = COPY.read_text(encoding="utf-8")
    for lit in DRAFT_LITERALS:
        assert lit in text, lit
    t1_text = T1_COPY.read_text(encoding="utf-8")
    for lit in T1_STANDIN_LITERALS:
        assert lit in t1_text, lit
    rig = RT.RigKitchen.from_cart(_json.loads(K.CART_FILE.read_bytes()))
    np.testing.assert_allclose(rig.t, [-0.2289, -0.2516, 0.07104], atol=1e-12)
    # the robot bases: RIGHT and LEFT are the rig bases, the plan's kitchen bases are their shifts
    np.testing.assert_allclose(rig.point(np.array([0.10, 0.0, 0.0])), plan["robots"]["right"]["base_kitchen"], atol=1e-9)
    np.testing.assert_allclose(rig.point(np.array([-0.10, 0.0, 0.0])), plan["robots"]["left"]["base_kitchen"], atol=1e-9)
    # the knife's park point: the rig's (3, 3, 3), in the kitchen (the copy writes PARK_POS = rig.point(...))
    np.testing.assert_allclose(rig.point(np.array([3.0, 3.0, 3.0])), [2.7711, 2.7484, 3.07104], atol=1e-9)
    # the board top: -0.06 in the rig is the plan's kitchen top
    assert float(rig.point(np.array([0.0, 0.0, -0.06]))[2]) == pytest.approx(plan["board_top_kitchen_m"], abs=1e-9)
    # the board centre (the front camera's target) and the front camera's frame points
    np.testing.assert_allclose(rig.point(np.array([0.0, 0.18, -0.06])), [-0.2289, -0.0716, 0.01104], atol=1e-9)
    # the pedestals' stand-ins: their xy is the plan's pedestal centres; their tops are the plan's (0.07104 in the kitchen)
    for name, rig_xy in (("pedestal_right", (0.10, 0.023)), ("pedestal_left", (-0.10, 0.023))):
        box = next(b for b in plan["boxes"] if b["name"] == name)
        p = rig.point(np.array([rig_xy[0], rig_xy[1], -0.04]))
        # the stand-in's y (rig 0.023) and the plan's (rig 0.02295, the middle of the -10.7..+56.6 mm range) differ by 0.05 mm: measured, kept
        np.testing.assert_allclose(p[:2], box["centre_m"][:2], atol=1e-4)
        assert float(p[2] + 0.04) == pytest.approx(box["centre_m"][2] + 0.5 * box["size_m"][2], abs=1e-9)  # the same top
    # the tofu's centre in the kitchen, and the layout's left press point (which the front camera framing uses)
    layout, _ = L.load_pinned_layout()
    np.testing.assert_allclose(rig.point(np.asarray(layout["tofu"]["centre_world_m"], dtype=float)), plan["tofu"]["centre_kitchen"], atol=1e-9)
    press = np.asarray(layout["left_press"]["press_point_world_m"], dtype=float)
    np.testing.assert_allclose(rig.point_to_rig(rig.point(press)), press, atol=1e-12)  # a shift, and back


@needs_files
def test_the_park_position_is_far_from_every_kitchen_box(plan):
    """The knife is parked at (3, 3, 3) in the copy: a value chosen to be far from the scene (G1 checks it in the first run). Its distance from every
    box of the plan's kitchen is more than a metre, which the CPU can check."""
    park = np.array([2.77, 2.75, 3.07])  # PARK_POS in the kitchen (the rig value 3, 3, 3 with the cart's shift)
    for box in plan["boxes"]:
        lo = np.asarray(box["centre_m"]) - 0.5 * np.asarray(box["size_m"])
        hi = np.asarray(box["centre_m"]) + 0.5 * np.asarray(box["size_m"])
        d = np.linalg.norm(np.maximum(lo - park, 0.0) + np.maximum(park - hi, 0.0))
        assert d > 1.0, box["name"]


def test_the_shape_file_keeps_the_visual_mesh_for_levelling_and_the_58_point_collider_apart(shape):
    """The levelling reads the visual mesh only (P3's rule, EPISODE_T2_SCENE_APPLY.md 5.3): the shape's centroid and covariance are the visual
    mesh's, and the collision mesh (the PhysX collider, the 6c check) is kept whole, 58 points."""
    import json as _json
    d = _json.loads(C.BOARD_SHAPE_FILE.read_text(encoding="utf-8"))
    assert d["visual"]["n_points"] == 21949 and d["collision"]["n_points"] == 58
    assert shape["collision_points"].shape == (58, 3)
    np.testing.assert_allclose(shape["centroid"], d["visual"]["centroid"], atol=1e-15)
    np.testing.assert_allclose(shape["cov"], d["visual"]["cov"], atol=1e-15)
