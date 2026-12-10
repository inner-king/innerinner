# SPDX-License-Identifier: Apache-2.0
"""The board refit's pieces (scripts/cutting/board_refit/) and the reconstruction's scale (simfoundry/cutting/real2sim.py).

The scale rule is checked on a synthetic one-object scene (no data needed). The board's numbers are checked against the
kitchen scene and the capture when they are on this machine; otherwise those tests are skipped, not passed.
"""

import json, os
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation as Rot

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "cutting" / "board_refit"))

from simfoundry.cutting import real2sim as R  # noqa: E402
import board_fit as B  # noqa: E402
import board_pose as P  # noqa: E402

SOURCE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/lidar_rerun_merge_preview/Data/lidar_kitchen_full_lidar'))
CAPTURE = Path((os.environ.get("SIMFOUNDRY_LIDAR", "lidar_recorder_s3") + '/20261025_175154_1'))
BOARD_OBJ = SOURCE / "s11_sim/objects/cutting_board/ysnvwn/urdf/shape/visual/cutting_board_ysnvwn_link_textured_mesh.obj"


def _synthetic_scene(root, scale):
    """A one-object reconstruction (a 0.2 x 0.1 x 0.02 m box, scale given) with its poses, camera and depth files."""
    box = trimesh.creation.box(extents=(0.2, 0.1, 0.02))
    obj = root / "s11_sim/objects/tray/abc/urdf/shape/visual"
    obj.mkdir(parents=True)
    box.export(obj / "tray_abc_link_textured_mesh.obj")
    (root / "s11_sim/scene_objects_info.json").write_text(json.dumps({"0": {"name": "tray", "category": "tray", "model": "abc"}}))
    pos = [0.1, -0.2, 0.3]
    quat = [0.0, 0.0, 0.0, 1.0]
    (root / "s12_physics").mkdir()
    (root / "s12_physics/pb_scene_poses.json").write_text(json.dumps({"tray": [pos, quat]}))
    (root / "s4_frame").mkdir()
    np.save(root / "s4_frame/image_0_cam2world.npy", np.eye(4))
    (root / "s2_da/da/exports/npz").mkdir(parents=True)
    np.savez(root / "s2_da/da/exports/npz/results.npz", image=np.zeros((1, 4, 4, 3)), depth=np.zeros((1, 4, 4)),
             conf=np.zeros((1, 4, 4)), extrinsics=np.zeros((1, 3, 4)), intrinsics=np.eye(3)[None])
    (root / "s14_og").mkdir()
    (root / "s14_og/reconstructed_og_scene.json").write_text(json.dumps({"objects_info": {"init_info": {
        "tray": {"args": {"scale": scale}}}}}))
    return pos, quat


def test_the_reconstruction_applies_the_scene_scale_before_the_pose(tmp_path):
    pos, quat = _synthetic_scene(tmp_path, [2.0, 1.0, 0.5])
    rec = R.load_reconstruction(tmp_path)
    v = np.asarray(rec.objects["tray"].mesh.vertices)
    # the box is 0.2 x 0.1 x 0.02 about its centre; scaled per axis, then posed (identity rotation, translation pos)
    assert np.allclose(v.max(0) - v.min(0), [0.4, 0.1, 0.01], atol=1e-9)
    assert np.allclose(v.mean(0), pos, atol=1e-9)


def test_a_scale_of_one_leaves_the_reconstruction_as_it_was(tmp_path):
    pos, _ = _synthetic_scene(tmp_path, [1.0, 1.0, 1.0])
    rec = R.load_reconstruction(tmp_path)
    v = np.asarray(rec.objects["tray"].mesh.vertices)
    assert np.allclose(v.max(0) - v.min(0), [0.2, 0.1, 0.02], atol=1e-9)
    assert np.allclose(v.mean(0), pos, atol=1e-9)


def test_a_scene_without_json_has_no_scales(tmp_path):
    assert R.object_scales(tmp_path) == {}


def test_the_residual_of_a_silhouette_on_its_own_mask_is_zero_and_grows_with_a_shift():
    m = np.zeros((60, 80), bool)
    m[20:40, 25:55] = True
    assert B.residual_px(m, m, None)["sil_to_mask_max"] == 0.0
    means = [B.residual_px(np.roll(m, k, axis=0), m, None)["sil_to_mask_mean"] for k in (0, 1, 3)]
    assert means[0] == 0.0 and 0.0 < means[1] < means[2]  # grows with the shift
    assert B.residual_px(np.roll(m, 3, axis=0), m, None)["left_out_fraction"] == 0.0


def test_the_min_rectangle_gives_the_long_side_and_its_yaw():
    th = np.radians(30.0)
    rect = np.array([[0.15, 0.105], [-0.15, 0.105], [-0.15, -0.105], [0.15, -0.105]]) @ Rot.from_euler("z", th).as_matrix()[:2, :2].T
    centre, long_m, short_m, yaw = B.min_rectangle(rect + [0.3, -0.1])
    assert np.allclose(centre, [0.3, -0.1], atol=1e-6)
    assert np.isclose(long_m, 0.3, atol=1e-6) and np.isclose(short_m, 0.21, atol=1e-6)
    assert np.isclose(np.degrees(yaw), 30.0, atol=1e-4)


@pytest.mark.skipif(not BOARD_OBJ.exists(), reason="the kitchen scene's board mesh is not on this machine")
def test_the_plan_numbers_come_out_of_the_fit():
    """The plan's CPU check: a footprint of 0.318 x 0.213 m at yaw 2.5 deg needs scale (1.122, 0.890, 0.890), and the placed
    thickness is 16.7 mm from 13.8 mm."""
    verts = np.asarray(trimesh.load(BOARD_OBJ, process=False, force="mesh").vertices, float)
    Rb = Rot.from_quat([0.6594, 0.6106, 0.3305, 0.2883]).as_matrix()
    sol = P.fit_scale_and_yaw(verts, Rb, 0.318, 0.213, np.radians(2.5))
    assert np.allclose(sol["scale"], [1.122, 0.890, 0.890], atol=2e-3)
    placed = P.place(verts, sol["scale"], sol["R_world"], (0.0, 0.0))
    assert np.isclose(placed[:, 2].max() - placed[:, 2].min(), 0.0167, atol=5e-4)
    v0 = verts @ Rb.T
    assert np.isclose(v0[:, 2].max() - v0[:, 2].min(), 0.0138, atol=5e-4)


def test_a_hand_within_twenty_pixels_of_the_board_makes_a_frame_ineligible():
    import round2 as R2

    board = np.zeros((60, 80), bool)
    board[20:40, 20:60] = True
    hand = np.zeros_like(board)
    hand[20:40, 62:64] = True  # 2 px right of the board: within 20 px
    assert not R2.hand_free(board, hand)
    far = np.zeros_like(board)
    far[0:5, 0:5] = True
    assert R2.hand_free(board, far)


def test_the_round_two_exclusion_is_fifteen_pixels_and_the_default_stays_five():
    assert B.NEAR_PX == 5
    m = np.zeros((60, 80), bool)
    m[20:40, 25:55] = True
    others = np.zeros_like(m)
    others[20:40, 56:58] = True  # 2 px right of the mask's right edge
    r15 = B.residual_px(m, m, others, near_px=15)
    assert r15["left_out_fraction"] > 0.0


def _box(mask):
    """A mask's box (x0, y0, x1, y1), as segment_index.json lists a detection's box."""
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return [float(cols[0]), float(rows[0]), float(cols[-1] + 1), float(rows[-1] + 1)]


def _occluder_frame(board, hands=(), knives=(), trays=()):
    """A frame as segment_frames.py saves it: the board's best mask, and per occluder kind the union of the detections at or
    above 0.3, the best mask, and the index entry. Each detection is (score, mask)."""
    z, entry = {"board_best": board}, {}
    for kind, dets in (("hand", hands), ("knife", knives), ("tray", trays)):
        union = np.zeros(board.shape, bool)
        for s, m in dets:
            if s >= 0.3:
                union |= m
        z[f"{kind}_union"] = union
        z[f"{kind}_best"] = max(dets, key=lambda d: d[0])[1] if dets else np.zeros(board.shape, bool)
        entry[kind] = [{"score": s, "box": _box(m)} for s, m in dets]
    return z, entry


def test_a_detection_is_an_occluder_up_to_five_percent_of_its_area_on_the_board():
    import round2 as R2

    det = np.zeros((60, 80), bool)
    det[0:10, 0:10] = True  # 100 px
    for on_board, occluder in ((5, True), (6, False)):
        board = np.zeros_like(det)
        board[0:1, 0:on_board] = True  # the first `on_board` of the 100 px lie on the board: 5 % and 6 %
        z, entry = _occluder_frame(board, hands=[(0.9, det)])
        _, log = R2.occluder_rule(z, entry, board)
        assert (log["rejected"] is None) is occluder
        assert bool(log["discarded"]) is (not occluder)


def test_the_tray_keeps_its_highest_scoring_detection_that_is_not_discarded():
    import round2 as R2

    board = np.zeros((60, 80), bool)
    board[20:40, 20:60] = True
    off = np.zeros_like(board)
    off[0:10, 60:80] = True  # a tray off the board
    z, entry = _occluder_frame(board, trays=[(0.95, board.copy()), (0.8, off)])  # the best detection is the board itself
    masks, log = R2.occluder_rule(z, entry, board)
    assert log["rejected"] is None
    assert np.array_equal(masks["tray"], off)  # the second one, since the first was discarded
    assert [d["kind"] for d in log["discarded"]] == ["tray"]
    z, entry = _occluder_frame(board, trays=[(0.9, off), (0.7, board.copy())])
    masks, log = R2.occluder_rule(z, entry, board)
    assert log["rejected"] is None and np.array_equal(masks["tray"], off)


def test_a_frame_is_rejected_when_every_tray_detection_is_on_the_board():
    import round2 as R2

    board = np.zeros((60, 80), bool)
    board[20:40, 20:60] = True
    left = np.zeros_like(board)
    left[20:40, 20:40] = True
    right = np.zeros_like(board)
    right[20:40, 40:60] = True
    z, entry = _occluder_frame(board, trays=[(0.9, left), (0.7, right)])
    _, log = R2.occluder_rule(z, entry, board)
    assert "every tray detection" in log["rejected"]
    assert len(log["discarded"]) == 2


def test_a_knife_or_hand_detection_on_the_board_rejects_the_frame():
    import round2 as R2

    board = np.zeros((60, 80), bool)
    board[20:40, 20:60] = True
    z, entry = _occluder_frame(board, knives=[(0.9, board.copy())])
    _, log = R2.occluder_rule(z, entry, board)
    assert "a knife detection was discarded" in log["rejected"]
    assert log["discarded"][0]["kind"] == "knife" and log["discarded"][0]["share"] == 1.0


def test_occluders_that_miss_the_board_are_all_kept_even_when_their_boxes_overlap():
    import round2 as R2

    board = np.zeros((60, 80), bool)
    board[20:40, 20:60] = True
    a = np.zeros_like(board)
    a[0:10, 0:10] = True
    b = np.zeros_like(board)
    b[5:15, 5:15] = True
    z, entry = _occluder_frame(board, hands=[(0.9, a), (0.8, b)])
    masks, log = R2.occluder_rule(z, entry, board)
    assert log["rejected"] is None and log["discarded"] == []
    assert np.array_equal(masks["hand"], a | b)


def test_two_detections_that_meet_the_board_with_overlapping_boxes_cannot_be_split():
    import round2 as R2

    board = np.zeros((60, 80), bool)
    board[20:40, 20:60] = True
    a = np.zeros_like(board)
    a[20:40, 20:40] = True
    b = np.zeros_like(board)
    b[30:50, 30:50] = True  # the boxes overlap and the union meets the board: neither mask can be read from the file
    z, entry = _occluder_frame(board, hands=[(0.9, a), (0.8, b)])
    with pytest.raises(SystemExit):
        R2.occluder_rule(z, entry, board)


def test_the_boardfit_copy_holds_every_source_file_as_a_real_copy(tmp_path):
    import os

    import write_boardfit_scene as W

    src = tmp_path / "src"
    (src / "s5_scene" / "removal_mask").mkdir(parents=True)
    (src / "s5_scene" / "removal_mask" / "iter_4.png").write_bytes(b"mask")
    os.link(src / "s5_scene" / "removal_mask" / "iter_4.png", src / "s5_scene" / "removal_mask" / "alias.png")  # a hard link in the source
    (src / "s7_mesh").mkdir()
    (src / "s7_mesh" / "mesh.obj").write_text("v 0 0 0\n")
    (src / "s14_og").mkdir()
    (src / "s14_og" / "reconstructed_og_scene.json").write_text("{}")
    out = tmp_path / "out"
    W.copy_scene(src, out)

    def files(root):
        return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())

    assert files(out) == files(src)
    for rel in files(src):
        assert (out / rel).read_bytes() == (src / rel).read_bytes()
        assert (out / rel).stat().st_nlink == 1  # a new file, not a link into the source
        assert (out / rel).stat().st_ino != (src / rel).stat().st_ino
