# SPDX-License-Identifier: Apache-2.0
"""The T2 kitchen plan (scripts/elrobot/twoarm/t2_kitchen.py) on the pinned files: the removed and kept objects, the board's move, the
pedestals and the robots' bases, the tofu's centre in the kitchen frame, and the board top against the rig.

The plan is data; the checks read the pinned scene, cart, board record and layout. They skip when a file is not on this machine.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_asset_guard as G  # noqa: E402
import t2_kitchen as K  # noqa: E402
import t2_layout as L  # noqa: E402


def _need(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    return pytest.mark.skipif(bool(missing), reason=f"not on this machine: {missing}")


needs_files = _need(K.CART_FILE, K.BOARD_RECORD, K.SCENE_FILE, L.LAYOUT)


@pytest.fixture(scope="module")
def plan():
    layout, _ = L.load_pinned_layout()
    return K.kitchen_plan(layout)


@pytest.fixture(scope="module")
def scene_doc():
    import json
    return json.loads(K.SCENE_FILE.read_text())


@needs_files
def test_the_removed_objects_are_the_guards_list_in_scene_order(plan):
    assert plan["removed"] == ["robot0", "iter_4", "iter_0"]  # the scene's own order
    assert set(plan["removed"]) == set(G.RUNNER_REMOVES)


@needs_files
def test_the_other_scene_objects_keep_their_scene_poses(plan, scene_doc):
    assert plan["kept"] == ["iter_7", "iter_6", "iter_5", "iter_3", "iter_2", "iter_1", "mesh_background_0"]
    for name in plan["kept"]:
        if name == K.BOARD:
            continue
        pos, ori = K.scene_root_pose(scene_doc, name)
        assert np.array_equal(plan["poses"][name][0], pos) and np.array_equal(plan["poses"][name][1], ori), name


@needs_files
def test_the_board_is_the_scene_pose_moved_80_mm_toward_the_cart_and_the_record_agrees(plan, scene_doc):
    pos_s, ori_s = K.scene_root_pose(scene_doc, K.BOARD)
    pos, ori = plan["poses"][K.BOARD]
    assert pos[0] == pytest.approx(pos_s[0], abs=1e-6) and ori == pytest.approx(ori_s, abs=1e-12)
    assert pos[1] == pytest.approx(pos_s[1] - 0.08, abs=1e-6)  # the move is -y (the record is stored to about 2e-8 m)
    assert plan["board"]["moved_by"] == pytest.approx(np.array([0.0, -0.08, 0.0]), abs=1e-12)
    assert plan["board"]["levelled"] is True  # the record levelled the board: its z is not the scene's z
    assert pos[2] - pos_s[2] == pytest.approx(0.00104453, abs=1e-7)


@needs_files
def test_the_robots_stand_on_the_pedestals_at_their_arm_bases(plan):
    boxes = {b["name"]: b for b in plan["boxes"]}
    for side, name in (("left", "pedestal_left"), ("right", "pedestal_right")):
        base = plan["robots"][side]["base_kitchen"]
        ped = boxes[name]
        assert base[0] == pytest.approx(ped["centre_m"][0], abs=1e-9)  # the base's x is the pedestal centre's x (x +-50 mm)
        # the pedestal reaches from 10.7 mm short of the base point to 56.6 mm past it in y (coder 1's PEDESTAL_Y_RANGE_M)
        y_lo = ped["centre_m"][1] - ped["size_m"][1] / 2
        y_hi = ped["centre_m"][1] + ped["size_m"][1] / 2
        assert y_lo == pytest.approx(base[1] - 0.0107, abs=1e-9) and y_hi == pytest.approx(base[1] + 0.0566, abs=1e-9)
        assert base[2] == pytest.approx(ped["centre_m"][2] + ped["size_m"][2] / 2, abs=1e-9)  # on the pedestal's top
        assert np.array_equal(plan["robots"][side]["quat_xyzw"], [0.0, 0.0, 0.0, 1.0])
    assert plan["robots"]["left"]["base_kitchen"][0] == pytest.approx(plan["rig_t"][0] - 0.10, abs=1e-12)
    assert plan["robots"]["right"]["base_kitchen"][0] == pytest.approx(plan["rig_t"][0] + 0.10, abs=1e-12)


@needs_files
def test_the_tofu_centre_in_the_kitchen_is_the_layout_centre_shifted_by_the_rig(plan):
    import json
    cart = json.loads(K.CART_FILE.read_text())
    assert plan["tofu"]["centre_kitchen"][0] == pytest.approx(cart["tofu_centre_x"], abs=1e-9)  # the cart file's own tofu x
    assert plan["tofu"]["centre_kitchen"][2] == pytest.approx(-0.045 + 0.07104, abs=1e-9)
    assert plan["tofu"]["yaw_deg"] == 0.0


@needs_files
def test_the_board_top_in_the_kitchen_is_the_rig_board_top_shifted_and_within_4_um_of_p3(plan):
    import t2_runtime as R
    assert plan["board_top_kitchen_m"] == pytest.approx(-0.06 + 0.07104, abs=1e-9)
    assert abs(plan["board_top_kitchen_m"] - R.BOARD_TOP_P3_KITCHEN_M) < 5e-6


@needs_files
def test_a_scene_that_differs_from_its_pin_stops_the_plan(tmp_path):
    layout, _ = L.load_pinned_layout()
    import json
    bad = json.loads(K.SCENE_FILE.read_text())
    bad["state"]["registry"]["object_registry"][K.BOARD]["root_link"]["pos"][1] += 0.01  # the scene says otherwise
    scene = tmp_path / "scene.json"
    scene.write_text(json.dumps(bad))
    with pytest.raises(K.KitchenError):
        K.kitchen_plan(layout, scene=scene)  # the scene's sha no longer matches the pin


@needs_files
def test_g1_passes_when_the_live_bases_are_the_plan_bases(plan):
    live = {side: (plan["robots"][side]["base_kitchen"].copy(), np.array([0.0, 0.0, 0.0, 1.0])) for side in ("left", "right")}
    out = K.check_robot_bases(live, plan)
    assert all(v["pos_error_m"] == 0.0 and v["quat_error"] == 0.0 for v in out.values())


@needs_files
def test_g1_stops_a_base_0_2_mm_off(plan):
    live = {side: (plan["robots"][side]["base_kitchen"].copy(), np.array([0.0, 0.0, 0.0, 1.0])) for side in ("left", "right")}
    live["right"] = (live["right"][0] + np.array([2e-4, 0.0, 0.0]), live["right"][1])
    with pytest.raises(K.KitchenError, match="right"):
        K.check_robot_bases(live, plan)


@needs_files
def test_g1_stops_a_turned_base_and_a_missing_side(plan):
    live = {side: (plan["robots"][side]["base_kitchen"].copy(), np.array([0.0, 0.0, 0.0, 1.0])) for side in ("left", "right")}
    live["left"] = (live["left"][0], np.array([0.0, 0.0, np.sin(0.01), np.cos(0.01)]))  # a 0.02 rad turn
    with pytest.raises(K.KitchenError, match="left"):
        K.check_robot_bases(live, plan)
    with pytest.raises(K.KitchenError):
        K.check_robot_bases({"left": live["left"]}, plan)
