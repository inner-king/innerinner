# SPDX-License-Identifier: Apache-2.0
"""The JSON layer of the T2 kitchen scene (scripts/elrobot/twoarm/t2_scene_apply.py, EPISODE_T2_SCENE_APPLY.md sections 1–3), on CPU.

The scene JSON and the plan are the pinned files (skipped when they are not on this machine). The OmniGibson calls (make_env, place_robots,
scene_objects, place_boxes) are the first GPU run's check (G1); they are not run here.
"""

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_kitchen as K  # noqa: E402
import t2_layout as L  # noqa: E402
import t2_scene_apply as A  # noqa: E402
import t2_scene_calls as SC  # noqa: E402


def _need(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    return pytest.mark.skipif(bool(missing), reason=f"not on this machine: {missing}")


needs_files = _need(K.CART_FILE, K.BOARD_RECORD, K.SCENE_FILE, L.LAYOUT)


@pytest.fixture(scope="module")
def layout():
    return L.load_pinned_layout()[0]


@pytest.fixture(scope="module")
def edited(layout):
    return A.edited_scene(layout)


@needs_files
def test_the_edited_scene_drops_the_three_removed_objects_from_the_init_and_the_registry(edited):
    scene, plan = edited
    for name in ("robot0", "iter_0", "iter_4"):
        assert name not in scene["objects_info"]["init_info"], name
        assert name not in scene["state"]["registry"]["object_registry"], name
    assert list(scene["objects_info"]["init_info"]) == plan["kept"]  # the kept seven, in the scene's order


@needs_files
def test_the_edited_board_is_the_levelled_pose_of_the_call_list(edited):
    scene, plan = edited
    shape = SC.load_board_shape()
    pos, ori = SC.level_board_pose(plan["board"]["pos"], plan["board"]["ori"], shape)
    rl = scene["state"]["registry"]["object_registry"]["iter_1"]["root_link"]
    np.testing.assert_allclose(rl["pos"], pos, atol=1e-12)
    np.testing.assert_allclose(rl["ori"], ori, atol=1e-12)
    assert scene["objects_info"]["init_info"]["iter_1"]["args"]["scale"] == [1.0, 1.0, 1.0]  # the board's scale is not touched


@needs_files
def test_every_object_left_is_at_rest(edited):
    scene, _plan = edited
    for name, obj in scene["state"]["registry"]["object_registry"].items():
        rl = obj["root_link"]
        assert rl["lin_vel"] == [0.0, 0.0, 0.0] and rl["ang_vel"] == [0.0, 0.0, 0.0], name
        if isinstance(obj.get("joint_vel"), list):
            assert all(v == 0.0 for v in obj["joint_vel"]), name


@needs_files
def test_the_scene_file_on_disk_is_not_changed_by_the_edit(layout):
    before = hashlib.sha256(K.SCENE_FILE.read_bytes()).hexdigest()
    A.edited_scene(layout)
    assert hashlib.sha256(K.SCENE_FILE.read_bytes()).hexdigest() == before == K.SCENE_FILE_SHA256


@needs_files
def test_the_edit_is_a_copy_of_the_loaded_scene(layout):
    """apply_json_calls works on a copy: the scene it is given is the same afterwards."""
    from simfoundry.utils.scene_utils import load_json_with_absolute_usd_paths
    plan = K.kitchen_plan(layout)
    scene = load_json_with_absolute_usd_paths(str(K.SCENE_FILE))
    before = copy.deepcopy(scene)
    A.apply_json_calls(scene, SC.scene_calls(plan, scene, SC.load_board_shape()))
    assert scene == before


@needs_files
def test_the_kept_objects_keep_their_own_collision_flags_and_the_background_is_visual_only(edited):
    scene, _plan = edited
    init = scene["objects_info"]["init_info"]
    for name, entry in init.items():
        visual = bool(entry["args"].get("visual_only", False))
        assert visual == (name == SC.BACKGROUND), name  # the scene's flags: only the background is visual-only


def test_a_background_name_that_is_not_the_scene_s_is_not_used():
    assert SC.BACKGROUND == "mesh_background_0"
    assert A.BACKGROUND == SC.BACKGROUND


KEPT = ["iter_7", "iter_6", "iter_5", "iter_3", "iter_2", "iter_1", "mesh_background_0"]
REMOVED = ["robot0", "iter_0", "iter_4"]


def test_the_scene_names_are_exactly_the_kept_list_with_the_two_robots_left_out():
    ok, reason = A.scene_names_guard(KEPT + ["right_arm", "left_arm"], KEPT, REMOVED)
    assert ok and reason == ""


def test_one_object_too_many_fails_and_names_it():
    ok, reason = A.scene_names_guard(KEPT + ["extra_crate", "right_arm", "left_arm"], KEPT, REMOVED)
    assert not ok and "extra_crate" in reason and "not in the plan's kept list" in reason


def test_one_object_missing_fails_and_names_it():
    ok, reason = A.scene_names_guard([n for n in KEPT if n != "iter_2"] + ["right_arm", "left_arm"], KEPT, REMOVED)
    assert not ok and "iter_2" in reason and "missing from the scene" in reason


def test_a_removed_object_still_in_the_scene_fails_even_if_the_rest_matches():
    ok, reason = A.scene_names_guard(KEPT + ["iter_4", "right_arm", "left_arm"], KEPT, REMOVED)
    assert not ok and "iter_4" in reason and "removed objects still in the scene" in reason


def test_the_robots_are_not_counted_as_scene_objects_either_way():
    """Without the robots in the list (they are not in the scene's objects) the check still passes; with another name it does not."""
    assert A.scene_names_guard(KEPT, KEPT, REMOVED)[0] is True
    assert A.scene_names_guard(KEPT + ["robot0_stub"], KEPT, REMOVED)[0] is False


def test_a_jointed_object_s_joint_velocities_are_zeroed_with_its_root_velocities():
    """AGENTS.md rule 3: every object the edit leaves at rest has zero joint velocities too (a state saved while paused carries live ones).
    A synthetic scene, since the kitchen's objects are rigid bodies."""
    scene = {"objects_info": {"init_info": {"drawer": {"args": {}}}},
             "state": {"registry": {"object_registry": {
                 "drawer": {"root_link": {"pos": [0, 0, 0], "ori": [0, 0, 0, 1], "lin_vel": [1.0, 0, 0], "ang_vel": [0, 0.5, 0]},
                            "joint_pos": [0.1, 0.2], "joint_vel": [0.7, -0.3]}}}}}
    out = A.apply_json_calls(scene, [])
    obj = out["state"]["registry"]["object_registry"]["drawer"]
    assert obj["joint_vel"] == [0.0, 0.0]
    assert obj["joint_pos"] == [0.1, 0.2]  # the positions are kept: they are the state, only the velocities go
    assert obj["root_link"]["lin_vel"] == [0.0, 0.0, 0.0] and obj["root_link"]["ang_vel"] == [0.0, 0.0, 0.0]
    assert scene["state"]["registry"]["object_registry"]["drawer"]["joint_vel"] == [0.7, -0.3]  # the input is not changed


def test_the_scene_config_does_not_load_robots_from_the_scene_file():
    """include_robots is False: the scene file's robots are not loaded (the two ElRobots come from the robot entries only). A source check of the
    config's dict, since the environment is built only on the GPU."""
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "t2_scene_apply.py").read_text(encoding="utf-8")
    assert '"include_robots": False' in source
