# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scene asset identity (simfoundry/utils/asset_identity.py): which files a scene's objects would really read.

Pure Python: no Isaac Sim, no GPU. The synthetic tests build a scene and two data roots under ``tmp_path``. The real
cases read the 2026-11-15 scene and its two data roots and skip where those are not on this machine.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from simfoundry.utils.asset_identity import (  # noqa: E402
    MISMATCH, MISSING, OK, UNCHECKED, AssetIdentityError, assert_scene_assets, capture_input_environment,
    check_scene_assets, file_digests, folder_fingerprint, main,
)

ROOT = Path(__file__).resolve().parents[1]
USD_BYTES = b"#usda 1.0\n( board )\n"
TEXTURE = b"\x89PNG board texture\n"
BACKGROUND_BYTES = b"#usda 1.0\n( background )\n"
ROBOT_BYTES = b"robot usd, resolved by OmniGibson\n"

REAL_SCENE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/lidar_kitchen_full_lidar'))
DEFAULT_ROOT = Path((os.environ.get("SIMFOUNDRY_OLD_CLONE", "SimFoundry") + '/deps/BEHAVIOR-1K/datasets'))
LIDAR_ROOT = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/datasets_lidar'))
REAL_BOARD_MD5 = "7d4047a8b77128d36356414e9438c9eb"  # the scene's board, and the lidar root's
DEFAULT_BOARD_MD5 = "02187defc71b252820363da26403bb18"  # the default root's board: the wrong one
needs_real = pytest.mark.skipif(
    not (REAL_SCENE.is_dir() and DEFAULT_ROOT.is_dir() and LIDAR_ROOT.is_dir()),
    reason="the lidar scene and its data roots are not on this machine",
)


def _md5(data):
    return hashlib.md5(data).hexdigest()


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _board_usd(root):
    return root / "real2sim-assets" / "objects" / "cutting_board" / "ysnvwn" / "usd" / "ysnvwn.usd"


def build(tmp_path):
    """A scene with a board (a dataset object), a background (a USD object) and a robot; two identical roots.

    Returns (scene folder, data root, robot file). The robot's file is not in the scene's own path, so it is UNCHECKED
    unless a test gives it.
    """
    scene = tmp_path / "scene"
    copy = scene / "s13_usd" / "objects" / "cutting_board" / "ysnvwn" / "usd"
    _write(copy / "ysnvwn.usd", USD_BYTES)
    _write(copy / "texture.png", TEXTURE)
    _write(scene / "s14_og" / "background" / "mesh_background_0.usd", BACKGROUND_BYTES)
    root = tmp_path / "data"
    _write(_board_usd(root), USD_BYTES)
    _write(_board_usd(root).parent / "texture.png", TEXTURE)
    robot = tmp_path / "robot" / "franka.usd"
    _write(robot, ROBOT_BYTES)
    init = {
        "iter_1": {"class_name": "DatasetObject", "args": {
            "dataset_name": "real2sim-assets", "category": "cutting_board", "model": "ysnvwn",
            "expected_file_hash": _md5(USD_BYTES), "scale": [1.0, 1.0, 1.0]}},
        "mesh_background_0": {"class_name": "USDObject", "args": {
            "usd_path": "background/mesh_background_0.usd", "expected_file_hash": _md5(BACKGROUND_BYTES)}},
        "robot0": {"class_name": "FrankaPanda", "args": {"expected_file_hash": _md5(ROBOT_BYTES)}},
    }
    _write(scene / "s14_og" / "reconstructed_og_scene.json",
           json.dumps({"objects_info": {"init_info": init}}).encode())
    return scene, root, robot


def _edit_arg(scene, name, key, value=None, remove=False):
    path = scene / "s14_og" / "reconstructed_og_scene.json"
    doc = json.loads(path.read_text())
    args = doc["objects_info"]["init_info"][name]["args"]
    if remove:
        del args[key]
    else:
        args[key] = value
    path.write_text(json.dumps(doc))


def _by_name(report):
    return {o.name: o for o in report.objects}


# -- the synthetic scene ---------------------------------------------------------------------


def test_matching_root_and_scene_copy_are_ok_and_the_robot_is_unchecked(tmp_path):
    scene, root, _ = build(tmp_path)
    report = check_scene_assets(scene, root)
    by = _by_name(report)
    assert by["iter_1"].status == OK
    assert by["mesh_background_0"].status == OK
    assert by["robot0"].status == UNCHECKED
    assert report.ok and report.unchecked == ["robot0"]
    assert [c.name for c in by["iter_1"].comparisons] == [
        "expected", "scene_copy.md5", "scene_copy.sha256", "scene_copy.folder"]
    assert all(c.result == "same" for c in by["iter_1"].comparisons)


def test_a_changed_byte_in_the_data_root_is_a_mismatch_against_the_scene_copy(tmp_path):
    scene, root, _ = build(tmp_path)
    _board_usd(root).write_bytes(USD_BYTES[:-1] + b"X")
    board = _by_name(check_scene_assets(scene, root))["iter_1"]
    assert board.status == MISMATCH
    names = {c.name for c in board.differing()}
    assert {"expected", "scene_copy.md5", "scene_copy.sha256"} <= names
    copy_md5 = next(c for c in board.comparisons if c.name == "scene_copy.md5")
    assert copy_md5.left == _md5(USD_BYTES[:-1] + b"X") and copy_md5.right == _md5(USD_BYTES)
    assert copy_md5.left_path == str(_board_usd(root)) and copy_md5.right_path.endswith("ysnvwn.usd")


def test_a_texture_in_the_usd_folder_alone_is_a_mismatch_by_the_folder_fingerprint(tmp_path):
    scene, root, _ = build(tmp_path)
    _write(_board_usd(root).parent / "texture.png", b"another texture\n")
    board = _by_name(check_scene_assets(scene, root))["iter_1"]
    assert board.status == MISMATCH
    assert [c.name for c in board.differing()] == ["scene_copy.folder"]  # the .usd itself is the same


def test_a_file_renamed_in_the_usd_folder_with_the_same_content_is_a_mismatch(tmp_path):
    scene, root, _ = build(tmp_path)
    folder = _board_usd(root).parent
    (folder / "texture.png").rename(folder / "texture_renamed.png")  # same bytes, another name
    board = _by_name(check_scene_assets(scene, root))["iter_1"]
    assert board.status == MISMATCH
    assert [c.name for c in board.differing()] == ["scene_copy.folder"]  # the .usd and its hashes are the same


def test_the_reason_names_the_first_differing_comparison_when_several_differ(tmp_path):
    scene, root, _ = build(tmp_path)
    _board_usd(root).write_bytes(USD_BYTES + b"edit\n")  # expected, md5, sha256 and the folder all differ
    board = _by_name(check_scene_assets(scene, root))["iter_1"]
    assert [c.name for c in board.differing()][0] == "expected"
    assert [c.name for c in board.differing()][-1] == "scene_copy.folder"
    assert board.reason == "expected differs"


def test_a_wrong_expected_hash_is_a_mismatch_against_the_expected_hash(tmp_path):
    scene, root, _ = build(tmp_path)
    _edit_arg(scene, "iter_1", "expected_file_hash", "0" * 32)
    board = _by_name(check_scene_assets(scene, root))["iter_1"]
    assert board.status == MISMATCH
    assert [c.name for c in board.differing()] == ["expected"]
    assert board.differing()[0].right == "0" * 32 and board.differing()[0].right_path == ""


def test_a_missing_data_file_is_missing_and_not_ok(tmp_path):
    scene, root, _ = build(tmp_path)
    _board_usd(root).unlink()
    report = check_scene_assets(scene, root)
    board = _by_name(report)["iter_1"]
    assert board.status == MISSING and str(_board_usd(root)) in board.reason
    assert not report.ok


def test_a_missing_scene_copy_is_missing_and_not_ok(tmp_path):
    scene, root, _ = build(tmp_path)
    (scene / "s13_usd" / "objects" / "cutting_board" / "ysnvwn" / "usd" / "ysnvwn.usd").unlink()
    report = check_scene_assets(scene, root)
    board = _by_name(report)["iter_1"]
    assert board.status == MISSING and "scene's own copy" in board.reason
    assert not report.ok


def test_a_usd_object_is_checked_against_its_expected_hash_only(tmp_path):
    scene, root, _ = build(tmp_path)
    background = _by_name(check_scene_assets(scene, root))["mesh_background_0"]
    assert background.status == OK
    assert [c.name for c in background.comparisons] == ["expected"]  # the scene's file is its own copy
    _write(scene / "s14_og" / "background" / "mesh_background_0.usd", b"changed\n")
    changed = _by_name(check_scene_assets(scene, root))["mesh_background_0"]
    assert changed.status == MISMATCH and [c.name for c in changed.differing()] == ["expected"]


def test_a_usd_object_with_no_expected_hash_is_unchecked_and_not_a_silent_pass(tmp_path):
    scene, root, _ = build(tmp_path)
    _edit_arg(scene, "mesh_background_0", "expected_file_hash", remove=True)
    background = _by_name(check_scene_assets(scene, root))["mesh_background_0"]
    assert background.status == UNCHECKED and "no expected_file_hash" in background.reason
    assert background.comparisons[0].result == "absent"
    with pytest.raises(AssetIdentityError, match="strict"):
        assert_scene_assets(scene, root, strict=True)


def test_a_robot_without_its_path_is_unchecked_and_strict_refuses_it(tmp_path):
    scene, root, _ = build(tmp_path)
    robot = _by_name(check_scene_assets(scene, root))["robot0"]
    assert robot.status == UNCHECKED and "resolved inside OmniGibson" in robot.reason
    assert_scene_assets(scene, root)  # not strict: the other objects are shown right, so it passes
    with pytest.raises(AssetIdentityError, match=r"strict.*robot0 \(FrankaPanda\): UNCHECKED"):
        assert_scene_assets(scene, root, strict=True)


def test_a_robot_given_its_path_is_compared_with_its_expected_hash(tmp_path):
    scene, root, robot = build(tmp_path)
    ok = _by_name(check_scene_assets(scene, root, extra_paths={"robot0": robot}))["robot0"]
    assert ok.status == OK and ok.read_md5 == _md5(ROBOT_BYTES)
    robot.write_bytes(b"another robot\n")
    bad = _by_name(check_scene_assets(scene, root, extra_paths={"robot0": robot}))["robot0"]
    assert bad.status == MISMATCH and [c.name for c in bad.differing()] == ["expected"]


def test_extra_paths_for_a_dataset_object_or_an_unknown_name_are_refused(tmp_path):
    scene, root, robot = build(tmp_path)
    with pytest.raises(ValueError, match="iter_1"):
        check_scene_assets(scene, root, extra_paths={"iter_1": robot})
    with pytest.raises(ValueError, match="not in the scene"):
        check_scene_assets(scene, root, extra_paths={"nobody": robot})


def test_an_absent_expected_hash_is_recorded_and_the_scene_copy_is_still_compared(tmp_path):
    scene, root, _ = build(tmp_path)
    _edit_arg(scene, "iter_1", "expected_file_hash", remove=True)
    board = _by_name(check_scene_assets(scene, root))["iter_1"]
    assert board.status == OK and board.expected is None
    assert board.comparisons[0].name == "expected" and board.comparisons[0].result == "absent"
    assert {c.name for c in board.comparisons if c.result == "same"} == {
        "scene_copy.md5", "scene_copy.sha256", "scene_copy.folder"}
    _board_usd(root).write_bytes(b"other\n")
    assert _by_name(check_scene_assets(scene, root))["iter_1"].status == MISMATCH


def test_the_first_problem_in_scene_order_is_named_with_both_values_and_paths(tmp_path):
    scene, root, _ = build(tmp_path)
    changed = USD_BYTES + b"edit\n"
    _board_usd(root).write_bytes(changed)  # the board, first in the scene
    _edit_arg(scene, "mesh_background_0", "expected_file_hash", "1" * 32)  # the background, second
    with pytest.raises(AssetIdentityError) as err:
        assert_scene_assets(scene, root)
    msg = str(err.value)
    assert "iter_1 (DatasetObject): MISMATCH" in msg and "mesh_background_0" not in msg
    assert _md5(changed) in msg and _md5(USD_BYTES) in msg
    assert str(_board_usd(root)) in msg


def test_the_scene_may_be_given_by_its_saved_state_json(tmp_path):
    scene, root, _ = build(tmp_path)
    as_folder = check_scene_assets(scene, root)
    as_json = check_scene_assets(scene / "s14_og" / "reconstructed_og_scene.json", root)
    assert [o.status for o in as_json.objects] == [o.status for o in as_folder.objects]


def test_the_report_is_json_and_the_environment_that_decides_the_assets_is_recorded(tmp_path, monkeypatch):
    scene, root, _ = build(tmp_path)
    monkeypatch.setenv("OMNIGIBSON_DATA_PATH", "/some/data")
    report = check_scene_assets(scene, root)
    records = json.loads(json.dumps(report.records))
    assert records["ok"] is True and records["unchecked"] == ["robot0"]
    assert records["environment"]["variables"]["OMNIGIBSON_DATA_PATH"] == "/some/data"
    assert len(records["objects"]) == 3


def test_capture_input_environment_lists_the_omnigibson_variables_and_marks_unset_ones_none():
    rec = capture_input_environment({"OMNIGIBSON_DATA_PATH": "/x", "OMNIGIBSON_KEY": "k", "PYTHONPATH": "p",
                                     "HOME": "h"})
    assert rec["variables"] == {"OMNIGIBSON_DATA_PATH": "/x", "OMNIGIBSON_KEY": "k", "PYTHONPATH": "p",
                                "LD_LIBRARY_PATH": None}
    assert rec["cwd"] == os.getcwd()
    json.dumps(rec)


def test_a_folder_fingerprint_changes_with_any_file_and_is_none_without_a_folder(tmp_path):
    folder = tmp_path / "usd"
    _write(folder / "a.usd", b"a")
    first = folder_fingerprint(folder)
    _write(folder / "b.png", b"b")
    assert folder_fingerprint(folder) != first
    assert folder_fingerprint(tmp_path / "nothing") is None
    assert file_digests(folder / "a.usd") == (_md5(b"a"), hashlib.sha256(b"a").hexdigest())


# -- the command line -----------------------------------------------------------------------


def test_the_command_line_exits_0_when_the_assets_are_shown_right(tmp_path, capsys):
    scene, root, _ = build(tmp_path)
    assert main(["--scene", str(scene), "--data-root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "result:    OK" in out and "FIRST PROBLEM" not in out and "UNCHECKED: robot0" in out


def test_the_command_line_exits_1_and_names_the_first_problem_when_a_file_differs(tmp_path, capsys):
    scene, root, _ = build(tmp_path)
    _board_usd(root).write_bytes(b"other\n")
    assert main(["--scene", str(scene), "--data-root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "result:    NOT OK" in out and "FIRST PROBLEM: iter_1 (DatasetObject): MISMATCH" in out


def test_the_command_line_strict_exits_1_for_an_unchecked_object_and_0_without(tmp_path):
    scene, root, _ = build(tmp_path)
    assert main(["--scene", str(scene), "--data-root", str(root)]) == 0
    assert main(["--scene", str(scene), "--data-root", str(root), "--strict"]) == 1
    robot = tmp_path / "robot" / "franka.usd"
    assert main(["--scene", str(scene), "--data-root", str(root), "--strict",
                 "--extra", f"robot0={robot}"]) == 0


def test_the_command_line_json_output_is_the_records(tmp_path, capsys):
    scene, root, _ = build(tmp_path)
    main(["--scene", str(scene), "--data-root", str(root), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] is True and [o["name"] for o in doc["objects"]] == ["iter_1", "mesh_background_0", "robot0"]


def test_the_command_line_exits_2_on_a_usage_error(tmp_path, capsys):
    scene, root, _ = build(tmp_path)
    assert main(["--scene", str(tmp_path / "missing"), "--data-root", str(root)]) == 2
    assert "asset_identity:" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exit_info:
        main(["--scene", str(scene), "--data-root", str(root), "--extra", "no-equals-sign"])
    assert exit_info.value.code == 2


def test_the_module_runs_as_a_program_with_the_same_exit_code(tmp_path):
    scene, root, _ = build(tmp_path)
    done = subprocess.run([sys.executable, "-m", "simfoundry.utils.asset_identity", "--scene", str(scene),
                           "--data-root", str(root)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    _board_usd(root).write_bytes(b"other\n")
    done = subprocess.run([sys.executable, "-m", "simfoundry.utils.asset_identity", "--scene", str(scene),
                           "--data-root", str(root)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 1 and "FIRST PROBLEM" in done.stdout


# -- the real case of 2026-11-15 ---------------------------------------------------------------


@needs_real
def test_the_default_root_reads_another_cutting_board_and_the_check_refuses_it():
    report = check_scene_assets(REAL_SCENE, DEFAULT_ROOT)
    board = _by_name(report)["iter_1"]
    assert board.status == MISMATCH
    assert board.read_md5 == DEFAULT_BOARD_MD5
    assert board.expected == REAL_BOARD_MD5
    assert _by_name(report)["robot0"].status == UNCHECKED
    # The first problem in scene order is the sink stopper (iter_7), which the scene lists before the board: the
    # default root differs for every dataset object, and the message names the first one.
    first = report.problems[0].name
    with pytest.raises(AssetIdentityError, match=rf"{first} \(DatasetObject\): MISMATCH"):
        assert_scene_assets(REAL_SCENE, DEFAULT_ROOT)


@needs_real
def test_the_lidar_root_reads_the_scene_cutting_board_and_it_is_ok():
    report = check_scene_assets(REAL_SCENE, LIDAR_ROOT)
    board = _by_name(report)["iter_1"]
    assert board.status == OK and board.read_md5 == REAL_BOARD_MD5
    assert _by_name(report)["mesh_background_0"].status == OK
    assert report.problems == []
