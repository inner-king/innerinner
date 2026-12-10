# SPDX-License-Identifier: Apache-2.0
"""The T2 asset guard (scripts/elrobot/twoarm/t2_asset_guard.py): the data root is set in code and must exist; the kept
objects of the kitchen scene are shown right against the lidar root; the default datasets root is refused, naming the
first mismatch in scene order; the removed objects are left out of the verdict but recorded with their reasons; the
runner's removal list must equal the guard's; the ElRobot files are pinned.

The real-scene tests read and hash the scene's files (a few seconds); they need the research 3 scene and the two data roots.
Synthetic-scene tests write their own small scene in a temporary folder.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_asset_guard as G  # noqa: E402
from simfoundry.utils import asset_identity as AI  # noqa: E402

DEFAULT_ROOT = (os.environ.get("SIMFOUNDRY_OLD_CLONE", "SimFoundry") + '/deps/BEHAVIOR-1K/datasets')  # the root the V0 launcher read by default
SCENE_KEPT_IN_ORDER = ["iter_7", "iter_6", "iter_5", "iter_3", "iter_2", "iter_1", "mesh_background_0"]  # the scene's own order
needs_scene = pytest.mark.skipif(not Path(G.KITCHEN_SCENE, "s14_og", "reconstructed_og_scene.json").exists(),
                                 reason="the kitchen scene is not on this machine")


def test_the_root_is_set_for_this_process_and_a_missing_folder_stops(tmp_path, monkeypatch):
    monkeypatch.delenv("OMNIGIBSON_DATA_PATH", raising=False)
    root = G.set_data_root(str(tmp_path))
    assert os.environ["OMNIGIBSON_DATA_PATH"] == root == str(tmp_path)
    with pytest.raises(G.DataRootError):
        G.set_data_root(str(tmp_path / "absent"))


@needs_scene
def test_the_kitchen_kept_objects_are_shown_right_with_the_lidar_root_in_scene_order():
    report, excluded = G.check_kept_objects()
    assert report.ok and not report.unchecked
    assert [o.name for o in report.objects] == SCENE_KEPT_IN_ORDER
    assert all(o.status == AI.OK for o in report.objects)
    assert [e["name"] for e in excluded] == ["robot0", "iter_4", "iter_0"]  # the scene's own order


@needs_scene
def test_the_default_datasets_root_is_refused_and_the_first_mismatch_in_scene_order_is_named():
    # the V0 failure: the same scene read from the default root has another cutting board (ysnvwn.usd, md5 02187def);
    # the first kept object in scene order that differs is iter_7 (rauhic.usd)
    with pytest.raises(AI.AssetIdentityError) as err:
        G.check_kept_objects(data_root=DEFAULT_ROOT)
    assert "iter_7" in str(err.value)


@needs_scene
def test_the_guard_record_names_the_excluded_objects_with_reasons_and_pins_the_elrobot_files(monkeypatch):
    monkeypatch.delenv("OMNIGIBSON_DATA_PATH", raising=False)
    rec = G.guard()
    assert rec["data_root"] == G.KITCHEN_DATA_ROOT
    assert os.environ["OMNIGIBSON_DATA_PATH"] == G.KITCHEN_DATA_ROOT
    assert [e["name"] for e in rec["excluded"]] == ["robot0", "iter_4", "iter_0"]  # the scene's own order
    assert all(e["reason"] and e["why_excluded"] for e in rec["excluded"])
    assert [o["name"] for o in rec["kept"]["objects"]] == SCENE_KEPT_IN_ORDER
    assert rec["kept"]["ok"] is True
    assert set(rec["robot_pins"]) == {"usd_no_knife", "knife_usd"}
    assert all(p["ok"] for p in rec["robot_pins"].values())
    json.dumps(rec)  # JSON-ready


@needs_scene
def test_a_runner_removal_list_that_differs_from_the_guard_stops_the_run(monkeypatch):
    monkeypatch.delenv("OMNIGIBSON_DATA_PATH", raising=False)
    with pytest.raises(G.RemovedSetError):
        G.guard(runner_removes=("robot0", "iter_0"))


@needs_scene
def test_a_wrong_excluded_object_is_recorded_and_does_not_stop_the_run(tmp_path, monkeypatch):
    # the Franka arm is removed by the T2 build: a wrong file for it is recorded as MISMATCH and the run goes on
    monkeypatch.delenv("OMNIGIBSON_DATA_PATH", raising=False)
    wrong = tmp_path / "franka_wrong.usd"
    wrong.write_bytes(b"not the franka arm")
    rec = G.guard(extra_paths={"robot0": str(wrong)})
    robot = next(e for e in rec["excluded"] if e["name"] == "robot0")
    assert robot["status"] == AI.MISMATCH
    assert rec["kept"]["ok"] is True


def _synthetic_scene(tmp_path, bad_kept):
    """A scene folder with the three removed objects and one kept background file; bad_kept makes that file's expected hash wrong."""
    scene_dir = tmp_path / "scene"
    og = scene_dir / "s14_og"
    og.mkdir(parents=True)
    for name in ("bg.usd", "k.usd", "t.usd"):
        (og / name).write_bytes(name.encode() * 10)
    good = hashlib.md5((og / "bg.usd").read_bytes()).hexdigest()  # the scene records md5 digests
    entry = lambda rel, expected: {"class_name": "USDObject", "args": {"usd_path": rel, "expected_file_hash": expected}}  # noqa: E731
    doc = {"objects_info": {"init_info": {
        "robot0": {"class_name": "FrankaPanda", "args": {"expected_file_hash": "0" * 64}},
        "iter_0": entry("k.usd", hashlib.md5((og / "k.usd").read_bytes()).hexdigest()),
        "iter_4": entry("t.usd", hashlib.md5((og / "t.usd").read_bytes()).hexdigest()),
        "mesh_background_0": entry("bg.usd", "1" * 32 if bad_kept else good),
    }}}
    (og / "reconstructed_og_scene.json").write_text(json.dumps(doc))
    return str(og / "reconstructed_og_scene.json")


def test_a_wrong_kept_object_stops_the_run_before_physics_and_names_it(tmp_path):
    scene = _synthetic_scene(tmp_path, bad_kept=True)
    with pytest.raises(AI.AssetIdentityError) as err:
        G.check_kept_objects(scene=scene, data_root=str(tmp_path), removed=G.RUNNER_REMOVES)
    assert "mesh_background_0" in str(err.value)


def test_a_synthetic_scene_whose_kept_object_is_right_passes_and_names_the_removed_ones(tmp_path):
    scene = _synthetic_scene(tmp_path, bad_kept=False)
    report, excluded = G.check_kept_objects(scene=scene, data_root=str(tmp_path), removed=G.RUNNER_REMOVES)
    assert [o.name for o in report.objects] == ["mesh_background_0"] and report.ok
    assert [e["name"] for e in excluded] == ["robot0", "iter_0", "iter_4"]  # this synthetic scene's own order


def test_a_wrong_elrobot_pin_stops_the_run(tmp_path):
    f = tmp_path / "elrobot.usda"
    f.write_bytes(b"x")
    with pytest.raises(G.RobotPinError):
        G.check_robot_pins({"usd_no_knife": (str(f), "0" * 64)})
    with pytest.raises(G.RobotPinError):
        G.check_robot_pins({"absent": (str(tmp_path / "absent.usda"), "0" * 64)})


def test_the_real_elrobot_files_match_their_pins():
    if not all(os.path.isfile(p) for p, _ in G.ROBOT_PINS.values()):
        pytest.skip("the ElRobot files are not on this machine")
    rec = G.check_robot_pins()
    assert set(rec) == {"usd_no_knife", "knife_usd"} and all(v["ok"] for v in rec.values())


def _synthetic_unchecked(tmp_path):
    """A scene whose kept background file has no expected hash and no copy: UNCHECKED, which strict refuses."""
    scene = _synthetic_scene(tmp_path, bad_kept=False)
    doc = json.loads(Path(scene).read_text())
    doc["objects_info"]["init_info"]["mesh_background_0"]["args"]["expected_file_hash"] = None
    Path(scene).write_text(json.dumps(doc))
    return scene


def test_a_kept_object_that_cannot_be_compared_is_refused_by_the_strict_check(tmp_path):
    scene = _synthetic_unchecked(tmp_path)
    with pytest.raises(AI.AssetIdentityError) as err:
        G.check_kept_objects(scene=scene, data_root=str(tmp_path), removed=G.RUNNER_REMOVES)
    assert "not complete (strict)" in str(err.value) and "mesh_background_0" in str(err.value)


def test_a_removed_name_that_the_scene_does_not_have_stops_the_check(tmp_path):
    scene = _synthetic_scene(tmp_path, bad_kept=False)
    with pytest.raises(AI.AssetIdentityError) as err:
        G.check_kept_objects(scene=scene, data_root=str(tmp_path), removed=("robot0", "iter_0", "iter_9"))
    assert "iter_9" in str(err.value)


def test_a_data_root_different_from_an_already_imported_omnigibson_stops_the_run(tmp_path, monkeypatch):
    import types
    gm = types.SimpleNamespace(DATA_PATH="/some/other/root")
    fake = types.ModuleType("omnigibson")
    fake.macros = types.SimpleNamespace(gm=gm)
    monkeypatch.setitem(sys.modules, "omnigibson", fake)
    monkeypatch.delenv("OMNIGIBSON_DATA_PATH", raising=False)
    with pytest.raises(G.DataRootError):
        G.set_data_root(str(tmp_path))
    gm.DATA_PATH = str(tmp_path)  # the same root: the run may go on
    assert G.set_data_root(str(tmp_path)) == str(tmp_path)
