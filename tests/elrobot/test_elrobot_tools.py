# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Light tests for scripts/elrobot (coder 2, 2026-11-12).

None of these starts Kit, touches the real GPU locks, or reads the ElRobot source folder. The lock tests use temporary lock
files and a fake nvidia-smi; the USD summary test runs only when usd-core (pxr) is installed.
"""

import hashlib
import importlib.util
import json
import os
import signal
import stat
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "elrobot"
GPU_RUN = SCRIPTS / "gpu_run.sh"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


imp = _load("import_elrobot")
insp = _load("inspect_usd")


def _template():
    return yaml.safe_load((SCRIPTS / "elrobot_import.yaml").read_text(encoding="utf-8"))


# ---- import_elrobot.py -------------------------------------------------------------------------------------------------

def test_config_has_the_decided_values_and_no_tbd():
    cfg = _template()
    assert imp.find_tbd(cfg) == []
    assert cfg["collision"]["method"] == "premade"  # the hulls are made here, in metres
    assert cfg["gripper"]["eef_link"] == "tool_frame"
    assert cfg["gripper"]["eef_parent_link"] == "Gripper_Base_v1_1"
    assert cfg["collision"]["visual_only_links"] == ["Gripper_Gear_v1_1"]
    assert len(cfg["collision"]["convex_links"]) == 18
    # the five B' patches, one OBJ replacement per visual and per collision block of the 19 STL links, and the eight
    # servo mass blocks (run 004: 0.055 kg each)
    assert len(cfg["urdf_patches"]) == 51
    assert all(p["count"] == 1 for p in cfg["urdf_patches"])
    assert all(".stl" in p["find"] and ".obj" in p["replace"] for p in cfg["urdf_patches"][5:43])
    assert all('<mass value="0.055"/>' in p["replace"] for p in cfg["urdf_patches"][43:])
    assert cfg["visual_meshes_to_obj"] is True
    assert cfg["dataset_name"] == "elrobot_b1_007"
    assert cfg["drive"]["arm"]["stiffness"] == 80.0 and cfg["drive"]["finger"]["max_force"] == 127.8
    # the appdata path is not configured: every run uses the default appdata
    assert "appdata_dir" not in cfg


def test_find_tbd_still_finds_a_placeholder():
    assert imp.find_tbd({"collision": {"method": "TBD"}}) == ["collision.method"]


def test_copy_source_copies_checks_and_refuses_overwrite(tmp_path):
    src = tmp_path / "src"
    (src / "assets").mkdir(parents=True)
    (src / "robot.urdf").write_text("<robot/>", encoding="utf-8")
    (src / "assets" / "link.stl").write_bytes(b"\x00\x01solid")
    work = tmp_path / "work"
    manifest = tmp_path / "manifest.json"
    entries = imp.copy_source(src, work, manifest)
    assert sorted(e["path"] for e in entries) == ["assets/link.stl", "robot.urdf"]
    assert (work / "assets" / "link.stl").read_bytes() == b"\x00\x01solid"
    assert manifest.exists()
    with pytest.raises(SystemExit, match="already exists"):
        imp.copy_source(src, work, tmp_path / "manifest2.json")


def test_patches_must_match_exactly_and_stay_inside_work_dir(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "robot.urdf").write_text("a a b", encoding="utf-8")
    with pytest.raises(SystemExit, match="2 matches, expected 1"):
        imp.apply_patches(work, [{"file": "robot.urdf", "find": "a", "replace": "x"}])
    assert (work / "robot.urdf").read_text(encoding="utf-8") == "a a b"  # nothing changed
    done = imp.apply_patches(work, [{"file": "robot.urdf", "find": "a", "replace": "x", "count": 2}])
    assert (work / "robot.urdf").read_text(encoding="utf-8") == "x x b"
    assert done[0]["matches"] == 2
    with pytest.raises(SystemExit, match="outside work_dir"):
        imp.apply_patches(work, [{"file": "../robot.urdf", "find": "x", "replace": "y"}])


def _config_for(tmp_path, **extra):
    cfg = _template()
    cfg.update(
        source_dir=str(tmp_path / "src"),
        work_dir=str(tmp_path / "work"),
        out_root=str(tmp_path / "usd"),
        run_root=str(tmp_path / "runs"),
        dataset_name="t_run",
        **extra,
    )
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_real_run_refuses_while_tbd_remains_and_writes_nothing(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "elrobot_follower.urdf").write_text("<robot/>", encoding="utf-8")
    path = _config_for(tmp_path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["collision"]["method"] = "TBD"  # a placeholder left in the config
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert imp.main(["--config", str(path), "--expect-root", str(tmp_path)]) == 2
    assert not (tmp_path / "work").exists()
    assert not (tmp_path / "runs").exists()
    assert not (tmp_path / "usd").exists()


def test_real_run_refuses_an_eef_link_whose_parent_or_name_is_wrong(tmp_path):
    (tmp_path / "src").mkdir()
    path = _config_for(tmp_path)  # the template's eef link: tool_frame under Gripper_Base_v1_1
    # the parent is not a link of this URDF
    (tmp_path / "src" / "elrobot_follower.urdf").write_text('<robot><link name="base_link"/></robot>', encoding="utf-8")
    assert imp.main(["--config", str(path), "--expect-root", str(tmp_path)]) == 2
    # the parent exists, but the new name is already a link of the URDF
    (tmp_path / "src" / "elrobot_follower.urdf").write_text(
        '<robot><link name="Gripper_Base_v1_1"/><link name="tool_frame"/></robot>', encoding="utf-8"
    )
    assert imp.main(["--config", str(path), "--expect-root", str(tmp_path)]) == 2
    assert not (tmp_path / "work").exists()
    assert not (tmp_path / "runs").exists()


def test_real_run_refuses_an_eef_link_without_its_offset(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "elrobot_follower.urdf").write_text('<robot><link name="Gripper_Base_v1_1"/></robot>', encoding="utf-8")
    path = _config_for(tmp_path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    del cfg["gripper"]["eef_position"]
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert imp.main(["--config", str(path), "--expect-root", str(tmp_path)]) == 2
    assert not (tmp_path / "runs").exists()


def test_dry_run_lists_tbd_and_creates_nothing(tmp_path):
    path = _config_for(tmp_path)
    assert imp.main(["--config", str(path), "--dry-run", "--expect-root", str(tmp_path)]) == 0
    for folder in ("src", "work", "usd", "runs"):
        assert not (tmp_path / folder).exists(), folder


def test_mesh_patch_problems_flags_a_changed_scale_and_a_leftover_stl():
    before = (
        '<robot><link name="a"><visual><mesh filename="assets/a.stl" scale="0.001 0.001 0.001"/></visual>'
        '<collision><mesh filename="assets/a.stl" scale="0.001 0.001 0.001"/></collision></link></robot>'
    )
    both = before.replace("assets/a.stl", "assets/a.obj")
    assert imp.mesh_patch_problems(before, both) == []
    one_left = before.replace("assets/a.stl", "assets/a.obj", 1)
    assert any("still referenced" in p for p in imp.mesh_patch_problems(before, one_left))
    rescaled = both.replace('scale="0.001 0.001 0.001"', 'scale="1 1 1"', 1)
    assert imp.mesh_patch_problems(before, rescaled)


def test_patch_preview_counts_matches_and_refuses_a_repeat(tmp_path):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text(
        '<robot><link name="a"><visual><mesh filename="assets/a.stl" scale="0.001 0.001 0.001"/></visual></link>'
        '<link name="b"><visual><mesh filename="assets/a.stl" scale="0.001 0.001 0.001"/></visual></link></robot>',
        encoding="utf-8",
    )
    repeated = [{"file": "robot.urdf", "find": 'assets/a.stl" scale', "replace": 'assets/a.obj" scale', "count": 1}]
    lines, problems = imp.preview_patches(urdf, repeated)
    assert lines == ["patch  0: 2 match(es), expected 1: MISMATCH"]
    assert "2 matches, expected 1" in problems[0]
    assert urdf.read_text(encoding="utf-8").count("assets/a.stl") == 2  # the preview writes nothing


def test_export_stl_to_obj_keeps_counts_bounds_and_the_urdf_scale(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    work = tmp_path / "work"
    (work / "assets").mkdir(parents=True)
    trimesh.creation.box(extents=(10.0, 20.0, 30.0)).export(str(work / "assets" / "box.stl"))
    urdf = work / "robot.urdf"
    urdf.write_text(
        '<robot><link name="a"><visual><mesh filename="assets/box.stl" scale="0.001 0.001 0.001"/></visual></link></robot>',
        encoding="utf-8",
    )
    records = imp.export_stl_meshes_to_obj(work, ["assets/box.stl"], tmp_path / "check.json", urdf)
    assert (work / "assets" / "box.obj").exists()
    assert records[0]["checks_passed"]
    assert records[0]["stl_faces"] == records[0]["obj_faces"] == 12
    assert records[0]["urdf_scale"] == ["0.001 0.001 0.001"]
    assert json.loads((tmp_path / "check.json").read_text(encoding="utf-8"))["files"][0]["obj_file"] == "box.obj"


def test_finish_adds_the_tool_frame_under_its_parent_and_checks_it(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    fin = _load("finish_asset")  # imports pxr, so it is loaded only where pxr exists
    robot = tmp_path / "robot.usda"
    stage = Usd.Stage.CreateNew(str(robot))
    root = UsdGeom.Xform.Define(stage, "/robot")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, "/robot/joints")
    parent = UsdGeom.Xform.Define(stage, "/robot/Gripper_Base")
    UsdPhysics.RigidBodyAPI.Apply(parent.GetPrim())
    parent.AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
    parent.AddOrientOp().Set(Gf.Quatf(0.70710678, 0.0, 0.0, 0.70710678))  # 90 degrees about z
    parent.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
    stage.GetRootLayer().Save()
    eef = {
        "eef_link": "tool_frame",
        "eef_parent_link": "Gripper_Base",
        "eef_position": [0.01, 0.0, 0.0],  # along the parent's x axis, which the parent turns onto its y axis
        "eef_orientation": [0.0, 0.0, 0.0, 1.0],
    }
    before = hashlib.sha256(robot.read_bytes()).hexdigest()
    dry = fin.add_tool_frame(robot, eef, tmp_path / "backup" / "robot.usda", dry_run=True)
    assert dry["checks_passed"] and not dry["written"]
    assert not (tmp_path / "backup").exists()
    assert hashlib.sha256(robot.read_bytes()).hexdigest() == before  # the dry run writes nothing

    summary = fin.add_tool_frame(robot, eef, tmp_path / "backup" / "robot.usda")
    assert summary["checks_passed"] and summary["written"]
    assert summary["links_before"] == 1 and summary["links_after"] == 2
    assert summary["joints_before"] == 0 and summary["joints_after"] == 1
    reopened = Usd.Stage.Open(str(robot))
    tool = UsdGeom.Xformable(reopened.GetPrimAtPath("/robot/tool_frame")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    origin = tool.ExtractTranslation()
    assert origin[0] == pytest.approx(1.0, abs=1e-6)
    assert origin[1] == pytest.approx(2.01, abs=1e-6)
    assert origin[2] == pytest.approx(3.0, abs=1e-6)
    joint = UsdPhysics.FixedJoint(reopened.GetPrimAtPath("/robot/joints/Gripper_Base_tool_frame_joint"))
    assert [str(p) for p in joint.GetBody0Rel().GetTargets()] == ["/robot/Gripper_Base"]
    assert [str(p) for p in joint.GetBody1Rel().GetTargets()] == ["/robot/tool_frame"]
    with pytest.raises(SystemExit, match="already exists"):
        fin.add_tool_frame(robot, eef, tmp_path / "backup2" / "robot.usda")


def test_floor_alignment_shifts_the_root_once_and_leaves_a_grounded_robot_alone():
    pytest.importorskip("pxr")
    from types import SimpleNamespace

    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    def fake_lazy(lowest_z):
        bounds = SimpleNamespace(
            create_bbox_cache=lambda use_extents_hint: None,
            compute_aabb=lambda bbox_cache, prim_path: [0.0, 0.0, lowest_z, 1.0, 1.0, 1.0],
        )
        return SimpleNamespace(isaacsim=SimpleNamespace(core=SimpleNamespace(utils=SimpleNamespace(bounds=bounds))))

    def robot():
        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/robot")
        UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
        stage.SetDefaultPrim(root.GetPrim())
        link = UsdGeom.Xform.Define(stage, "/robot/base")
        link.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.5))
        UsdGeom.Mesh.Define(stage, "/robot/base/visual")  # nested under the link, as the converted asset nests its meshes
        return stage

    def world_z(stage, path):
        return UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()[2]

    stage = robot()
    assert imp.normalize_base_to_floor(stage.GetPrimAtPath("/robot"), fake_lazy(0.25)) == 0.25
    assert world_z(stage, "/robot/base") == pytest.approx(0.25)  # one shift of 0.25, not two
    assert world_z(stage, "/robot/base/visual") == pytest.approx(0.25)

    grounded = robot()
    assert imp.normalize_base_to_floor(grounded.GetPrimAtPath("/robot"), fake_lazy(0.0)) == 0.0
    assert UsdGeom.Xformable(grounded.GetPrimAtPath("/robot")).GetOrderedXformOps() == []  # nothing written


def test_premade_collisions_are_in_metres_and_match_the_visual_box(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    work = tmp_path / "work"
    (work / "assets").mkdir(parents=True)
    # a box in millimetres, the way the STL is, with the URDF visual scale 0.001
    trimesh.creation.box(extents=(100.0, 67.25, 62.5)).export(str(work / "assets" / "link.obj"))
    urdf = work / "robot.urdf"
    urdf.write_text(
        '<robot><link name="link"><visual><origin xyz="0 0 0" rpy="0 0 0"/>'
        '<geometry><mesh filename="assets/link.obj" scale="0.001 0.001 0.001"/></geometry></visual>'
        '<collision><origin xyz="0 0 0" rpy="0 0 0"/><geometry><mesh filename="assets/link.stl" scale="100 67.25 62.5"/>'
        '</geometry></collision></link>'
        '<link name="gear"><visual><origin xyz="0 0 0" rpy="0 0 0"/>'
        '<geometry><mesh filename="assets/link.obj" scale="0.001 0.001 0.001"/></geometry></visual></link></robot>',
        encoding="utf-8",
    )
    records = imp.premade_convex_collisions(work, urdf, ["link"])
    assert records[0]["collision_scale_m"] == pytest.approx([0.1, 0.06725, 0.0625])  # metres, not millimetres
    unit = trimesh.load(str(work / "meshes" / "collision" / "link_col_0.obj"), force="mesh", process=False)
    assert unit.extents == pytest.approx([1.0, 1.0, 1.0])  # the unit box, scaled by the URDF
    root = ET.parse(urdf).getroot()
    gear = [el for el in root.findall("link") if el.get("name") == "gear"][0]
    assert gear.findall("collision") == []  # the visual-only link gets no collision
    link = [el for el in root.findall("link") if el.get("name") == "link"][0]
    assert len(link.findall("collision")) == 1  # the old STL collision is gone


def test_drive_types_become_force_and_the_finger_cap_is_metres_per_second():
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/robot")
    stage.SetDefaultPrim(root.GetPrim())
    arm = UsdPhysics.RevoluteJoint.Define(stage, "/robot/joints/rev_motor_01")
    arm.GetPrim().CreateAttribute("drive:angular:physics:type", Sdf.ValueTypeNames.Token).Set("acceleration")
    arm.GetPrim().CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float).Set(269.86)
    finger = UsdPhysics.PrismaticJoint.Define(stage, "/robot/joints/rev_motor_08_1")
    finger.GetPrim().CreateAttribute("drive:linear:physics:type", Sdf.ValueTypeNames.Token).Set("acceleration")
    finger.GetPrim().CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float).Set(4.71)
    changes = imp.fix_drive_types_and_finger_speed(root.GetPrim(), ["rev_motor_08_1"], 0.054)
    assert arm.GetPrim().GetAttribute("drive:angular:physics:type").Get() == "force"
    assert finger.GetPrim().GetAttribute("drive:linear:physics:type").Get() == "force"
    assert finger.GetPrim().GetAttribute("physxJoint:maxJointVelocity").Get() == pytest.approx(0.054)
    assert arm.GetPrim().GetAttribute("physxJoint:maxJointVelocity").Get() == pytest.approx(269.86)  # the revolute cap is right
    before = {(c["joint"], c["attribute"]): c["before"] for c in changes}
    assert before[("rev_motor_08_1", "physxJoint:maxJointVelocity")] == pytest.approx(4.71)


def test_drive_gains_are_written_per_degree_for_rotary_joints():
    pytest.importorskip("pxr")
    import math

    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/robot")
    stage.SetDefaultPrim(root.GetPrim())
    arm = UsdPhysics.RevoluteJoint.Define(stage, "/robot/joints/rev_motor_02").GetPrim()
    for name, value in (("stiffness", 1.0), ("damping", 1.0), ("maxForce", 1.0)):
        arm.CreateAttribute(f"drive:angular:physics:{name}", Sdf.ValueTypeNames.Float).Set(value)
    finger = UsdPhysics.PrismaticJoint.Define(stage, "/robot/joints/rev_motor_08_1").GetPrim()
    for name, value in (("stiffness", 1.0), ("damping", 1.0), ("maxForce", 1.0)):
        finger.CreateAttribute(f"drive:linear:physics:{name}", Sdf.ValueTypeNames.Float).Set(value)
    drive = {"arm": {"stiffness": 80.0, "damping": 5.0, "max_force": 2.94},
             "finger": {"stiffness": 20000.0, "damping": 200.0, "max_force": 127.8}}
    imp.set_drive_gains(root.GetPrim(), ["rev_motor_08_1"], drive)
    deg = math.pi / 180.0
    assert arm.GetAttribute("drive:angular:physics:stiffness").Get() == pytest.approx(80.0 * deg, rel=1e-6)
    assert arm.GetAttribute("drive:angular:physics:damping").Get() == pytest.approx(5.0 * deg, rel=1e-6)
    assert arm.GetAttribute("drive:angular:physics:maxForce").Get() == pytest.approx(2.94)  # a torque, not per degree
    assert finger.GetAttribute("drive:linear:physics:stiffness").Get() == pytest.approx(20000.0)  # N/m, no conversion
    assert finger.GetAttribute("drive:linear:physics:maxForce").Get() == pytest.approx(127.8)


def test_work_copy_is_per_dataset_name(tmp_path):
    # the plan names work_dir/dataset_name, so a new dataset name never needs a hand move
    path = _config_for(tmp_path)
    cfg = imp.load_config(path)
    assert Path(cfg["work_dir"]) / cfg["dataset_name"] == tmp_path / "work" / "t_run"


# ---- gpu_run.sh (temporary lock paths, fake nvidia-smi; the real locks are never named) --------------------------------

FAKE_SMI = """#!/bin/bash
# fake nvidia-smi for tests: prints the pids in $FAKE_PIDS_FILE for compute apps, fails when $FAKE_SMI_FAIL is set
if [ -n "${FAKE_SMI_FAIL:-}" ]; then exit 9; fi
case "$*" in
  *compute-apps*) [ -f "$FAKE_PIDS_FILE" ] && cat "$FAKE_PIDS_FILE" ;;
  *query-gpu*) echo "15 MiB, 0 %" ;;
esac
exit 0
"""


@pytest.fixture
def gpu_env(tmp_path):
    smi = tmp_path / "nvidia-smi"
    smi.write_text(FAKE_SMI, encoding="utf-8")
    smi.chmod(0o755)
    pids = tmp_path / "pids.txt"
    pids.write_text("", encoding="utf-8")
    (tmp_path / "main").mkdir()
    (tmp_path / "alt").mkdir()
    env = dict(os.environ)
    env.update(
        GPU_LOCK_MAIN=str(tmp_path / "main" / "GPU_LOCK"),
        GPU_LOCK_ALT=str(tmp_path / "alt" / "GPU_LOCK"),
        GPU_RUN_NVIDIA_SMI=str(smi),
        FAKE_PIDS_FILE=str(pids),
    )
    env.pop("FAKE_SMI_FAIL", None)
    yield env, tmp_path
    for folder in ((tmp_path / "ro"),):
        if folder.exists():
            folder.chmod(0o755)  # so pytest can clean up after the read-only test


def _gpu_run(env, tmp_path, *command):
    log = tmp_path / "run.log"
    args = ["bash", str(GPU_RUN), "--what", "test job", "--max-min", "1", "--log", str(log), "--", *command]
    return subprocess.run(args, env=env, capture_output=True, text=True, timeout=120), log


def test_refuses_when_either_lock_file_exists(gpu_env):
    env, tmp = gpu_env
    Path(env["GPU_LOCK_ALT"]).write_text("someone else", encoding="utf-8")
    res, _ = _gpu_run(env, tmp, "true")
    assert res.returncode == 75, res.stdout + res.stderr
    assert "lock held" in res.stdout
    assert not Path(env["GPU_LOCK_MAIN"]).exists()


def test_refuses_when_main_lock_exists_and_keeps_it(gpu_env):
    env, tmp = gpu_env
    Path(env["GPU_LOCK_MAIN"]).write_text("held by another session", encoding="utf-8")
    res, _ = _gpu_run(env, tmp, "true")
    assert res.returncode == 75
    assert Path(env["GPU_LOCK_MAIN"]).read_text(encoding="utf-8") == "held by another session"


def test_refuses_when_a_non_shared_gpu_process_is_running(gpu_env):
    env, tmp = gpu_env
    busy = subprocess.Popen(["sleep", "300"])
    try:
        Path(env["FAKE_PIDS_FILE"]).write_text(f"{busy.pid}\n", encoding="utf-8")
        res, _ = _gpu_run(env, tmp, "true")
        assert res.returncode == 75
        assert "busy" in res.stdout
        assert not Path(env["GPU_LOCK_MAIN"]).exists()
        assert not Path(env["GPU_LOCK_ALT"]).exists()
    finally:
        busy.kill()
        busy.wait()


def test_refuses_when_nvidia_smi_is_unreadable(gpu_env):
    env, tmp = gpu_env
    env["FAKE_SMI_FAIL"] = "1"
    res, _ = _gpu_run(env, tmp, "true")
    assert res.returncode == 75
    assert "unreadable" in res.stdout
    assert not Path(env["GPU_LOCK_MAIN"]).exists()
    assert not Path(env["GPU_LOCK_ALT"]).exists()


def test_second_lock_failure_gives_the_first_one_back(gpu_env):
    env, tmp = gpu_env
    # the second lock cannot be written: its folder is read-only (a permission error, not a held lock)
    ro = tmp / "ro"
    ro.mkdir()
    env["GPU_LOCK_ALT"] = str(ro / "GPU_LOCK")
    ro.chmod(stat.S_IRUSR | stat.S_IXUSR)
    res, _ = _gpu_run(env, tmp, "true")
    assert res.returncode == 75, res.stdout + res.stderr
    assert "second lock taken by someone else" in res.stdout
    assert not Path(env["GPU_LOCK_MAIN"]).exists(), "the first lock must be given back"
    assert not (ro / "GPU_LOCK").exists()


def test_runs_passes_the_status_through_and_releases_both_locks(gpu_env):
    env, tmp = gpu_env
    res, log = _gpu_run(env, tmp, "sh", "-c", "exit 7")
    assert res.returncode == 7, res.stdout + res.stderr
    assert not Path(env["GPU_LOCK_MAIN"]).exists()
    assert not Path(env["GPU_LOCK_ALT"]).exists()
    text = log.read_text(encoding="utf-8")
    assert "locks: 코드 리드 (코더 2) | test job | token" in text
    assert "job rc=7" in text


def test_term_stops_the_job_group_and_releases_both_locks(gpu_env):
    env, tmp = gpu_env
    pidfile = tmp / "job.pid"
    job = ["sh", "-c", f"echo $$ > {pidfile}; exec sleep 120"]
    log = tmp / "run.log"
    proc = subprocess.Popen(
        ["bash", str(GPU_RUN), "--what", "test job", "--max-min", "5", "--log", str(log), "--", *job],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 30
        while not pidfile.exists() and time.time() < deadline:
            time.sleep(0.1)
        assert pidfile.exists(), "the job never started"
        job_pid = int(pidfile.read_text().strip())
        assert Path(env["GPU_LOCK_MAIN"]).exists()
        assert Path(env["GPU_LOCK_ALT"]).exists()
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert rc == 143
    assert not Path(env["GPU_LOCK_MAIN"]).exists()
    assert not Path(env["GPU_LOCK_ALT"]).exists()
    with pytest.raises(ProcessLookupError):
        os.kill(job_pid, 0)


# ---- inspect_usd.py on a small synthetic stage (only when usd-core is installed) -----------------------------------------

def test_inspect_reads_joints_mimic_drive_mass_and_collision(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(str(tmp_path / "robot.usda"))
    root = UsdGeom.Xform.Define(stage, "/robot")
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    base = UsdGeom.Xform.Define(stage, "/robot/base")
    UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
    link = UsdGeom.Xform.Define(stage, "/robot/link1")
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(0.12)
    mesh = UsdGeom.Mesh.Define(stage, "/robot/link1/collision")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/robot/rev_motor_01")
    joint.CreateBody0Rel().SetTargets([base.GetPath()])
    joint.CreateBody1Rel().SetTargets([link.GetPath()])
    joint.CreateLowerLimitAttr(-1.5)
    joint.CreateUpperLimitAttr(1.5)
    UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular").CreateStiffnessAttr(10.0)
    finger = UsdPhysics.PrismaticJoint.Define(stage, "/robot/rev_motor_08_1")
    finger.CreateBody0Rel().SetTargets([base.GetPath()])
    finger.CreateBody1Rel().SetTargets([link.GetPath()])
    finger.GetPrim().CreateAttribute("physxMimicJoint:gearing", Sdf.ValueTypeNames.Float).Set(-0.0115)
    stage.GetRootLayer().Save()

    summary = insp.summarise(str(tmp_path / "robot.usda"), ["rev_motor_08_1", "rev_motor_08_2"])
    names = {j["name"]: j for j in summary["joints"]}
    assert names["rev_motor_01"]["kind"] == "revolute"
    assert names["rev_motor_01"]["lower"] == pytest.approx(-1.5)
    assert names["rev_motor_01"]["drive"]["drive:angular:physics:stiffness"] == pytest.approx(10.0)
    assert names["rev_motor_08_1"]["is_mimic"] is True
    assert names["rev_motor_08_1"]["mimic_attrs"]["physxMimicJoint:gearing"] == pytest.approx(-0.0115)
    assert summary["mimic_joints"] == ["rev_motor_08_1"]
    assert any("rev_motor_08_2 not found" in w for w in summary["warnings"])
    link_rows = {l["name"]: l for l in summary["links"]}
    assert link_rows["link1"]["mass_kg"] == pytest.approx(0.12)
    assert summary["collisions_by_link"]["/robot/link1"][0]["approximation"] == "convexHull"
    assert summary["articulation_roots"] == ["/robot"]


def test_import_helpers_find_articulation_joints_bodies_and_meshes():
    # the helpers that normalize_base_to_floor uses (copied from the example: they are not in asset_conversion_utils)
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/robot")
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    base = UsdGeom.Xform.Define(stage, "/robot/base")
    UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
    UsdPhysics.RevoluteJoint.Define(stage, "/robot/rev_motor_01")
    UsdPhysics.FixedJoint.Define(stage, "/robot/fix_1")
    UsdGeom.Mesh.Define(stage, "/robot/base/visual")
    robot = stage.GetPrimAtPath("/robot")
    assert imp.find_articulation_root_prim(robot).GetPath().pathString == "/robot"
    assert [p.GetName() for p in imp.find_all_joints(robot)] == ["rev_motor_01"]  # fixed joints are left out by default
    assert [p.GetName() for p in imp.find_all_rigid_bodies(robot)] == ["base"]
    assert [p.GetName() for p in imp.find_all_meshes(robot)] == ["visual"]
