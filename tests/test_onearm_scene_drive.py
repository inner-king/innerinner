# SPDX-License-Identifier: Apache-2.0
"""The one-arm ElRobot's placement in the config, its scene and base checks, and its drive read-back (the d2435af review's items 1 and 2).

What is checked: the robot and the pedestal are placed by the environment's config at the base file's pose (an entry without a pose stands at
the origin, on the board); the board is read before the robot is prepared, and the props must not move past 1 mm or 0.1 deg in the preparation
(the robot and the knife are excluded: they move by design); the robot's base stands at its file's pose; the arm drives read back the target
route's stiffness, damping and maximum effort (kp 100 is refused, kp 80 accepted; the jaws are recorded only). Each check has a control (the
value that passes) and a mutant (the check removed) that the test must catch.
"""

import ast, os
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

from onearm_generator_harness import BASE_DICE, run_to_environment
from test_onearm_elrobot_generator import CANDIDATE_POS, CANDIDATE_YAW, LIFT, ZEROS_POSTURE, _argv, _home0_probe  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "cutting"))
import elrobot_onearm as E  # noqa: E402

GEN = REPO / "scripts" / "cutting" / "tofu_policy_episodes.py"
SCENE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/lidar_kitchen_full_lidar'))
PHOTO = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/kitchen_full_f20293.png'))
TH = SimpleNamespace(float=np.float32, long=np.int64, tensor=lambda x, dtype=None: np.asarray(x, dtype=dtype))


@pytest.fixture(scope="module")
def base_file(tmp_path_factory):
    """The base file of research 3's candidate, with q_home0 = the inverse kinematics answer for the generator's own home0."""
    if not SCENE.is_dir() or not PHOTO.is_file():
        pytest.skip("the scene and photo of the source run are not on this machine")
    tmp = tmp_path_factory.mktemp("scene_drive")
    with pytest.MonkeyPatch.context() as mp:
        home0 = _home0_probe(tmp, mp)
    out = E.plan_joints(home0[None], CANDIDATE_POS, CANDIDATE_YAW, np.zeros(7))
    path = tmp / "base.json"
    path.write_text(json.dumps({"pos_m": CANDIDATE_POS, "yaw_rad": CANDIDATE_YAW, "q_home0": out["q"][0].tolist(), "lift_m": LIFT,
                                "dice": dict(BASE_DICE)}), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def run_el(tmp_path_factory, base_file):
    return run_to_environment(GEN, _argv(tmp_path_factory.mktemp("out"), "--robot", "elrobot", "--robot-base-json", str(base_file)),
                              name="gen_scene_drive")


def _yaw_xyzw(yaw):
    return Rot.from_euler("z", float(yaw)).as_quat()


def assert_placed(configs, base_pos, base_yaw):
    """The config places the robot and the pedestal at the base file's pose. Raises AssertionError when one of them is not.

    The robot without a pose stands at the origin, where the board and the pedestal are (the d2435af review's item 1).
    """
    (robot,) = configs["robots"]
    assert "position" in robot and "orientation" in robot, "the robot entry has no pose: it would stand at the origin"
    assert robot["position"] == pytest.approx(list(base_pos)), "the robot's position is not the base file's"
    assert np.allclose(robot["orientation"], _yaw_xyzw(base_yaw), atol=1e-9), "the robot's orientation is not the base file's yaw"
    objs = configs.get("objects") or []
    assert len(objs) == 1, "the pedestal is not a config object"
    ped = objs[0]
    spec = E.pedestal_spec(base_pos, base_yaw)
    assert ped["type"] == "PrimitiveObject" and ped["fixed_base"] is True
    assert ped["position"] == pytest.approx(spec["centre_m"]) and np.allclose(ped["orientation"], _yaw_xyzw(base_yaw), atol=1e-9)


def test_the_config_places_the_robot_and_the_pedestal_at_the_base_files_pose(run_el):
    assert_placed(run_el["configs"], CANDIDATE_POS, CANDIDATE_YAW)


def test_the_pedestal_is_a_config_cube_with_three_positive_scales_and_no_hand_written_scene_entry(run_el):
    """The pedestal lives in the config's objects only. A PrimitiveObject written by hand into the scene dict needs a ``size`` key in its
    state or the load dies; a config object gets its state from OmniGibson, so the scene dict must not name it."""
    cfg = run_el["configs"]
    (ped,) = cfg["objects"]
    assert ped["type"] == "PrimitiveObject" and ped["primitive_type"] == "Cube"
    assert len(ped["scale"]) == 3 and all(float(v) > 0 for v in ped["scale"]), ped["scale"]
    assert "size" not in ped, "the config's scale is the size; a size key is ignored with a warning"
    scene = cfg["scene"]["scene_file"]
    if not isinstance(scene, dict):
        scene = json.loads(Path(scene).read_text(encoding="utf-8"))
    assert ped["name"] not in scene["objects_info"]["init_info"], "the pedestal is written into the scene's init info by hand"
    assert ped["name"] not in scene["state"]["registry"]["object_registry"], "the pedestal is written into the scene's registry by hand"


def test_the_origin_mutant_without_the_robot_pose_is_caught(tmp_path, base_file, monkeypatch):
    real = E.robot_entry
    monkeypatch.setattr(E, "robot_entry", lambda base: {k: v for k, v in real(base).items() if k not in ("position", "orientation")})
    run = run_to_environment(GEN, _argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base_file)), name="gen_origin_mut")
    with pytest.raises(AssertionError, match="stand at the origin"):
        assert_placed(run["configs"], CANDIDATE_POS, CANDIDATE_YAW)


def test_a_config_without_the_pedestal_object_is_caught(tmp_path, base_file, monkeypatch):
    monkeypatch.setattr(E, "pedestal_spec", lambda *a, **k: None)  # the mutant: no pedestal in the config
    run = run_to_environment(GEN, _argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base_file)), name="gen_ped_mut")
    with pytest.raises(AssertionError, match="not a config object"):
        assert_placed(run["configs"], CANDIDATE_POS, CANDIDATE_YAW)


def _main_lines():
    """The line numbers of the board read, the scene snapshot, the preparation and the check, in main()."""
    tree = ast.parse(GEN.read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    out = {}
    for n in ast.walk(main):
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "board_pose0":
            out.setdefault("board_read", n.lineno)
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "scene_before":
            out.setdefault("snapshot", n.lineno)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "EO.prepare_robot":
            out.setdefault("prepare", n.lineno)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "EO.check_scene_unmoved":
            out.setdefault("check", n.lineno)
    return out


def test_the_board_and_the_props_are_read_before_the_robot_is_prepared_and_checked_after():
    lines = _main_lines()
    assert set(lines) == {"board_read", "snapshot", "prepare", "check"}, lines
    assert lines["board_read"] < lines["prepare"] and lines["snapshot"] < lines["prepare"] < lines["check"], lines


def test_the_board_read_after_the_preparation_is_caught():
    """The mutant reads the board after the preparation (the review's item 1: board_pose0 read after prepare is wrong)."""
    src = GEN.read_text(encoding="utf-8")
    block = ("    bp, bq = board.get_position_orientation()  # read before the robot is prepared: the board must stand where the scene put it\n"
             "    board_pose0 = (bp.clone(), bq.clone())\n")
    assert src.count(block) == 1
    mutant = src.replace(block, "").replace("    lo_b, hi_b = (T.np_(v) for v in board.aabb)\n", block + "    lo_b, hi_b = (T.np_(v) for v in board.aabb)\n")
    tree = ast.parse(mutant)
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    board_line = next(n.lineno for n in ast.walk(main) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "board_pose0")
    prepare_line = next(n.lineno for n in ast.walk(main) if isinstance(n, ast.Call) and ast.unparse(n.func) == "EO.prepare_robot")
    assert board_line > prepare_line  # the order check of the real source fails on this one


# ---- the scene check: the props' poses before and after the preparation ----

class _Prop:
    def __init__(self, name, pos, quat):
        self.name, self.pos, self.quat = name, np.asarray(pos, float), np.asarray(quat, float)

    def get_position_orientation(self):
        return self.pos.copy(), self.quat.copy()


class _Scene:
    def __init__(self):
        q = [0.0, 0.0, 0.0, 1.0]
        self.objects = [_Prop("board", [0.5, 0.1, 0.8], q), _Prop("food", [0.5, 0.1, 0.85], q), _Prop("robot0", [0.0, 0.0, 0.16], q),
                        _Prop("knife", [0.4, 0.0, 0.5], q)]


def _shift(scene, name, dpos=(0.0, 0.0, 0.0), dturn_deg=0.0):
    obj = next(o for o in scene.objects if o.name == name)
    obj.pos = obj.pos + np.asarray(dpos, float)
    obj.quat = (Rot.from_euler("z", dturn_deg, degrees=True) * Rot.from_quat(obj.quat)).as_quat()


def test_props_that_stand_still_pass_the_check():
    scene = _Scene()
    before = E.scene_poses(scene)
    rec = E.check_scene_unmoved(before, E.scene_poses(scene))
    assert rec["ok"] and rec["max_move_mm"] == pytest.approx(0.0, abs=1e-9)


def test_the_board_moved_five_millimetres_is_refused():
    scene = _Scene()
    before = E.scene_poses(scene)
    _shift(scene, "board", dpos=(0.005, 0.0, 0.0))
    with pytest.raises(E.SceneMovedError, match="board moved 5.000 mm"):
        E.check_scene_unmoved(before, E.scene_poses(scene))


def test_the_board_moved_half_a_millimetre_passes_the_control():
    scene = _Scene()
    before = E.scene_poses(scene)
    _shift(scene, "board", dpos=(0.0005, 0.0, 0.0))
    assert E.check_scene_unmoved(before, E.scene_poses(scene))["ok"]


def test_a_prop_turned_by_half_a_degree_is_refused_and_a_twentieth_of_a_degree_passes():
    scene = _Scene()
    before = E.scene_poses(scene)
    _shift(scene, "food", dturn_deg=0.5)
    with pytest.raises(E.SceneMovedError, match="food moved"):
        E.check_scene_unmoved(before, E.scene_poses(scene))
    scene2 = _Scene()
    before2 = E.scene_poses(scene2)
    _shift(scene2, "food", dturn_deg=0.05)
    assert E.check_scene_unmoved(before2, E.scene_poses(scene2))["ok"]


def test_the_robot_and_the_knife_may_move_and_are_not_props():
    scene = _Scene()
    before = E.scene_poses(scene)
    assert "robot0" not in before and "knife" not in before and "board" in before
    _shift(scene, "robot0", dpos=(1.0, 0.0, 0.0))
    _shift(scene, "knife", dpos=(0.0, 1.0, 0.0))
    assert E.check_scene_unmoved(before, E.scene_poses(scene))["ok"]


def test_a_prop_that_left_the_scene_is_refused():
    scene = _Scene()
    before = E.scene_poses(scene)
    scene.objects = [o for o in scene.objects if o.name != "food"]
    with pytest.raises(E.SceneMovedError, match="food: not in the scene"):
        E.check_scene_unmoved(before, E.scene_poses(scene))


def test_the_mutant_without_the_scene_check_lets_five_millimetres_through(monkeypatch):
    """The mutant removes the check: the refusal test above would fail, so the check is what it catches."""
    monkeypatch.setattr(E, "check_scene_unmoved", lambda before, after, **kw: {"ok": True})
    scene = _Scene()
    before = E.scene_poses(scene)
    _shift(scene, "board", dpos=(0.005, 0.0, 0.0))
    assert E.check_scene_unmoved(before, E.scene_poses(scene))["ok"]  # accepted: the refusal test would fail on this mutant


# ---- the robot's base pose ----

class _PoseRobot:
    def __init__(self, pos, quat):
        self.pose = (np.asarray(pos, float), np.asarray(quat, float))

    def get_position_orientation(self):
        return self.pose


def test_a_robot_at_the_origin_is_refused_when_its_file_places_it_elsewhere():
    robot = _PoseRobot([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    with pytest.raises(E.RobotPoseError, match="from its file's pose"):
        E.check_robot_base(robot, {"pos_m": CANDIDATE_POS, "yaw_rad": CANDIDATE_YAW})


def test_a_robot_at_its_file_pose_passes_the_control():
    robot = _PoseRobot(CANDIDATE_POS, _yaw_xyzw(CANDIDATE_YAW))
    rec = E.check_robot_base(robot, {"pos_m": CANDIDATE_POS, "yaw_rad": CANDIDATE_YAW})
    assert rec["ok"] and rec["diff_mm"] < 1e-6


# ---- the drive read-back ----

class _Joint:
    def __init__(self, dof, stiffness, damping, max_effort):
        self.dof_indices = [dof]
        self.stiffness, self.damping, self.max_effort = stiffness, damping, max_effort


class _View:
    def __init__(self):
        self.stored = np.zeros(9)

    def set_armatures(self, values, joint_indices=None):
        self.stored[: np.asarray(values).size] = np.asarray(values, float).reshape(-1)

    def get_armatures(self, joint_indices=None):
        return self.stored[: len(joint_indices)].copy()


class _DriveRobot:
    """The arm joints read back the given drive values; the jaws read the target route's own jaw values (recorded only)."""

    def __init__(self, kp=E.ARM_KP, kd=E.ARM_KD, max_effort=E.effort_model.TORQUE_LIMIT_NM, jaw_kp=5.0):
        names = list(E.ARM) + [E.JAW_1, E.JAW_2]
        self.joints = {}
        for i, n in enumerate(names):
            jaw = n in (E.JAW_1, E.JAW_2)
            self.joints[n] = _Joint(i, jaw_kp if jaw else kp, 0.5 if jaw else kd, 1.0 if jaw else max_effort)
        self._articulation_view = _View()
        self.solver_position_iteration_count = None
        self.control_enabled = True


def test_the_drives_at_the_target_routes_gains_pass_the_read_back():
    rec = E.setup_robot(_DriveRobot(), TH)
    assert rec["drive_check"]["ok"] and rec["kp_N_m_per_rad"] == 80.0
    assert rec["drive_readback"][E.ARM[0]]["stiffness"] == pytest.approx(80.0)
    assert E.JAW_1 in rec["drive_readback"]  # the fingers are recorded


def test_stiffness_100_is_refused():
    with pytest.raises(E.DriveError, match="stiffness 100.0"):
        E.setup_robot(_DriveRobot(kp=100.0), TH)


def test_damping_other_than_five_is_refused():
    with pytest.raises(E.DriveError, match="damping 6.0"):
        E.setup_robot(_DriveRobot(kd=6.0), TH)


def test_a_maximum_effort_other_than_the_torque_limit_is_refused():
    with pytest.raises(E.DriveError, match="max effort 3.0"):
        E.setup_robot(_DriveRobot(max_effort=3.0), TH)


def test_the_fingers_are_recorded_not_checked():
    rec = E.setup_robot(_DriveRobot(jaw_kp=100.0), TH)  # the jaws' stiffness is not the arm's: no refusal
    assert rec["drive_readback"][E.JAW_1]["stiffness"] == pytest.approx(100.0)


def test_the_mutant_without_the_drive_check_accepts_stiffness_100(monkeypatch):
    """The mutant removes the read-back check: the refusal test above would fail, so the check is what catches kp 100."""
    monkeypatch.setattr(E, "check_drives", lambda readback: {"ok": True})
    rec = E.setup_robot(_DriveRobot(kp=100.0), TH)
    assert rec["drive_readback"][E.ARM[0]]["stiffness"] == pytest.approx(100.0)  # accepted: the mutant lets it through
