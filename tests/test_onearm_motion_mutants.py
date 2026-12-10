# SPDX-License-Identifier: Apache-2.0
"""The motion code's checks that the d2435af mutation run let through: the jaws' sign, the arm's controllers off, the teleport's pose write,
the knife's gravity back on after the attach, the held judgement on each maximum, and the expert-only refusal.

Each check runs on the module as written and on a copy with one line changed (the mutant). The module must pass; the mutant must fail the same
check. The pxr modules are stubbed (Kit is not here); the robot, the knife and the stage are recording fakes.
"""

import sys, os
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from onearm_generator_harness import run_to_environment
from test_onearm_elrobot_generator import _argv

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "cutting"))
sys.path.insert(0, str(REPO / "scripts" / "elrobot" / "twoarm"))
import elrobot_onearm as E  # noqa: E402
from t2_v1_judge import V1_THRESHOLDS  # noqa: E402

SRC_PATH = REPO / "scripts" / "cutting" / "elrobot_onearm.py"
GEN = REPO / "scripts" / "cutting" / "tofu_policy_episodes.py"
SCENE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/lidar_kitchen_full_lidar'))
SRC = SRC_PATH.read_text(encoding="utf-8")
TH = SimpleNamespace(float=np.float32, long=np.int64, tensor=lambda x, dtype=None: np.asarray(x, dtype=dtype),
                     zeros=lambda shape, dtype=None: np.zeros(shape, dtype=dtype), zeros_like=lambda a: np.zeros_like(a))


def _variant(old, new):
    """The module with one line replaced (the mutant), loaded as a module of its own. The line must occur once in the module."""
    assert SRC.count(old) == 1, f"the mutant's line is not unique in the module: {old!r}"
    mod = types.ModuleType("elrobot_onearm_variant")
    mod.__file__ = str(SRC_PATH)
    exec(compile(SRC.replace(old, new), str(SRC_PATH), "exec"), mod.__dict__)
    return mod


class _Rec:
    """A recorder for the pxr classes, which Kit provides: any attribute is another recorder, and a call returns one."""

    def __getattr__(self, name):
        return _Rec()

    def __call__(self, *a, **k):
        return _Rec()


class _View:
    def __init__(self):
        self.stored = np.zeros(9)

    def set_armatures(self, values, joint_indices=None):
        self.stored[: np.asarray(values).size] = np.asarray(values, float).reshape(-1)

    def get_armatures(self, joint_indices=None):
        return self.stored[: len(joint_indices)].copy()


class _Link:
    def __init__(self, prim_path):
        self.prim_path = prim_path

    def get_position_orientation(self):
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])


class _Robot:
    """The robot: its joints, its arm view, its controllers flag, its gripper link, and every drive write in order (name, values, drive)."""

    def __init__(self):
        names = list(E.ARM) + [E.JAW_1, E.JAW_2]
        self.joints = {n: SimpleNamespace(dof_indices=[i], stiffness=E.ARM_KP, damping=E.ARM_KD, max_effort=E.effort_model.TORQUE_LIMIT_NM)
                       for i, n in enumerate(names)}
        self._articulation_view = _View()
        self.solver_position_iteration_count = None
        self.control_enabled = True
        self.calls = []
        self.links = {E.GRIPPER_LINK: _Link("/World/robot0/gripper")}
        self.default_arm = "default"

    def set_joint_positions(self, positions, indices=None, drive=False, normalized=False):
        self.calls.append(("set_joint_positions", np.asarray(positions, float).reshape(-1).copy(), bool(drive)))

    def set_joint_velocities(self, velocities, indices=None, drive=False, normalized=False):
        self.calls.append(("set_joint_velocities", np.asarray(velocities, float).reshape(-1).copy(), bool(drive)))

    def set_joint_efforts(self, efforts, indices=None, normalized=False):
        self.calls.append(("set_joint_efforts", np.asarray(efforts, float).reshape(-1).copy(), None))


# ---- the jaws' sign: JAW_1 closes toward negative, JAW_2 toward positive (episode_t2 460) ----

def _jaw_targets(mod):
    robot = _Robot()
    drive = mod.ElRobotDrive(robot)
    drive.gravity = lambda: [0.0] * 7  # the gravity and the knife's weight are not what this checks
    drive.knife_ff = lambda: [0.0] * 7
    drive.apply_action({"q": np.zeros(7)})
    (positions,) = [c[1] for c in robot.calls if c[0] == "set_joint_positions"]
    return positions[7:9]


def test_the_jaws_targets_are_minus_then_plus_the_closed_jaw():
    j = E.GEAR_M_PER_RAD * E.GEAR_CLOSED
    assert np.allclose(_jaw_targets(E), [-j, j])


def test_the_jaws_sign_mutant_is_caught():
    j = E.GEAR_M_PER_RAD * E.GEAR_CLOSED
    mutant = _variant("        self.jaws = (-j, j)", "        self.jaws = (j, -j)")
    assert np.allclose(_jaw_targets(mutant), [j, -j])  # the mutant writes the jaws the other way round
    assert not np.allclose(_jaw_targets(mutant), [-j, j])  # and the check above fails on it


# ---- the arm's controllers are off after the setup ----

def _controllers_off(mod):
    robot = _Robot()
    mod.setup_robot(robot, TH)
    return robot.control_enabled is False


def test_the_controllers_are_off_after_the_setup():
    assert _controllers_off(E)


def test_the_controllers_off_mutant_is_caught():
    mutant = _variant("    robot.control_enabled = False\n", "")
    assert not _controllers_off(mutant)  # the mutant leaves the controllers on: the drives would fight the targets


# ---- teleport: the drive target, then the pose without a drive, then zero velocities ----

_TELEPORT_WRITES = [("set_joint_positions", True), ("set_joint_positions", False), ("set_joint_velocities", False)]


def _teleport_writes(mod):
    robot = _Robot()
    idx = TH.tensor(list(range(9)), dtype=TH.long)
    mod.teleport(robot, idx, [0.1] * 9, TH)
    return [(name, drive) for name, _, drive in robot.calls]


def test_teleport_writes_the_target_then_the_pose_without_a_drive_then_zero_velocity():
    assert _teleport_writes(E) == _TELEPORT_WRITES


def test_the_teleport_mutant_without_the_pose_write_is_caught():
    mutant = _variant("    robot.set_joint_positions(t, indices=idx, drive=False)\n", "")
    assert _teleport_writes(mutant) != _TELEPORT_WRITES


# ---- attach: the knife is gravity-free while it is placed, and its gravity is back on after the fixed joint ----

class _Stage:
    def GetPrimAtPath(self, path):
        return SimpleNamespace(IsValid=lambda: False)

    def RemovePrim(self, path):
        pass


def _attach_events(mod, monkeypatch):
    pxr = types.ModuleType("pxr")
    pxr.Gf, pxr.Sdf, pxr.UsdPhysics = _Rec(), _Rec(), _Rec()
    monkeypatch.setitem(sys.modules, "pxr", pxr)
    events = []

    class _Knife:
        root_link = SimpleNamespace(prim_path="/World/knife", disable_gravity=lambda: events.append("gravity_off"),
                                    enable_gravity=lambda: events.append("gravity_on"))

        def set_position_orientation(self, position, orientation):
            events.append("placed")

        def set_linear_velocity(self, v):
            pass

        def set_angular_velocity(self, v):
            pass

    mod.attach_knife(_Robot(), _Knife(), _Stage(), lambda: events.append("step"), "/World/knife_joint", np.eye(4), TH)
    return events


ATTACH_EVENTS = ["gravity_off"] + ["step"] * 30 + ["placed", "step", "gravity_on", "step"]


def test_the_knife_is_gravity_free_while_placed_and_back_on_after_the_attach(monkeypatch):
    assert _attach_events(E, monkeypatch) == ATTACH_EVENTS


def test_the_gravity_back_on_mutant_is_caught(monkeypatch):
    mutant = _variant("    knife.root_link.enable_gravity()\n", "")
    ev = _attach_events(mutant, monkeypatch)
    assert "gravity_on" not in ev  # the mutant leaves the knife gravity-free after the attach
    assert ev != ATTACH_EVENTS


# ---- held: the largest mount drift in mm and the largest in deg, each over the whole episode ----

def _rows(mm, deg):
    return [{"mount_drift_mm": m, "mount_drift_deg": d} for m, d in zip(mm, deg)]


def test_held_is_judged_on_the_largest_mm_and_the_largest_deg_separately():
    lim_mm, lim_deg = V1_THRESHOLDS["knife_mount_drift_mm"], V1_THRESHOLDS["knife_mount_drift_deg"]
    assert E.episode_held(_rows([0.1 * lim_mm, 0.2 * lim_mm], [0.1 * lim_deg, 0.2 * lim_deg])) is True  # control: both within
    assert E.episode_held(_rows([0.1 * lim_mm, 0.1 * lim_mm], [0.1 * lim_deg, 2.0 * lim_deg])) is False  # deg alone over: not held
    assert E.episode_held(_rows([2.0 * lim_mm, 0.1 * lim_mm], [0.1 * lim_deg, 0.1 * lim_deg])) is False  # mm alone over: not held


def test_the_held_deg_by_mm_mutant_is_caught():
    lim_mm, lim_deg = V1_THRESHOLDS["knife_mount_drift_mm"], V1_THRESHOLDS["knife_mount_drift_deg"]
    mutant = _variant('max((r["mount_drift_deg"] for r in rows), default=0.0))', 'max((r["mount_drift_mm"] for r in rows), default=0.0))')
    rows = _rows([0.1 * lim_mm, 0.1 * lim_mm], [0.1 * lim_deg, 2.0 * lim_deg])
    assert mutant.episode_held(rows) is True  # the mutant reads the deg as mm: held where the knife turned past its limit


def test_the_generator_judges_held_with_the_modules_episode_held():
    import ast

    tree = ast.parse(GEN.read_text(encoding="utf-8"))
    calls = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == "EO.episode_held"]
    assert calls == ["EO.episode_held(rows)"], calls


# ---- the expert-only refusal: the parser's own message, before the base file is read ----

def _policy_argv(tmp_path, base_json=None):
    """The expert argv with the mode changed to policy. The base file is a file of the wrong content (refused by load_base, not missing), so a
    run that gets past the mode check is refused at the base file."""
    if base_json is None:
        base_json = tmp_path / "wrong.json"
        base_json.write_text('{"not": "a base file"}', encoding="utf-8")
    argv = _argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base_json))
    argv[argv.index("expert")] = "policy"
    return argv


def test_an_elrobot_policy_run_is_refused_by_the_parser_before_anything_is_read(tmp_path, capsys):
    if not SCENE.is_dir():
        pytest.skip("the scene of the source run is not on this machine")
    with pytest.raises(SystemExit):
        run_to_environment(GEN, _policy_argv(tmp_path), name="gen_refusal")
    assert "runs the expert stroke or the dice: --mode expert or --mode dice" in capsys.readouterr().err


def test_the_expert_refusal_mutant_is_caught(tmp_path, capsys):
    if not SCENE.is_dir():
        pytest.skip("the scene of the source run is not on this machine")
    src = GEN.read_text(encoding="utf-8")
    old = ('        if args.mode not in ("expert", "dice") and not (args.mode == "policy" and args.action_mode == "joint"):\n'
           '            ap.error("--robot elrobot runs the expert stroke or the dice: --mode expert or --mode dice, or the joint policy: "\n'
           '                     "--mode policy --action-mode joint")\n')
    assert src.count(old) == 1
    mutant_dir = tmp_path / "mutant"
    mutant_dir.mkdir()
    mutant = mutant_dir / "tofu_policy_episodes.py"
    mutant.write_text(src.replace(old, ""), encoding="utf-8")
    with pytest.raises(SystemExit):  # the mutant is refused later, for the base file, not for the mode
        run_to_environment(mutant, _policy_argv(tmp_path), name="gen_refusal_mut")
    assert "runs the expert stroke" not in capsys.readouterr().err  # caught: the mode refusal is gone
