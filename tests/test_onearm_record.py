# SPDX-License-Identifier: Apache-2.0
"""The one-arm ElRobot episode's record, from the generator's own capture and array writer, read back by npz_to_lerobot's own reads.

The fakes are the robot (joints and the tool frame's pose), two cameras and the simulator's clock; the capture, the arm's frame conversions
and write_episode_npz are the generator's. The checks are the converter's layout: state = joints (7), fingers (2), hand position (3) and
quaternion xyzw (4) in the base frame; cmd = target position (3) and the first two rotation columns (6) in the base frame; the images are 224.
Each layout property has a mutant (the quaternion's order, the cmd's columns, the frame the hand is recorded in) that must be caught.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

from onearm_generator_harness import load_generator

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "cutting" / "policy")]
import elrobot_onearm as E  # noqa: E402
import npz_to_lerobot as NL  # noqa: E402
import tofu_og_cut as T  # noqa: E402

GEN = load_generator(REPO / "scripts" / "cutting" / "tofu_policy_episodes.py", "gen_record_test")
BASE_POS, BASE_YAW = [0.20, -0.05, 0.0], 0.35
Q_SEQ = [np.array([0.3, -0.4, 0.2, 0.5, -0.2, 0.1, 0.0]) + 0.03 * k * np.ones(7) for k in range(3)]


class _Link:
    def __init__(self, p, q):
        self._p, self._q = p, q

    def get_position_orientation(self):
        return self._p, self._q


class _Joint:
    def __init__(self, dof):
        self.dof_indices = [dof]


class _Robot:
    """The robot's joints and its tool frame (eef_links), as the arm object reads them."""

    default_arm = "default"

    def __init__(self):
        self.joints = {n: _Joint(i) for i, n in enumerate(E.ARM + [E.JAW_1, E.JAW_2])}
        self.q9 = np.zeros(9)
        self.tool = None  # set per tick
        self.gripper = None

    def set_pose(self, q7, base_T, fingers):
        kin = E._kin()
        T_fk, _ = kin.fk(E.arm_ik._joints(np.asarray(q7, float)))
        G_world = base_T @ T_fk[E.GRIPPER_LINK]
        tool_world = G_world @ E.T_G_TOOL
        self.q9 = np.concatenate([np.asarray(q7, float), np.asarray(fingers, float)])
        self.tool = _Link(tool_world[:3, 3].copy(), Rot.from_matrix(tool_world[:3, :3]).as_quat())
        self.gripper = _Link(G_world[:3, 3].copy(), Rot.from_matrix(G_world[:3, :3]).as_quat())

    @property
    def eef_links(self):
        return {"default": self.tool}

    def get_joint_positions(self):
        return self.q9.copy()


class _Cam:
    def __init__(self, n):
        self.n = n
        self.pose = None
        self.focal_length = None

    def set_position_orientation(self, position, orientation):
        self.pose = (np.asarray(position.numpy() if hasattr(position, "numpy") else position),
                     np.asarray(orientation.numpy() if hasattr(orientation, "numpy") else orientation))

    def get_obs(self):
        img = np.full((224, 224, 4), 40 + 7 * len(self.n), dtype=np.uint8)
        return ({"rgb": img}, {})


class _Og:
    class sim:  # noqa: N801 - the simulator's clock and render, as the run reads them
        @staticmethod
        def get_physics_dt():
            return 1.0 / 120.0

        @staticmethod
        def render():
            return None


def _episode(tmp_path, base_T, n_ticks=3):
    tmp_path.mkdir(parents=True, exist_ok=True)
    robot = _Robot()
    arm = E.ElRobotArm(robot, base_T)
    cams = {"front": _Cam("front"), "wrist": _Cam("wrist")}
    mount, _, _ = E.right_wrist_mount()
    run = GEN.EpisodeRun(_Og, None, arm, None, None, cams, tmp_path, 10.0, set(), wrist_offset=E.wrist_offset(mount))
    run.rec = []
    run.cmd_steps = []
    targets = []
    for k in range(n_ticks):
        robot.set_pose(Q_SEQ[k], base_T, fingers=[-0.004 - 0.001 * k, 0.004 + 0.001 * k])
        target = np.eye(4)
        target[:3, :3] = Rot.from_rotvec([0.05 * k, -0.02, 0.1]).as_matrix() @ arm.eef()[:3, :3]
        target[:3, 3] = arm.eef()[:3, 3] + np.array([0.01 * k, -0.004, 0.006])
        run.cmd = target
        run.capture()
        targets.append(target)
    rows = [{"t": 0.01 * i, "phase": "stroke", "fx": 0.1 * i, "fy": 0.0, "fz": -0.2, "clear_mm": 1.0, "pos_err_mm": 0.0,
             "edge_z": 0.01, "top_z": 0.0, "edge_x": 0.0, "edge_y": 0.0} for i in range(6)]
    cmd_steps = [np.asarray(targets[0], np.float32)] * 6
    path = tmp_path / "ep_00000.npz"
    GEN.write_episode_npz(path, run.rec, rows, cmd_steps, np.zeros(7, np.float32), None, None, False)
    return path, targets, arm


@pytest.fixture
def episode(tmp_path):
    base_T = E.base_pose(BASE_POS, BASE_YAW)
    path, targets, arm = _episode(tmp_path, base_T)
    z = np.load(path)
    data = {k: z[k] for k in z.files}
    return data, targets, base_T


def _base_frame(T_world, base_T):
    return np.linalg.inv(base_T) @ T_world


def test_the_episode_arrays_are_the_converters_shapes_and_keys(episode):
    data, _, _ = episode
    assert data["images_front"].shape == (3, 224, 224, 3) and data["images_wrist"].shape == (3, 224, 224, 3)
    assert data["state"].shape == (3, 16) and data["cmd"].shape == (3, 9) and data["block"].shape == (7,)
    assert data["cmd_steps"].shape == (1, 4, 4) or data["cmd_steps"].shape[1:] == (4, 4)
    for key in ("images_front", "images_wrist", "state", "cmd", "block"):
        assert key in data


def test_the_state_is_the_joints_the_fingers_the_hand_position_and_the_quaternion_in_the_base_frame(episode):
    data, _, base_T = episode
    st = data["state"].astype(float)
    assert np.allclose(st[:, :7], np.array(Q_SEQ), atol=1e-6)  # the arm's seven joints
    assert np.allclose(st[:, 7:9], np.array([[-0.004 - 0.001 * k, 0.004 + 0.001 * k] for k in range(3)]), atol=1e-6)  # the fingers, m
    hand = NL.STATE_COLS
    assert NL.STATE[0:2] == ["finger0", "finger1"]
    ref = []
    for k in range(3):
        kin = E._kin()
        T_fk, _ = kin.fk(E.arm_ik._joints(Q_SEQ[k]))
        tool_base = T_fk[E.GRIPPER_LINK] @ E.T_G_TOOL  # the tool frame in the base frame (the robot's own frame)
        ref.append(tool_base)
    ref = np.array(ref)
    assert np.allclose(st[:, 9:12], ref[:, :3, 3], atol=1e-6)  # hand position: the tool frame, in the base frame
    quat_from_state = NL.quat_xyzw_to_matrix(st[:, 12:16])
    assert np.allclose(quat_from_state, ref[:, :3, :3], atol=1e-6)  # the quaternion is xyzw and the hand's rotation
    assert np.allclose(st[:, hand], st[:, 7:16])


def test_the_cmd_is_the_target_position_and_the_first_two_rotation_columns_in_the_base_frame(episode):
    data, targets, base_T = episode
    cmd = data["cmd"].astype(float)
    for k, target in enumerate(targets):
        Tb = _base_frame(target, base_T)
        assert np.allclose(cmd[k, :3], Tb[:3, 3], atol=1e-6)
        assert np.allclose(cmd[k, 3:6], Tb[:3, 0], atol=1e-6)
        assert np.allclose(cmd[k, 6:9], Tb[:3, 1], atol=1e-6)


def test_the_converter_reads_the_hand_columns_it_takes_as_the_state(episode):
    data, _, _ = episode
    st = data["state"]
    assert st[:, NL.STATE_COLS].shape == (3, 9)
    assert len(NL.STATE) == 9 and len(NL.ACTION) == 9


def test_a_quaternion_in_wxyz_order_is_caught(tmp_path, monkeypatch):
    base_T = E.base_pose(BASE_POS, BASE_YAW)
    real = GEN.matrix_to_quat_xyzw
    monkeypatch.setattr(GEN, "matrix_to_quat_xyzw", lambda m: np.roll(real(m), 1))  # the mutant: w first
    path, _, _ = _episode(tmp_path / "wxyz", base_T)
    st = np.load(path)["state"].astype(float)
    assert not np.allclose(NL.quat_xyzw_to_matrix(st[:, 12:16]), _tool_rot(base_T), atol=1e-6)  # the converter's xyzw reads it wrong


def _tool_rot(base_T):
    out = []
    for k in range(3):
        T_fk, _ = E._kin().fk(E.arm_ik._joints(Q_SEQ[k]))
        out.append((T_fk[E.GRIPPER_LINK] @ E.T_G_TOOL)[:3, :3])
    return np.array(out)


def test_a_cmd_with_the_wrong_rotation_columns_is_caught(tmp_path, monkeypatch):
    base_T = E.base_pose(BASE_POS, BASE_YAW)
    monkeypatch.setattr(GEN, "rot6", lambda R: np.concatenate([R[:3, 0], R[:3, 2]]))  # the mutant: the third column, not the second
    path, targets, _ = _episode(tmp_path / "rot6", base_T)
    cmd = np.load(path)["cmd"].astype(float)
    Tb = _base_frame(targets[0], base_T)
    assert not np.allclose(cmd[0, 6:9], Tb[:3, 1], atol=1e-6)


def test_a_hand_recorded_at_the_gripper_base_instead_of_the_tool_frame_is_caught(tmp_path, monkeypatch):
    base_T = E.base_pose(BASE_POS, BASE_YAW)

    def gripper_eef(self):
        return E._pose(*self._robot_sim.gripper.get_position_orientation())  # the mutant: Gripper_Base as the hand

    monkeypatch.setattr(E.ElRobotArm, "eef", gripper_eef)
    path, _, _ = _episode(tmp_path / "gb", base_T)
    st = np.load(path)["state"].astype(float)
    kin = E._kin()
    T_fk, _ = kin.fk(E.arm_ik._joints(Q_SEQ[0]))
    tool0 = (T_fk[E.GRIPPER_LINK] @ E.T_G_TOOL)[:3, 3]
    assert not np.allclose(st[0, 9:12], tool0, atol=1e-6)  # off the tool frame by T_G_TOOL's offset
