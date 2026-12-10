# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the arm's link poses (scripts/elrobot/twoarm/arm_poses.py, coder 2, 2026-11-14; review C11): the base is a translation
of the forward kinematics; the gripper joint moves the jaws and not the base link; a malformed arm vector is refused; and the base
positions agree with knife_frame_nograv.json. The URDF tests are skipped when the research-1 files are not on this machine."""

import importlib.util, os
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import arm_poses as ap  # noqa: E402
import elrobot_kin as K  # noqa: E402

URDF = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_src/elrobot_follower.urdf'))
KNIFE_JSON = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json'))
needs_urdf = pytest.mark.skipif(not URDF.exists(), reason="the research-1 URDF is not on this machine")
RIGHT_BASE = [0.1, 0.0, 0.0]


@pytest.fixture(scope="module")
def robot():
    return K.Robot()


@needs_urdf
def test_the_base_is_a_translation_of_the_forward_kinematics(robot):
    q7 = np.array([0.1, -0.2, 0.3, 0.0, 0.5, -0.4, 0.2])
    poses = ap.arm_link_poses(robot, q7, 0.0, RIGHT_BASE)
    q = {n: float(q7[i]) for i, n in enumerate(K.ARM)}
    q[ap.GEAR_JOINT] = 0.0
    T, _ = robot.fk(q)
    assert set(poses) == set(T)
    for name in T:
        assert np.allclose(poses[name][:3, :3], T[name][:3, :3], atol=1e-12)
        assert np.allclose(poses[name][:3, 3], T[name][:3, 3] + np.array(RIGHT_BASE), atol=1e-12)


@needs_urdf
def test_the_gripper_joint_moves_the_jaws_and_not_the_base_link(robot):
    q7 = np.zeros(7)
    closed = ap.arm_link_poses(robot, q7, 2.2028, RIGHT_BASE)
    open_ = ap.arm_link_poses(robot, q7, 0.0, RIGHT_BASE)
    assert np.array_equal(closed["Gripper_Base_v1_1"], open_["Gripper_Base_v1_1"])
    for jaw in ("Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1"):
        assert np.linalg.norm(closed[jaw][:3, 3] - open_[jaw][:3, 3]) > 0.020  # measured 25.3 mm between 0 and GEAR_CLOSED


@needs_urdf
def test_a_gripper_command_beyond_its_limit_gives_the_pose_at_the_limit(robot):
    lo, hi = (float(v) for v in robot.limits([ap.GEAR_JOINT])[0])
    q7 = np.array([0.1, -0.2, 0.3, 0.0, 0.5, -0.4, 0.2])
    at_hi = ap.arm_link_poses(robot, q7, hi, RIGHT_BASE)
    beyond = ap.arm_link_poses(robot, q7, hi + 1.0, RIGHT_BASE)  # a command past the closed limit moves nothing more
    at_lo = ap.arm_link_poses(robot, q7, lo, RIGHT_BASE)
    below = ap.arm_link_poses(robot, q7, lo - 1.0, RIGHT_BASE)
    inside = ap.arm_link_poses(robot, q7, 0.5 * (lo + hi), RIGHT_BASE)
    for name in at_hi:
        assert np.allclose(at_hi[name], beyond[name], atol=1e-12, rtol=0.0), name
        assert np.allclose(at_lo[name], below[name], atol=1e-12, rtol=0.0), name
    assert not np.allclose(inside["Gripper_Jaw_01_v1_1"], at_hi["Gripper_Jaw_01_v1_1"], atol=1e-6)  # inside the range the jaws move


def test_a_malformed_arm_vector_is_refused():
    with pytest.raises(ValueError):
        ap.arm_link_poses(object(), np.zeros(6), 0.0, RIGHT_BASE)


@pytest.mark.skipif(not KNIFE_JSON.exists(), reason="the knife frame file is not on this machine")
def test_the_base_positions_agree_with_the_knife_frame_file():
    J = json.loads(KNIFE_JSON.read_text(encoding="utf-8"))
    assert np.allclose(J["right_base_world_m"], RIGHT_BASE)
    assert np.allclose(J["left_base_world_m"], [-0.1, 0.0, 0.0])
