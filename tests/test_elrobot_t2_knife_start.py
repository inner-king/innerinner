# SPDX-License-Identifier: Apache-2.0
"""The two record-only G1 facts of the knife's start (scripts/elrobot/twoarm/t2_knife_start.py), on the kinematic robot (elrobot_kin) that the plan uses.

Why: knife_start_minus_plan_mm (8.58 mm) must be separable into the arm's sag under gravity and a mismatch between the simulator's arm and the
kinematic model. The facts are computed from the same kinematics the plan uses (arm_poses.arm_link_poses, arm_ik.BASE_WORLD_M, the rig's point),
so the checks here are exact: a simulator position made from the model's own pose has a residual of zero, and a shifted one has the shift.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch as th

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import arm_ik  # noqa: E402
import arm_poses  # noqa: E402
import elrobot_kin  # noqa: E402
import t2_knife_start as KS  # noqa: E402
import t2_runtime  # noqa: E402

ARM = [f"rev_motor_0{i}" for i in range(1, 8)]
Q = np.array([0.10, -0.25, 0.05, 0.30, -0.02, 0.15, -0.40])  # a pose with every joint away from zero, in radians


@pytest.fixture(scope="module")
def kin():
    return elrobot_kin.Robot()


@pytest.fixture(scope="module")
def rig():
    return t2_runtime.RigKitchen(np.array([0.5, -0.2, 0.9]))


def _model_gripper_base_kitchen(kin, rig, q):
    """The model's Gripper_Base position in the kitchen, the way the plan places it (arm_poses + the rig's point)."""
    pose = arm_poses.arm_link_poses(kin, [float(v) for v in q], 0.0, arm_ik.BASE_WORLD_M["right"])[KS.GRIPPER_BASE]
    return rig.point(np.asarray(pose, dtype=float)[:3, 3])


def test_joint_error_is_the_largest_absolute_angle_in_degrees():
    assert KS.joint_error_deg(np.zeros(7)) == 0.0
    assert KS.joint_error_deg(np.array([0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0])) == pytest.approx(np.degrees(0.5))
    assert KS.joint_error_deg(Q) == pytest.approx(np.degrees(0.40))


def test_fk_residual_is_zero_for_the_models_own_position_and_equals_a_shift(kin, rig):
    at_model = _model_gripper_base_kitchen(kin, rig, Q)
    assert KS.fk_residual_mm(Q, at_model, kin, rig) == pytest.approx(0.0, abs=1e-9)
    shifted = at_model + np.array([0.001, 0.0, 0.0])  # 1 mm along x in the kitchen
    assert KS.fk_residual_mm(Q, shifted, kin, rig) == pytest.approx(1.0, abs=1e-9)


def test_fk_residual_uses_the_rig_placement_so_a_wrong_placement_shows(kin, rig):
    """A simulator position in the rig's own frame (not moved to the kitchen) differs from the model's kitchen position by the rig's shift."""
    in_rig = _model_gripper_base_kitchen(kin, rig, Q) - rig.t  # the same point, back in the rig's frame
    assert KS.fk_residual_mm(Q, in_rig, kin, rig) == pytest.approx(np.linalg.norm(rig.t) * 1e3, rel=1e-9)


def test_the_gripper_joint_is_not_an_input_of_the_residual(kin, rig):
    """The arm's docstring: the gripper moves the jaw links only, so the Gripper_Base pose does not depend on it (gear 0 is used)."""
    a = arm_poses.arm_link_poses(kin, [float(v) for v in Q], 0.0, arm_ik.BASE_WORLD_M["right"])[KS.GRIPPER_BASE]
    b = arm_poses.arm_link_poses(kin, [float(v) for v in Q], 1.2, arm_ik.BASE_WORLD_M["right"])[KS.GRIPPER_BASE]
    assert np.allclose(a, b)


class _Joint:
    def __init__(self, value):
        self.value = value


def _robot_with_joints(values):
    """A stand-in arm whose get_joint_positions() gives the simulator's torch tensor of one value per degree of freedom."""
    return SimpleNamespace(get_joint_positions=lambda: th.tensor(values, dtype=th.float32))


def test_read_at_start_takes_the_arm_joints_by_their_degree_and_the_position():
    dof = {n: i for i, n in enumerate(ARM)}
    values = list(np.concatenate([Q, [0.0, 0.0]]))  # seven arm joints and two jaw joints
    facts = KS.read_at_start(_robot_with_joints(values), dof, ARM, th.tensor([0.4, 0.1, 0.9]))
    assert facts["error"] is None
    assert np.allclose(facts["q_right"], Q, atol=1e-6)
    assert np.allclose(facts["gripper_base"], [0.4, 0.1, 0.9], atol=1e-6)


def test_a_failed_read_is_kept_as_its_sentence_and_value_of_names_it():
    dof = {n: i for i, n in enumerate(ARM)}
    broken = SimpleNamespace(get_joint_positions=lambda: (_ for _ in ()).throw(RuntimeError("no articulation view")))
    facts = KS.read_at_start(broken, dof, ARM, th.tensor([0.0, 0.0, 0.0]))
    assert facts["q_right"] is None and "RuntimeError: no articulation view" == facts["error"]
    with pytest.raises(ValueError, match="no articulation view"):
        KS.value_of(facts, "q_right")
    assert KS.value_of({"q_right": Q, "error": None}, "q_right") is not None
