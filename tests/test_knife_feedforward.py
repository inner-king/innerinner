# SPDX-License-Identifier: Apache-2.0
"""CPU tests for knife_gravity_term (scripts/elrobot/twoarm/knife_feedforward.py, coder 2, 2026-11-13): numpy only.

The sign and size are checked on one horizontal joint, where the answer is -m g L by hand. The formula is also checked
against the runner's own copy, knife_ff in episode_1b.py (lines 268-278 at bc3f4d2). The runner cannot be imported here,
because its module level reads sys.argv, so the copy below repeats its lines on numpy arrays.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

_spec = importlib.util.spec_from_file_location(
    "knife_feedforward", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "knife_feedforward.py")
kf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kf)

# the runner's constants (episode_1b.py:84-86 at bc3f4d2)
RUNNER_M_KNIFE = 0.18
RUNNER_G_VEC = np.array([0.0, 0.0, -9.80665])
RUNNER_C_G = np.array([-0.00066, 0.07391, -0.06448])
G = 9.80665


class FakeView:
    """What knife_gravity_term reads from an ArticulationView: body_names and get_jacobians()[0][body] as (6, n_dof)."""

    def __init__(self, body_names, jacobians):
        self.body_names = list(body_names)
        self._jac = np.asarray(jacobians, float)  # (n_bodies, 6, n_dof)

    def get_jacobians(self):
        return [self._jac]


def _runner_knife_ff(J_base, arm_cols, q_G):
    """The runner's knife_ff (episode_1b.py:268-278), line for line on numpy arrays.

    J_base is the Gripper_Base Jacobian (6, n_dof) and q_G its orientation (xyzw).
    """
    Jv, Jw = J_base[:3, :], J_base[3:, :]
    R_G = Rot.from_quat(q_G).as_matrix()
    cw = R_G @ RUNNER_C_G
    Sk = np.array([[0, -cw[2], cw[1]], [cw[2], 0, -cw[0]], [-cw[1], cw[0], 0]])
    Jc = Jv[:, arm_cols] - Sk @ Jw[:, arm_cols]
    return [float(v) for v in -(Jc.T @ (RUNNER_M_KNIFE * RUNNER_G_VEC))]


def test_module_constants_are_the_runners():
    assert kf.KNIFE_MASS_KG == RUNNER_M_KNIFE
    assert np.array_equal(kf.GRAVITY_WORLD, RUNNER_G_VEC)
    assert np.array_equal(kf.KNIFE_COM_GRIPPER_BASE, RUNNER_C_G)


@pytest.mark.parametrize("lever", [0.25, -0.10])
def test_horizontal_joint_gets_minus_m_g_times_the_lever_arm(lever):
    # one revolute joint about +y through the Gripper_Base origin; the knife's centre of mass is ``lever`` along the base's +x
    m = 0.18
    J = np.zeros((2, 6, 1))
    J[1, 4, 0] = 1.0  # the base row: angular velocity about y, no linear velocity at the joint
    view = FakeView(["base", "Gripper_Base_v1_1"], J)
    tau = kf.knife_gravity_term(view, [0], gripper_base_quat_xyzw=[0.0, 0.0, 0.0, 1.0], mass=m, com_g=[lever, 0.0, 0.0])
    # the weight loads the joint with (r x F) . axis = ((L,0,0) x (0,0,-m g)) . (0,1,0) = +m g L; the feedforward cancels it
    load = float(np.dot(np.cross([lever, 0.0, 0.0], [0.0, 0.0, -m * G]), [0.0, 1.0, 0.0]))
    assert tau == pytest.approx([-load], rel=1e-12)
    assert tau[0] == pytest.approx(-m * G * lever, rel=1e-12)


def test_matches_the_runners_knife_ff_on_random_jacobians():
    rng = np.random.default_rng(7)
    arm = [0, 2, 3, 5, 6, 7, 8]  # seven arm columns out of nine DOFs, not in order
    for _ in range(25):
        J_base = rng.normal(size=(6, 9))
        q_G = Rot.random(random_state=int(rng.integers(1 << 31))).as_quat()
        # the Gripper_Base row sits between two other bodies, so the lookup by name is exercised too
        J_stack = np.stack([rng.normal(size=(6, 9)), J_base, rng.normal(size=(6, 9))])
        view = FakeView(["base_link", "Gripper_Base_v1_1", "Gripper_Jaw_01_v1_1"], J_stack)
        got = kf.knife_gravity_term(view, arm, gripper_base_quat_xyzw=q_G)
        want = _runner_knife_ff(J_base, arm, q_G)
        assert np.allclose(got, want, rtol=1e-12, atol=1e-12)
