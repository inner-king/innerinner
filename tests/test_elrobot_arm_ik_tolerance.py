# SPDX-License-Identifier: Apache-2.0
"""CPU tests for arm_ik.solve's convergence tolerances (scripts/elrobot/twoarm/arm_ik.py, coder 2, 2026-11-14; the code lead's review of crash
check 2). The tolerances are keyword-only arguments that default to the module's constants, and the default call returns the same bits as before
they were arguments: the golden values below are the solver's output before the change, as float.hex(). A tighter tolerance runs more iterations
and ends closer to its goal on the same inputs. The right arm's golden needs the knife mount file and is skipped when it is not on this machine."""

import inspect, os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import arm_ik as ik  # noqa: E402
import elrobot_kin as K  # noqa: E402
import knife_mount  # noqa: E402

URDF = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_src/elrobot_follower.urdf'))
KNIFE_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json'))
needs_urdf = pytest.mark.skipif(not URDF.exists(), reason="the research-1 URDF is not on this machine")
needs_knife = pytest.mark.skipif(not (URDF.exists() and KNIFE_FILE.exists()), reason="the knife mount file is not on this machine")

GOLDEN_LEFT = {
    "q": ["0x1.0b6d1a79bfacap-2", "-0x1.c2c1eb7e6c794p-2", "0x1.8906ce6270feep-3", "0x1.f94144a7754f4p-2",
          "-0x1.e7193b3a14136p-3", "0x1.1030bfe997eeep-2", "0x1.3239708504a37p-3"],
    "residual_mm": "0x1.538f3650e0524p-4", "residual_rad": "0x1.4b300eb3e0bd5p-16", "iterations": 5,
}
GOLDEN_RIGHT = {
    "q": ["0x1.31c9764e4268ep-4", "-0x1.013cb2f3d3b49p-1", "0x1.ccd633462add3p-3", "0x1.48c3b482260fep-1",
          "0x1.530632c020b79p-2", "-0x1.0a8312d1468c6p-2", "-0x1.f40e4da700b60p-6"],
    "residual_mm": "0x1.50b9e99958f07p-4", "residual_rad": "0x1.8c7263c9221f1p-16", "iterations": 6,
}


def _left_inputs(robot):
    """The golden left solve's inputs: a fixed joint set, its hand point shifted by (4, -3, 6) mm and rotated by a small rotation, and a
    perturbed start. Rebuilt with the same arithmetic the golden capture used."""
    q0 = np.array([0.3, -0.4, 0.2, 0.5, -0.1, 0.2, 0.0])
    p0, R0 = ik.hand_pose(robot, q0, "left")
    goal = np.asarray(p0, dtype=float) + ik.BASE_WORLD_M["left"] + np.array([0.004, -0.003, 0.006])
    R = np.asarray(R0, dtype=float) @ Rot.from_rotvec([0.01, -0.005, 0.002]).as_matrix()
    q_ref = q0 + np.array([0.02, -0.01, 0.0, 0.03, 0.0, -0.02, 0.01])
    return q_ref, goal, R


def test_the_tolerances_are_keyword_only_and_default_to_the_module_constants():
    params = inspect.signature(ik.solve).parameters
    for name, default in (("pos_tol_m", ik.POS_TOL_M), ("rot_tol_rad", ik.ROT_TOL_RAD)):
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY, name
        assert params[name].default == default, name


@needs_urdf
def test_the_default_left_solve_returns_the_bits_it_returned_before_the_tolerances_were_arguments():
    robot = K.Robot()
    q_ref, goal, R = _left_inputs(robot)
    q, r_mm, r_rad, it = ik.solve(robot, q_ref, goal, R, "left")
    assert [float(v).hex() for v in q] == GOLDEN_LEFT["q"]
    assert (float(r_mm).hex(), float(r_rad).hex(), int(it)) == (GOLDEN_LEFT["residual_mm"], GOLDEN_LEFT["residual_rad"],
                                                                 GOLDEN_LEFT["iterations"])


@needs_knife
def test_the_default_right_solve_returns_the_bits_it_returned_before_the_tolerances_were_arguments():
    robot = K.Robot()
    T = knife_mount.load_knife_mount(str(KNIFE_FILE))["T"]
    q0 = np.array([0.1, -0.5, 0.3, 0.6, 0.2, -0.3, 0.1])
    p0, R0 = ik.hand_pose(robot, q0, "right", T)
    goal = np.asarray(p0, dtype=float) + ik.BASE_WORLD_M["right"] + np.array([0.003, -0.002, 0.004])
    R = np.asarray(R0, dtype=float) @ Rot.from_rotvec([0.005, 0.01, -0.004]).as_matrix()
    q_ref = q0 + np.array([0.01, 0.02, -0.01, 0.0, 0.03, 0.0, -0.02])
    q, r_mm, r_rad, it = ik.solve(robot, q_ref, goal, R, "right", tool_T=T)
    assert [float(v).hex() for v in q] == GOLDEN_RIGHT["q"]
    assert (float(r_mm).hex(), float(r_rad).hex(), int(it)) == (GOLDEN_RIGHT["residual_mm"], GOLDEN_RIGHT["residual_rad"],
                                                                 GOLDEN_RIGHT["iterations"])


@needs_urdf
def test_a_tighter_tolerance_runs_more_iterations_and_ends_closer_to_the_goal():
    robot = K.Robot()
    q_ref, goal, R = _left_inputs(robot)
    _, r_default, _, it_default = ik.solve(robot, q_ref, goal, R, "left")
    _, r_fine, _, it_fine = ik.solve(robot, q_ref, goal, R, "left", pos_tol_m=1e-6, rot_tol_rad=1e-5)
    assert it_fine > it_default
    assert r_fine < 1e-3 < r_default  # 1 um against the default's 0.08 mm
