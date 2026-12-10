# SPDX-License-Identifier: Apache-2.0
"""The knife's mount drift per tick (scripts/elrobot/twoarm/t2_run_facts.knife_drift_per_tick, the code lead's Q2): the per-step values of T1's
tofu_record.knife_mount_drift_record, reduced by tick. The oracle is T1's own function on the same input: the per-tick maximum equals its max_mm and
max_deg (to its 4 decimals), the tick and the number of known steps agree, and a tick with no known step is NaN.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_run_facts as F  # noqa: E402
import tofu_record as TR  # noqa: E402  (T1's pure function: the oracle)


def _poses(seed, n_steps=48, n_ticks=4):
    rng = np.random.default_rng(seed)
    mount = np.eye(4)
    mount[:3, :3] = Rot.from_euler("xyz", [0.1, -0.2, 0.3]).as_matrix()
    mount[:3, 3] = [0.0, 0.0, 0.05]
    knife, gripper = [], []
    for s in range(n_steps):
        G = np.eye(4)
        G[:3, :3] = Rot.from_euler("xyz", rng.normal(scale=0.3, size=3)).as_matrix()
        G[:3, 3] = rng.normal(scale=0.1, size=3)
        K = G @ mount
        K[:3, 3] += rng.normal(scale=0.002, size=3)  # the knife moves off the mount by a few mm
        K[:3, :3] = K[:3, :3] @ Rot.from_euler("xyz", rng.normal(scale=0.01, size=3)).as_matrix()
        knife.append(K)
        gripper.append(G)
    ticks = [s // 12 for s in range(n_steps)]
    phases = ["P2b"] * 12 + ["R3b"] * 24 + ["L5"] * 12
    return mount, knife, gripper, ticks, phases[:n_steps]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_per_tick_maximum_equals_the_t1_function_on_the_same_input(seed):
    mount, knife, gripper, ticks, phases = _poses(seed)
    t1 = TR.knife_mount_drift_record(knife, gripper, mount, ticks, phases)
    mm_t, deg_t = F.knife_drift_per_tick(knife, gripper, mount, ticks, n_ticks=4)
    assert round(float(np.nanmax(mm_t)), 4) == pytest.approx(t1["max_mm"], abs=1e-4)
    assert round(float(np.nanmax(deg_t)), 4) == pytest.approx(t1["max_deg"], abs=1e-4)
    assert int(np.nanargmax(mm_t)) == t1["tick"]  # the tick of the largest translation
    assert np.isfinite(mm_t).all() and np.isfinite(deg_t).all()


def test_a_tick_with_no_known_step_is_nan_and_the_others_are_the_steps_maxima():
    mount, knife, gripper, ticks, phases = _poses(3)
    for s in range(12, 24):  # tick 1 unknown
        knife[s] = None
    mm_t, deg_t = F.knife_drift_per_tick(knife, gripper, mount, ticks, n_ticks=4)
    assert np.isnan(mm_t[1]) and np.isnan(deg_t[1])
    t1 = TR.knife_mount_drift_record(knife, gripper, mount, ticks, phases)
    assert t1["steps"] == 36  # the known steps only
    assert round(float(np.nanmax(mm_t)), 4) == pytest.approx(t1["max_mm"], abs=1e-4)


def test_pose_matrix_is_the_quaternion_in_x_y_z_w_order():
    R = Rot.from_euler("xyz", [0.2, 0.0, -0.4])
    q = R.as_quat()  # scipy's x, y, z, w
    M = F.pose_matrix([1.0, 2.0, 3.0], q)
    assert np.allclose(M[:3, :3], R.as_matrix(), atol=1e-12) and np.allclose(M[:3, 3], [1.0, 2.0, 3.0])
