# SPDX-License-Identifier: Apache-2.0
"""The rig and the kitchen frames in the knife's drift, with the real numbers (the pinned cart, mount and kinematic robot).

Why: the knife's record is in the kitchen (the simulator's world); the kinematic wrist (gripper_mats_fk) is in the rig, which the cart places in
the kitchen by a shift of t (RigKitchen, no turn). Comparing them without that shift gives |t| = 347.48 mm as the knife's drift, the slot 2 run's
knife_mount_drift. The conversion lives in one place (t2_run_readings.rig_pose_to_kitchen), and these checks hold it there: a zero-drift
episode reads 0, and the mutant without the shift reads |t| and fails the same check.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"))

import t2_finish as FT  # noqa: E402
import t2_run_readings as TR  # noqa: E402
import t2_runtime as RT  # noqa: E402
import test_elrobot_t2_reachability as RE  # noqa: E402  (the pinned cart, mount and kinematic robot; skipped when absent)

N = 48  # four ticks of 12 physics steps (the drift is per tick)


def _steps(n):
    """Joint vectors (16) that differ step to step: the wrist moves, so a frame error cannot cancel out."""
    k = np.arange(n)[:, None]
    j = np.arange(16)[None, :]
    return list(RE.Q16[None, :] + 0.03 * np.sin(0.37 * k + 0.9 * j))


def _records(knife_kitchen):
    """The coupler's records (t, physics_step, pos, quat with quat XYZW) of the knife's kitchen poses."""
    return [{"t": (i + 1) / 120.0, "physics_step": i + 1, "pos": M[:3, 3].tolist(), "quat": Rot.from_matrix(M[:3, :3]).as_quat().tolist()}
            for i, M in enumerate(knife_kitchen)]


def _drift_inputs(qs, knife_kitchen, rig, mount):
    """The finish's inputs for the drift only: the steps' joints, the knife's records (kitchen), the robot, the rig and the mount."""
    return SimpleNamespace(loop=SimpleNamespace(steps=[SimpleNamespace(q16=q) for q in qs]), coupler_records=_records(knife_kitchen),
                           robot=RE._kinematic_robot(), rig_kitchen=rig, mount=mount)


def _max_drift_mm(inp, n):
    mm, _deg = FT._knife_drift(inp, n)
    return float(np.nanmax(mm))


def test_rig_pose_to_kitchen_moves_the_origin_by_the_rig_and_keeps_the_orientation():
    rig = RT.RigKitchen(np.array([0.1, -0.2, 0.07104]))
    M = np.eye(4)
    M[:3, :3] = Rot.from_euler("xyz", [10.0, 20.0, 30.0], degrees=True).as_matrix()
    M[:3, 3] = [0.3, 0.4, 0.5]
    out = TR.rig_pose_to_kitchen(M, rig)
    np.testing.assert_allclose(out[:3, 3], [0.4, 0.2, 0.57104])  # kitchen = rig + t: the rig has no turn
    np.testing.assert_allclose(out[:3, :3], M[:3, :3])
    np.testing.assert_allclose(M[:3, 3], [0.3, 0.4, 0.5])  # the input is not changed


def test_the_knife_in_the_kitchen_and_the_wrist_in_the_rig_read_zero_drift_with_the_real_rig_and_mount():
    rig, mount = RE._rig(), RE._draft_mount()
    qs = _steps(N)
    fk = TR.gripper_mats_fk(qs, RE._kinematic_robot())  # the wrist, in the rig
    knife = [TR.rig_pose_to_kitchen(M @ mount, rig) for M in fk]  # the knife's record, in the kitchen
    assert _max_drift_mm(_drift_inputs(qs, knife, rig, mount), N) < 1e-6


def test_without_the_rig_shift_the_drift_is_the_rig_offset_347_48_mm_and_the_zero_drift_check_is_red(monkeypatch):
    rig, mount = RE._rig(), RE._draft_mount()
    qs = _steps(N)
    fk = TR.gripper_mats_fk(qs, RE._kinematic_robot())
    knife = [TR.rig_pose_to_kitchen(M @ mount, rig) for M in fk]  # the knife is right; only the wrist side is mutated below
    monkeypatch.setattr(TR, "rig_pose_to_kitchen", lambda M, rig: np.array(M, dtype=float, copy=True))  # the mutant: no rig -> kitchen
    mm = _max_drift_mm(_drift_inputs(qs, knife, rig, mount), N)
    # without the shift the wrist's origin lacks the rig's t, and rotated by the wrist it is R^T t at every step: the drift is |t| whatever the joints
    assert mm == pytest.approx(1000.0 * float(np.linalg.norm(rig.t)), abs=1e-6)
    assert mm == pytest.approx(347.48, abs=0.01)
    with pytest.raises(AssertionError):  # the zero-drift check above, applied to the mutant, is red
        assert mm < 1e-6


def test_the_finish_refuses_the_kinematic_wrist_without_the_rig_placement():
    loop = SimpleNamespace(steps=[SimpleNamespace(q16=q) for q in _steps(12)])
    with pytest.raises(ValueError, match="rig placement"):
        FT._gripper_mats(loop, RE._kinematic_robot(), 12, None)


def test_the_good_pair_knife_has_zero_drift_in_both_speeds():
    episodes, _refs = RE.good_pair()
    for speed, (ep, _arr) in episodes.items():
        assert ep["knife_mount_drift"]["max_mm"] < 1e-3, speed
