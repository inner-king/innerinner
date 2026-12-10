# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the copied research-1 kinematics (scripts/elrobot/twoarm/elrobot_kin.py, coder 2, 2026-11-14; review C11): the copy is
the recorded file, its forward kinematics covers every link name of the clearance archive, and its rotations are orthonormal. The URDF
is read from the research-1 path; the URDF test is skipped when that file is not on this machine."""

import hashlib, os
import importlib.util
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
_spec = importlib.util.spec_from_file_location("elrobot_kin", TWOARM / "elrobot_kin.py")
K = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(K)

ARCHIVE = TWOARM / "clearance_points.npz"
URDF = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_src/elrobot_follower.urdf'))
COPY_SHA = "5026519f578336126cbdadf6a13ffa924c559ff2354aa0b4fbbdf3792be14f12"  # scrub-induced pin update (was ff7ff64c...: the file with the authors' paths)
needs_urdf = pytest.mark.skipif(not URDF.exists(), reason="the research-1 URDF is not on this machine")


def _pose(value):
    q = {n: value for n in K.ARM}
    q["rev_motor_08"] = 0.0
    return q


def test_the_copy_is_the_recorded_research_1_file():
    assert hashlib.sha256((TWOARM / "elrobot_kin.py").read_bytes()).hexdigest() == COPY_SHA


@needs_urdf
def test_forward_kinematics_covers_every_archive_link_name():
    T, _ = K.Robot().fk(_pose(0.0))
    names = [str(n) for n in np.load(ARCHIVE, allow_pickle=False)["dense_names"]]
    assert [n for n in names if n not in T] == []


@needs_urdf
@pytest.mark.parametrize("value", [0.0, 0.3, -0.7])
def test_the_link_rotations_are_orthonormal(value):
    T, _ = K.Robot().fk(_pose(value))
    for name in ("Gripper_Base_v1_1", "Joint_03_v1_1", "Gripper_Jaw_01_v1_1"):
        R = T[name][:3, :3]
        assert np.max(np.abs(R.T @ R - np.eye(3))) < 1e-9 and abs(np.linalg.det(R) - 1.0) < 1e-9
