# SPDX-License-Identifier: Apache-2.0
"""The robot the finish takes for the gripper's forward kinematics is elrobot_kin.Robot, and a robot of any other kind stops the finish
(scripts/elrobot/twoarm: t2_run_readings.check_kinematic_robot, t2_finish.compute_readings, episode_t2.py).

A simulator-shaped robot (the articulation of the scene) has no limits or fk the kinematics can use. The knife's drift then could not be
measured, and read_guarded would absorb that as an INCONCLUSIVE item, which is a wiring error passing as a measurement. So the finish refuses the
robot before any reading is taken, and the draft passes the kinematic robot (kin_robot) with its own mount.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import elrobot_kin as EK  # noqa: E402
import t2_finish as FT  # noqa: E402
import t2_run_readings as R  # noqa: E402
from test_elrobot_t2_finish import EXPECTED_STEPS, KIN, N_TICKS, inputs, run_loop  # noqa: E402

COPY = TWOARM / "episode_t2.py"


def test_the_kinematic_robot_passes_the_check():
    R.check_kinematic_robot(EK.Robot())  # no raise


@pytest.mark.parametrize("robot", [SimpleNamespace(links={}), object(), None])
def test_a_simulator_shaped_robot_or_none_stops_the_compute_before_any_reading(robot):
    with pytest.raises(R.ReadingError):
        FT.compute_readings(inputs(run_loop(), robot=robot))


@pytest.mark.parametrize("robot", [SimpleNamespace(links={}), None])
def test_the_finish_stops_and_writes_no_record_for_such_a_robot(tmp_path, robot):
    with pytest.raises(R.ReadingError):
        FT.finish(inputs(run_loop(), robot=robot), tmp_path)
    assert list(tmp_path.iterdir()) == []  # nothing written: a wiring error is not a record


def test_the_error_is_a_guard_error_so_read_guarded_never_absorbs_it():
    assert issubclass(R.ReadingError, R.GuardError)
    errors = {}
    with pytest.raises(R.ReadingError):
        R.read_guarded(errors, "knife_drift", lambda: R.check_kinematic_robot(SimpleNamespace(links={})))
    assert errors == {}  # not named as a measurement that did not happen


def test_with_the_kinematic_robot_the_knife_drift_is_measured_through_its_forward_kinematics():
    steps = [SimpleNamespace(q16=np.zeros(16)) for _ in range(EXPECTED_STEPS)]
    inp = inputs(SimpleNamespace(steps=steps, records=[]), robot=KIN, mount=np.eye(4))
    mm, deg = FT._knife_drift(inp, EXPECTED_STEPS)  # the real forward kinematics: no monkeypatch of the gripper
    assert mm.shape == (N_TICKS,) and np.isfinite(mm).all() and np.isfinite(deg).all()


def test_the_draft_hands_the_finish_the_kinematic_robot_with_its_own_mount():
    text = COPY.read_text(encoding="utf-8")
    assert "robot=kin_robot, mount=T_G_KNIFE" in text
    assert "robot=right, mount=T_G_KNIFE" not in text  # the simulator's right arm is not the kinematic robot
