# SPDX-License-Identifier: Apache-2.0
"""The T2 physics step (scripts/elrobot/twoarm/t2_physics_step.py) on CPU, with a fake coupler and a fake physics step.

The fake coupler is what TwoToolStepCoupler exposes: a begin_cut it consumes after each step, the steps and the records it appends, one
of each per physics step, and none for a step it skips. The checks: the step's result is the coupling's, with the plate pose the record
holds; the joint targets are applied before the step; begin_cut is a bool at every step; a skipped step gives None; a step that does not
add exactly one step and one record is refused.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_physics_step as S  # noqa: E402

from simfoundry.cutting.two_tool_cosim import PlatePose, TwoToolStep  # noqa: E402


class FakeCoupler:
    """The coupler's surface the physics step uses: begin_cut (consumed by the step), steps and records."""

    def __init__(self):
        self.begin_cut = None
        self.steps = []
        self.records = []
        self.seen_begin = []  # the begin_cut each coupling call received, in order
        self.pose_error = None  # the coupler's first skipped step, as its record (tool, tools, t, after_steps)
        self.pose_error_steps = 0  # the skipped physics steps so far


def _step(force=0.5):
    return TwoToolStep(force=np.array([0.0, 0.0, force]), moment=np.zeros(3), point=np.zeros(3), advanced=True)


def _physics(coupler, *, plate=(0.0, 0.0, 0.05), yaw=0.3, skip=False, extra_steps=0, extra_records=0, log=None):
    """The fake physics step: the coupler's post-step callback, as the real one runs it (or skips it, or misbehaves)."""

    def sim_step():
        if log is not None:
            log.append("sim_step")
        if skip:  # the coupler's skipped step: nothing appended, the pending begin_cut stays pending, the first pose_error is kept
            if coupler.pose_error is None:
                coupler.pose_error = dict(tool="knife", tools=["knife"], t=0.0, after_steps=len(coupler.records))
            coupler.pose_error_steps += 1
            return
        coupler.seen_begin.append(coupler.begin_cut)
        coupler.begin_cut = None  # the real coupler consumes the flag it was given
        for _ in range(1 + extra_steps):
            coupler.steps.append(_step())
        for _ in range(1 + extra_records):
            coupler.records.append(dict(physics_step=len(coupler.records) + 1,
                                        plate_centre=None if plate is None else [float(v) for v in plate],
                                        plate_yaw=None if plate is None else float(yaw)))

    return sim_step


def _apply(log):
    def apply_targets(target):
        log.append(("apply", np.array(target, dtype=float)))

    return apply_targets


def test_a_step_gives_the_coupling_s_step_with_the_plate_pose_its_record_holds():
    coupler = FakeCoupler()
    physics_step = S.make_physics_step(lambda t: None, _physics(coupler, plate=(0.1, -0.2, 0.05), yaw=0.3), coupler)
    out = physics_step(np.arange(16, dtype=float), 1, True)
    assert out is coupler.steps[-1]  # the coupling's own result, not a copy
    assert isinstance(out.plate_pose, PlatePose)
    assert np.allclose(out.plate_pose.centre, [0.1, -0.2, 0.05], atol=0.0, rtol=0.0) and out.plate_pose.yaw == pytest.approx(0.3)


def test_without_a_plate_the_plate_pose_is_none():
    coupler = FakeCoupler()
    physics_step = S.make_physics_step(lambda t: None, _physics(coupler, plate=None), coupler)
    assert physics_step(np.zeros(16), 1, False).plate_pose is None


def test_the_targets_are_applied_before_the_physics_step():
    coupler, log = FakeCoupler(), []
    physics_step = S.make_physics_step(_apply(log), _physics(coupler, log=log), coupler)
    physics_step(np.full(16, 2.0), 1, False)
    assert [entry if isinstance(entry, str) else entry[0] for entry in log] == ["apply", "sim_step"]
    assert np.array_equal(log[0][1], np.full(16, 2.0))


def test_begin_cut_is_given_to_the_coupler_as_a_bool_at_every_step():
    coupler = FakeCoupler()
    physics_step = S.make_physics_step(lambda t: None, _physics(coupler), coupler)
    for step, begin in enumerate([False, True, False], start=1):
        physics_step(np.zeros(16), step, begin)
    assert coupler.seen_begin == [False, True, False]
    assert all(type(b) is bool for b in coupler.seen_begin)  # never None: None would leave the start to the coupling's automatic rule


def test_a_begin_left_pending_by_a_skipped_step_is_not_carried_to_the_next_step():
    coupler = FakeCoupler()
    skip = _physics(coupler, skip=True)
    physics_step = S.make_physics_step(lambda t: None, skip, coupler)
    assert physics_step(np.zeros(16), 1, True).skipped  # the skip: the coupler's begin stays pending
    coupler.records.clear()  # the next physics step is a real one
    physics_step_next = S.make_physics_step(lambda t: None, _physics(coupler), coupler)
    physics_step_next(np.zeros(16), 2, False)
    assert coupler.seen_begin[-1] is False  # the new step says what it does: the earlier True is not carried


def test_a_skipped_step_gives_a_skipped_step_with_the_coupler_s_pose_error():
    coupler = FakeCoupler()
    physics_step = S.make_physics_step(lambda t: None, _physics(coupler, skip=True), coupler)
    out = physics_step(np.zeros(16), 7, False)
    assert isinstance(out, S.SkippedStep) and out.skipped is True and out.plate_pose is None
    assert out.pose_error == dict(tool="knife", tools=["knife"], t=0.0, after_steps=0) and out.count == 1
    assert coupler.steps == [] and coupler.records == []


def test_a_skip_the_coupler_did_not_record_is_refused():
    coupler = FakeCoupler()

    def skip_without_record():
        pass

    physics_step = S.make_physics_step(lambda t: None, skip_without_record, coupler)
    with pytest.raises(S.StepRecordError, match="pose_error"):
        physics_step(np.zeros(16), 8, False)


def test_two_steps_in_one_physics_step_are_refused():
    coupler = FakeCoupler()
    physics_step = S.make_physics_step(lambda t: None, _physics(coupler, extra_steps=1), coupler)
    with pytest.raises(S.StepRecordError, match="2 step"):
        physics_step(np.zeros(16), 3, False)


def test_two_records_in_one_physics_step_are_refused():
    coupler = FakeCoupler()
    physics_step = S.make_physics_step(lambda t: None, _physics(coupler, extra_records=1), coupler)
    with pytest.raises(S.StepRecordError, match="2 record"):
        physics_step(np.zeros(16), 3, False)


def test_a_step_without_its_record_is_refused():
    coupler = FakeCoupler()

    def steps_only():
        coupler.steps.append(_step())

    physics_step = S.make_physics_step(lambda t: None, steps_only, coupler)
    with pytest.raises(S.StepRecordError):
        physics_step(np.zeros(16), 4, False)


def test_a_plate_centre_that_is_not_three_values_is_refused():
    with pytest.raises(ValueError, match="three values"):
        S.plate_pose_of({"plate_centre": [0.0, 0.0], "plate_yaw": 0.0})


def test_plate_pose_of_a_record_without_a_plate_is_none():
    assert S.plate_pose_of({"plate_centre": None, "plate_yaw": None}) is None


def test_the_joints_read_after_the_step_are_on_the_result_when_a_reader_is_given():
    coupler = FakeCoupler()
    joints = np.arange(16, dtype=float) * 0.1
    physics_step = S.make_physics_step(lambda t: None, _physics(coupler), coupler, read_q16=lambda: joints)
    out = physics_step(np.zeros(16), 1, False)
    assert np.array_equal(out.q16, joints)  # the joints after the step, for the measured gap
    bare_coupler = FakeCoupler()
    bare = S.make_physics_step(lambda t: None, _physics(bare_coupler), bare_coupler)
    assert not hasattr(bare(np.zeros(16), 1, False), "q16")  # no reader given: no joints on the result
