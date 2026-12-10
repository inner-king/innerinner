# SPDX-License-Identifier: Apache-2.0
"""The T2 physics step: one physics step of the two-tool run, as the tick loop's physics_step port (t2_episode_loop.Ports).

The loop calls physics_step(target, step, begin_cut) once per physics step. This module is the T2 part of that call only: it sets the
coupler's begin_cut for the step, applies the joint targets (the T1 closure apply_targets: PD, gears and the forward torques), takes one
physics step, and returns that step's coupling result with the plate pose the coupling received after the step.

The coupler (og_two_tool_cosim.TwoToolStepCoupler) reads the knife and the plate in its post-step callback, and appends one TwoToolStep to
``steps`` and one record to ``records`` per physics step. A step whose pose is not finite is skipped by the coupler: it appends to neither.
This module returns a SkippedStep for such a step (carrying the coupler's pose_error), so the loop can end the episode on it; a step that appends to only one of the two lists, or more than one
step, is a bug and raises StepRecordError.

Nothing here imports OmniGibson: the OG calls (the apply and the step) are passed in, so the module runs on CPU with a fake coupler.
"""

from dataclasses import dataclass

import numpy as np


class StepRecordError(RuntimeError):
    """The coupler recorded other than exactly one step (or one record) for the physics step that was taken."""


@dataclass(frozen=True)
class SkippedStep:
    """The coupler skipped this physics step, because a pose it reads is not finite: there is no step result.

    pose_error: the coupler's first skipped step (tool, tools, t, after_steps); count: the coupler's skipped physics steps so far.
    The loop ends the episode with ended_by "pose_error" and the record's sim_blown is set from it (t2_runtime.assemble_facts).
    """

    pose_error: dict
    count: int
    plate_pose: object = None
    skipped: bool = True


def plate_pose_of(record):
    """The plate pose the coupling received after the step, from the coupler's record (plate_centre, plate_yaw); None without a plate.

    Raises:
        ValueError: the record has a plate centre that is not three values.
    """
    centre = record.get("plate_centre")
    if centre is None:
        return None
    from simfoundry.cutting.two_tool_cosim import PlatePose  # the PhysX-free class the coupling uses

    c = np.asarray(centre, dtype=float)
    if c.shape != (3,):
        raise ValueError(f"the record's plate centre must be three values, not {c.shape}")
    return PlatePose(c, float(record["plate_yaw"]))


def make_physics_step(apply_targets, sim_step, coupler, read_q16=None):
    """The physics_step port of the loop: one call is one physics step.

    Args:
        apply_targets: callable(target) that drives the joints to the tick's interpolated target (the T1 closure's PD, gears and forward
            torques). Its effects are whatever the T1 closure makes them.
        sim_step: callable() that takes one physics step (og.sim.step_physics in the T2 runner).
        coupler: the step coupler (TwoToolStepCoupler), with ``begin_cut``, ``steps`` and ``records``.
        read_q16: optional callable() -> the joints after the step, as the command's 16 entries (left 7, left gear, right 7, right gear).
            Given, the result carries them as ``q16``: the measured two-arm gap at each step is counted from them (t2_two_arm_gap).

    Returns:
        physics_step(target, step, begin_cut): the step's TwoToolStep with ``plate_pose`` set (None without a plate), or a SkippedStep
        when the coupler skipped the step.

    Raises:
        StepRecordError: the coupler's lists did not grow by exactly one step and one record.
    """

    def physics_step(target, step, begin_cut):
        coupler.begin_cut = bool(begin_cut)  # every step says what it does: the coupler's pending flag is never left to a later step
        n_records, n_steps = len(coupler.records), len(coupler.steps)
        apply_targets(target)
        sim_step()
        new_records = len(coupler.records) - n_records
        new_steps = len(coupler.steps) - n_steps
        if new_records == 0 and new_steps == 0:
            # the coupler skipped this step (a pose that is not finite): no result; the coupler keeps the first such record
            if coupler.pose_error is None:
                raise StepRecordError(f"physics step {step}: the coupler appended nothing and holds no pose_error")
            return SkippedStep(pose_error=dict(coupler.pose_error), count=int(coupler.pose_error_steps))
        if new_records != 1 or new_steps != 1:
            raise StepRecordError(f"physics step {step}: the coupler recorded {new_steps} step(s) and {new_records} record(s), "
                                  "not one of each")
        out = coupler.steps[-1]
        out.plate_pose = plate_pose_of(coupler.records[-1])
        if read_q16 is not None:
            out.q16 = np.asarray(read_q16(), dtype=float).reshape(16)
        return out

    return physics_step
