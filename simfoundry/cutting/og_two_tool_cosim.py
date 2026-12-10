# SPDX-License-Identifier: Apache-2.0
"""The two-tool coupling on PhysX's physics step: a knife and a press plate, one physics step at a time.

``TwoToolStepCoupler`` is ``og_cosim.PhysicsStepCoupler`` for a ``two_tool_cosim.TwoToolCoupling`` (design T2 section
5, decision D4). After each physics step it reads the knife's rigid body where PhysX has it, then the plate's world
pose in the same callback, and gives both to the coupling. Before the next physics step it applies the knife's wrench
as the coupling capped it, so the force the solver measured on one step reaches PhysX on the next.

Three things are left out on purpose:

* The plate's reaction is measured and recorded, not applied to the left arm. That is the arm's business and comes after
  the V3 step (D4); nothing here decides it.
* The wrench is not capped again. The coupling caps it (``two_tool_cosim.cap_wrench``), so a second cap would be a
  second opinion about the same number.
* There is no stop rule. ``blown`` is read through, and the runner decides whether a blown coupling ends the run.

The module imports without Isaac Sim: ``omnigibson`` is imported inside the methods, as in ``og_cosim``.
"""

import math

import numpy as np

from simfoundry.cutting import og_cosim
from simfoundry.cutting.og_cosim import PhysicsStepCoupler


class TwoToolStepCoupler(PhysicsStepCoupler):
    """Runs a ``TwoToolCoupling`` in PhysX's step, with the press plate's pose given at every step.

    Args:
        coupling: The two-tool coupling. Its plate, if it has one, must already be on its solver.
        knife_body: Prim path of the knife's rigid body.
        plate_pose_fn: Called with no arguments in each post-step callback, after the knife has been read. It returns
            the plate's world ``PlatePose`` (underside centre and yaw) at that physics instant. Required with a plate,
            and not allowed without one.
        apply_wrench: Apply the knife's wrench to the knife; False only measures (a control run).
        order: Order of the step callbacks among PhysX's (OmniGibson's own run at 0).

    Attributes:
        steps: The ``TwoToolStep`` of each physics step since the last ``drain_steps``. This is a list of the results,
            not the coupling's own step counter.
        records: One JSON-ready dict per physics step, holding the poses this class gave and whether it applied a
            wrench. The solver's numbers are in the coupling's ``records``, under the same step number (``physics_step``
            here, ``step`` there), so they are not repeated here.
        blown: The coupling's ``blown`` flag, read through; it is read-only here.
        pose_error: None until a physics step has a pose that is not finite; then the first such step's
            dict(tool, tools, t, after_steps), kept from then on. ``tool`` is the first tool with a non-finite pose
            ("knife" before "plate"), ``tools`` every tool that had one at that step, ``t`` the simulation clock
            (``og.sim.current_time``, the physics clock, not the solver's) [s] and ``after_steps`` the number of
            physics steps the coupling ran before it. Only str, float, int and lists of str are in it, so it writes to
            JSON. The runner reads it and decides whether to stop; this class never stops.
        pose_error_steps: The number of physics steps skipped for a pose that was not finite.
    """

    def __init__(self, coupling, knife_body, plate_pose_fn=None, apply_wrench=True, order=10):
        if coupling.plate is not None and plate_pose_fn is None:
            raise ValueError("the coupling has a plate, so plate_pose_fn must give its pose at every physics step")
        if coupling.plate is None and plate_pose_fn is not None:
            raise ValueError("plate_pose_fn was given, but the coupling has no plate")
        super().__init__(coupling, knife_body, apply_wrench=apply_wrench, order=order)
        self.plate_pose_fn = plate_pose_fn
        self.steps = []
        self.pose_error = None
        self.pose_error_steps = 0

    @property
    def blown(self):
        """The coupling's blow-up flag. Whether a blown coupling stops the run is the runner's decision."""
        return self.coupling.blown

    def drain_steps(self):
        """The ``TwoToolStep`` of every physics step since the last call, in order; the list is then emptied.

        A runner that builds its observation once per tick calls this once per tick, after that tick's physics steps.
        Whether the steps it got are the right number is for the runner to check.
        """
        steps, self.steps = self.steps, []
        return steps

    def _post_step(self, dt):
        # Written out in full rather than extended: the base class calls coupling.step without plate_pose, which a
        # coupling with a plate refuses. The knife is read before the plate so that both are the state at the same
        # physics instant, and both are read inside this one callback.
        import omnigibson as og

        pos, quat = og_cosim.rigid_body_pose(self.knife_body)
        plate_pose = self.plate_pose_fn() if self.plate_pose_fn is not None else None
        bad = _nonfinite_tools(pos, quat, plate_pose)
        if bad:
            # A pose that is not finite is not a blow-up of the solver, and PhysX's callback must not raise. So the step
            # is skipped: the coupling is not asked, nothing is recorded, and no wrench from an earlier step is kept.
            # A begin_cut asked for stays pending until a step runs. The first such step is kept for the runner, and
            # later ones only count, so that the record says where the trouble began.
            self.wrench = None
            self.pose_error_steps += 1
            if self.pose_error is None:
                self.pose_error = dict(tool=bad[0], tools=bad, t=float(og.sim.current_time),
                                       after_steps=int(self.physics_steps))
            return
        begin, self.begin_cut = self.begin_cut, None
        step = self.coupling.step(float(dt), pos, quat, begin_cut=begin, plate_pose=plate_pose)
        self.physics_steps += 1
        self.steps.append(step)
        # A step the solver rested on has no wrench, and neither has a non-finite one: the coupling gives None for it,
        # and nothing is applied, so the knife keeps the state it has.
        self.wrench = None
        if step.advanced and step.force_applied is not None:
            self.wrench = (step.force_applied, step.point, step.moment_applied)
        self.records.append(dict(
            t=float(og.sim.current_time),
            physics_step=int(self.physics_steps),
            pos=[float(v) for v in pos],
            quat=[float(v) for v in quat],
            plate_centre=None if plate_pose is None else [float(v) for v in plate_pose.centre],
            plate_yaw=None if plate_pose is None else float(plate_pose.yaw),
            applied=bool(self.apply_wrench and self.wrench is not None),
        ))


def _nonfinite_tools(pos, quat, plate_pose):
    """The tools whose pose is not finite, "knife" first, then "plate"; an empty list when both are finite."""
    tools = []
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(quat))):
        tools.append("knife")
    if plate_pose is not None and not (np.all(np.isfinite(plate_pose.centre)) and math.isfinite(plate_pose.yaw)):
        tools.append("plate")
    return tools


def rest_reasons(steps):
    """The rest reason of each step: "" where the solver ran, "near" or "not_near" where it rested."""
    return [s.rest_reason for s in steps]


def press_reaction_z(steps):
    """The plate's vertical reaction of each step [N], NaN where there is none.

    A step the solver rested on keeps its NaN: a zero would read as a plate that touches nothing. A step of a coupling
    without a plate has no reaction at all, and is NaN too.
    """
    return [float("nan") if s.press_force is None else float(np.asarray(s.press_force, dtype=float)[2]) for s in steps]
