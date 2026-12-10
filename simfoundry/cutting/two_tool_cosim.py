# SPDX-License-Identifier: Apache-2.0
"""The knife and the press plate coupled to one MPM food, one physics step at a time (design T2 section 5, W2).

``TwoToolCoupling`` extends ``cosim.KnifeCoupling`` with a press plate that the robot simulator also moves. It is the
side of the coupling that needs no Isaac Sim: given the knife's and the plate's world poses at the end of a physics
step, it advances the solver and returns the knife's wrench and the plate's reaction, and it records what it did.
``og_cosim.PhysicsStepCoupler`` (the PhysX side) and the runner that reads the records are later work.

Four rules are kept here, each for a reason the design gives:

* **Without a plate the step is the knife coupling's own.** ``step`` hands the no-plate case to
  ``KnifeCoupling.step`` unchanged, so the solver and the knife's forces are the same bits as before.
* **The rest rule counts the plate.** A step runs when the knife or the plate is near the solver's box (design 3
  section 6). A plate that presses the food keeps the solver awake for as long as it presses, even when the knife is
  far away: its outline is tested against the same box as the knife's blade.
* **The plate moves along a straight line, and the solver asks for its pose at the end of each substep.** The solver
  takes the plate's velocity from the difference between the pose it asks for and the last one. Asked at the middle of
  a substep, a straight line gives a wrong velocity in the last partial substep; asked at the end it gives the
  straight-line velocity in every substep (lead's decision 11-15, after the 02:19 one was withdrawn). The end-of-substep
  query is in coder 2's ``mpm.advance`` change, which lands separately. Until it does, the last partial substep is
  wrong, and the velocity test (test 5) must not pass on the old query.
* **The wrench the knife gets is capped, and the measured one is kept.** The cap is the one in
  ``scripts/cutting/tofu_policy_episodes.py`` (``capped_coupler``); the measured wrench is what the records and the
  blow-up flag read.
"""

import math
import time
from dataclasses import dataclass, field

import numpy as np

from simfoundry.cutting.cosim import CouplingStep, KnifeCoupling, _unwrap
from simfoundry.cutting.knife import KnifeTrajectory

#: Press fields that a later commit (the coder 2's friction) adds to the solver. They are read with getattr and recorded
#: as None until then, so the records do not change shape when the friction lands.
OPTIONAL_PRESS_FIELDS = ("press_tangential", "press_clamped", "press_xi_max", "press_slip")

#: The start of the solver's warning when particles reach the wall band (mpm.MPMCuttingSim.advance).
WALL_BAND_MESSAGE = "particles reached the wall band"


@dataclass(frozen=True)
class PlatePose:
    """A plate's pose: the centre of its underside and the turn of its u axis about z.

    Args:
        centre: (3,) position of the centre of the underside, in the frame it is given in [m].
        yaw: turn about z of the plate's u axis, in the same frame [rad].
    """

    centre: np.ndarray
    yaw: float

    def __post_init__(self):
        object.__setattr__(self, "centre", np.asarray(self.centre, dtype=float).reshape(3))
        object.__setattr__(self, "yaw", float(self.yaw))


@dataclass(frozen=True)
class PlateTrajectory:
    """The plate's straight move over one physics step, for ``MPMCuttingSim.advance(..., press_trajectory=)``.

    ``state(t)`` is the linear interpolation between the two poses over [t0, t1], held at the ends outside it. The
    solver asks for the pose at the end of each substep (its ``self.time + dt``), so every substep's velocity, the
    last partial one included, is the straight-line velocity (see the module docstring).

    Attributes:
        t0, t1: the step's start and end, solver time [s].
        start_centre, end_centre: (3,) the plate's underside centre at ``t0`` and ``t1``.
        start_yaw, end_yaw: the plate's yaw at ``t0`` and ``t1`` [rad], continuous with each other.
    """

    t0: float
    t1: float
    start_centre: np.ndarray
    end_centre: np.ndarray
    start_yaw: float
    end_yaw: float

    @classmethod
    def linear(cls, t0, t1, start, end):
        """The move from the pose ``start`` at ``t0`` to ``end`` at ``t1`` (both PlatePose in one frame).

        Raises:
            ValueError: if the step is empty.
        """
        if not t1 > t0:
            raise ValueError("the plate's step must end after it starts")
        # The yaw is taken the short way round from start, as the knife's pose is (cosim._unwrap).
        end_yaw = _unwrap(end.yaw, start.yaw)
        return cls(float(t0), float(t1), start.centre.copy(), end.centre.copy(), float(start.yaw), float(end_yaw))

    def state(self, t):
        """The plate's underside centre (3,) and yaw at time t, held at the ends outside [t0, t1]."""
        frac = min(max((float(t) - self.t0) / (self.t1 - self.t0), 0.0), 1.0)
        centre = self.start_centre + frac * (self.end_centre - self.start_centre)
        yaw = self.start_yaw + frac * (self.end_yaw - self.start_yaw)
        return centre, float(yaw)


@dataclass
class TwoToolStep(CouplingStep):
    """What one physics step of the two-tool coupling gives the robot simulator.

    On top of ``CouplingStep``'s fields (``force`` and ``moment`` are the knife's wrench as measured, world frame,
    before the cap):

    Attributes:
        force_applied, moment_applied: the knife's wrench after the cap, world frame; None when the measured one is not
            finite (nothing is applied, and the coupling is blown).
        capped: whether the cap changed the wrench this step.
        rest_reason: "" when the solver ran; "near" when the rule said near and the solver rested anyway; "not_near"
            when the rule said the step is far and the solver rested. The rule never rests a near step, so "near" cannot
            occur with this rule; the field says what happened all the same.
        near_knife, near_plate: the two parts of the rule's "near" for this step.
        press_force, press_moment: the plate's reaction on the plate (the material's push on it), world frame [N, N m];
            the moment is about the centre of the plate's underside. NaN where the solver did not run.
        press_load_centre: (u, v) of the reaction's centre in the plate's frame [m]; NaN where the solver did not run.
    """

    force_applied: np.ndarray = None
    moment_applied: np.ndarray = None
    capped: bool = False
    rest_reason: str = ""
    near_knife: bool = False
    near_plate: bool = False
    press_force: np.ndarray = None
    press_moment: np.ndarray = None
    press_load_centre: np.ndarray = None


def cap_wrench(force, moment, f_max, m_max, point=None):
    """The wrench the knife gets: capped as ``capped_coupler`` caps it, as a pure function.

    The force and the moment are scaled separately: the force by ``min(1, f_max / |F|)`` and the moment by
    ``min(1, m_max / |M|)``. A wrench that is not finite is not applied at all. A force above ten times ``f_max`` is
    flagged, since the solver is then not trusted; a large moment alone is not.

    Args:
        force: (3,) the measured force [N].
        moment: (3,) the measured moment [N m].
        f_max: the force cap [N].
        m_max: the moment cap [N m].
        point: optional (3,) the point the wrench acts at; a point that is not finite counts as a non-finite wrench.

    Returns:
        (force_applied, moment_applied, flags) with flags a dict of ``capped``, ``nonfinite`` and ``over_10x``. The
        applied values are None when ``nonfinite`` is true.
    """
    force = np.asarray(force, dtype=float)
    moment = np.asarray(moment, dtype=float)
    finite = bool(np.all(np.isfinite(force)) and np.all(np.isfinite(moment))
                  and (point is None or np.all(np.isfinite(np.asarray(point, dtype=float)))))
    if not finite:
        return None, None, dict(capped=False, nonfinite=True, over_10x=False)
    nf = float(np.linalg.norm(force))
    nm = float(np.linalg.norm(moment))
    capped = nf > f_max or nm > m_max
    if capped:
        force = force * min(1.0, f_max / max(nf, 1e-12))
        moment = moment * min(1.0, m_max / max(nm, 1e-12))
    return force.copy(), moment.copy(), dict(capped=bool(capped), nonfinite=False, over_10x=bool(nf > 10.0 * f_max))


def _plain(value):
    """A value as a JSON-ready Python one: numpy scalars and arrays become floats, ints, bools and lists."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return float(value)


def _vec(value):
    return None if value is None else [float(v) for v in np.asarray(value, dtype=float).reshape(-1)]


@dataclass
class TwoToolCoupling(KnifeCoupling):
    """Advances an ``MPMCuttingSim`` along a knife and a press plate that another simulator moves.

    Args (on top of ``KnifeCoupling``'s):
        plate: The press plate, which must already be on the solver (``sim.set_press_plate(plate)``); None for a knife
            alone, which is then ``KnifeCoupling`` exactly.
        plate_thickness: The plate's height above its underside [m]; its outline is tested at both heights for the
            rule (the W1 experiments used 10 mm).
        f_max: The cap on the knife's force [N] (design 3 section 1).
        m_max: The cap on the knife's moment [N m].

    Attributes:
        records: One JSON-ready dict per physics step (``step`` counts from 1). Without a plate the press fields are
            None. On a step the solver rested, the measured press floats (reaction, load centre) are NaN and the integer
            ones are None; NaN is written with ``allow_nan``.
        wrench_cap_steps: The number of solver steps on which the cap changed the knife's wrench.
        blown: True once the coupling has blown; it stays so (design 7 section 4).
        blown_reasons: The reasons it blew, in the order they first happened.
        blown_first: dict(step, solver_t, reason) of the first blow, or None.
    """

    plate: object = None
    plate_thickness: float = 0.010
    f_max: float = 50.0
    m_max: float = 5.0
    records: list = field(default_factory=list)

    def __post_init__(self):
        super().__post_init__()
        if not (self.f_max > 0.0 and self.m_max > 0.0):
            raise ValueError("the wrench caps must be positive")
        if not self.plate_thickness > 0.0:
            raise ValueError("the plate's thickness must be positive")
        self.plate_prev = None  # the plate's pose at the end of the last step, solver frame (PlatePose)
        self.wrench_cap_steps = 0
        self.blown = False
        self.blown_reasons = []
        self.blown_first = None
        if self.plate is not None:
            if self.sim._press is not self.plate:
                raise ValueError("the plate is not on the solver: call sim.set_press_plate(plate) before the coupling")
            # The plate's normal is the solver's z. A world-to-solver map that turns z (or flips it) would put the plate
            # on the wrong side of the food, so it is refused; a tilted plate is later work.
            if abs(float(self.R[2, 2]) - 1.0) > 1e-9:
                raise ValueError("sim_from_world must keep the world's z axis (a turn about z only) for a plate")

    # -- stepping ----------------------------------------------------------------------

    def step(self, dt: float, link_pos, link_quat_xyzw, begin_cut=None, plate_pose=None) -> TwoToolStep:
        """Advances the food over one physics step that ended with the knife and the plate at these poses.

        Args:
            dt: Length of the physics step [s].
            link_pos, link_quat_xyzw: The knife's rigid body at the step's end, world frame (as ``KnifeCoupling.step``).
            begin_cut: True or False to force a cut's start, None for the rule (as ``KnifeCoupling.step``).
            plate_pose: PlatePose of the plate's underside centre and yaw at the step's end, world frame. Required with
                a plate, and not allowed without one.

        Returns:
            The step's ``TwoToolStep``.

        Raises:
            ValueError: if ``plate_pose`` is given without a plate, or is missing with one.
        """
        if self.plate is None:
            if plate_pose is not None:
                raise ValueError("plate_pose was given to a coupling without a plate")
            return self._step_knife_only(dt, link_pos, link_quat_xyzw, begin_cut)
        if plate_pose is None:
            raise ValueError("a coupling with a plate needs plate_pose at every step")
        return self._step_with_plate(dt, link_pos, link_quat_xyzw, begin_cut, plate_pose)

    def _step_knife_only(self, dt, link_pos, link_quat_xyzw, begin_cut):
        """The no-plate step: KnifeCoupling.step itself, with the knife's part of the rule read beforehand."""
        n_warn = len(self.sim.warnings)
        # The start and end poses as KnifeCoupling.step builds them, read before its call, so the record can say which
        # part of the rule was near. knife_pose does not change self.prev.
        end = self.knife_pose(link_pos, link_quat_xyzw)
        start = end if self.prev is None else self.prev
        near_knife = self._near(start) or self._near(end)
        core = super().step(dt, link_pos, link_quat_xyzw, begin_cut=begin_cut)
        rest_reason = _rest_reason(core.advanced, near_knife)
        return self._finish(core, n_warn, rest_reason, near_knife, False, None, None)

    def _step_with_plate(self, dt, link_pos, link_quat_xyzw, begin_cut, plate_pose):
        sim = self.sim
        n_warn = len(sim.warnings)
        end = self.knife_pose(link_pos, link_quat_xyzw)
        start = end if self.prev is None else self.prev
        self.prev = end
        self.steps += 1
        point = self.to_world_point(end.origin)
        if begin_cut is None:
            begin_cut = self.auto_cut and self._auto_begin(start, end)
        if begin_cut:
            self.armed = False
        p_end = self._solver_plate(plate_pose)
        p_start = p_end if self.plate_prev is None else self.plate_prev
        self.plate_prev = p_end
        near_knife = self._near(start) or self._near(end)
        # The start pose is the last step's end, and that step was near, so it kept the solver awake through linger:
        # testing the start as well changes nothing, except on the first step, where start is end.
        near_plate = self._near_plate(p_start) or self._near_plate(p_end)
        near = near_knife or near_plate
        if near:
            self.awake_until = max(self.awake_until, sim.time + dt + self.linger)
        if not (near or begin_cut or sim.time < self.awake_until):
            self.idle_steps += 1
            sim.set_knife(end)
            self._rest_plate(p_end)
            core = CouplingStep(np.zeros(3), np.zeros(3), point, advanced=False)
            return self._finish(core, n_warn, _rest_reason(False, near), near_knife, near_plate,
                                _press_rest(), p_end)
        cuts = sim.n_cuts
        t_wall = time.perf_counter()
        n0 = sim.time
        force, moment = self._advance_with_plate(dt, start, end, p_start, p_end, begin_cut)
        wall = time.perf_counter() - t_wall
        cut = sim.n_cuts - 1 if sim.n_cuts > cuts else None
        if cut is not None:
            self.log.append(dict(time=n0, cut=cut, origin=[float(v) for v in start.origin]))
        core = CouplingStep(
            force=self.to_world_vector(force), moment=self.to_world_vector(moment), point=point,
            advanced=True, cut=cut, wall_s=wall, substeps=int(math.ceil(dt / sim.dt - 1e-9)),
        )
        return self._finish(core, n_warn, "", near_knife, near_plate, self._press_now(), p_end)

    def _advance_with_plate(self, dt, start, end, p_start, p_end, begin_cut):
        """sim.advance over one step with the knife and the plate on their straight moves (KnifeCoupling's fallback).

        When the solver raises (too many cuts or pieces), the step goes on without the cut, as KnifeCoupling does. The
        plate is put back at its pre-placed start for the second call, since the failed call already moved it.
        """
        sim = self.sim
        t0 = sim.time
        traj = KnifeTrajectory.linear(sim.time, sim.time + dt, start, end, begins_cut=bool(begin_cut))
        self._place_plate(p_start)
        ptraj = PlateTrajectory.linear(sim.time, sim.time + dt, p_start, p_end)
        try:
            return sim.advance(sim.time + dt, traj, press_trajectory=ptraj)
        except RuntimeError as e:  # too many cuts or pieces: go on without this cut
            self.log.append(dict(time=t0, error=str(e)))
            traj = KnifeTrajectory.linear(sim.time, sim.time + dt, start, end)
            self._place_plate(p_start)
            ptraj = PlateTrajectory.linear(sim.time, sim.time + dt, p_start, p_end)
            return sim.advance(sim.time + dt, traj, press_trajectory=ptraj)

    # -- the plate ---------------------------------------------------------------------

    def _solver_plate(self, pose: PlatePose) -> PlatePose:
        """The plate's world pose in the solver's frame, its yaw kept continuous with the last step's."""
        R = self.R
        centre = R @ np.asarray(pose.centre, dtype=float).reshape(3) + self.t
        u = R @ np.array([math.cos(pose.yaw), math.sin(pose.yaw), 0.0])
        yaw = math.atan2(float(u[1]), float(u[0]))
        if self.plate_prev is not None:
            yaw = _unwrap(yaw, self.plate_prev.yaw)
        return PlatePose(centre, yaw)

    def _place_plate(self, pose: PlatePose):
        """Puts the plate at a pose before the solver moves it, so that its first velocity is the step's own."""
        self.plate.centre = pose.centre.copy()
        self.plate.yaw = float(pose.yaw)

    def _rest_plate(self, pose: PlatePose):
        """A rested step: the plate is put where the step ends, with zero velocity (design 3 section 6, rule 6)."""
        self.plate.centre = pose.centre.copy()
        self.plate.yaw = float(pose.yaw)
        self.plate.velocity = np.zeros(3)

    def _plate_outline(self, pose: PlatePose):
        """The eight corners of the plate's footprint at its underside and at its top (solver frame)."""
        e_u = np.array([math.cos(pose.yaw), math.sin(pose.yaw), 0.0])
        e_v = np.array([-math.sin(pose.yaw), math.cos(pose.yaw), 0.0])
        hu, hv = float(self.plate.half_u), float(self.plate.half_v)
        pts = []
        for su in (-1.0, 1.0):
            for sv in (-1.0, 1.0):
                for dz in (0.0, self.plate_thickness):
                    pts.append(pose.centre + su * hu * e_u + sv * hv * e_v + np.array([0.0, 0.0, dz]))
        return np.array(pts)

    def _near_plate(self, pose: PlatePose) -> bool:
        """The plate's part of the rule: its outline against the solver's box, as the knife's blade is tested.

        The corners at the top of the plate (``plate_thickness`` above the underside) do not change the answer: the
        underside is the lowest point, and no pose puts the plate below the box's floor, where it would.
        """
        p = self._plate_outline(pose)
        m = self.wake_margin
        return bool(np.all(p.max(axis=0) >= -m) and np.all(p.min(axis=0) <= self.box_hi + m))

    def _press_now(self):
        """The plate's reaction after a solver step that ran, world frame where it is a vector."""
        sim = self.sim
        return dict(
            force=self.to_world_vector(sim.press_force),
            moment=self.to_world_vector(sim.press_moment),
            load_centre=np.asarray(sim.press_load_centre, dtype=float).reshape(2),
            penetration=float(sim.press_penetration),
            penetration_wmean=float(sim.press_penetration_wmean),
            capped=int(sim.press_capped),
            contacts=int(sim.press_contacts),
            work=float(sim.press_work),
            area=float(sim.press_area),
            optional={name: _plain(getattr(sim, name, None)) for name in OPTIONAL_PRESS_FIELDS},
        )

    # -- blow-up, records --------------------------------------------------------------

    def _blow(self, reason):
        """Marks the coupling blown for ``reason``; the first time it blows, the step and the solver time are kept."""
        if reason not in self.blown_reasons:
            self.blown_reasons.append(reason)
        if self.blown_first is None:
            self.blown_first = dict(step=self.steps, solver_t=float(self.sim.time), reason=reason)
        self.blown = True

    def check_particles(self) -> bool:
        """Whether every particle position is finite; the runner calls this once per tick.

        A non-finite particle blows the coupling with the step count of the last step, since the check is not made
        inside the step (``blown_first['step']`` is then the tick's last step).
        """
        finite = bool(np.all(np.isfinite(self.sim.positions())))
        if not finite:
            self._blow("nonfinite_particles")
        return finite

    def _finish(self, core, n_warn, rest_reason, near_knife, near_plate, press, plate_pose):
        """Caps the knife's wrench, checks the step for a blow-up, and records it."""
        sim = self.sim
        measured_f = np.asarray(core.force, dtype=float)
        measured_m = np.asarray(core.moment, dtype=float)
        f_app, m_app, flags = cap_wrench(measured_f, measured_m, self.f_max, self.m_max, core.point)
        if core.advanced:
            if flags["nonfinite"]:
                self._blow("nonfinite_wrench")
            elif flags["over_10x"]:
                self._blow("force_over_10x_cap")
            if press is not None and not (np.all(np.isfinite(press["force"])) and np.all(np.isfinite(press["moment"]))):
                self._blow("nonfinite_plate")
            if flags["capped"]:
                self.wrench_cap_steps += 1
        if any(str(m).startswith(WALL_BAND_MESSAGE) for m in sim.warnings[n_warn:]):
            self._blow("wall_band")
        result = TwoToolStep(
            force=core.force, moment=core.moment, point=core.point, advanced=core.advanced, cut=core.cut,
            wall_s=core.wall_s, substeps=core.substeps, force_applied=f_app, moment_applied=m_app,
            capped=bool(flags["capped"]), rest_reason=rest_reason, near_knife=bool(near_knife),
            near_plate=bool(near_plate),
            press_force=None if press is None else press["force"],
            press_moment=None if press is None else press["moment"],
            press_load_centre=None if press is None else press["load_centre"],
        )
        self.records.append(self._record(result, press, plate_pose))
        return result

    def _record(self, step, press, plate_pose):
        rec = dict(
            step=int(self.steps), solver_t=float(self.sim.time), advanced=bool(step.advanced),
            rest_reason=step.rest_reason, near_knife=step.near_knife, near_plate=step.near_plate,
            cut=None if step.cut is None else int(step.cut), wall_s=float(step.wall_s), substeps=int(step.substeps),
            force=_vec(step.force), moment=_vec(step.moment), force_applied=_vec(step.force_applied),
            moment_applied=_vec(step.moment_applied), capped=bool(step.capped),
            plate_centre=None if plate_pose is None else _vec(plate_pose.centre),
            plate_yaw=None if plate_pose is None else float(plate_pose.yaw),
        )
        if press is None:  # no plate: the press fields are absent, not measured
            rec.update(press_force=None, press_moment=None, press_load_centre=None, press_penetration=None,
                       press_penetration_wmean=None, press_capped=None, press_contacts=None, press_work=None,
                       press_area=None)
            rec.update({name: None for name in OPTIONAL_PRESS_FIELDS})
            return rec
        rec.update(
            press_force=_vec(press["force"]), press_moment=_vec(press["moment"]),
            press_load_centre=_vec(press["load_centre"]), press_penetration=float(press["penetration"]),
            press_penetration_wmean=float(press["penetration_wmean"]),
            press_capped=press["capped"], press_contacts=press["contacts"], press_work=float(press["work"]),
            press_area=float(press["area"]),
        )
        rec.update(press["optional"])
        return rec


def _rest_reason(advanced, near):
    """The reason a step rested, as the records and the runner read it: "" when the solver ran."""
    if advanced:
        return ""
    return "near" if near else "not_near"


def _press_rest():
    """The plate's reaction on a step the solver did not run: NaN, not zero, so no reader takes it for no contact."""
    nan = np.full(3, np.nan)
    return dict(force=nan, moment=nan.copy(), load_centre=np.full(2, np.nan), penetration=float("nan"),
                penetration_wmean=float("nan"), capped=None, contacts=None, work=float("nan"), area=float("nan"),
                optional={name: None for name in OPTIONAL_PRESS_FIELDS})
