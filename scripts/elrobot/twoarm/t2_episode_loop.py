# SPDX-License-Identifier: Apache-2.0
"""The T2 episode's tick loop: T1's main() tick loop (episode_tofu.py 1767-1883) as a pure-Python module, so that it runs on CPU with fake
ports (design DESIGN_T2_episode_loop_ko.md, code lead). The OmniGibson and PhysX calls go through Ports, which episode_t2.py fills from
the T1 closures; this module never imports OmniGibson.

Two places where the design text is followed with a choice made here:
  * one source for the plate pose. The coupling reads the plate after each physics step (og_two_tool_cosim's post-step callback), so
    the pose the coupling received is the one its step result carries (``plate_pose``). The press observation reads that same pose from
    the results. Reading the plate before the step would lag the coupling by one step (1/120 s): the depth would be one step behind the
    pose the coupling used.
  * there is no RunState argument. RunState is not approved (T2_RUN_STATE_ko.md, section 0), so the loop returns a LoopResult and the
    caller fills RunState from it. The loop writes nothing else.

The stop sources are T1's words (guard, runner_ik, controller, gate) and the press's tick cap is T1's ("press_tick_cap"); E3 checks them
against the T1 source. The press is driven through a PressDriver (t2_press_loop's functions in T1's order), or through any object with
the same methods (the tests use scripted doubles).
"""

import itertools
import time
from collections import namedtuple
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

import press_control as pcn
import press_control_mpm as pcm
import press_poses as pp
import t2_knife_path as K
import t2_particles as PT
import t2_physics_step as PS
import t2_press_loop as P

STEPS_PER_TICK = K.STEPS_PER_TICK  # 12 physics steps a tick (the record's KNIFE_STEPS_PER_TICK)
STOP_GUARD = "guard"  # the press's tick cap, reached before the controller ended
STOP_RUNNER_IK = "runner_ik"  # the left arm cannot reach the press's command
STOP_CONTROLLER = "controller"  # the press's controller failed before its gate
STOP_GATE = "gate"  # the press's gate failed
T1_STOP_SOURCES = (STOP_GUARD, STOP_RUNNER_IK, STOP_CONTROLLER, STOP_GATE)  # the words T1 uses; E3 checks them against its source
ENDED_BY_POSE_ERROR = "pose_error"  # the coupler skipped a physics step: the episode ends with no stop word (stopped stays None), and the
# record's sim_blown is set from the pose_error (t2_runtime.assemble_facts), which the outcome judges as the head failure
PRESS_GUARD_STOP = P.PRESS_GUARD_STOP  # "press_tick_cap": T1's stopped value for the guard
RUNNER_IK_STOP = pcn.FAIL_IK_RESIDUAL  # T1's stopped value for the runner_ik stop
GATE_STAGE = "GATE"
ZERO7 = np.zeros(7)  # the right arm rests at zero through the press (the knife path's R1side starts there)
NO_DART = np.zeros(16)  # the press has no dart offset; the row has the command's 16 entries

JointRead = namedtuple("JointRead", ["qL", "qR", "gL", "gR"])


@dataclass(frozen=True)
class Ports:
    """The OmniGibson and PhysX calls the loop makes. episode_t2.py fills them from the T1 closures (and the T2 physics).

    capture(with_convergence) -> (imgs, first, conv); read_joints() -> JointRead; tool_pose(side) -> (p, q); knife_pose() -> (p, q);
    board_pose() -> (pos, quat); physics_step(target, step, begin_cut) -> the coupling's step result, which has rest_reason, press_force,
    cut, and plate_pose (the plate pose the coupling received, after the step); particle_positions() -> (N, 3) in the solver frame.
    """

    capture: Callable
    read_joints: Callable
    tool_pose: Callable
    knife_pose: Callable
    board_pose: Callable
    physics_step: Callable
    particle_positions: Callable
    #: Optional (None: no probe, and the loop is the same as without the field). Called as probe_step(step, result) right after each
    #: physics step's result, before the next step; it returns (min_m, part, rebuilds) and reads the solver's particles only.
    probe_step: Optional[Callable] = None
    #: Optional (None: no per-step readings, and the loop is the same as without the field). Called as step_readings(step, result) right
    #: after each physics step's result, like the probe; it returns a small dict of the step's readings (arm contacts, knife contacts ...),
    #: which the loop collects per step (LoopResult.step_readings). A call that raises leaves that step unmeasured (None) and is counted.
    step_readings: Optional[Callable] = None


@dataclass(frozen=True)
class ParticleProbeStep:
    """One physics step's particle probe. ``min_m``: the least value over the placed parts [m] (NaN when the step is not measured); ``part``:
    that part's index (-1 when there is none); ``seconds``: the time of the probe call, copy included [s] (None when the probe was not called:
    a skipped step); ``rebuilds``: the candidate-list builds so far (None before the first call); ``bolster_m``: see the field below."""

    min_m: float
    part: int
    seconds: Optional[float]
    rebuilds: Optional[int]
    #: The least signed value over the bolster and handle parts only [m] (the knife parts that are not the blade), when the port gives it; None
    #: when it does not. V1's 7a (bolster_risk) reads this value, so the V1 runner must give the port that returns it.
    bolster_m: Optional[float] = None


@dataclass
class PressBundle:
    """What the loop needs of the press: its driver, the frame of its observation, the gears, the tick cap and the phases it observes.

    Args:
        driver: a PressDriver, or an object with its methods (start, command, observe, end, stage, failed, failure, done, ticks).
        frame: "rig" or "kitchen": the frame of the plate poses that the observation reads (t2_press_loop.tick_observation).
        left_gear: the left jaws' command during the press [rad]. right_gear: the right jaws' closed command.
        guard_ticks: the press's tick cap (T1's press_guard_ticks): a press that has not ended after this many ticks stops the episode.
        start_after: the planned phase whose last left command starts the press (T1 code 2, P2a).
        observe_names: the planned phases the controller also observes (T1: P1 and P2a).
        post_rows: called with the press's hold joints when the press ends; returns {code: (clean, exec, dart)} for the phases after it.
    """

    driver: Any
    frame: str
    left_gear: float
    right_gear: float
    guard_ticks: int
    start_after: str = "P2a"
    observe_names: tuple = ("P1", "P2a")
    post_rows: Optional[Callable] = None


class PressDriver:
    """The press's controller, driven tick by tick with t2_press_loop's functions in T1's order.

    A planned tick that the controller observes (P1, P2a) and each press tick end with ``observe``: the tick's steps become the controller's
    observation and the controller gives its next state and command. A press tick starts with ``command``: the next command's height is
    solved for the left arm from the last left command. The side correction is zero (press_control_mpm has none).

    Args:
        rig: t2_press_loop.PressRig.
        plan: press_control_mpm.Plan.
    """

    def __init__(self, rig, plan):
        self.rig = rig
        self.plan = plan
        self.state, self.cmd = pcm.initial_state(plan)
        self.q = None  # the left joints the next command starts from
        self.ticks = 0  # press ticks commanded so far

    @property
    def stage(self):
        return self.state.stage

    @property
    def failure(self):
        return self.state.failure

    @property
    def failed(self):
        return self.state.failure is not None

    @property
    def done(self):
        return self.state.failure is not None or self.state.stage == GATE_STAGE

    def start(self, q_left):
        """The press starts from the left joints the approach ended on."""
        self.q = np.asarray(q_left, dtype=float).copy()

    def observe(self, steps, plate_poses, frame):
        """The tick's observation (its steps' rest reasons and reactions, the plate's bottom) becomes the controller's next state and command."""
        obs = P.tick_observation(steps, plate_poses, self.rig, frame)
        self.state, self.cmd = pcm.step(self.state, obs, self.plan)

    def command(self):
        """This press tick's left joints (7,) and whether the solve missed its check (the episode then stops before the tick)."""
        self.ticks += 1
        q, r_mm, r_rad = pp.command_joints(self.rig.robot, self.q, self.rig.goal_tool_m, self.rig.R_goal, self.cmd.h_mm, (0.0, 0.0))
        self.q = np.asarray(q, dtype=float)
        return self.q.copy(), pp.command_missed(r_mm, r_rad)

    def end(self):
        """The press's end: the gate's report when it reached GATE, the failure and its source (t2_press_loop.press_end)."""
        return P.press_end(self.state, self.plan, self.q)


@dataclass
class LoopResult:
    """What the loop produced: the stop, the phases run, the ticks and their names, the per-tick and per-step records, the particle log,
    the cut flags, and the press's end. ``records`` and ``steps`` are in tick and step order."""

    stopped: Any = None
    stop_source: Optional[str] = None
    phases_run: list = field(default_factory=list)
    ticks: int = 0
    tick_names: list = field(default_factory=list)
    records: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    plate_poses: list = field(default_factory=list)
    begin_cut_flags: list = field(default_factory=list)
    begin_cut_commanded_step: Optional[int] = None
    begin_cut_observed_steps: list = field(default_factory=list)
    particles: Optional[PT.ParticleLog] = None
    press_end: Any = None
    gate: Any = None
    record_errors: dict = field(default_factory=dict)
    ended_by: Optional[str] = None  # why the episode ended with no stop word: "pose_error" (a skipped physics step), else None
    pose_error: Optional[dict] = None  # the coupler's pose_error for that step (tool, tools, t, after_steps), else None
    pose_error_steps: int = 0  # the coupler's skipped physics steps when the episode ended (SkippedStep.count), 0 without a pose error
    probes: list = field(default_factory=list)  # one ParticleProbeStep per physics step when the run has a probe port, else empty
    step_readings: list = field(default_factory=list)  # one dict (or None: unmeasured) per physics step when the run has a readings port
    step_read_errors: int = 0  # the calls that raised (each such step is None); the first error is in record_errors["step_readings"]


class LoopError(ValueError):
    """The loop was given a press phase with no press, or another arrangement it cannot run."""


class _Loop:
    """The loop's state while it runs: the target, the tick count, the names, the flags and the logs."""

    def __init__(self, ports, press, start_target, steps_per_tick):
        self.ports = ports
        # No press (the first GPU run, V1): None, or a bundle with no driver. Then the controller observes nothing, starts nothing, and
        # gives no gate; the planned names run as they are.
        self.press = press if (press is not None and press.driver is not None) else None
        self.spt = steps_per_tick
        self.cur = np.asarray(start_target, dtype=float).copy()
        self.tick_index = 0
        self.names = []
        self.flags = []
        self.steps = []
        self.plate_poses = []
        self.records = []
        self.particles = PT.ParticleLog()
        self.particle_locked = False
        self.board_errors = {}
        self.stopped = None
        self.stop_source = None
        self.phases_run = []
        self.press_end = None
        self.gate = None
        self.ended_by = None
        self.pose_error = None
        self.pose_error_steps = 0
        self.probes = []
        self.step_reads = []
        self.step_read_errors = 0

    def stop(self, stopped, source):
        self.stopped, self.stop_source = stopped, source

    def halted(self):
        """Whether the episode has ended: by a stop word, or by a skipped physics step (no stop word)."""
        return self.stopped is not None or self.ended_by is not None

    def press_target(self, q_left):
        """The press's 16-entry command: the left joints, the left gear, the right arm at zero, the right gear closed."""
        return np.concatenate([np.asarray(q_left, dtype=float), [self.press.left_gear], ZERO7, [self.press.right_gear]])

    def tick(self, name, code, clean, tgt, dart, observe):
        """One tick: the capture and the reads, the tick's physics steps with begin_cut and the plate pose, the particle read, the record,
        and the controller's observation when the tick is observed."""
        t = self.tick_index
        ports = self.ports
        imgs, first, conv = ports.capture(with_convergence=False)
        joints = ports.read_joints()
        pl, ql = ports.tool_pose("left")
        pr, qr = ports.tool_pose("right")
        kp, kq = ports.knife_pose()
        board = PT.board_row(ports.board_pose, self.board_errors)
        flags = K.tick_flags(self.names, name, self.spt)  # the names so far: the tick's own name is not in them yet
        start = self.cur.copy()
        results = []
        for s, target in enumerate(step_targets(start, tgt, self.spt), start=1):
            result = ports.physics_step(target, t * self.spt + s, flags[s - 1])
            results.append(result)
            if ports.probe_step is not None:  # the particle probe: after this step's result, before the next step
                self._probe(t * self.spt + s, result)
            if ports.step_readings is not None:  # the step's readings: the same place, one entry per step, in step order
                self._step_read(t * self.spt + s, result)
        # The pose the coupling received after each step is the one source of the depth. A skipped step has no result (a SkippedStep,
        # with the coupler's pose_error): the tick is still recorded, nothing is observed from it, and the episode ends on it with no
        # stop word, so that the outcome judges the pose error as the blow-up it is.
        skipped = [r for r in results if getattr(r, "skipped", False)]
        plates = [getattr(r, "plate_pose", None) for r in results]
        self.cur = tgt.copy()
        history = list(self.names)
        self.names.append(name)
        self.flags.extend(flags)
        self.steps.extend(results)
        self.plate_poses.extend(plates)
        self._read_particles(t, name, history)
        self.records.append(dict(tick=t, phase=code, name=name, action=np.asarray(clean, dtype=float).copy(),
                                 action_exec=tgt.copy(), dart_offset=np.asarray(dart, dtype=float).copy(), capture=imgs, first_read=first,
                                 convergence=conv, joints=joints, tool_left=(pl, ql), tool_right=(pr, qr), knife=(kp, kq), board=board))
        if skipped:
            self.ended_by, self.pose_error = ENDED_BY_POSE_ERROR, dict(skipped[0].pose_error)
            self.pose_error_steps = int(skipped[0].count)
        elif observe:
            self.press.driver.observe(results, plates, self.press.frame)
        self.tick_index += 1

    def _step_read(self, step, result):
        """One step's readings. A skipped step has no pose and is not read (None). A reading that raises does not stop the run: the step is
        unmeasured (None), the call is counted, and the first error goes to the record's errors (record_errors["step_readings"])."""
        if getattr(result, "skipped", False):
            self.step_reads.append(None)
            return
        try:
            row = self.ports.step_readings(step, result)
            if not isinstance(row, Mapping):  # a value that is not a dict is a failed reading too, not a stop (the conversion is inside the try)
                raise TypeError(f"the readings are a {type(row).__name__}, not a dict")
            row = dict(row)
        except Exception as exc:  # a record-only reading in the loop: its failure is an error of the record, not a stop of the run
            self.step_read_errors += 1
            self.board_errors.setdefault("step_readings", f"physics step {step}: {type(exc).__name__}: {exc}")
            self.step_reads.append(None)
            return
        self.step_reads.append(row)

    def _last_rebuilds(self):
        """The candidate-list builds the last probe call reported (None before any call)."""
        for row in reversed(self.probes):
            if row.rebuilds is not None:
                return row.rebuilds
        return None

    def _probe(self, step, result):
        """One step's particle probe. A skipped step has no pose: the probe is not called for it, and the step is unmeasured. A probe that
        raises does not stop the run: the step is unmeasured (NaN, part -1), its time is counted, and the first such error is kept in the
        record's errors (board_errors, which the run's record_errors reads)."""
        if getattr(result, "skipped", False):
            self.probes.append(ParticleProbeStep(min_m=float("nan"), part=-1, seconds=None, rebuilds=self._last_rebuilds()))
            return
        t0 = time.perf_counter()
        try:
            out = self.ports.probe_step(step, result)
        except Exception as exc:  # the probe is record-only in V1: its failure is an error of the record, not a stop of the run
            elapsed = time.perf_counter() - t0
            self.board_errors.setdefault("particle_probe", f"physics step {step}: {type(exc).__name__}: {exc}")
            self.probes.append(ParticleProbeStep(min_m=float("nan"), part=-1, seconds=elapsed, rebuilds=self._last_rebuilds(),
                                                 bolster_m=float("nan")))
            return
        elapsed = time.perf_counter() - t0
        min_m, part, rebuilds = out[0], out[1], out[2]
        bolster_m = float(out[3]) if len(out) > 3 and out[3] is not None else None  # the optional fourth value: the bolster and handle
        self.probes.append(ParticleProbeStep(min_m=float(min_m), part=int(part), seconds=elapsed, rebuilds=int(rebuilds), bolster_m=bolster_m))

    def _read_particles(self, t, name, history):
        """The particle reads of one tick, in t2_particles.read_run's order: the reference at the P2s tick, the lock at the first P2b tick,
        then the window's reads. The positions are read only when one of them is due."""
        step = PT.read_step(t, self.spt)
        if name == PT.REF_TICK_NAME:
            self.particles.note_reference(t, step, self.ports.particle_positions())
        if name == PT.READ_FROM and not self.particle_locked:
            self.particles.lock_reference()
            self.particle_locked = True
        if PT.should_read(history, name):
            self.particles.record(t, step, self.ports.particle_positions())

    def planned_phase(self, code, name, n_ticks, rows):
        """A planned phase: each tick takes its row. The controller observes it when the phase is in the press bundle's observe_names."""
        clean, exe, dart = rows
        observe = self.press is not None and name in self.press.observe_names
        for i in range(n_ticks):
            self.tick(name, code, clean[i], exe[i], dart[i], observe)
            if self.halted():  # a stop, or a skipped step: the episode ends after its tick
                break
            if observe and self.press.driver.failed:  # a controller failure in a planned phase ends the episode after its tick, as in T1
                self.stop(self.press.driver.failure, STOP_CONTROLLER)
                break
        self.phases_run.append(name)
        if not self.halted() and self.press is not None and name == self.press.start_after:
            self.press.driver.start(exe[n_ticks - 1][0:7])  # the press starts from the approach's last left command (T1 code 2)

    def press_phase(self, code, name):
        """The press: each tick takes the controller's command, until the controller is done, the tick cap or a runner_ik stop."""
        if self.press is None:
            raise LoopError(f"the phase {name!r} is a press, and this run has no press (press=None or no driver)")
        drv = self.press.driver
        while True:
            if drv.done:
                break
            if drv.ticks >= self.press.guard_ticks:
                self.stop(PRESS_GUARD_STOP, STOP_GUARD)
                break
            name_now = drv.stage  # the tick's name is the controller's stage at its start
            q, missed = drv.command()
            if missed:
                self.stop(RUNNER_IK_STOP, STOP_RUNNER_IK)
                break
            tgt = self.press_target(q)
            self.tick(name_now, code, tgt, tgt, NO_DART, observe=True)
            if self.halted():  # a stop, or a skipped step: the episode ends after its tick
                break
            if drv.failed and drv.stage != GATE_STAGE:  # a controller failure before the gate ends the episode after its tick (T1)
                self.stop(drv.failure, STOP_CONTROLLER)
                break
        self.phases_run.append(name)
        if not self.halted() and not drv.done:
            self.stop(PRESS_GUARD_STOP, STOP_GUARD)
        if not self.halted():
            self.press_end = drv.end()
            if self.press_end.source == STOP_GATE:  # the gate failed: the episode ends before the right arm moves (T1 gate)
                self.stop(self.press_end.stopped, STOP_GATE)
            self.gate = self.press_end.gate


def run_episode_loop(phases, rows, ports, press, *, start_target, steps_per_tick=STEPS_PER_TICK):
    """Runs the episode's ticks over the phases.

    Args:
        phases: ((code, name, n_ticks), ...) in order; n_ticks None marks the press (it runs until the controller ends or the tick cap).
        rows: {code: (clean, exec, dart)} for the planned phases, each an (n_ticks, 16) array (T1's rows); the press's rows come from
            the controller, and the phases after the press from press.post_rows.
        ports: a Ports.
        press: a PressBundle, or None for a run with no press (the first GPU run, V1: the planned names run, and a press phase is refused).
        start_target: the joint command (16) before the first tick.
        steps_per_tick: physics steps a tick (12).

    Returns:
        LoopResult.
    """
    loop = _Loop(ports, press, start_target, steps_per_tick)
    rows = dict(rows)
    for code, name, n_ticks in phases:
        if n_ticks is None:
            loop.press_phase(code, name)
        else:
            loop.planned_phase(code, name, n_ticks, rows[code])
        if loop.halted():
            break
        if n_ticks is None and press.post_rows is not None and loop.press_end is not None:
            rows.update(press.post_rows(loop.press_end.q_hold))  # the phases after the press come from the caller's plan
    flags = loop.flags
    return LoopResult(
        stopped=loop.stopped, stop_source=loop.stop_source, phases_run=loop.phases_run, ticks=loop.tick_index,
        tick_names=list(loop.names), records=loop.records, steps=loop.steps, plate_poses=loop.plate_poses, begin_cut_flags=flags,
        begin_cut_commanded_step=K.commanded_begin_step(flags),
        begin_cut_observed_steps=[i for i, r in enumerate(loop.steps, start=1) if getattr(r, "cut", None) is not None],
        particles=loop.particles, press_end=loop.press_end, gate=loop.gate, record_errors=loop.board_errors,
        ended_by=loop.ended_by, pose_error=loop.pose_error, pose_error_steps=loop.pose_error_steps, probes=loop.probes,
        step_readings=loop.step_reads, step_read_errors=loop.step_read_errors,
    )


def make_ports(*, capture, knife_pose, tool_pose, apply_targets, sim_step, coupler, solver, board, left, right, joint_map, probe_step=None,
               step_readings=None):
    """The loop's Ports for the T2 run: the T1 closures it calls, the reads it makes (the joints and the board), the solver's particles,
    and the physics step (t2_physics_step.make_physics_step).

    Args:
        capture, knife_pose, apply_targets: the T1 closures (capture(with_convergence), knife_pose(), apply_targets(target)).
        tool_pose: T1's tool_pose(robot); the loop asks for a side, and this maps it to the robot.
        sim_step: one physics step (og.sim.step_physics). coupler: the step coupler. solver: the MPM solver (positions()).
        board: the board object (get_position_orientation()). left, right: the arms (get_joint_positions()).
        joint_map: (dL, dR, arm, jaw, gear_m_per_rad): T1's joint indices of each arm, the arm's joint names, the jaw's joint name, and the
            gear's metres per radian. The reads are T1's expressions (the tick body's 1795-1803).
    """
    dL, dR, arm, jaw, gear_m_per_rad = joint_map
    robots = {"left": left, "right": right}

    def read_joints():
        qL = [float(left.get_joint_positions().float()[dL[n]]) for n in arm]
        qR = [float(right.get_joint_positions().float()[dR[n]]) for n in arm]
        gL = float(left.get_joint_positions().float()[dL[jaw]]) / gear_m_per_rad
        gR = float(right.get_joint_positions().float()[dR[jaw]]) / gear_m_per_rad
        return JointRead(np.array(qL), np.array(qR), gL, gR)

    def read_q16():
        j = read_joints()
        return np.concatenate([j.qL, [j.gL], j.qR, [j.gR]])

    def tool_by_side(side):
        return tool_pose(robots[side])

    def board_pose():
        pos, quat = board.get_position_orientation()
        return np.array([float(v) for v in pos]), np.array([float(v) for v in quat])

    def particle_positions():
        return solver.positions()

    return Ports(capture=capture, read_joints=read_joints, tool_pose=tool_by_side, knife_pose=knife_pose, board_pose=board_pose,
                 physics_step=PS.make_physics_step(apply_targets, sim_step, coupler, read_q16=read_q16),
                 particle_positions=particle_positions, probe_step=probe_step, step_readings=step_readings)


def step_targets(start, tgt, steps_per_tick=STEPS_PER_TICK):
    """The physics steps' targets of one tick: step s (1-based) at start + (s / steps_per_tick) (tgt - start), so the last step reaches tgt.

    This is T1's interpolation, the one formula the loop uses for its steps, and the plan's per-step gap uses too (t2_two_arm_gap).
    Returns (steps_per_tick, len(tgt)).
    """
    start = np.asarray(start, dtype=float)
    tgt = np.asarray(tgt, dtype=float)
    return np.array([start + (s / steps_per_tick) * (tgt - start) for s in range(1, steps_per_tick + 1)])


def plan_phases(names):
    """The phases of a planned run, from the plan's tick names: each run of one name as (code, name, n_ticks), in order.

    The code is the run's index (the plan has no T1 codes). Every phase has a whole number of ticks, so the loop runs them as planned
    phases; a press (a phase with no length) is not made here.
    """
    return tuple((i, name, len(list(group))) for i, (name, group) in enumerate(itertools.groupby(names)))


def press_locals_from_plan(phases, rows):
    """T1's press-plan locals, from the T2 plan (v1_plan's phases and rows), as the copy's outside lines read them.

    hold0: the first row of the S0 phase (the command the ports hold while the arms settle; 16 entries). clean, exe, dart: the plan's per-phase
    rows of plan_rows, each a dict keyed by phase code: clean and exe are the phase's rows, dart is zeros of the same shape (a press-free plan
    has no dart offset).

    Raises:
        ValueError: the plan has no S0 phase.
    """
    codes = {name: code for code, name, _n in phases}
    if "S0" not in codes:
        raise ValueError("the plan has no S0 phase (its first row is the hold command)")
    hold0 = np.array(rows[codes["S0"]][0][0], dtype=float)
    clean = {code: block[0] for code, block in rows.items()}
    exe = {code: block[1] for code, block in rows.items()}
    dart = {code: block[2] for code, block in rows.items()}
    return hold0, clean, exe, dart


def plan_rows(rows, names):
    """The planned rows of each phase of plan_phases: {code: (clean, exec, dart)}, the run's own rows, clean = exec, dart zeros.

    Raises:
        ValueError: the rows and the names do not have the same number of ticks.
    """
    rows = np.asarray(rows, dtype=float)
    if rows.shape[0] != len(names):
        raise ValueError(f"the rows have {rows.shape[0]} ticks and the names {len(names)}")
    out, start = {}, 0
    for code, _name, n in plan_phases(names):
        block = rows[start:start + n].copy()
        out[code] = (block, block.copy(), np.zeros_like(block))
        start += n
    return out


def v1_rows(robot, T_knife, corner=64, variant="top", v_cut_m_s=None):
    """The V1 run's planned rows and tick names: the pinned plan's rows at the cut speed (t2_knife_path.plan_rows_for_speed; 30 mm/s is
    the plan's own). Returns (rows (T, 16), names (T,))."""
    import t2_knife_path as KP
    import t2_layout as L

    if v_cut_m_s is None:
        v_cut_m_s = KP.V_CUT_DEFAULT_M_S
    rows, names = L.load_plan_rows(corner, variant)
    return KP.plan_rows_for_speed(rows, names, v_cut_m_s, robot=robot, T_knife=T_knife)


def v1_plan(robot, T_knife, corner=64, variant="top", v_cut_m_s=None):
    """The V1 run's phases and rows, as planned phases with no press (plan_phases, plan_rows) of v1_rows. Returns (phases, rows)."""
    rows, names = v1_rows(robot, T_knife, corner, variant, v_cut_m_s)
    return plan_phases(names), plan_rows(rows, names)
