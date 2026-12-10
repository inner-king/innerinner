# SPDX-License-Identifier: Apache-2.0
"""The ElRobot's knife motions, planned whole, retimed within the joint speed limit, and then run (pure: numpy, scipy and elrobot_retime).

tofu_og_cut.move_knife and cook make each pose as they go. On the ElRobot a unit of motion is first planned as the list of knife poses it
will command, one per physics step; the list is retimed (elrobot_retime.retime_segment), its bottoms are held on a policy tick
(pad_to_tick), and only then executed. The executed poses are the planned ones, and the online IK solves each from the joints the previous
step left: the chain the retiming solved (tests/test_elrobot_path.py checks the two).

Units: one move_knife call is one unit (home, lift, approach); one cook call is one unit (stroke, slide, after); a dice's new direction
turns by one of turn_candidates' three, the first that retimes within the cap (retime_turn), then settles. A single cook's lift after
it is not retimed (the end lift), but it is planned here too. Bottoms: a dice stroke's rests and slide (from its segments); a single
cook's poses at its lowest height. Only the bottoms are held on the tick; every other pose may be retimed.

Every unit starts from the knife pose last **commanded** (start_pose: the hand command times the knife in the hand), not from the
measured knife. The drives lag the command (kd/kp 62.5 ms); a unit started from the lagging measured pose made the command jump back by
the lag (17-29 mm in one step in the D3 smoke, df108ef), the IK with it (0.31 rad in one step), and the next lag larger. The placement
rule's path is the commanded one too.
"""

import hashlib
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import elrobot_retime as R
import elrobot_timing as TM

#: how far above the lowest height a single cook's pose may be and still count as a bottom [m] (hand value)
BOTTOM_TOL_M = 0.5e-3


@dataclass
class Plan:
    """One unit: its knife poses (world, one per step) and what each one is."""

    poses: np.ndarray  # (N, 4, 4)
    labels: list  # the phase of each pose (a hold: "hold")
    times: np.ndarray  # the trajectory's time of each pose [s] (a hold: the time it holds)
    traj: np.ndarray  # (N,) bool: a sample of the trajectory (the cook's traj_t record); holds and the settle are not
    frozen: np.ndarray  # (N,) bool: a bottom (not retimed; held on the tick)
    index: np.ndarray  # (N,) the pose's index in the unretimed unit (a hold: the index of the pose it holds)
    hovers: list = field(default_factory=list)  # per bottom: the index of the hover the descent starts from


class PlanRejected(RuntimeError):
    """A unit that cannot run within the rules (speed, bottoms, the time cap, a tick hold). ``reason`` is the rule's name."""

    def __init__(self, name, reason):
        super().__init__(f"{name}: {reason}")
        self.name, self.reason = name, reason


def rotation_angle(Ra, Rb):
    """The angle between two rotations [rad] (move_knife's rotation_deg, in radians)."""
    c = (np.trace(np.asarray(Ra).T @ np.asarray(Rb)) - 1.0) / 2.0
    return math.acos(min(1.0, max(-1.0, float(c))))


def _plan(poses, labels, times, traj=None, frozen=None, index=None, hovers=None):
    poses = np.asarray(poses, dtype=float).reshape(-1, 4, 4)
    n = len(poses)
    return Plan(poses=poses, labels=list(labels), times=np.asarray(times, dtype=float),
                traj=np.zeros(n, bool) if traj is None else np.asarray(traj, bool),
                frozen=np.zeros(n, bool) if frozen is None else np.asarray(frozen, bool),
                index=np.arange(n) if index is None else np.asarray(index, int),
                hovers=[] if hovers is None else list(hovers))


def move_plan(K0, K_target, *, dt, speed, ang_speed, settle, phase):
    """The poses of tofu_og_cut.move_knife: a minimum-jerk path from K0 to K_target (at least 0.5 s, the slower of the speed and the turn
    rate), then ``settle`` s holding K_target. The first pose is one step along the path, as in move_knife."""
    K0, K_target = np.asarray(K0, float), np.asarray(K_target, float)
    dist = float(np.linalg.norm(K_target[:3, 3] - K0[:3, 3]))
    ang = rotation_angle(K0[:3, :3], K_target[:3, :3])
    T = max(0.5, dist / speed, ang / ang_speed)
    n = int(math.ceil(T / dt))
    poses = [R._piece(K0, K_target, R._min_jerk(i / n)) for i in range(1, n + 1)]
    holds = [K_target.copy() for _ in range(int(round(settle / dt)))]
    times = [i * dt for i in range(1, n + 1)] + [n * dt] * len(holds)
    labels = [phase] * (n + len(holds))  # move_knife's settle holds keep the move's phase
    return _plan(poses + holds, labels, times)


def bottoms_of(traj, lead, dt, n):
    """The bottoms of a stroke trajectory on its sample grid (sample i is at trajectory time i * dt + lead): the samples held at each bottom
    (from the end of its downward stroke to the start of the lift: its rests and slide), and for each bottom the sample of the hover that the
    descent starts from (the last sample at or before the stroke's start)."""
    segs = traj.segments
    taus = np.arange(n + 1) * dt + lead
    frozen = np.zeros(n + 1, bool)
    hovers = []
    for j, s in enumerate(segs):
        if not s.begins_cut:
            continue
        up = next((m for m in range(j + 1, len(segs)) if segs[m].p1[2] > segs[m].p0[2] + 1e-12), None)
        if up is None:
            raise ValueError("a downward stroke has no lift after it")
        frozen |= (taus >= segs[j].t1) & (taus < segs[up].t0)
        before = np.nonzero(taus <= s.t0 + 1e-12)[0]
        hovers.append(int(before[-1]) if before.size else -1)  # -1: no sample before the descent (it began with the approach)
    return frozen, hovers


def stroke_plan(traj, to_world, *, dt, lead, after, bottoms, K_now):
    """The poses of tofu_og_cut.cook: the knife now (``K_now``, the approach's end: the hover the cut starts from), then the trajectory's
    knife pose at every step (time i * dt, pose at i * dt + lead), then ``after`` s holding its end. ``bottoms``: the dice's strokes, whose
    bottoms are the segments' rests and slide (bottoms_of); otherwise a single cook's bottom is its lowest height (within BOTTOM_TOL_M).
    The hover of each bottom is the last pose before its descent; the leading pose when no sample precedes it."""
    n = int(math.ceil(traj.duration / dt))
    cut_t = traj.cut_times[0]
    poses = [np.asarray(K_now, float).copy()]
    labels, times, traj_flags = ["hover"], [0.0], [False]
    for i in range(n + 1):
        t = i * dt
        poses.append(to_world(traj.state(t + lead)[0]))
        labels.append("hover" if t < cut_t else "stroke")
        times.append(t)
        traj_flags.append(True)
    K_end = to_world(traj.state(traj.duration)[0])
    holds = int(round(after / dt))
    poses += [K_end.copy() for _ in range(holds)]
    labels += ["after"] * holds
    times += [traj.duration] * holds
    traj_flags += [False] * holds
    if bottoms:
        frozen_s, hovers_s = bottoms_of(traj, lead, dt, n)
    else:
        z = np.array([p[2, 3] for p in poses[1: n + 2]])
        frozen_s, hovers_s = z <= z.min() + BOTTOM_TOL_M, [-1]
    frozen = np.concatenate([[False], frozen_s, np.zeros(holds, bool)])
    hovers = [1 + h if h >= 0 else 0 for h in hovers_s]  # the leading pose is index 0
    return _plan(poses, labels, times, traj=traj_flags, frozen=frozen, hovers=hovers)


def _with_holds(plan, padded):
    """The plan with the holds pad_to_tick put in: after pose i, when the padded path's count after it is the hold's start."""
    at = dict(padded)
    out = {"poses": [], "labels": [], "times": [], "traj": [], "frozen": [], "index": []}
    emitted = 0
    for i in range(len(plan.poses)):
        def put(pose, label, time, traj, frozen, index):
            out["poses"].append(pose)
            out["labels"].append(label)
            out["times"].append(time)
            out["traj"].append(traj)
            out["frozen"].append(frozen)
            out["index"].append(index)
        put(plan.poses[i], plan.labels[i], plan.times[i], plan.traj[i], plan.frozen[i], plan.index[i])
        emitted += 1
        for _ in range(at.get(emitted, 0)):
            put(plan.poses[i], "hold", plan.times[i], False, False, plan.index[i])
            emitted += 1
    return _plan(out["poses"], out["labels"], out["times"], traj=out["traj"], frozen=out["frozen"], index=out["index"])


class ElRobotPlanner:
    """The motion units of one run: a move, a cook, a dice's turn; each planned, retimed and run, and recorded.

    ``solve_E(q_prev, E_world)`` is the online IK's step: the joints for a hand target from the joints before it (the warm start).
    """

    def __init__(self, solve_E, *, f=R.F_DEFAULT, window=R.WINDOW_DEFAULT, cap_s=R.CAP_S_DEFAULT, v_limit=R.JOINT_SPEED_LIMIT_RAD_S,
                 budget_s=None):
        self.solve_E = solve_E
        self.budget_s = None if budget_s is None else float(budget_s)  # the episode's plan budget [s]; None: no budget (the Franka's, the tools')
        self.refused = None  # the episode's refusal for its planning time (elrobot_timing.refusal), set when the budget ran out in a unit
        self.f, self.window, self.cap_s, self.v_limit = float(f), int(window), float(cap_s), float(v_limit)
        self.records = []
        self.skip_next_move = False  # set by a single cook: its lift after it is the end lift, not retimed
        self._unretimed = False  # the move now taken is that end lift
        self.last = None  # the latest unit's retime result and final plan (for the tests)
        self.gate = None  # elrobot_self_eye.UnitGate (the dice): each unit is measured before it runs, and a refused one raises

    # ---- the plan budget

    def deadline(self, run):
        """The clock reading (time.perf_counter) at which the episode's plan budget runs out: the budget less the ``plan_s`` the episode has
        spent so far (the run's EpisodeTiming, which every planning step adds to and which starts at 0 with each episode). None without a
        budget. A run that keeps no timing (the setup's move to home0) gets the whole budget."""
        if self.budget_s is None:
            return None
        timing = getattr(run, "timing", None)
        return TM.deadline_after(self.budget_s, 0.0 if timing is None else timing.parts["plan_s"])

    def _exceeded(self, run, since, unit, phase, err):
        """The budget ran out in a unit's planning: the time spent counts, the refusal is kept for the episode's record, and the error goes on
        (the runner closes the episode and takes the next seed)."""
        self._planned(run, since)
        timing = getattr(run, "timing", None)
        spent = time.perf_counter() - since if timing is None else timing.parts["plan_s"]
        self._refuse(unit, phase, err, spent)

    def _refuse(self, unit, phase, err, spent):
        self.refused = TM.refusal(self.budget_s, spent, unit, phase, err.where)
        raise err

    # ---- the units

    def reset(self):
        """Forgets an episode that stopped part way: the pending end lift is not the next episode's first move."""
        self.skip_next_move, self._unretimed = False, False

    def take_move_unit(self):
        """Every move_knife is the planner's (so it starts from the command); the end lift after a single cook is planned but not retimed
        (the flag is taken once)."""
        self._unretimed, self.skip_next_move = self.skip_next_move, False
        return True

    @staticmethod
    def start_pose(run, K_in_E):
        """The knife pose a unit starts from: the last hand command (``run.cmd``) times the knife in the hand; the measured knife only
        before anything was commanded (or on a run that keeps no command)."""
        E = getattr(run, "cmd", None)
        if E is None:
            return run.knife_pose()
        return np.asarray(E, float) @ np.asarray(K_in_E, float)

    def move(self, run, K_in_E, K_target, gripper, *, speed, ang_speed, settle, phase):
        K0 = self.start_pose(run, K_in_E)
        plan = move_plan(K0, K_target, dt=run.dt, speed=speed, ang_speed=ang_speed, settle=settle, phase=phase)
        if self._unretimed:  # the end lift: run as planned (it leaves the food), recorded as not retimed
            self._unretimed = False
            E_in_K = np.linalg.inv(np.asarray(K_in_E, float))
            self._check(run, phase, plan, E_in_K, end_lift=True)
            self.records.append({"phase": phase, "candidate": None, "retimed": False, "original_steps": len(plan.poses),
                                 "new_steps": len(plan.poses), "added_s": 0.0, "holds": [], "bottoms": []})
            self._execute(run, plan, E_in_K, gripper, False)
        else:
            self._run(run, phase, plan, K_in_E, gripper)
        return {"duration_s": len(plan.poses) * run.dt,
                "distance_m": float(np.linalg.norm(np.asarray(K_target, float)[:3, 3] - K0[:3, 3]))}

    def cook(self, run, K_in_E, traj, W, *, lead, after, gripper, to_world, bottoms, name="stroke"):
        plan = stroke_plan(traj, lambda p: to_world(p, W), dt=run.dt, lead=lead, after=after, bottoms=bottoms,
                           K_now=self.start_pose(run, K_in_E))
        self.skip_next_move = not bottoms
        self._run(run, name, plan, K_in_E, gripper, trajectory=True)

    def turn(self, run, K_in_E, target, *, lift_m, speed, ang_speed, rest_s, settle, gripper, name="turn", use_lift_turn=True):
        """A dice's new direction: the turn from the knife's pose now to ``target``, by the first of turn_candidates that retimes
        within the cap (retime_turn), then ``settle`` s at the target. ``use_lift_turn`` False leaves the "lift_turn" candidate out (the
        knife height cap leaves it no room to rise: elrobot_zcap.turn_lift); its rise is then passed as 0."""
        t_plan = time.perf_counter()
        E_in_K = np.linalg.inv(np.asarray(K_in_E, float))
        cands = R.turn_candidates(self.start_pose(run, K_in_E), target, lift_m=lift_m if use_lift_turn else 0.0, dt=run.dt, speed_m_s=speed,
                                  ang_speed_rad_s=ang_speed, rest_s=rest_s)
        if not use_lift_turn:
            cands = [c for c in cands if c[0] != "lift_turn"]
        q0 = np.asarray(run.arm.q_prev, float)
        try:
            chosen, results = R.retime_turn(cands, q0, self._solve_K(E_in_K), dt=run.dt, v_limit=self.v_limit, cap_s=self.cap_s,
                                            f=self.f, window=self.window, deadline=self.deadline(run))
        except TM.PlanBudgetExceeded as err:
            self._exceeded(run, t_plan, name, "turn_candidates", err)
        if chosen is None:
            raise PlanRejected(name, "no turn candidate within the cap")
        poses, labels, original, added, before, after_ = [], [], 0, 0.0, [], []
        for (label, phase_poses), res in zip(dict(cands)[chosen], results):
            original += len(phase_poses)
            poses += list(res.poses)
            labels += [label] * len(res.poses)
            added += res.added_s
            before.append(float(np.max(res.max_speed_before)))
            after_.append(float(np.max(res.max_speed_after)))
        holds = int(round(settle / run.dt))
        poses += [np.asarray(target, float).copy() for _ in range(holds)]
        labels += ["hold"] * holds
        plan = _plan(poses, labels, [0.0] * len(poses))
        self._planned(run, t_plan)
        self._check(run, name, plan, E_in_K)
        self.records.append({"phase": name, "candidate": chosen, "lift_turn_m": round(float(lift_m), 9) if use_lift_turn else None,
                             "original_steps": original, "new_steps": len(poses) - holds, "added_s": round(added, 6),
                             "speed_before_max": round(max(before), 6), "speed_after_max": round(max(after_), 6), "holds": [holds] if holds else [], "bottoms": []})
        self._execute(run, plan, E_in_K, gripper, False)

    # ---- the rest

    def _solve_K(self, E_in_K):
        return lambda q, K: self.solve_E(q, np.asarray(K, float) @ E_in_K)

    def _run(self, run, name, plan, K_in_E, gripper, *, trajectory=False):
        t_plan = time.perf_counter()
        E_in_K = np.linalg.inv(np.asarray(K_in_E, float))
        q0 = np.asarray(run.arm.q_prev, float)
        original = len(plan.poses)
        if plan.frozen.any():
            bottom_starts = [int(i) for i in range(1, len(plan.frozen)) if plan.frozen[i] and not plan.frozen[i - 1]]
            if bottom_starts and bottom_starts[0] == 0:
                raise PlanRejected(name, "a bottom at the first pose")
        try:
            res = R.retime_segment(plan.poses, q0, self._solve_K(E_in_K), run.dt, self.v_limit, f=self.f, window=self.window,
                                   frozen=plan.frozen if plan.frozen.any() else None, cap_s=self.cap_s, deadline=self.deadline(run))
        except TM.PlanBudgetExceeded as err:
            self._exceeded(run, t_plan, name, "retime", err)
        if not res.ok:
            raise PlanRejected(name, res.reason)
        idx = np.asarray(res.index, int)
        frozen_new = np.asarray(res.frozen, bool) if res.frozen is not None else np.zeros(len(idx), bool)
        retimed = _plan(res.poses, [plan.labels[i] for i in idx], plan.times[idx], traj=plan.traj[idx], frozen=frozen_new,
                        index=plan.index[idx])
        holds = []
        if retimed.frozen.any():
            hover_new = [int(np.nonzero(idx == h)[0][-1]) for h in plan.hovers]
            try:
                padded_poses, padded = R.pad_to_tick(retimed.poses, retimed.frozen, run.k + 1, run.every, hover_new)
            except R.PadError as e:
                raise PlanRejected(name, f"tick hold: {e}")
            retimed = _with_holds(retimed, padded)
            holds = [c for _, c in padded]
        bottoms = []
        for s in (i for i in range(len(retimed.frozen)) if retimed.frozen[i] and (i == 0 or not retimed.frozen[i - 1])):
            length = 0
            while s + length < len(retimed.frozen) and retimed.frozen[s + length]:
                length += 1
            bottoms.append([int(s), int(length)])
        self._planned(run, t_plan)
        self._check(run, name, retimed, E_in_K)  # the final poses, with the tick's holds: what is run
        self.records.append({"phase": name, "candidate": None, "original_steps": original, "new_steps": len(retimed.poses),
                             "added_s": round(float(res.added_s), 6),
                             "speed_before_max": round(float(np.max(res.max_speed_before)), 6),
                             "speed_after_max": round(float(np.max(res.max_speed_after)), 6),
                             "holds": holds, "bottoms": bottoms, "passes": int(res.passes)})
        self.last = {"result": res, "plan": retimed, "q0": q0, "k0": run.k + 1}  # k0: the step count of the unit's first pose
        self._execute(run, retimed, E_in_K, gripper, trajectory)

    @staticmethod
    def _planned(run, since, inside=None):
        """Adds a unit's planning time to the episode's plan_s (elrobot_timing), and to its ``inside`` share, on a run that keeps one."""
        timing = getattr(run, "timing", None)
        if timing is not None:
            seconds = time.perf_counter() - since
            timing.add("plan_s", seconds)
            if inside is not None:
                timing.add(inside, seconds)

    def _check(self, run, name, plan, E_in_K, *, end_lift=False):
        """Before a unit runs: the gate measures the hand targets _execute will send, from the joints the arm's solver holds now."""
        if self.gate is None:
            return
        since = time.perf_counter()
        try:
            self.gate.check(name, [K @ E_in_K for K in plan.poses], plan.labels, np.asarray(run.arm.q_prev, float).copy(),
                            end_lift=end_lift)
        finally:
            self._planned(run, since, "self_eye_s")
        # the check cannot be cut short, so the budget can run out inside it: the unit is then not run (a unit under the bar was refused above)
        timing = getattr(run, "timing", None)
        try:
            TM.check_deadline(self.deadline(run), "self_eye")
        except TM.PlanBudgetExceeded as err:
            self._refuse(name, "self_eye_check", err, 0.0 if timing is None else timing.parts["plan_s"])

    @staticmethod
    def _execute(run, plan, E_in_K, gripper, trajectory):
        for j in range(len(plan.poses)):
            K = plan.poses[j]
            run.phase = plan.labels[j]
            extra = None
            if trajectory and plan.traj[j]:
                run.hud = f"cook's stroke   t {plan.times[j]:4.2f} s"
                extra = {"traj_t": float(plan.times[j])}
            run.step(K @ E_in_K, gripper, K_cmd=K, extra=extra)

    def take_records(self):
        out, self.records = self.records, []
        return out


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup_record():
    """The retiming's settings and the sha256 of the modules that make it, for setup.json."""
    return {"f": R.F_DEFAULT, "window": R.WINDOW_DEFAULT, "cap_s": R.CAP_S_DEFAULT, "v_limit": R.JOINT_SPEED_LIMIT_RAD_S,
            "hold_clearance_m": R.HOVER_CLEARANCE_M, "bottom_tol_m": BOTTOM_TOL_M,
            "modules": {"elrobot_retime.py": _sha256(R.__file__), "elrobot_path.py": _sha256(__file__)}}
