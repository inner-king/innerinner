# SPDX-License-Identifier: Apache-2.0
"""Joint-speed retiming of the ElRobot's knife path (pure numpy and scipy; no simulator, no warp, no torch).

The path is a list of knife poses, one per physics step. Solved by the arm's inverse kinematics, some steps need a joint faster than the arm
can turn (the research 3 placement v6 at 120 Hz: 5.16 rad/s against 4.71, at a wrist singularity [estimated]). Retiming adds physics steps
where they are needed, with the path's order and shape unchanged, until every joint is within f times its limit.

The rules (the coordinator's, retime brief):

1. Solve the path with the IK, each pose from the one before (the warm start).
2. For each transition, r = max over joints of |dq| / (dt f v). The transition gets n = max(1, ceil(largest r within +-window steps)) pieces.
3. Each transition is cut into n pieces: position linear, rotation by the shortest turn. The original poses stay in order.
4. Solve again. A violation starts again from 2, at most max_passes times; a violation that remains is an IK branch jump ("ik_discontinuity").

A bottom (a rest or a slide at the board) is frozen: it is never retimed, so a violation on one is refused ("bottom_speed"). Each bottom must start
on a tick boundary: pad_to_tick holds the hover before the descent. A phase that adds more than cap_s is refused ("added_time"). A turn
(retime_turn) takes the first of its candidates that passes within the cap; if none does, it is rejected.

The IK step is passed in (``solve(q_prev, pose) -> q``), so the generator's solve_tool_pose and the research's sweep are the same function.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

import elrobot_timing as TM

#: The ElRobot's arm joint speed limit [rad/s]: the URDF's joint velocity (scripts/elrobot/import_elrobot.py, lines 245-246).
JOINT_SPEED_LIMIT_RAD_S = 4.71
#: The share of the limit the retimed path may use [hand].
F_DEFAULT = 0.85
#: The window, in physics steps either side of a transition, over which the largest ratio sets its pieces [hand].
WINDOW_DEFAULT = 5
#: The most re-solve and re-cut passes [hand].
MAX_PASSES = 8
#: The most time a phase may add [s] [hand].
CAP_S_DEFAULT = 1.0


@dataclass
class RetimeResult:
    """A retimed phase: its poses, the joints, the original index of each pose, the time added, and the speeds before and after."""

    poses: np.ndarray
    q: np.ndarray
    index: np.ndarray
    added_s: float
    max_speed_before: np.ndarray
    max_speed_after: np.ndarray
    passes: int
    ok: bool
    reason: str = None  # None when ok; "bottom_speed", "ik_discontinuity" or "added_time" otherwise
    frozen: np.ndarray = None  # the bottoms, per pose of the retimed path


def _limits(v_limit):
    return np.broadcast_to(np.asarray(v_limit, dtype=float), (7,)).copy()


def _solve(poses, q0, solve, deadline=None):
    q = np.empty((len(poses), 7))
    prev = np.asarray(q0, dtype=float).reshape(7)
    for i, pose in enumerate(poses):
        prev = np.asarray(solve(prev, pose), dtype=float).reshape(7)
        q[i] = prev
        TM.check_deadline(deadline, "retime_segment")  # the plan budget: after each pose
    return q


def _speeds(q, dt):
    """The joint speed of each transition [rad/s] (shape (N-1, 7))."""
    return np.abs(np.diff(q, axis=0)) / float(dt)


def _ratios(q, dt, f, v):
    """r per transition: the largest joint's speed over f times its limit (above 1 is a violation)."""
    if len(q) < 2:
        return np.zeros(0)
    return np.max(np.abs(np.diff(q, axis=0)) / (float(dt) * float(f) * v), axis=1)


def _pieces(r, window, frozen):
    """The number of pieces for each pose: index 0 has none; pose t+1 takes max(1, ceil(largest r within +-window of t)), and 1 when
    the transition is a bottom's (frozen)."""
    n = np.ones(len(r) + 1, dtype=int)
    for t in range(len(r)):
        if frozen[t] or frozen[t + 1]:
            continue
        lo, hi = max(0, t - window), min(len(r), t + window + 1)
        n[t + 1] = max(1, int(math.ceil(float(np.max(r[lo:hi])))))
    return n


def _piece(P0, P1, s):
    """The pose a fraction s of the way from P0 to P1: position linear, rotation by the shortest turn."""
    out = np.eye(4)
    rel = Rotation.from_matrix(P0[:3, :3].T @ P1[:3, :3]).as_rotvec()
    out[:3, :3] = P0[:3, :3] @ Rotation.from_rotvec(s * rel).as_matrix()
    out[:3, 3] = (1.0 - s) * P0[:3, 3] + s * P1[:3, 3]
    return out


def _subdivide(poses, index, frozen, n):
    """Each transition i is cut into n[i] pieces; the piece that ends it is the pose itself (not re-interpolated)."""
    out, out_index, out_frozen = [poses[0].copy()], [index[0]], [frozen[0]]
    for i in range(1, len(poses)):
        for k in range(1, n[i] + 1):
            pose = poses[i].copy() if k == n[i] else _piece(poses[i - 1], poses[i], k / n[i])
            out.append(pose)
            out_index.append(index[i])
            out_frozen.append(frozen[i])
    return np.asarray(out), np.asarray(out_index, dtype=int), np.asarray(out_frozen, dtype=bool)


def retime_segment(poses, q0, solve, dt, v_limit, *, f=F_DEFAULT, window=WINDOW_DEFAULT, max_passes=MAX_PASSES, frozen=None,
                   cap_s=CAP_S_DEFAULT, deadline=None):
    """Retimes one phase (rules 1 to 4). ``frozen`` marks the bottoms (per pose): they are not retimed, and a violation on one is refused.
    ``deadline`` (a time.perf_counter reading, None: none) is the plan budget's end: the call, every pass and every pose checks it
    (elrobot_timing.PlanBudgetExceeded); without one the result is what it was.

    Returns a RetimeResult; ``ok`` is False when the phase cannot be retimed within the rules, with the reason.
    """
    poses = np.asarray(poses, dtype=float)
    N = len(poses)
    frz = np.zeros(N, dtype=bool) if frozen is None else np.asarray(frozen, dtype=bool).reshape(N)
    v = _limits(v_limit)
    TM.check_deadline(deadline, "retime_segment")  # the plan budget: before the first pose
    q0_speed = _solve(poses, q0, solve, deadline) if N >= 2 else np.zeros((N, 7))
    before = np.max(_speeds(q0_speed, dt), axis=0) if N >= 2 else np.zeros(7)
    cur, index, cur_frz = poses, np.arange(N), frz
    passes, reason = 0, None
    while True:
        TM.check_deadline(deadline, "retime_segment")  # the plan budget: before each pass (time passes between passes too)
        q = _solve(cur, q0, solve, deadline)
        r = _ratios(q, dt, f, v)
        if r.size == 0 or float(np.max(r)) <= 1.0:
            break
        violating = np.where(r > 1.0)[0]
        if np.any(cur_frz[violating] | cur_frz[violating + 1]):
            reason = "bottom_speed"
            break
        if passes == max_passes:
            reason = "ik_discontinuity"
            break
        n = _pieces(r, window, cur_frz)
        added = (float(np.sum(n[1:] - 1)) + (len(cur) - N)) * float(dt)
        if added > cap_s:
            reason = "added_time"
            break
        cur, index, cur_frz = _subdivide(cur, index, cur_frz, n)
        passes += 1
    after = np.max(_speeds(q, dt), axis=0) if len(q) >= 2 else np.zeros(7)
    return RetimeResult(poses=cur, q=q, index=index, added_s=(len(cur) - N) * float(dt), max_speed_before=before,
                        max_speed_after=after, passes=passes, ok=reason is None, reason=reason, frozen=cur_frz)


class PadError(ValueError):
    """A hover that cannot hold a bottom: not before it, or less than HOVER_CLEARANCE_M above it, or a bottom with no hover before it."""


#: The hover before a descent must be at least this far above the bottom [m] (hand value).
HOVER_CLEARANCE_M = 0.010


def bottom_starts(frozen):
    """The indices where a bottom (a run of frozen poses) starts, and where it ends (its last frozen index)."""
    frz = np.asarray(frozen, dtype=bool)
    starts, ends = [], []
    for i in range(len(frz)):
        if frz[i] and (i == 0 or not frz[i - 1]):
            starts.append(i)
        if frz[i] and (i + 1 == len(frz) or not frz[i + 1]):
            ends.append(i)
    return starts, ends


def pad_to_tick(poses, frozen, k0, every, hover_at, *, clearance_m=HOVER_CLEARANCE_M):
    """Holds the hover before each bottom's descent so that the bottom starts on a tick boundary (physics step % every == 0).

    ``hover_at`` gives, for each bottom in order, the index of the hover pose the descent starts from (the caller knows it: the last pose
    before the descent, e.g. the cut's start in the knife trajectory). The hold is that pose repeated, placed right after it, so the descent
    still starts from the hover. Refused (PadError): a hover not before its bottom, a hover that is not after the previous bottom, a bottom
    at the path's first pose, or a hover less than ``clearance_m`` above its bottom (a descent begun from low down would not be a descent).

    ``k0`` is the physics step index of the path's first pose. Returns (poses, padded): ``padded`` lists (index, count) for each hold, the
    index in the new path; extend_frozen gives the frozen flags of the padded path. A hold is less than one tick.
    """
    poses = np.asarray(poses, dtype=float)
    frz = np.asarray(frozen, dtype=bool).reshape(len(poses))
    starts, ends = bottom_starts(frz)
    if starts and starts[0] == 0:
        raise PadError("a bottom at the path's first pose has no hover before it")
    hover_at = [int(h) for h in np.atleast_1d(hover_at)]
    if len(hover_at) != len(starts):
        raise PadError(f"one hover per bottom: {len(starts)} bottoms, {len(hover_at)} hovers")
    last_end = -1
    for b, e, h in zip(starts, ends, hover_at):
        if not (last_end < h < b):
            raise PadError(f"hover {h} must lie between the previous bottom's end ({last_end}) and its bottom at {b}")
        drop = float(poses[h][2, 3] - poses[b][2, 3])
        if drop < clearance_m:
            raise PadError(f"hover {h} is {1e3 * drop:.3f} mm above its bottom at {b}: the brief needs at least {1e3 * clearance_m:.0f} mm")
        last_end = e
    holds, inserted = {}, 0
    for b, h in zip(starts, hover_at):
        count = (-(int(k0) + b + inserted)) % int(every)
        if count:
            holds[h] = count
            inserted += count
    out, padded = [], []
    for i in range(len(poses)):
        out.append(poses[i].copy())
        if i in holds:
            at = len(out)
            out.extend(poses[i].copy() for _ in range(holds[i]))
            padded.append((at, holds[i]))
    return np.asarray(out), padded


def extend_frozen(frozen, padded):
    """The frozen flags of a padded path (from pad_to_tick): each hold is not frozen; the other poses keep their flags, in order."""
    frz = np.asarray(frozen, dtype=bool)
    hold = set()
    for at, count in padded:
        hold.update(range(at, at + count))
    out, j = [], 0
    for i in range(len(frz) + len(hold)):
        if i in hold:
            out.append(False)
        else:
            out.append(bool(frz[j]))
            j += 1
    return np.asarray(out, dtype=bool)


def _min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def _move(P0, P1, dt, speed, ang_speed, lift=0.0):
    """One minimum-jerk move from P0 to P1 (move_knife's timing: at least 0.5 s, the slower of the speed and the turn rate); ``lift`` is
    a bump of that height [m] at the middle of the move (it returns to P1). The poses exclude P0 and include P1."""
    dist = float(np.linalg.norm(P1[:3, 3] - P0[:3, 3]))
    ang = float(Rotation.from_matrix(P0[:3, :3].T @ P1[:3, :3]).magnitude())
    T = max(0.5, dist / float(speed), ang / float(ang_speed))
    n = max(1, int(math.ceil(T / float(dt))))
    poses = []
    for i in range(1, n + 1):
        s = i / n
        pose = _piece(P0, P1, _min_jerk(s))
        pose[2, 3] += float(lift) * math.sin(math.pi * s)
        poses.append(pose)
    return poses


def turn_candidates(start, end, *, lift_m, dt, speed_m_s, ang_speed_rad_s, rest_s=0.1):
    """The candidate ways to turn the knife from ``start`` to ``end`` (both hover poses), in the order they are tried:

    - "direct": one move, at the hover height;
    - "lift_turn": one move that rises by ``lift_m`` at its middle and returns (the lift and the turn together);
    - "split45": two half turns with a rest of ``rest_s`` between them.

    Returns [(name, [(phase, poses), ...])]. The phase names are for the record.
    """
    start, end = np.asarray(start, float), np.asarray(end, float)
    mid = _piece(start, end, 0.5)
    rest = max(1, int(math.ceil(float(rest_s) / float(dt))))
    return [
        ("direct", [("turn", _move(start, end, dt, speed_m_s, ang_speed_rad_s))]),
        ("lift_turn", [("lift_turn", _move(start, end, dt, speed_m_s, ang_speed_rad_s, lift=lift_m))]),
        ("split45", [("turn_1", _move(start, mid, dt, speed_m_s, ang_speed_rad_s)), ("rest", [mid.copy() for _ in range(rest)]),
                     ("turn_2", _move(mid, end, dt, speed_m_s, ang_speed_rad_s))]),
    ]


def retime_turn(candidates, q0, solve, dt, v_limit, *, cap_s=CAP_S_DEFAULT, f=F_DEFAULT, window=WINDOW_DEFAULT, max_passes=MAX_PASSES,
                deadline=None):
    """The first candidate (name, phases) whose every phase retimes within the cap (cap_s in all, across its phases). Each phase starts
    from the joints the previous one ended at. Returns (name, [RetimeResult per phase]), or (None, None): rejected. ``deadline``: as
    retime_segment's, checked before each candidate."""
    for name, phases in candidates:
        TM.check_deadline(deadline, "retime_turn")  # the plan budget: one candidate at a time
        results, q_start, total = [], np.asarray(q0, dtype=float), 0.0
        for _, poses in phases:
            res = retime_segment(poses, q_start, solve, dt, v_limit, f=f, window=window, max_passes=max_passes, deadline=deadline,
                                 cap_s=cap_s - total)
            if not res.ok:
                results = None
                break
            results.append(res)
            total += res.added_s
            q_start = res.q[-1]
        if results is not None and total <= cap_s + 1e-12:
            return name, results
    return None, None
