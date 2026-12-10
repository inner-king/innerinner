# SPDX-License-Identifier: Apache-2.0
"""The T2 knife path (W5-2, step 5): the 'both' way of the knife, the R3b cut speed, and the knife's world pose per tick and per physics step.

The legs are built from the runner's own kinematics (arm_ik, tofu_poses, arm_poses; their sha256 equals the batch worktree that
robot/tools/plan_variants.py imported). plan_variants.py builds the same legs at 30 mm/s; the pinned plan_both.json is the check that
these legs reproduce it, and the pinned dump's R3b and R4a rows are the check of the T1 legs.

The way (design 11; the coordinator's decision 'both'):
  R1side  the joint line from zero to s60 (15 ticks); s60 = h60 moved DELTA along the knife's normal, away from the left wrist
  R2a     s60 -> s_low, straight down; R2b s_low -> h_low, straight across at LOW above the tofu top; R2c h_low -> h30, straight down
  R3      the right arm holds at h30 (3 ticks)
  R3b     h30 -> h0, straight down: the cut leg, at the speed v_cut_m_s (30 mm/s by default; 0.075 m/s for the second V1 run), then
          3 ticks holding h0
  R4a     h0 -> h30_up, straight up (10 ticks, the T1 leg)
  R4b     h30_up -> h_low_up; R4c h_low_up -> s_low_up, across; R4d s_low_up -> s60_up, straight up
  L5      the right arm holds at s60_up

Every leg but R3b runs at 30 mm/s: a leg of length L has ceil(L / 3 mm) ticks (plan_variants' rule). At 0.075 m/s, R3b's 30 mm is
ceil(30 / 7.5) = 4 ticks of 7.5 mm, and only R3b's tick count changes.

Frame: the kitchen layout's world, with the bases at x = -0.10 m (left) and +0.10 m (right) and the board top at z = -0.06 m.
The explicit begin_cut option is not here: the R2 start rule is the code lead's and reads knife_link_poses.
"""

import hashlib, os
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

import arm_ik as ik
import arm_poses
import knife_mount
import tofu_poses as tp

DT_S = 0.1  # the tick [s]: plan_variants' dt_s and the runner's tick
V_CUT_DEFAULT_M_S = 0.030  # 30 mm/s: the T1 cut speed, R3b in 10 ticks
V_CUT_SECOND_RUN_M_S = 0.075  # the second V1 run: R3b in 4 ticks of 7.5 mm
CUT_DIST_M = 0.030  # the nominal cut depth, h30 to h0 (T1's 10 ticks); cut_leg counts with the measured span instead
SIDE_MM_PER_TICK = 3.0  # 30 mm/s for every other leg (plan_variants.SPEED_MM)
R1_TICKS = 15
R3_TICKS = 3
R3B_HOLD_TICKS = 3
R4A_TICKS = 10  # the T1 leg h0 -> h30_up
L5_TICKS = 15
DELTA_M = 0.050  # the kitchen's Δ: plan_variants_meta fed8410f5e11, delta_mm 50
LOW_M = 0.001  # the kitchen's LOW: plan_variants_meta fed8410f5e11, low_mm 1
GC = 2.2028  # the right gear's command, the jaws' limit; the gear moves the jaws only, so the knife's Gripper_Base pose and the
# knife link pose do not depend on it (tests pin this)
STEPS_PER_TICK = 12  # tofu_record.KNIFE_STEPS_PER_TICK
ZERO7 = np.zeros(7)

KNIFE_FRAME = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json')
KNIFE_FRAME_SHA256 = "74e99aebf634be04cf6790d3a89348c3e3c7e372b61d3ccb37da65de9c694721"
_RIGHT_BASE = ik.BASE_WORLD_M["right"]
_LEFT_BASE = ik.BASE_WORLD_M["left"]


class KnifePathError(ValueError):
    """A speed the path cannot use, a knife mount file that differs from its pin, or a leg that does not solve."""


def cut_ticks(v_cut_m_s, dist_m=CUT_DIST_M, dt_s=DT_S):
    """The R3b tick count at a cut speed: ceil(distance / (speed x tick)). The 1e-9 guard keeps an exact quotient from rounding up."""
    if not v_cut_m_s > 0:
        raise KnifePathError(f"the cut speed must be positive, not {v_cut_m_s}")
    # The guard is needed: 0.029 m at 0.145 m/s is an exact 2 ticks, but dist / (v x dt) comes out 2.0000000000000004 in floats and
    # plain ceil would give 3 (tests pin it).
    return max(1, math.ceil(dist_m / (v_cut_m_s * dt_s) - 1e-9))


def load_t_knife(path=KNIFE_FRAME, sha256=KNIFE_FRAME_SHA256):
    """The knife mount (orthonormal, from Gripper_Base), from the file whose sha256 is pinned; any other file stops the run."""
    got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if got != sha256:
        raise KnifePathError(f"the knife frame {path} has sha256 {got}, pinned {sha256}")
    return knife_mount.load_knife_mount(path)["T"]


def _edge(robot, q, T_knife):
    """The knife edge's midpoint and the hand's rotation, in the layout world."""
    p, R = ik.hand_pose(robot, q, "right", T_knife)
    return np.asarray(p, dtype=float) + _RIGHT_BASE, np.asarray(R, dtype=float)


def _solve(robot, q_ref, p, R, T_knife):
    q, res_mm, res_rad, _ = ik.solve(robot, q_ref, p, R, "right", T_knife)
    return np.asarray(q, dtype=float)


def _leg(robot, q0, q1, T_knife, mm_per_tick=SIDE_MM_PER_TICK):
    """A straight leg at mm_per_tick, ticks = ceil(length / mm_per_tick) (plan_variants.leg)."""
    length_mm = 1000 * np.linalg.norm(_edge(robot, q1, T_knife)[0] - _edge(robot, q0, T_knife)[0])
    n = max(1, math.ceil(length_mm / mm_per_tick))
    return _vertical(robot, q0, q1, T_knife, n)


def _vertical(robot, q0, q1, T_knife, n):
    leg = tp.vertical_leg(robot, q0, q1, T_knife, n)
    if not leg["ok"]:
        raise tp.PoseSolveError(f"the knife leg of {n} ticks does not solve on the vertical path: the largest residual "
                                f"{float(np.max(leg['res_mm'])):.4f} mm, the largest step {leg['max_step_deg']:.3f} deg")
    return np.asarray(leg["q"], dtype=float)


def cut_span_m(robot, h30, h0, T_knife):
    """The knife edge's distance from h30 to h0, measured from the poses (the layout's is 29.948 mm, not the nominal 30 mm)."""
    return float(np.linalg.norm(_edge(robot, h0, T_knife)[0] - _edge(robot, h30, T_knife)[0]))


def cut_leg(robot, h30, h0, T_knife, v_cut_m_s=V_CUT_DEFAULT_M_S):
    """R3b's motion: h30 to h0 in ceil(measured span / (speed x tick)) ticks, evenly spaced along the knife's straight line; the last tick is h0."""
    n = cut_ticks(v_cut_m_s, cut_span_m(robot, h30, h0, T_knife))
    return _vertical(robot, np.asarray(h30, float), np.asarray(h0, float), T_knife, n)


def _away_dir(robot, h60, left_q7, left_gear, T_knife):
    """The knife's normal (horizontal part, the y axis of the hand) turned away from the left wrist's Gripper_Base, at h60."""
    p, R = _edge(robot, h60, T_knife)
    Gl = arm_poses.arm_link_poses(robot, left_q7, left_gear, _LEFT_BASE)[ik.GRIPPER_LINK]
    n = R[:, 1].copy()
    n[2] = 0.0
    n /= np.linalg.norm(n)
    return n if n @ (p - Gl[:3, 3]) > 0 else -n


def knife_segments(robot, T_knife, poses, left_q7, left_gear, *, v_cut_m_s=V_CUT_DEFAULT_M_S, delta_m=DELTA_M, low_m=LOW_M,
                   l5_ticks=L5_TICKS):
    """The right arm's rows of the 'both' way, one segment per phase.

    Args:
        robot: an elrobot_kin.Robot.
        T_knife: the knife mount (load_t_knife()).
        poses: dict of the right arm's joints (7,) at "h60", "h30", "h0", "h30_up", "h60_up" (the pinned plan's poses).
        left_q7, left_gear: the left arm's joints and gripper while the knife moves (it holds through R1; the test checks this).
        v_cut_m_s: R3b's speed.
        delta_m, low_m: Δ and LOW of the kitchen plan.
        l5_ticks: the L5 hold's ticks.

    Returns:
        list of (name, rows) where rows is the (n, 7) right-arm joints of that segment, in order: R1side, R2a, R2b, R2c, R3, R3b, R4a,
        R4b, R4c, R4d, L5.

    Raises:
        KnifePathError: a speed the path cannot use; tofu_poses.PoseSolveError: a leg that does not solve.
    """
    h60, h30, h0 = (np.asarray(poses[k], float) for k in ("h60", "h30", "h0"))
    h30_up, h60_up = (np.asarray(poses[k], float) for k in ("h30_up", "h60_up"))
    p60, R60 = _edge(robot, h60, T_knife)
    p30, R30 = _edge(robot, h30, T_knife)
    p30u, R30u = _edge(robot, h30_up, T_knife)
    p60u, R60u = _edge(robot, h60_up, T_knife)
    n = _away_dir(robot, h60, left_q7, left_gear, T_knife)
    up = np.array([0.0, 0.0, low_m])
    s60 = _solve(robot, h60, p60 + delta_m * n, R60, T_knife)
    s_low = _solve(robot, h30, p30 + up + delta_m * n, R30, T_knife)
    h_low = _solve(robot, h30, p30 + up, R30, T_knife)
    h_low_up = _solve(robot, h30_up, p30u + up, R30u, T_knife)
    s_low_up = _solve(robot, h30_up, p30u + up + delta_m * n, R30u, T_knife)
    s60_up = _solve(robot, h60_up, p60u + delta_m * n, R60u, T_knife)
    r1side = s60[None, :] * (np.arange(1, R1_TICKS + 1)[:, None] / R1_TICKS)  # the joint line from zero to s60
    cut = cut_leg(robot, h30, h0, T_knife, v_cut_m_s)
    return [
        ("R1side", r1side),
        ("R2a", _leg(robot, s60, s_low, T_knife)),
        ("R2b", _leg(robot, s_low, h_low, T_knife)),
        ("R2c", _leg(robot, h_low, h30, T_knife)),
        ("R3", _hold(h30, R3_TICKS)),
        ("R3b", np.vstack([cut, _hold(h0, R3B_HOLD_TICKS)])),
        ("R4a", _vertical(robot, h0, h30_up, T_knife, R4A_TICKS)),
        ("R4b", _leg(robot, h30_up, h_low_up, T_knife)),
        ("R4c", _leg(robot, h_low_up, s_low_up, T_knife)),
        ("R4d", _leg(robot, s_low_up, s60_up, T_knife)),
        ("L5", _hold(s60_up, l5_ticks)),
    ]


def _hold(q, k):
    """k ticks holding one joint vector."""
    return np.repeat(np.asarray(q, dtype=float)[None, :], k, axis=0)


def phase_steps(names, phase, steps_per_tick=STEPS_PER_TICK):
    """The first and last physics step of one phase, as global step numbers counted from 1 (the record's physics_step, T2_RECORD_SCHEMA):
    tick t holds steps t x steps_per_tick + 1 ... (t + 1) x steps_per_tick, and the window includes both ends.

    Args:
        names: the phase name of every tick of the whole episode (not only the knife's segments).
        phase: the phase to find, e.g. "R3b".
        steps_per_tick: the physics steps per tick.

    Returns:
        (first_step, last_step), both inclusive.

    Raises:
        KnifePathError: the phase is absent, or its ticks are not one contiguous run.
    """
    ticks = [i for i, name in enumerate(names) if name == phase]
    if not ticks:
        raise KnifePathError(f"no tick is named {phase!r}")
    if ticks != list(range(ticks[0], ticks[-1] + 1)):
        raise KnifePathError(f"the ticks of {phase!r} are not one contiguous run")
    return ticks[0] * steps_per_tick + 1, (ticks[-1] + 1) * steps_per_tick


def begin_cut_flags(names, steps_per_tick=STEPS_PER_TICK):
    """begin_cut for every physics step of the episode, in step order: entry s-1 is physics step s, as the record counts them.

    True on the first R3b step only, and False on every other step. Never None: the coupling's auto rule begins a cut where the
    knife's stroke passes R2b (plan_both's corners: 21.8 to 25.0 mm off the R3b plane), and the wrapper og_two_tool_cosim clears
    its pending flag after each step, so the runner sets the flag on every physics step.

    Args:
        names: the phase name of every tick of the whole episode.
        steps_per_tick: the physics steps per tick.

    Returns:
        list of bool, one per physics step (T x steps_per_tick entries).
    """
    first, _last = phase_steps(names, "R3b", steps_per_tick)
    return [s == first for s in range(1, len(names) * steps_per_tick + 1)]


def tick_flags(names_so_far, tick_name, steps_per_tick=STEPS_PER_TICK):
    """begin_cut for the physics steps of the tick about to run, from the names of the ticks already run (in order) and this tick's name.

    True on the first step of the first R3b tick only; False on every other step. A run that has already begun its R3b gets False
    again, so the cut begins once. Never None. The tick's name is known when the tick starts (the runner decides it from the press's
    state), so the flags follow the run, not a plan.
    """
    first = tick_name == "R3b" and "R3b" not in names_so_far
    return [first and i == 0 for i in range(steps_per_tick)]


def flags_for_run(names, steps_per_tick=STEPS_PER_TICK):
    """The flags of a whole run, built tick by tick (tick_flags). Equal to begin_cut_flags on a plan that reaches R3b; a run that stops
    before R3b gives all False and no error."""
    out, history = [], []
    for name in names:
        out.extend(tick_flags(history, name, steps_per_tick))
        history.append(name)
    return out


def commanded_begin_step(flags):
    """The record's begin_cut_commanded_step: the 1-based physics step given True, or None when no step was given True."""
    steps = [i + 1 for i, f in enumerate(flags) if f]
    return steps[0] if steps else None


def r3b_first_step(names, steps_per_tick=STEPS_PER_TICK):
    """The record's r3b.first_step for a run: the first R3b physics step (1-based), or None when the run never reached R3b."""
    if "R3b" not in names:
        return None
    return phase_steps(names, "R3b", steps_per_tick)[0]


class CutWindow(NamedTuple):
    """The R3b cut's physics steps: first and last, both inclusive and 1-based; complete is False when the run stopped inside the descent."""

    first: int
    last: int
    complete: bool


def r3b_cut_window(names, v_cut_m_s, steps_per_tick=STEPS_PER_TICK):
    """The physics steps of the R3b cut: the descent to h0 only, from the run's first R3b step for 12 x cut_ticks(v) steps.

    phase_steps covers the whole R3b phase, the three hold ticks included, so the record's r3b.last_step is this window's end and not the
    phase's: at 30 mm/s the cut is 120 steps, the phase 156. A run that stops inside the descent is cut at its last executed tick, and
    complete is False. The descent's tick count is the plan's at this speed (cut_ticks, the nominal 30 mm); the measured span gives the
    same count (the knife path's tests pin it).

    Args:
        names: the phase name of every tick of the run.
        v_cut_m_s: the cut speed [m/s].
        steps_per_tick: the physics steps per tick.

    Returns:
        CutWindow, or None when the run never reaches R3b.

    Raises:
        KnifePathError: the speed is not positive, or the R3b ticks are not one contiguous run.
    """
    if "R3b" not in names:
        return None
    first, _phase_last = phase_steps(names, "R3b", steps_per_tick)
    descent = cut_ticks(v_cut_m_s)
    executed = sum(1 for name in names if name == "R3b")  # descent and hold ticks alike: the hold comes after the descent
    ran = min(executed, descent)
    return CutWindow(first=first, last=first + steps_per_tick * ran - 1, complete=executed >= descent)


def right_sequence(segments):
    """The segments as one (T, 7) array and the phase name of each row."""
    rows = np.vstack([q for _, q in segments])
    names = [name for name, q in segments for _ in range(len(q))]
    return rows, names


def _knife_world(robot, q7, T_knife):
    """The knife link's 4x4 world transform for the right arm at q7: Gripper_Base in the layout world, times the mount."""
    links = arm_poses.arm_link_poses(robot, q7, GC, _RIGHT_BASE)
    return links[ik.GRIPPER_LINK] @ np.asarray(T_knife, dtype=float)


def knife_link_poses(robot, T_knife, right_q, q_start=ZERO7, steps_per_tick=STEPS_PER_TICK):
    """The knife link's world pose at every tick and every physics step of the right arm's rows.

    The physics steps follow the runner's joint interpolation: step s of tick t is at q_prev + (s + 1)/steps_per_tick x (q_t - q_prev),
    with q_prev the previous tick's target (q_start for the first tick). The last step of a tick is its target up to rounding.

    Args:
        robot: an elrobot_kin.Robot.
        T_knife: the knife mount.
        right_q: (T, 7) the right arm's joints per tick.
        q_start: the right arm before the first tick (zero before R1 in the plan).
        steps_per_tick: the physics steps per tick.

    Returns:
        dict: "tick" (T, 4, 4) and "step" (T, steps_per_tick, 4, 4), the knife link's world transforms.
    """
    right_q = np.asarray(right_q, dtype=float)
    if right_q.ndim != 2 or right_q.shape[1] != 7:
        raise KnifePathError(f"right_q must be (T, 7), not {right_q.shape}")
    T = right_q.shape[0]
    tick = np.empty((T, 4, 4))
    step = np.empty((T, steps_per_tick, 4, 4))
    prev = np.asarray(q_start, dtype=float)
    for t in range(T):
        target = right_q[t]
        for s in range(steps_per_tick):
            step[t, s] = _knife_world(robot, prev + ((s + 1) / steps_per_tick) * (target - prev), T_knife)
        tick[t] = _knife_world(robot, target, T_knife)
        prev = target
    return {"tick": tick, "step": step}


def plan_rows_for_speed(rows, names, v_cut_m_s, *, robot, T_knife):
    """The planned rows with the R3b cut at ``v_cut_m_s``: only R3b's leg changes, every other tick keeps the plan's values.

    The plan is made at 30 mm/s, so at that speed the plan's rows come back unchanged (a copy). At another speed the R3b block is rebuilt:
    the right arm's descent from h30 (the last R3 row) to h0 (the plan's last descent row) by cut_leg at ``v_cut_m_s``, then R3B_HOLD_TICKS
    holds at h0. The left arm and the right gear are the plan's (constant through R3b, checked). The phases before R3b keep their ticks, so
    the cut's first physics step stays where it is; the phases after move in time, with the same values.

    Args:
        rows: (T, 16) the planned rows (load_plan_rows); names: the T tick names.
        v_cut_m_s: the cut speed [m/s].
        robot: an elrobot_kin.Robot. T_knife: the knife mount (load_t_knife()).

    Returns:
        (rows, names): new arrays and a new list.

    Raises:
        KnifePathError: the rows and names do not match, R3b is absent, split, or not after R3, the hold is not at h0, the left arm or
        the right gear changes through R3b, or the speed is not positive.
    """
    rows = np.asarray(rows, dtype=float)
    names = list(names)
    if rows.ndim != 2 or rows.shape[1] != 16 or rows.shape[0] != len(names):
        raise KnifePathError(f"the rows must be (T, 16) with one name per row, not {rows.shape} and {len(names)} names")
    if v_cut_m_s == V_CUT_DEFAULT_M_S:
        return rows.copy(), names
    idx = [i for i, name in enumerate(names) if name == "R3b"]
    if not idx:
        raise KnifePathError("the plan has no R3b tick")
    first, last = idx[0], idx[-1]
    if idx != list(range(first, last + 1)):
        raise KnifePathError("the R3b ticks are not one run")
    if first == 0 or names[first - 1] != "R3":
        raise KnifePathError("R3b must follow the R3 hold")
    n_desc = len(idx) - R3B_HOLD_TICKS
    if n_desc < 1:
        raise KnifePathError(f"R3b has {len(idx)} ticks: fewer than its {R3B_HOLD_TICKS} hold ticks")
    block = rows[first:last + 1]
    h0 = block[n_desc - 1, 8:15]
    if not np.allclose(block[n_desc:, 8:15], h0, rtol=0.0, atol=1e-12):
        raise KnifePathError("the last R3b ticks are not the hold at h0")
    left, gear = block[0, 0:8], block[0, 15]
    if not (np.allclose(block[:, 0:8], left, rtol=0.0, atol=1e-12) and np.allclose(block[:, 15], gear, rtol=0.0, atol=1e-12)):
        raise KnifePathError("the left arm or the right gear changes through R3b: the R3b block cannot be rebuilt on its own")
    h30 = rows[first - 1, 8:15]
    cut = cut_leg(robot, h30, h0, T_knife, v_cut_m_s)
    right = np.vstack([cut, _hold(h0, R3B_HOLD_TICKS)])
    new_block = np.hstack([np.repeat(left[None, :], len(right), axis=0), right, np.full((len(right), 1), gear)])
    rows_out = np.vstack([rows[:first], new_block, rows[last + 1:]])
    names_out = names[:first] + ["R3b"] * len(new_block) + names[last + 1:]
    return rows_out, names_out
