# SPDX-License-Identifier: Apache-2.0
"""The T2 food particles' positions, read at the end of each tick in the window from the press's first P2b tick to the start of L5 (todo 24).

The read is the one the FoodPoints view takes: ``MPMCuttingSim.positions()`` (the solver's particle array, in the solver frame). The read
happens after a tick's last physics step, which is step 12t + 12 for the tick t (0-based), counted from 1 like the record's physics_step.

The window: from the first tick named P2b, through the last tick before the first L5 tick. A tick named L5 is not read (L5 has started).
A run that never reaches P2b reads nothing; a run that stops before L5 reads up to its last tick.

Frames: the positions are the solver's (sim_from_world, the kitchen's solver_frame). The record keeps them as they are and says so in
its key name; a consumer that wants the kitchen maps them back with the frame's inverse.
"""

import numpy as np

import tofu_record
from t2_knife_path import STEPS_PER_TICK

READ_FROM = "P2b"  # the first tick of the window
READ_UNTIL = "L5"  # the window ends before the first tick with this name


def should_read(history, tick_name):
    """Whether the tick just run (named tick_name, after the ticks in history) is in the window.

    The tick's name is known when it starts, so the decision is the same at its end.
    """
    if READ_UNTIL in history or tick_name == READ_UNTIL:
        return False
    return READ_FROM in history or tick_name == READ_FROM


def read_step(tick_index, steps_per_tick=STEPS_PER_TICK):
    """The physics step (1-based) after which the tick's positions are read: the tick's last step, 12t + 12 for the 0-based tick t."""
    return (tick_index + 1) * steps_per_tick


REF_TICK_NAME = "P2s"  # the reference is the particles at the end of the press's last P2s tick (the sag's reference step, the request's 2 1)


class ParticleLog:
    """The positions read in a run.

    The window's reads: one (N, 3) float64 copy per read tick, with its tick index and physics step; or, with a sink, each read goes to
    sink(tick, step, positions) and nothing is kept here (the streaming form, for a large run).

    The reference: the particles at the end of the last P2s tick, kept as one copy (ref_tick, ref_step, ref_positions). It is fixed when the
    window starts (the first P2b tick): after lock_reference, no reference is taken, and a P2s tick after the lock is an error. A run with no
    P2s tick has no reference (the three keys are None).
    """

    def __init__(self, sink=None):
        self.sink = sink
        self.ticks = []
        self.steps = []
        self.positions = []
        self.ref_tick = None
        self.ref_step = None
        self.ref_positions = None
        self._locked = False

    @staticmethod
    def _copy(positions):
        p = np.array(positions, dtype=float, copy=True)
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError(f"the particle positions must be (N, 3), got {p.shape}")
        return p

    def _same_count(self, p):
        if self.positions and p.shape != self.positions[0].shape:
            raise ValueError(f"the particle count changed: {p.shape[0]} against {self.positions[0].shape[0]}")
        if self.ref_positions is not None and p.shape[0] != self.ref_positions.shape[0]:
            raise ValueError(f"the particle count changed: {p.shape[0]} against {self.ref_positions.shape[0]}")

    def note_reference(self, tick_index, step, positions):
        """Keeps the latest P2s end as the reference (one copy). Refused once the window has started."""
        if self._locked:
            raise ValueError("the reference is fixed at the first P2b tick; a P2s tick after that is an error")
        p = self._copy(positions)
        self._same_count(p)
        self.ref_tick, self.ref_step, self.ref_positions = int(tick_index), int(step), p

    def lock_reference(self):
        """Fixes the reference: called when the window starts (the first P2b tick)."""
        self._locked = True

    def record(self, tick_index, step, positions):
        """Keeps a copy of the window's positions for one tick (or passes it to the sink)."""
        p = self._copy(positions)
        self._same_count(p)
        self.ticks.append(int(tick_index))
        self.steps.append(int(step))
        if self.sink is not None:
            self.sink(int(tick_index), int(step), p)
        else:
            self.positions.append(p)

    def arrays(self):
        """The log as arrays: ticks (T,), steps (T,), positions (T, N, 3) in the solver frame [m] (empty with a sink)."""
        if self.sink is not None:
            return dict(ticks=np.asarray(self.ticks, dtype=int), steps=np.asarray(self.steps, dtype=int), positions=None)
        if not self.positions:
            return dict(ticks=np.zeros(0, dtype=int), steps=np.zeros(0, dtype=int), positions=np.zeros((0, 0, 3)))
        return dict(ticks=np.asarray(self.ticks, dtype=int), steps=np.asarray(self.steps, dtype=int), positions=np.stack(self.positions))

    def reference(self):
        """The reference as its keys: ref_tick, ref_step, ref_positions; all None when the run has none."""
        if not self._locked or self.ref_positions is None:
            return dict(ref_tick=None, ref_step=None, ref_positions=None)
        return dict(ref_tick=self.ref_tick, ref_step=self.ref_step, ref_positions=self.ref_positions.copy())


def read_run(names, positions_fn, steps_per_tick=STEPS_PER_TICK, sink=None):
    """The positions of a whole run from its tick names: positions_fn(step) gives the solver's particle positions after that step.

    The reference is read at each P2s tick's end and kept as the last of them; the window's reads start at the first P2b tick, which fixes the
    reference. Returns the ParticleLog.
    """
    log = ParticleLog(sink=sink)
    history = []
    for t, name in enumerate(names):
        if name == REF_TICK_NAME:  # after the lock, note_reference refuses: a P2s tick after the window has started is an error
            step = read_step(t, steps_per_tick)
            log.note_reference(t, step, positions_fn(step))
        if name == READ_FROM and not log._locked:
            log.lock_reference()
        if should_read(history, name):
            step = read_step(t, steps_per_tick)
            log.record(t, step, positions_fn(step))
        history.append(name)
    return log


def pose7(pos, quat):
    """A pose as its position (3) and quaternion XYZW (4): seven values. NaN for all seven when the object is not in the scene (pos None)."""
    if pos is None:
        return np.full(7, np.nan)
    return np.concatenate([np.asarray(pos, dtype=float).reshape(3), np.asarray(quat, dtype=float).reshape(4)])


def board_row(read_board, errors):
    """The board's pose for one tick (the board record of the T2 episode; the food's own record is the particle log).

    read_board() gives (pos, quat) of the board. A failing read is a record-only error (tofu_record.guarded_record): the row is NaN and the
    error is counted in ``errors``; the run goes on.
    """
    return tofu_record.guarded_record(errors, "board_pose", lambda: pose7(*read_board()), default=np.full(7, np.nan))
