# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Where one ElRobot episode's wall time goes (pure): the outcome's ``timing``.

``plan_s``: the knife plan of the dice, the units' retiming and the self and eye checks; ``self_eye_s`` is the part of plan_s those
checks took (the joints solved again along each unit, and the distances), not a part of its own. ``physics_s``: the physics steps' own wall time
(the rows' step_wall_s, which holds the solver's step), over every step of the episode, the home move's too. ``render_s``: the ticks'
render and camera reads (frame_times' render_s and read_s; other renders are not in it). ``write_s``: from the episode's npz to its last
image. ``boot_s``: the process's start to the environment's creation, in the run's first episode only. ``total_s`` is boot_s (when
there) plus the episode from its start to the end of its writes, and ``other_s`` is what total_s holds beyond the parts. The outcome's
``wall_s`` is not that total: it ends before the writes.
"""

import os
import time
from pathlib import Path

#: the plan budget [s] [hand]: the most planning time one dice episode may take (``plan_s``: the knife plan's place search, every unit's
#: retiming and the self and eye checks), before it is refused and the run goes on to the next seed. The v9b5dirs records of 391 paths:
#: (0, -90) took 73 s at the median and 122 s at most, the other pairs 381-798 s and up to 3090 s, and the plumbing runs B and C were
#: stopped at 15 minutes
PLAN_BUDGET_S = 300.0

PARTS = ("plan_s", "physics_s", "render_s", "write_s")
INSIDE = ("self_eye_s",)  # a share of one of PARTS, shown beside them and not added to their sum


class PlanBudgetExceeded(RuntimeError):
    """The episode's planning time passed its budget. ``where`` names the loop that noticed: "retime_segment", "retime_turn" or
    "dice_place"."""

    def __init__(self, where):
        super().__init__(f"the plan budget ran out in {where}")
        self.where = where

    @property
    def why(self):
        return str(self)


def deadline_after(budget_s, spent_s):
    """The clock reading (time.perf_counter) at which a budget of ``budget_s`` s, ``spent_s`` of it spent, runs out."""
    return time.perf_counter() + float(budget_s) - float(spent_s)


def check_deadline(deadline, where):
    """Raises PlanBudgetExceeded when the clock is past ``deadline``; None (no budget) never does. The clock is read through the module,
    so a test can drive it."""
    if deadline is not None and time.perf_counter() > deadline:
        raise PlanBudgetExceeded(where)


def refusal(budget_s, plan_s, unit, phase, where):
    """The record of an episode refused for its planning time (the outcome's ``refused``)."""
    return {"reason": "plan_budget", "budget_s": float(budget_s), "plan_s": round(float(plan_s), 3), "unit": unit, "phase": phase,
            "where": where}


def process_age_s():
    """Seconds since this process started (Linux: its start time in /proc/self/stat against /proc/uptime)."""
    start_ticks = float(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
    return float(Path("/proc/uptime").read_text().split()[0]) - start_ticks / os.sysconf("SC_CLK_TCK")


class EpisodeTiming:
    """The parts of one episode, added as they happen; made at the episode's start."""

    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.t0 = clock()
        self.parts = dict.fromkeys(PARTS + INSIDE, 0.0)

    def add(self, part, seconds):
        self.parts[part] += float(seconds)

    def since(self, part, t):
        """Adds the time from ``t`` (a reading of this clock) to now."""
        self.add(part, self.clock() - t)

    def record(self, boot_s=None):
        """The outcome's ``timing``, taken now. ``boot_s`` is given for the run's first episode only."""
        total = self.clock() - self.t0 + (0.0 if boot_s is None else float(boot_s))
        out = {} if boot_s is None else {"boot_s": float(boot_s)}
        out.update({k: self.parts[k] for k in PARTS})
        out["other_s"] = total - sum(out.values())
        out.update({k: self.parts[k] for k in INSIDE})
        out["total_s"] = total
        return {k: round(v, 3) for k, v in out.items()}
