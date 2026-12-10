# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The knife height cap of the ElRobot's dice (research 1's placement rule v8 and v8a), as pure functions (no simulator).

The robot base file may carry ``z_cap_m``: the highest the knife origin (the solver's knife frame, ``tofu_og_cut.knife_world``) may stand above
the board's top (put_on_board's ``board_z``) anywhere outside the cuts. The rule capped five knife waypoints of the dice with a min, and
the CPU path check it was chosen with (placement tools ``dice_path_v8.py`` and ``path_check_v8.py``) did exactly that:

1. home0, the episodes' reference pose (the knife's start, raised 8 cm);
2. the episode's home, home0 moved by the seed's start jitter;
3. ``up``, where the knife rises to before a new direction;
4. ``above``, the turn's end above the direction's first cut;
5. the last lift's target.

The turn's ``lift_turn`` candidate rises at its middle by ``min(LIFT_TURN_M, cap - the higher end)``; when that is not positive the
candidate is left out. Nothing else of the path changes. The rule's file is named by the base file's ``rule_md5``; a run that uses the
cap names the rule's file, and the runner compares the file's md5 with that key (no hash is typed by hand).
"""

import hashlib
import math
from pathlib import Path

import numpy as np

#: dice_expert's turn: the lift_turn candidate's rise at its middle [m] (``run.planner.turn(..., lift_m=0.04)``)
LIFT_TURN_M = 0.04
#: a commanded knife origin above the cap by more than this is a breach [m] (path_check_v8.GUARD_TOL_M)
GUARD_TOL_M = 1e-6


class CapError(ValueError):
    """A cap that cannot be used: malformed, or its rule's file is not the one the base file names."""


def read_cap(content):
    """The cap of a base file's content (the parsed JSON): ``{"z_cap_m": m, "frame": text or None}``, or None when the file has none.

    Raises:
        CapError: when z_cap_m is not a finite positive number.
    """
    if not isinstance(content, dict) or "z_cap_m" not in content:
        return None
    z = content["z_cap_m"]
    if not isinstance(z, (int, float)) or isinstance(z, bool) or not math.isfinite(float(z)) or float(z) <= 0.0:
        raise CapError(f"z_cap_m must be a finite positive number [m], not {z!r}")
    frame = content.get("z_cap_frame")
    return {"z_cap_m": float(z), "frame": None if frame is None else str(frame)}


def md5_of(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def check_rule(content, rule_path):
    """The rule's file against the base file's ``rule_md5``: the md5 is computed here from the file, never typed.

    Returns ``{"path", "md5", "rule"}`` (``rule`` is the base file's own label, kept as written).

    Raises:
        CapError: when the file cannot be read, the base file has no rule_md5, or the two differ.
    """
    try:
        md5 = md5_of(rule_path)
    except OSError as err:
        raise CapError(f"{rule_path}: the rule's file cannot be read ({err})") from err
    want = content.get("rule_md5") if isinstance(content, dict) else None
    if not isinstance(want, str) or not want:
        raise CapError("the base file has no rule_md5 to check the rule's file against")
    if md5 != want:
        raise CapError(f"{rule_path} has md5 {md5}; the base file was written under rule_md5 {want}")
    return {"path": str(rule_path), "md5": md5, "rule": content.get("rule")}


def cap_abs(board_top, z_cap_m):
    """The cap in the world: the board's top plus z_cap_m [m]."""
    return float(board_top) + float(z_cap_m)


def capped(K, cap):
    """A copy of the knife pose K (4 x 4) with its origin's z no higher than ``cap``; K itself when cap is None."""
    if cap is None:
        return K
    out = np.array(K, dtype=float, copy=True)
    out[2, 3] = min(out[2, 3], cap)
    return out


def start_home(home0, start_m, cap):
    """The episode's home: home0 moved by the seed's start jitter (``draw``'s start_m), then capped (waypoint 2)."""
    home = np.array(home0, dtype=float, copy=True)
    home[:3, 3] += np.asarray(start_m, dtype=float)
    return capped(home, cap)


def turn_lift(cap, z_from, z_to, lift_max=LIFT_TURN_M):
    """The lift_turn candidate's rise: ``lift_max`` without a cap, else ``min(lift_max, cap - max(z_from, z_to))``. A result that is
    not positive means the candidate is left out (``use_lift_turn`` False); the rise is then reported as computed."""
    if cap is None:
        return float(lift_max), True
    lift = min(float(lift_max), float(cap) - max(float(z_from), float(z_to)))
    return lift, lift > 0.0


def shift_frames(W0, centre_w, d_xy):
    """The solver frame and the food's centre moved by ``d_xy`` (world x, y) from put_on_board's place, as the placement rule's path
    check moves them (path_check_v7.shifted). Returns new arrays."""
    d = np.asarray(d_xy, dtype=float)
    Tr = np.eye(4)
    Tr[:2, 3] = d
    W1 = Tr @ np.asarray(W0, dtype=float)
    c1 = np.asarray(centre_w, dtype=float) + np.array([d[0], d[1], 0.0])
    return W1, c1


def board_centre_xy(board_vertices):
    """put_on_board's board centre: the horizontal centre of the (levelled, scaled) board mesh's bounding box, world x and y."""
    v = np.asarray(board_vertices, dtype=float)
    return [float(x) for x in 0.5 * (v[:, :2].min(axis=0) + v[:, :2].max(axis=0))]


class CapGuard:
    """The episode's commanded knife origins against the cap (the rule's guard, as a record).

    Every move starts from the knife's measured pose (move_knife, the planner): when the knife stands a little above the cap (a drive's
    settling, the measured chain against the commanded one), the move's first commands are there too and come down. That is not the path
    rising. A **breach** is a command above the cap that is also above the previous command and above the knife's measured height at the
    previous step, each by more than GUARD_TOL_M: the path raising the knife above the cap. ``ok`` is no breach.

    ``track(z_cmd, phase, z_measured)`` takes each step's commanded knife origin (world z) and the knife's measured origin after the step;
    ``z_start`` is the measured origin before the first command. The record keeps the highest command and the highest measured origin as
    they were, with their phases, and the first breach. Without a cap nothing is a breach."""

    def __init__(self, cap, board_top, z_start=None):
        self.cap = None if cap is None else float(cap)
        self.board_top = float(board_top)
        self.z_max, self.phase, self.n = -math.inf, None, 0
        self.z_meas_max, self.meas_phase = -math.inf, None
        self.z_start = None if z_start is None else float(z_start)
        self._prev_cmd, self._prev_meas = None, self.z_start
        self.breaches, self.first_breach = 0, None
        self.meas_above = 0  # steps whose measured knife origin is above the cap (a record: the drives' settling, not judged)

    def track(self, z, phase, z_measured=None):
        z = float(z)
        self.n += 1
        if z > self.z_max:
            self.z_max, self.phase = z, phase
        if self.cap is not None and z > self.cap + GUARD_TOL_M:
            below = [v for v in (self._prev_cmd, self._prev_meas) if v is not None]
            if not below or z > max(below) + GUARD_TOL_M:
                self.breaches += 1
                if self.first_breach is None:
                    self.first_breach = {"step": self.n, "phase": phase, "z_above_board_m": round(z - self.board_top, 9)}
        self._prev_cmd = z
        if z_measured is not None:
            self._prev_meas = float(z_measured)
            if self._prev_meas > self.z_meas_max:
                self.z_meas_max, self.meas_phase = self._prev_meas, phase
            if self.cap is not None and self._prev_meas > self.cap + GUARD_TOL_M:
                self.meas_above += 1

    @property
    def ok(self):
        return self.breaches == 0

    def record(self):
        def above(v):
            return None if v is None or not math.isfinite(v) else round(v - self.board_top, 9)
        return {"cap_above_board_m": None if self.cap is None else round(self.cap - self.board_top, 9),
                "z_max_above_board_m": above(self.z_max) if self.n else None, "z_max_phase": self.phase,
                "z_measured_max_above_board_m": above(self.z_meas_max), "z_measured_max_phase": self.meas_phase,
                "z_start_above_board_m": above(self.z_start), "steps": self.n, "steps_measured_above_cap": self.meas_above,
                "breaches": self.breaches,
                "first_breach": self.first_breach, "tol_m": GUARD_TOL_M, "ok": bool(self.ok)}
