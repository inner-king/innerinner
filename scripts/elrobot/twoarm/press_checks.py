# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure checks of the left arm's press on the tofu box, for the two-arm tofu episodes (T1, coder 2, 2026-11-13).

No Isaac, no OmniGibson: the runner feeds these with the simulator's readings, and the tests run on the CPU.

The left arm never grasps the tofu (its shortest side, 91.8 mm, is wider than the jaws' 51 mm opening). It closes its
jaws and presses the tofu's top face near one end, in three stages:
  PA approach  PA_TICKS: from the start pose to the press point, 6 cm above the top face (joint or IK path)
  PP press     PP_TICKS: down until the jaws touch the top face, then on to the press depth the layout gives
  PH hold      PH_TICKS: held still; the gate reads the last GATE_S seconds of it, per physics step
The press force is the jaws' normal contact force with the tofu, summed over the contacts of a physics step, divided by dt:
the same quantity rule.py reads for the blade. (The joint torques are not used: the measured joint efforts do not show the
drive output in our tests.) The tofu's displacement is measured from its position at the start of the press (PP).

The gate: the right arm starts the cut only when the press passes. It passes when the tofu has not moved more than
MAX_MOVE_MM at any tick of PP and PH, and the hold's mean force lies in [force_lo, force_hi] with at least
IN_RANGE_FRACTION of its samples inside the range. The layout (research 1's layout_tofu.json) gives the press point, the
press depth and the force range; these tick counts are placeholders until it arrives.

A failed press stops the episode after the gate: the right arm does not cut. The episode's failure kinds and its success are read by
tofu_outcome.evaluate_outcome (the 22 kinds, OUTCOME spec), not here; this module keeps the press gate's measures.
"""

import numpy as np

PA_TICKS = 15  # 1.5 s at 10 Hz (placeholder)
PP_TICKS = 15  # 1.5 s (placeholder)
PH_TICKS = 10  # 1 s (placeholder)
GATE_S = 0.5  # the gate reads the last half second of the hold, per physics step (60 samples at 120 Hz)
MAX_MOVE_MM = 1.0  # the tofu may not move more than this during the press (the brief's gate)
IN_RANGE_FRACTION = 0.9  # at least this share of the hold's force samples inside the range

#: The cutting threshold per millimetre of blade contact, drawn per episode (the brief: 0.079–0.144 N/mm).
FORCE_PER_MM_RANGE = (0.079, 0.144)
FORCE_PER_MM_SEED_TAG = 0x70F0


def stages():
    """The press stages in order, as (name, ticks)."""
    return [("PA", PA_TICKS), ("PP", PP_TICKS), ("PH", PH_TICKS)]


def gate_window(n_hold_steps, phys_dt_s):
    """The slice of the hold's per-physics-step force samples the gate reads: the last GATE_S seconds.

    Raises:
        ValueError: if the hold is shorter than the gate window.
    """
    n = round(GATE_S / float(phys_dt_s))
    if n_hold_steps < n:
        raise ValueError(f"the hold has {n_hold_steps} physics steps; the gate needs {n}")
    return slice(n_hold_steps - n, n_hold_steps)


PRESS_CLEARANCE_M = 0.06  # the press starts 6 cm above the press point (the approach's end; the same as the grasp's)


def press_waypoints(start_xyz, press_xyz, top_z, overpress_m):
    """The jaws' press path, one point per tick: PA from the start to 6 cm above the press point, PP straight down to the top
    face and on by overpress_m (the depth the layout gives), PH held at the last point.

    Args:
        start_xyz (array-like, (3,)): the jaw tip's position at the start of the approach [m], world
        press_xyz (array-like, (3,)): the press point on the top face's edge region [m], world; its z is ignored
        top_z (float): the top face's height [m]
        overpress_m (float): how far below the top face the press target lies [m] (>= 0)

    Returns:
        list of (stage name, (3,) np.ndarray), PA_TICKS + PP_TICKS + PH_TICKS entries
    """
    if overpress_m < 0.0:
        raise ValueError("the overpress is a depth below the top face, so it cannot be negative")
    s = np.asarray(start_xyz, dtype=np.float64)
    p = np.asarray(press_xyz, dtype=np.float64).copy()
    above = np.array([p[0], p[1], top_z + PRESS_CLEARANCE_M])
    target = np.array([p[0], p[1], top_z - overpress_m])
    out = [("PA", s + (k + 1) / PA_TICKS * (above - s)) for k in range(PA_TICKS)]
    out += [("PP", above + (k + 1) / PP_TICKS * (target - above)) for k in range(PP_TICKS)]
    out += [("PH", target.copy()) for _ in range(PH_TICKS)]
    return out


def normal_force_N(normals, impulses, dt):
    """The normal contact force of one physics step: the sum over its contacts of |normal · impulse| / dt.

    Args:
        normals (array-like, (n, 3)): the contacts' normals
        impulses (array-like, (n, 3)): the contacts' impulses over the step [N·s]
        dt (float): the physics step [s]

    Returns:
        float: the force [N]; 0.0 with no contacts.
    """
    n = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    j = np.asarray(impulses, dtype=np.float64).reshape(-1, 3)
    if len(n) == 0:
        return 0.0
    return float(np.abs(np.einsum("ij,ij->i", n, j)).sum() / float(dt))


def displacement_mm(positions_m, reference_index=0):
    """How far each position is from the reference position, in millimetres.

    Args:
        positions_m (array-like, (n, 3)): the tofu's centre over time [m], world frame
        reference_index (int): the sample taken as the press's start (the first tick of PP)

    Returns:
        np.ndarray (n,): the distances [mm]
    """
    p = np.asarray(positions_m, dtype=np.float64).reshape(-1, 3)
    return np.linalg.norm(p - p[reference_index], axis=1) * 1000.0


def press_gate(force_N, moves_mm, force_lo_N, force_hi_N, max_move_mm=MAX_MOVE_MM, in_range_fraction=IN_RANGE_FRACTION):
    """The gate of the press: whether the right arm may start the cut.

    Args:
        force_N (array-like): the press force of each tick of the hold's gate window [N]
        moves_mm (array-like): the tofu's displacement at each tick of PP and PH [mm]
        force_lo_N, force_hi_N (float): the target range [N] (from research 1's layout)
        max_move_mm (float): the largest tolerated displacement [mm]
        in_range_fraction (float): the share of the force samples that must be inside the range

    Returns:
        dict: passed (bool), reason ('ok', 'press_slip' or 'press_force_out_of_range'), and the numbers the json records.
    """
    if not force_hi_N > force_lo_N > 0.0:
        raise ValueError(f"the force range [{force_lo_N}, {force_hi_N}] N is not a positive interval")
    f = np.asarray(force_N, dtype=np.float64).ravel()
    m = np.asarray(moves_mm, dtype=np.float64).ravel()
    if f.size == 0 or m.size == 0:
        raise ValueError("the gate needs force samples and displacement samples")
    max_move = float(m.max())
    in_range = float(np.mean((f >= force_lo_N) & (f <= force_hi_N)))
    mean = float(f.mean())
    p05, p95 = np.percentile(f, [5, 95])
    record = {"max_move_mm": round(max_move, 4), "force_mean_N": round(mean, 4), "force_min_N": round(float(f.min()), 4),
              "force_max_N": round(float(f.max()), 4), "force_p05_N": round(float(p05), 4), "force_p95_N": round(float(p95), 4),
              "n_force_samples": int(f.size), "in_range_fraction": round(in_range, 4),
              "force_range_N": [float(force_lo_N), float(force_hi_N)], "max_move_limit_mm": float(max_move_mm)}
    if max_move > max_move_mm:
        return dict(record, passed=False, reason="press_slip")
    if not (force_lo_N <= mean <= force_hi_N and in_range >= in_range_fraction):
        return dict(record, passed=False, reason="press_force_out_of_range")
    return dict(record, passed=True, reason="ok")


def draw_force_per_mm(seed):
    """The episode's cutting threshold per millimetre of blade contact, drawn from 0.079–0.144 N/mm by its seed."""
    lo, hi = FORCE_PER_MM_RANGE
    return float(np.random.default_rng([int(seed), FORCE_PER_MM_SEED_TAG]).uniform(lo, hi))


def threshold_range_N(width_mm_range=(92.0, 96.3)):
    """The cutting threshold range [N] for a blade contact width (mm) in the given range: the brief's 7.3–13.9 N."""
    lo, hi = FORCE_PER_MM_RANGE
    w_lo, w_hi = width_mm_range
    return (lo * w_lo, hi * w_hi)
