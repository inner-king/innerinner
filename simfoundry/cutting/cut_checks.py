# SPDX-License-Identifier: Apache-2.0
"""Pure cut rules for the runtime cutting rule (rule.py), without Isaac Sim or OmniGibson (coder 2, 2026-11-13).

The rule in rule.py calls these after it has read PhysX's contacts. Keeping them here makes them testable on the CPU:

- threshold_newtons: the cut threshold of one cuttable. An object whose ``cutting`` entry has ``force_per_mm_n`` is cut at
  force_per_mm_n x the knife-edge section width (mm); other objects keep ``min_force_n``.
- blade_mesh_names: which collider meshes are the blade. A bare name matches a mesh of that exact name (any link); a
  ``link/mesh`` name matches that link's mesh. A prefix never matches (so a later ``blade_support`` is not the blade).
- blade_edge_direction: the blade's edge direction, its longest axis, from the blade's collision vertices.
- edge_direction: the edge a section is measured along: the knife's declared ``edge_axis``, else blade_edge_direction.
- forces_run_before: the cut log's force_steps_before_cut, the run of positive forces before a cut.
- sustain_steps and cut_decision: whether a knife/cuttable contact history cuts. The force must stay at or above the
  threshold for a sustain time (at least a few physics steps), counted across step boundaries. A contact that begins
  already overlapped (separation deeper than start_overlap_m) cannot cut until it has ended; a later contact starting
  outside can.
"""

import math

import numpy as np

DEFAULT_START_OVERLAP_M = 0.001
MIN_SUSTAIN_STEPS = 3


def threshold_newtons(cutting_spec, section_width_mm, min_force_n):
    """The cut threshold (N) of one cuttable.

    Args:
        cutting_spec (dict or None): the cuttable's ``cutting`` entry.
        section_width_mm (float or None): the knife-edge section width at the contact (mm); needed for force_per_mm_n.
        min_force_n (float): the threshold for objects without force_per_mm_n.

    Returns:
        float: the threshold in newtons.

    Raises:
        ValueError: if force_per_mm_n is set and the section width is missing.
    """
    spec = cutting_spec or {}
    if "force_per_mm_n" in spec:
        if section_width_mm is None:
            raise ValueError("force_per_mm_n needs the section width at the contact")
        return float(spec["force_per_mm_n"]) * float(section_width_mm)
    return float(min_force_n)


def blade_mesh_names(meshes, blade_name="blade"):
    """The collider meshes that are the blade.

    Args:
        meshes (iterable of (link_name, mesh_name)): every collider of the knife, with its link.
        blade_name (str): ``"blade"`` (any link, exact mesh name) or ``"link/mesh"`` (that link and mesh).

    Returns:
        list of (link_name, mesh_name): the blade colliders, in the input order.
    """
    if "/" in blade_name:
        link, mesh = blade_name.split("/", 1)
        return [(l, m) for l, m in meshes if l == link and m == mesh]
    return [(l, m) for l, m in meshes if m == blade_name]


def blade_edge_direction(points):
    """The blade's edge direction: its longest axis, from its collision vertices.

    A blade is long, tall and thin, so its largest principal axis runs along the edge (the spread across the blade
    is the smallest one, which blade_plane_from_points takes as the normal). The sign is arbitrary: a section width
    does not depend on it.

    Args:
        points (np.ndarray): (n, 3) blade collision vertices in the knife's link frame

    Returns:
        np.ndarray: (3,) unit vector in the same frame.
    """
    P = np.asarray(points, np.float64)
    if len(P) < 4:
        raise ValueError("a blade needs at least four collision vertices")
    _, vecs = np.linalg.eigh(np.cov((P - P.mean(0)).T))
    return vecs[:, -1] / np.linalg.norm(vecs[:, -1])


def edge_direction(points, declared=None):
    """The blade's edge direction in its link frame, and where it came from.

    A knife declares its straight edge in its cutting entry (``edge_axis``, in the link frame), and the rule measures
    each section along that axis. Without a declaration the edge is the longest axis of the blade's vertices
    (blade_edge_direction). That axis is wrong for a blade that narrows toward its tip: the v4 knife's vertices tilt it
    6.93 deg below the straight edge, so a 91.836 mm section along the 30 mm tofu's side came out 94.78 mm, because the
    tilted line climbs the height of the box (CUTTING_ko.md section 1).

    Args:
        points (np.ndarray or None): (n, 3) blade collision vertices in the link frame; only read without a declaration.
        declared (array-like or None): the knife's ``edge_axis``: three finite numbers, not all zero. Its sign is kept.

    Returns:
        tuple: ((3,) unit vector in the link frame, "declared" or "pca").

    Raises:
        ValueError: if ``declared`` is not three finite numbers with a nonzero length.
    """
    if declared is None:
        return blade_edge_direction(points), "pca"
    d = np.asarray(declared, np.float64).reshape(-1)
    if d.shape != (3,) or not np.all(np.isfinite(d)) or not np.linalg.norm(d) > 0:
        raise ValueError(f"edge_axis must be three finite numbers, not all zero: got {declared!r}")
    return d / np.linalg.norm(d), "declared"


def forces_run_before(forces, end):
    """How many consecutive forces above zero end at index ``end``, counting back from it.

    The cut log's force_steps_before_cut: the steps of one contact run, up to the step the cut was decided at, during which
    the blade pushed. A step with no force (or a force that is not a number) ends the run.

    Args:
        forces (sequence of float): the normal force of each physics step of one contact run [N].
        end (int): the index of the step the cut was decided at; its own force counts.

    Returns:
        int: the length of the run that ends at ``end``, 0 when the force there is not above zero.

    Raises:
        ValueError: if ``end`` is not an index of ``forces``.
    """
    seq = list(forces)
    end = int(end)
    if not 0 <= end < len(seq):
        raise ValueError(f"end must index the {len(seq)} forces, not {end}")
    n = 0
    for f in reversed(seq[:end + 1]):
        if not float(f) > 0.0:
            break
        n += 1
    return n


def sustain_steps(sustain_s, dt, min_steps=MIN_SUSTAIN_STEPS):
    """How many consecutive physics steps the force must stay at or above the threshold.

    Args:
        sustain_s (float): the sustain time (s)
        dt (float): the physics step (s)
        min_steps (int): the floor, in physics steps

    Returns:
        int: the number of steps, at least ``min_steps``.
    """
    return max(int(min_steps), int(math.ceil(float(sustain_s) / float(dt) - 1e-9)))


REARM_TOLERANCE_S = 1e-9  # a sum of 120 steps of 1/120 s is 1.0 to within rounding


class RearmClock:
    """The simulated time between two looks of the rule (the re-arm counts this, not the number of looks).

    The rule is asked once per physics step in the teleop-style loops, so counting a fixed step per look would re-arm a
    knife four times too soon at 120 Hz physics and 1/30 s simulation steps.
    """

    def __init__(self):
        self._last = None

    def elapsed(self, now_s):
        """Seconds since the previous call (0.0 on the first call)."""
        now = float(now_s)
        if self._last is None:
            self._last = now
            return 0.0
        e = max(0.0, now - self._last)
        self._last = now
        return e


def rearm_step(clear_s, armed, touching, elapsed_s, rearm_s):
    """One look of a knife's re-arm: a blade touching a cuttable restarts the clear time; otherwise the clear time grows by
    elapsed_s, and a disarmed knife arms again once its clear time reaches rearm_s.

    Returns:
        tuple: (clear_s, armed)
    """
    if touching:
        return 0.0, armed
    clear_s = clear_s + float(elapsed_s)
    if not armed and clear_s >= rearm_s - REARM_TOLERANCE_S:
        armed = True
    return clear_s, armed


def cut_decision(steps, threshold_n, dt, sustain_s, start_overlap_m=DEFAULT_START_OVERLAP_M, min_steps=MIN_SUSTAIN_STEPS):
    """Whether a knife/cuttable contact history cuts.

    Args:
        steps (sequence of (force_n, separation_m)): one entry per physics step, the knife-cuttable pair's normal force
            (summed normal impulse / dt, N) and the smallest contact separation (m, negative when overlapping), or None when
            the pair has no contact in that step. The history is one sequence, so a sustained force may cross the step
            windows of the simulation.
        threshold_n (float): the cut threshold (N).
        dt (float): the physics step (s).
        sustain_s (float): how long the force must stay at or above the threshold (s).
        start_overlap_m (float): a contact that starts with separation below -start_overlap_m is not allowed to cut.
        min_steps (int): the sustain is never shorter than this many physics steps.

    Returns:
        dict: ``cut`` (bool), ``reason`` (str), ``step`` (index of the step where the cut is made, or None), and
        ``blocked_contacts`` (contacts that started overlapped).
    """
    needed = sustain_steps(sustain_s, dt, min_steps)
    run = 0
    in_contact = False
    blocked = False
    blocked_contacts = 0
    for i, (force, separation) in enumerate(steps):
        if separation is None:
            in_contact, run = False, 0
            continue
        if not in_contact:
            in_contact, run = True, 0
            blocked = separation < -start_overlap_m
            blocked_contacts += int(blocked)
        if blocked:
            run = 0
            continue
        if force >= threshold_n:
            run += 1
            if run >= needed:
                return {"cut": True, "reason": "sustained_force", "step": i, "blocked_contacts": blocked_contacts}
        else:
            run = 0
    reason = "contact_started_overlapped" if blocked_contacts else "no_sustained_force"
    return {"cut": False, "reason": reason, "step": None, "blocked_contacts": blocked_contacts}


class ContactRuns:
    """Consecutive physics steps of each knife/cuttable contact, keyed by pair (pure bookkeeping, no OmniGibson).

    The physics step counter advances by one per physics step, so a contact that continues from one step to the next
    has its steps one apart. A contact report for step n arrives after step n's counter tick, so two reports for
    consecutive steps differ by exactly 1; a step with no report leaves a gap of 2 or more, and the contact is over.
    A second report for the same step adds its impulses to that step.

    Attributes:
        current (dict): key -> {"last": step index, "steps": [(force_n, separation_m, point), ...]} for each contact in progress
        ended (list): (key, steps) of the contacts that ended since the last take_ended()
    """

    def __init__(self):
        self.current = {}
        self.ended = []

    def record(self, key, step, force, separation, point):
        """Add one physics step's force of a contact (summed normal impulse / dt) and its smallest separation."""
        run = self.current.get(key)
        if run is not None and step - run["last"] > 1:
            self._end(key)
            run = None
        if run is None:
            run = self.current[key] = {"last": step, "steps": []}
        if run["steps"] and run["last"] == step:
            f0, s0, p0 = run["steps"][-1]
            run["steps"][-1] = (f0 + force, min(s0, separation), p0)
        else:
            run["steps"].append((force, separation, point))
        run["last"] = step

    def close_stale(self, step):
        """End every contact that had no report at ``step`` (the last physics step)."""
        for key in [k for k, run in self.current.items() if run["last"] < step]:
            self._end(key)

    def forget(self, predicate):
        """Drop the contacts whose key satisfies ``predicate`` (their objects are gone)."""
        for key in [k for k in self.current if predicate(k)]:
            del self.current[key]

    def take_ended(self):
        """The contacts that ended since the last call, as (key, steps); the list starts again."""
        ended, self.ended = self.ended, []
        return ended

    def _end(self, key):
        run = self.current.pop(key)
        self.ended.append((key, run["steps"]))
