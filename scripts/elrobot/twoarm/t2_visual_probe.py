# SPDX-License-Identifier: Apache-2.0
"""The particle part of the visual penetration (V2's), by the facet planes of each arm and knife part, with the candidate lists reused between
physics steps. The record code and measure_visual_probe.py both import this module.

A particle's value on a part is the largest of the part's facet planes at the particle: negative inside (minus the depth to the nearest facet,
exact), and outside a lower bound on the distance to the part (never above it). A step's value for a particle is the least value over the
placed parts, clamped to the band; the part index is the one that gives it (the first one, on a tie).

Two forms that give the same numbers:
  probe_step_planes / probe_step_unpruned_clamped: the reference. Every particle in each part's box (its corners, grown by the band) is tested.
  probe_step_pruned: the same values and parts. The candidate lists are built once and reused while the particles and the parts have moved less
     than SLACK_M in total. A list holds every particle the reference would test at the poses it serves. A cheap test on SUB_PLANES facet planes
     drops only the candidates whose full value is at the band or beyond: the largest value over a subset of the planes is a lower bound on the
     largest over all of them.

Frames: the particles and the placed parts must be in one frame. The solver's particles are used in the solver's frame, and the parts' poses
are taken there by solver_pose (one rigid map of the pose, so each point's local coordinates are unchanged). No particle is transformed per
step.

What the value means (limits, not tuned here):
  inside a part: the value is minus the depth to the nearest facet, exact up to rounding.
  outside a part: the value is a lower bound on the distance, never above it, and below it by a few millimetres at most (measured at 3.01 mm on
     the accuracy points). So the outside value is conservative and its sign is exact.
"""

import time

import numpy as np
from scipy.spatial import ConvexHull

BAND_M = 0.012  # the band: a value at or beyond it is recorded as the band
SLACK_M = 0.010  # a list built at one pose serves later steps while the particles and the parts have moved less than this in total
SUB_PLANES = 12  # the facet planes of the cheap rejection, spread over the facet normals


def spread_normals(n, k=SUB_PLANES):
    """Indices of k unit normals spread over the sphere (farthest point first): the subset of planes for the cheap rejection."""
    k = min(k, n.shape[0])
    chosen = [0]
    dist = 1.0 - n @ n[0]
    for _ in range(k - 1):
        j = int(np.argmax(dist))
        chosen.append(j)
        dist = np.minimum(dist, 1.0 - n @ n[j])
    return np.array(chosen, dtype=np.int64)


class PartPlanes:
    """A convex part by its facet planes (n.x + d <= 0 inside), with its points, its box, and the subset the cheap rejection uses."""

    def __init__(self, points):
        pts = np.asarray(points, dtype=float)
        eq = np.unique(np.round(ConvexHull(pts).equations, 12), axis=0)  # coplanar triangles give one plane
        self.pts = pts
        self.n = np.ascontiguousarray(eq[:, :3])
        self.d = np.ascontiguousarray(eq[:, 3])
        self.lo = pts.min(axis=0)
        self.hi = pts.max(axis=0)
        self.corners = np.array([[x, y, z] for x in (self.lo[0], self.hi[0]) for y in (self.lo[1], self.hi[1]) for z in (self.lo[2], self.hi[2])])
        self.sub = spread_normals(self.n)
        self.n_sub = np.ascontiguousarray(self.n[self.sub])
        self.d_sub = np.ascontiguousarray(self.d[self.sub])


def value_planes(parts_planes, k, local):
    """The plane value of local points (n, 3) for part k: max_i(n_i.x + d_i), in chunks to bound the memory."""
    pp = parts_planes[k]
    out = np.empty(local.shape[0])
    step = max(1, int(4e6 // max(1, pp.n.shape[0])))
    for s0 in range(0, local.shape[0], step):
        out[s0:s0 + step] = (local[s0:s0 + step] @ pp.n.T + pp.d[None]).max(axis=1)
    return out


def probe_step_planes(parts_planes, placed, P):
    """The reference, one step: each particle's least value over the placed parts, for the particles in each part's box grown by the band.
    placed: [(part index, 4x4 pose)] in the particles' frame. Returns (best (N,), part index (N,)); best is inf where no part was tested."""
    best = np.full(P.shape[0], np.inf)
    part_of = np.zeros(P.shape[0], dtype=np.int64)
    for k, (pi, T) in enumerate(placed):
        pp = parts_planes[pi]
        R, t = T[:3, :3], T[:3, 3]
        cw = pp.corners @ R.T + t
        wlo, whi = cw.min(axis=0) - BAND_M, cw.max(axis=0) + BAND_M
        sel = np.nonzero(np.all((P >= wlo) & (P <= whi), axis=1))[0]
        if sel.size == 0:
            continue
        L = (P[sel] - t) @ R
        v = value_planes(parts_planes, pi, L)
        better = v < best[sel]
        best[sel[better]] = v[better]
        part_of[sel[better]] = k
    return best, part_of


def _finish(best, part_of, P):
    """The step's output from the least value and its part. The value is clamped to the band, and a particle at the band or beyond has no part
    (-1): its value is not a distance the record may name a part for. A particle whose position is not finite is NaN, with no part: it is not
    measured, and neither the band nor a stale list may stand in for it."""
    best = np.minimum(best, BAND_M)
    part_of = np.where(best >= BAND_M, -1, part_of)
    if not np.isfinite(P).all():
        bad = ~np.all(np.isfinite(P), axis=1)
        best = np.where(bad, np.nan, best)
        part_of = np.where(bad, -1, part_of)
    return best, part_of


def _poses_finite(placed):
    """True when every placed part's pose is finite. A pose that is not finite leaves the part unmeasured, so the whole step is."""
    return all(bool(np.isfinite(T).all()) for _, T in placed)


def _all_nan(P):
    """A step's output when it cannot be measured: every value NaN, every part -1."""
    return np.full(P.shape[0], np.nan), np.full(P.shape[0], -1, dtype=np.int64)


def probe_step_unpruned_clamped(parts_planes, placed, P):
    """The reference clamped to the band (see _finish): the values and parts that probe_step_pruned must reproduce. A placed pose that is not
    finite makes the step unmeasured (all NaN)."""
    if not _poses_finite(placed):
        return _all_nan(P)
    best, part_of = probe_step_planes(parts_planes, placed, P)
    return _finish(best, part_of, P)


def probe_step_nobox(parts_planes, placed, P):
    """The diagnostic: the planes over every particle, with no candidate box, clamped to the band. Its gap to the reference is what the box drops."""
    best = np.full(P.shape[0], np.inf)
    for pi, T in placed:
        L = (P - T[:3, 3]) @ T[:3, :3]
        best = np.minimum(best, value_planes(parts_planes, pi, L))
    return np.minimum(best, BAND_M)


class Cache:
    """The candidate lists of a run, with the particles and the placed parts' corners they were built at, the parts' indices, and the number
    of builds."""

    def __init__(self):
        self.lists = None
        self.ref_P = None
        self.ref_all_finite = False
        self.ref_finite = None
        self.ref_cw = None
        self.ref_pi = None
        self.rebuilds = 0


def _add(tm, name, t0):
    tm[name] = tm.get(name, 0.0) + (time.perf_counter() - t0)


def _build_lists(parts_planes, placed, P, cache, tm):
    """The lists at this pose: for each part, the particles in its corners' box grown by the band and the slack. One wide filter over all the
    particles, then each part's list from the wide filter's few."""
    t0 = time.perf_counter()
    boxes, cws = [], []
    for pi, T in placed:
        cw = parts_planes[pi].corners @ T[:3, :3].T + T[:3, 3]
        cws.append(cw)
        boxes.append((cw.min(axis=0) - BAND_M - SLACK_M, cw.max(axis=0) + BAND_M + SLACK_M))
    ulo = np.min([b[0] for b in boxes], axis=0)
    uhi = np.max([b[1] for b in boxes], axis=0)
    S0 = np.nonzero(np.all((P >= ulo) & (P <= uhi), axis=1))[0]
    _add(tm, "wide_filter", t0)
    t0 = time.perf_counter()
    P0 = P[S0]
    cache.lists = [S0[np.all((P0 >= lo) & (P0 <= hi), axis=1)] for lo, hi in boxes]
    _add(tm, "list_build", t0)
    cache.ref_P, cache.ref_cw, cache.ref_pi = P.copy(), cws, [pi for pi, _ in placed]
    cache.ref_all_finite = bool(np.isfinite(P).all())
    cache.ref_finite = np.all(np.isfinite(P), axis=1)
    cache.rebuilds += 1


def _motion(parts_planes, placed, P, cache):
    """The largest particle displacement and the largest corner displacement since the build, in the frame's units. A face of a part's box is
    the extreme of its corners, so no face moves more than the largest corner displacement. A particle without a position has no displacement
    here: the caller rebuilds when the set of particles with positions has changed."""
    d = P - cache.ref_P
    if not np.isfinite(d).all():
        d[~np.all(np.isfinite(d), axis=1)] = 0.0
    dp = float(np.sqrt(np.einsum("ij,ij->i", d, d).max())) if d.shape[0] else 0.0
    dpart = 0.0
    for k, (pi, T) in enumerate(placed):
        cw = parts_planes[pi].corners @ T[:3, :3].T + T[:3, 3]
        dpart = max(dpart, float(np.sqrt(((cw - cache.ref_cw[k]) ** 2).sum(axis=1)).max()))
    return dp, dpart


def probe_step_pruned(parts_planes, placed, P, cache, timing=None):
    """One step with the candidate lists reused. Returns (best (N,), part index (N,), rebuilt): best is clamped to the band, a particle at the band
    has part -1, and a particle without a finite position has best NaN and part -1 (see _finish). A placed pose that is not finite makes the step
    unmeasured (all NaN, all parts -1) and drops the lists, so the next step with finite poses builds them afresh (rebuilt is False here: nothing
    was built). The lists are rebuilt when the particles that have a position change, and when the motion reaches the slack. The motion is
    finite on every reachable input (non-finite particle rows count as no motion, and the poses are finite at this point), so "not below the
    slack" and "at or above it" agree; the negated form is kept as a guard. It gives the values and the parts of probe_step_unpruned_clamped at
    every step. timing (an optional dict) gets the seconds of each stage added to it."""
    tm = timing if timing is not None else {}
    if not _poses_finite(placed):
        # unmeasured: the lists are dropped, so the next step with finite poses builds them afresh (no build happens here: rebuilt is False)
        cache.lists = None
        best, part_of = _all_nan(P)
        return best, part_of, False
    t0 = time.perf_counter()
    all_finite = bool(np.isfinite(P).all())
    if cache.lists is None or cache.ref_pi != [pi for pi, _ in placed] or cache.ref_P.shape != P.shape:
        rebuild = True
    elif all_finite and cache.ref_all_finite:
        rebuild = False  # the common case: every particle has a position, as at the build
    else:  # a particle that gained or lost a position is not in the lists
        rebuild = not np.array_equal(np.all(np.isfinite(P), axis=1), cache.ref_finite)
    if not rebuild:
        dp, dpart = _motion(parts_planes, placed, P, cache)
        rebuild = not (dp + dpart < SLACK_M)  # written as the negation so that a NaN motion rebuilds
    _add(tm, "motion_check", t0)
    if rebuild:
        _build_lists(parts_planes, placed, P, cache, tm)
    best = np.full(P.shape[0], np.inf)
    part_of = np.zeros(P.shape[0], dtype=np.int64)
    for k, (pi, T) in enumerate(placed):
        idx = cache.lists[k]
        if idx.size == 0:
            continue
        pp = parts_planes[pi]
        R, t = T[:3, :3], T[:3, 3]
        t0 = time.perf_counter()
        cw = pp.corners @ R.T + t
        Pc = P[idx]
        sel = idx[np.all((Pc >= cw.min(axis=0) - BAND_M) & (Pc <= cw.max(axis=0) + BAND_M), axis=1)]  # the reference's candidates here
        _add(tm, "candidate_box", t0)
        if sel.size == 0:
            continue
        t0 = time.perf_counter()
        L = (P[sel] - t) @ R
        keep = (L @ pp.n_sub.T + pp.d_sub[None]).max(axis=1) < BAND_M  # at the band or beyond on the subset: beyond it in full
        sel, L = sel[keep], L[keep]
        _add(tm, "subset_reject", t0)
        if sel.size == 0:
            continue
        t0 = time.perf_counter()
        v = value_planes(parts_planes, pi, L)
        _add(tm, "facets", t0)
        better = v < best[sel]
        best[sel[better]] = v[better]
        part_of[sel[better]] = k
    best, part_of = _finish(best, part_of, P)
    return best, part_of, rebuild


def solver_pose(T_rig, rig_from_solver):
    """A placed part's pose given in the rig frame, expressed in the solver's frame. The same rigid map is applied to the pose, so each point's
    local coordinates are the same in both frames.

    Args:
        T_rig: (4, 4) the part's pose in the rig frame.
        rig_from_solver: (4, 4) the map of solver points into the rig frame (x_rig = A x_solver + b).

    Returns:
        (4, 4) the pose in the solver frame: inv(rig_from_solver) @ T_rig.
    """
    return np.linalg.inv(np.asarray(rig_from_solver, dtype=float)) @ np.asarray(T_rig, dtype=float)


def probe_step_timed(read_positions, parts_planes, placed, cache, seconds, timing=None):
    """probe_step_pruned on the solver's particles as read_positions() returns them, with the read (the copy to the host, where the backend
    needs one) inside the step's time. The time is appended to seconds."""
    t0 = time.perf_counter()
    P = np.asarray(read_positions(), dtype=float)
    out = probe_step_pruned(parts_planes, placed, P, cache, timing=timing)
    seconds.append(time.perf_counter() - t0)
    return out


def step_time_summary(seconds, cache=None):
    """The record's keys for the probe's per-step time, copy included: the median and the largest, in ms, the number of steps, and (with the
    cache) the number of list builds over the run, since the median is only the cost of a run whose lists are reused. An empty list gives no keys
    (the record leaves them out)."""
    if not seconds:
        return {}
    ms = np.asarray(seconds, dtype=float) * 1000.0
    out = {"vis_particle_probe_median_ms": float(np.median(ms)), "vis_particle_probe_max_ms": float(ms.max()),
           "vis_particle_probe_steps": int(ms.size)}
    if cache is not None:
        out["vis_particle_probe_rebuilds"] = int(cache.rebuilds)
    return out


def make_probe_step(*, parts_planes, link_names, knife_names, robot, T_knife, read_positions, rig_from_solver, cache, bolster_names=None):
    """The loop's probe port (t2_episode_loop.Ports.probe_step): probe_step(step, result) -> (min_m, part, rebuilds), for one run.

    The parts are placed from the step's joints, the same kinematics as the two-arm gap (t2_two_arm_gap, t2_knife_path): both arms' link
    poses from q16 (arm_poses.arm_link_poses at the arms' bases) and the knife at its mount on the right arm (t2_knife_path._knife_world). Only
    the particles come from the simulator: read_positions() gives them in the solver's frame, and the probe reads them, never writes.

    Args:
        parts_planes: PartPlanes for the link parts (in link_names order) followed by the knife parts (in knife_names order).
        link_names: the arm link names, one per link part (both arms use the same names).
        knife_names: the knife's part names (their parts follow the links in parts_planes).
        robot: an elrobot_kin.Robot.
        T_knife: the knife mount (4x4, t2_knife_path.load_t_knife).
        read_positions: callable() -> (N, 3) the solver's particle positions (read only).
        rig_from_solver: (4, 4) the map of solver points into the rig frame.
        cache: this run's Cache (the candidate lists; their builds are counted).
        bolster_names: the knife parts that make the bolster's clearance: the bolster (the support) and the handle, never the blade. None (the
            default) gives the three-value result; with names, the result has a fourth value, the least value over these parts only [m]: the
            bolster clearance V1's 7a reads (the V1 runner must give the port these names).

    Returns:
        callable(step, result) -> (min_m, part, rebuilds[, bolster_m]): the least value over the particles [m] (NaN when the step is not
        measured), the index of the part that gives it in parts_planes (-1 when none), the list builds so far, and (with bolster_names) the
        least value over the bolster and handle parts [m] (NaN when none is measured).

    Raises:
        ValueError: the parts do not match the link and knife names; or, when called, the step result has no joints (q16). A raise is the
            loop's to count (the step is then unmeasured).
    """
    import arm_poses  # the same forward kinematics as the two-arm gap
    from arm_ik import BASE_WORLD_M
    from t2_knife_path import _knife_world

    n_links = len(link_names)
    if len(parts_planes) != n_links + len(knife_names):
        raise ValueError(f"{len(parts_planes)} parts for {n_links} link names and {len(knife_names)} knife names")
    rig_from_solver = np.asarray(rig_from_solver, dtype=float)
    bolster_index = None
    bolster_cache = _new_cache()
    if bolster_names is not None:
        unknown = [n for n in bolster_names if n not in knife_names]
        if unknown or "knife_blade" in bolster_names:
            raise ValueError(f"the bolster names must be knife parts other than the blade: unknown {unknown}")
        bolster_index = {n_links + knife_names.index(n) for n in bolster_names}

    def probe_step(step, result):
        q16 = getattr(result, "q16", None)
        if q16 is None:
            raise ValueError(f"physics step {step}: the step result has no joints (q16), so the parts cannot be placed")
        q = np.asarray(q16, dtype=float).reshape(16)
        if not np.isfinite(q).all():
            return float("nan"), -1, cache.rebuilds  # the joints are not finite: the step is not measured
        left = arm_poses.arm_link_poses(robot, q[0:7], q[7], BASE_WORLD_M["left"])
        right = arm_poses.arm_link_poses(robot, q[8:15], q[15], BASE_WORLD_M["right"])
        knife = _knife_world(robot, q[8:15], T_knife)
        rig_placed = []
        for poses in (left, right):
            for k, name in enumerate(link_names):
                if name in poses:
                    rig_placed.append((k, poses[name]))
        for j in range(len(knife_names)):
            rig_placed.append((n_links + j, knife))
        if not rig_placed:
            return _out(float("nan"), -1, cache.rebuilds, float("nan"), bolster_names)
        placed = [(pi, solver_pose(T, rig_from_solver)) for pi, T in rig_placed]
        P = np.asarray(read_positions(), dtype=float)
        best, placed_index, _rebuilt = probe_step_pruned(parts_planes, placed, P, cache)
        bolster_m = float("nan")
        if bolster_index is not None:
            placed_b = [(pi, T) for pi, T in placed if pi in bolster_index]
            if placed_b:
                best_b, _idx_b, _r = probe_step_pruned(parts_planes, placed_b, P, bolster_cache)
                if np.isfinite(best_b).any():
                    bolster_m = float(np.nanmin(best_b))
        if not np.isfinite(best).any():
            return _out(float("nan"), -1, cache.rebuilds, bolster_m, bolster_names)
        i = int(np.nanargmin(best))
        k = int(placed_index[i])  # the placed entry, or -1 for a value at the band (no part: placed[-1] would name the last part)
        part = int(placed[k][0]) if k >= 0 else -1  # the placed entry's part index in parts_planes
        return _out(float(best[i]), part, cache.rebuilds, bolster_m, bolster_names)

    return probe_step


def _new_cache():
    """A fresh candidate-list cache for a subset of the placed parts (the bolster's), kept apart from the run's own cache."""
    return Cache()


def _out(min_m, part, rebuilds, bolster_m, bolster_names):
    """The probe's result: the three values, and the bolster's fourth when the probe was built with bolster names."""
    if bolster_names is None:
        return min_m, part, rebuilds
    return min_m, part, rebuilds, bolster_m


def part_planes_from_hulls(hulls_path):
    """The probe's parts from collider_hulls.npz (the source ExactClearance reads with shape="stl"): the PartPlanes of the arm's links, then the
    knife's parts, in the order make_probe_step takes them.

    A link's points are its visible mesh (``<name>__stl_points``); the knife has no mesh, so its collider stands in (exact_clearance's rule, the
    same points). The links are the file's parts that are not knife parts (the arm's 19, both arms share the names).

    Returns:
        (parts_planes, link_names, knife_names): the PartPlanes, and the two name lists make_probe_step takes.
    """
    import exact_clearance as EC  # the shape="stl" points of a part (its collider for the knife)

    with np.load(hulls_path) as z:
        names = [str(n) for n in z["part_names"]]
        knife_names = [n for n in names if n.startswith("knife_")]
        link_names = [n for n in names if not n.startswith("knife_")]
        parts_planes = [PartPlanes(EC._chosen_points(z, name, "stl")) for name in link_names + knife_names]
    if not knife_names:
        raise ValueError(f"{hulls_path} has no knife parts")
    return parts_planes, link_names, knife_names
