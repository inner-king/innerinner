# SPDX-License-Identifier: Apache-2.0
"""Cost and accuracy of the particle probe (the visual penetration's particle part), measured before the record code uses it.

The planes method (c), its pruned form and the helpers live in t2_visual_probe.py (the record code imports it). This script measures them and
the two other methods it compared earlier, the signed grid (b2) and the point-to-triangle (b).

Limits (set before the measurement, not moved by the result):
  budget: the median per physics step at most 10 ms, for 33k particles and the real shells, the particles' copy to the host included, and the
          rig-to-solver map (none per step: the parts' poses are taken into the solver's frame).
  accuracy for (c), by the code lead: (i) no sign mismatch; (ii) the depth inside within 0.01 mm of the exact depth; (iii) the value outside never
          above the exact distance (a lower bound). The outside gap is recorded as the slack. The 0.1 mm line of the grid methods (b, b2) is kept
          as the measurement of those methods only.

Run from the worktree root:  python scripts/elrobot/twoarm/measure_visual_probe.py          (the three methods, the first table)
                             python scripts/elrobot/twoarm/measure_visual_probe.py --pruning (the pruned probe's report)
It needs the pinned plan, the kitchen layout and the collider hulls (it reads them where the tests do).
"""

import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # the repo this script is in: simfoundry must be this tree's, not an older clone on the path
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from t2_visual_probe import BAND_M, PartPlanes, probe_step_planes, value_planes  # noqa: E402
import t2_visual_probe as V  # noqa: E402

GRID_M = 0.001  # the grid's spacing (1 mm)
MARGIN_M = 0.012  # the grid's margin round each part's box
BUDGET_MS = 10.0  # the median per physics step (set before the measurement)
ACCURACY_M = 0.0001  # 0.1 mm (set before the measurement)
SIGN_LIMIT_M = 0.0001  # a sign mismatch is allowed only within this of zero
N_POINTS = 10000


def hull_of(points):
    """The part's hull: its triangles (A, B, C) and the facet planes (n, d): n.x + d <= 0 inside."""
    pts = np.asarray(points, dtype=float)
    h = ConvexHull(pts)
    tri = pts[h.simplices]
    return tri[:, 0], tri[:, 1], tri[:, 2], h.equations[:, :3], h.equations[:, 3]


def _segment(P, A, B):
    """The distance from points P (n, 3) to the segments AB (m, 3): (n, m)."""
    AB = B - A
    L2 = np.einsum("mk,mk->m", AB, AB)
    t = np.einsum("nmk,mk->nm", P[:, None, :] - A[None], AB) / np.where(L2 > 0, L2, 1.0)[None]
    t = np.clip(t, 0.0, 1.0)
    Q = A[None] + t[..., None] * AB[None]
    return np.linalg.norm(P[:, None, :] - Q, axis=2)


def point_triangle_distance(P, A, B, C):
    """The distance from each point of P (n, 3) to each triangle (A, B, C) (m, 3): (n, m). Exact: the plane projection when it lies inside the
    triangle, else the nearest of the three edges."""
    AB, AC = B - A, C - A
    nrm = np.cross(AB, AC)
    nlen = np.linalg.norm(nrm, axis=1)
    nrm = nrm / np.where(nlen > 0, nlen, 1.0)[:, None]
    dist_plane = np.einsum("nmk,mk->nm", P[:, None, :] - A[None], nrm)  # signed distance to each triangle's plane
    Q = P[:, None, :] - dist_plane[..., None] * nrm[None]
    c0 = np.einsum("mk,nmk->nm", nrm, np.cross(B[None] - A[None], Q - A[None]))
    c1 = np.einsum("mk,nmk->nm", nrm, np.cross(C[None] - B[None], Q - B[None]))
    c2 = np.einsum("mk,nmk->nm", nrm, np.cross(A[None] - C[None], Q - C[None]))
    inside = (c0 >= 0) & (c1 >= 0) & (c2 >= 0)
    d_edges = np.minimum(np.minimum(_segment(P, A, B), _segment(P, B, C)), _segment(P, C, A))
    return np.where(inside, np.abs(dist_plane), d_edges)


class PartGrid:
    """A part's signed distance on a grid in the part's frame: the depth to the nearest facet inside (negative), the exact distance outside
    within the band, and the band beyond it."""

    def __init__(self, points, grid_m=GRID_M, margin_m=MARGIN_M, band_m=BAND_M):
        self.A, self.B, self.C, self.n, self.d = hull_of(points)
        self.band = band_m
        pts = np.asarray(points, dtype=float)
        self.lo = pts.min(axis=0) - margin_m
        hi = pts.max(axis=0) + margin_m
        self.h = grid_m
        self.shape = tuple(int(np.ceil((hi[k] - self.lo[k]) / grid_m)) + 1 for k in range(3))
        self.values = self._fill()

    def _fill(self):
        nx, ny, nz = self.shape
        xs = self.lo[0] + self.h * np.arange(nx)
        ys = self.lo[1] + self.h * np.arange(ny)
        zs = self.lo[2] + self.h * np.arange(nz)
        G = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
        lb = np.empty(G.shape[0])
        chunk = max(1, int(4e6 // max(1, self.n.shape[0])))
        for s in range(0, G.shape[0], chunk):
            lb[s:s + chunk] = (G[s:s + chunk] @ self.n.T + self.d[None]).max(axis=1)
        val = np.full(G.shape[0], self.band)
        inside = lb <= 0.0
        val[inside] = lb[inside]  # the nearest facet's plane: minus the depth inside the hull
        near = np.nonzero((lb > 0.0) & (lb <= self.band))[0]  # a plane's distance is a lower bound outside: the rest are beyond the band
        for s in range(0, near.size, max(1, int(2e6 // max(1, self.A.shape[0])))):
            idx = near[s:s + max(1, int(2e6 // max(1, self.A.shape[0])))]
            val[idx] = np.minimum(point_triangle_distance(G[idx], self.A, self.B, self.C).min(axis=1), self.band)
        return val.reshape(self.shape)

    def lookup(self, local):
        """Trilinear interpolation at the points local (n, 3) in the part's frame; the band beyond the grid."""
        f = (local - self.lo) / self.h
        i0 = np.floor(f).astype(np.int64)
        out = np.full(local.shape[0], self.band)
        ok = np.all((i0 >= 0) & (i0 < np.array(self.shape) - 1), axis=1)
        if not ok.any():
            return out
        i = i0[ok]
        t = f[ok] - i
        v = self.values
        x0, y0, z0 = i[:, 0], i[:, 1], i[:, 2]
        tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
        c = np.zeros(i.shape[0])
        for dx, wx in ((0, 1 - tx), (1, tx)):
            for dy, wy in ((0, 1 - ty), (1, ty)):
                for dz, wz in ((0, 1 - tz), (1, tz)):
                    c += wx * wy * wz * v[x0 + dx, y0 + dy, z0 + dz]
        out[ok] = c
        return out


def probe_step_grid(grids, placed, P):
    """(b2) One step: each particle's least signed distance over the placed parts, read from the grids. placed: [(grid index, 4x4 world pose)].
    Returns (best (N,), part index (N,))."""
    best = np.full(P.shape[0], BAND_M)
    part_of = np.zeros(P.shape[0], dtype=np.int64)
    for k, (gi, T) in enumerate(placed):
        grid = grids[gi]
        R, t = T[:3, :3], T[:3, 3]
        local = (P - t) @ R  # the particles in the part's frame (R is a rotation)
        hi = grid.lo + np.array(grid.shape) * grid.h
        sel = np.all((local >= grid.lo - BAND_M) & (local <= hi + BAND_M), axis=1)
        if not sel.any():
            continue
        v = grid.lookup(local[sel])
        idx = np.nonzero(sel)[0]
        better = v < best[idx]
        best[idx[better]] = v[better]
        part_of[idx[better]] = k
    return best, part_of


def probe_step_triangles(parts, placed, P):
    """(b) One step: each particle's least signed distance over the placed parts, by the distance to every triangle of each part's hull for the
    candidates (those within the band of the part's box). placed: [(part index, 4x4 world pose)]."""
    best = np.full(P.shape[0], BAND_M)
    part_of = np.zeros(P.shape[0], dtype=np.int64)
    for k, (pi, T) in enumerate(placed):
        A, B, C, n, d = parts[pi]
        R, t = T[:3, :3], T[:3, 3]
        local = (P - t) @ R
        lo = np.min(np.vstack([A, B, C]).reshape(-1, 3), axis=0) - BAND_M
        hi = np.max(np.vstack([A, B, C]).reshape(-1, 3), axis=0) + BAND_M
        sel = np.nonzero(np.all((local >= lo) & (local <= hi), axis=1))[0]
        if sel.size == 0:
            continue
        L = local[sel]
        outside = (L @ n.T + d[None]).max(axis=1) > 0.0
        dist = np.full(sel.size, BAND_M)
        if outside.any():
            cand = L[outside]
            dd = np.empty(cand.shape[0])
            step = max(1, int(2e6 // max(1, A.shape[0])))
            for s in range(0, cand.shape[0], step):
                dd[s:s + step] = point_triangle_distance(cand[s:s + step], A, B, C).min(axis=1)
            dist[np.nonzero(outside)[0]] = dd
        inside_lb = (L[~outside] @ n.T + d[None]).max(axis=1)
        dist[np.nonzero(~outside)[0]] = inside_lb
        dist = np.minimum(dist, BAND_M)
        better = dist < best[sel]
        best[sel[better]] = dist[better]
        part_of[sel[better]] = k
    return best, part_of


def triangle_value(local, A, B, C, n, d):
    """(b)'s signed distance of local points to a part's hull: the facet planes inside, the distance to the nearest triangle outside."""
    lb = (local @ n.T + d[None]).max(axis=1)
    out = lb.copy()
    outside = np.nonzero(lb > 0.0)[0]
    step = max(1, int(2e6 // max(1, A.shape[0])))
    for s0 in range(0, outside.size, step):
        idx = outside[s0:s0 + step]
        out[idx] = point_triangle_distance(local[idx], A, B, C).min(axis=1)
    return out


def reference_parts(exact, part, local_pts):
    """The reference for the planes method: inside (the sign) by the planes, the depth inside as the least distance to the hull's triangles (an
    independent measure), and outside the library's GJK distance. Returns (inside (n,) bool, value (n,): the depth inside, the distance outside)."""
    from exact_clearance import Part

    A, B, C, n, d = hull_of(part.points)
    inside = (local_pts @ n.T + d[None]).max(axis=1) < 0.0
    value = np.empty(local_pts.shape[0])
    ins = np.nonzero(inside)[0]
    step = max(1, int(2e6 // max(1, A.shape[0])))
    for s0 in range(0, ins.size, step):
        idx = ins[s0:s0 + step]
        value[idx] = point_triangle_distance(local_pts[idx], A, B, C).min(axis=1)
    for k in np.nonzero(~inside)[0]:
        value[k] = float(exact._pair_distance(part, Part("convex body", local_pts[k][None, :], None, None)))
    return inside, value


def reference_signed(exact, part, local_pts):
    """The exact signed distance of local points to a part (the part's points in the part's frame): the facet planes inside, the library's
    GJK distance outside (ExactClearance._pair_distance against a point body)."""
    from exact_clearance import Part

    A, B, C, n, d = hull_of(part.points)
    out = np.empty(local_pts.shape[0])
    for k, p in enumerate(local_pts):
        lb = float((n @ p + d).max())
        if lb <= 0.0:
            out[k] = lb
        else:
            out[k] = float(exact._pair_distance(part, Part("convex body", p[None, :], None, None)))
    return out


def main():
    import elrobot_kin as ek
    import t2_knife_path as K
    import t2_kitchen as KI
    import t2_layout as L
    import t2_mpm_tofu as M
    import t2_two_arm_gap as TG
    import arm_poses
    from arm_ik import BASE_WORLD_M
    from exact_clearance import ExactClearance

    layout, _ = L.load_pinned_layout()
    plan = KI.kitchen_plan(layout)
    sim, _c, _k, S = M.build_run_solver(plan, "knife", "cpu", plan["board_top_kitchen_m"], coupler_factory=lambda c, k: None)
    P_rig = np.ascontiguousarray(M.Frame(S).to_world(np.asarray(sim.positions(), dtype=float)) - np.asarray(plan["rig_t"], dtype=float))
    print(f"particles {P_rig.shape[0]}")
    rows, names = L.load_plan_rows(64, "top")
    robot = ek.Robot()
    T_knife = K.load_t_knife()
    exact = ExactClearance(TWOARM_HULLS, T_G_knife=T_knife, shape="stl")

    part_names = list(exact.links) + [f"knife:{n}" for n in exact.knife]
    parts = [exact.links[n] for n in exact.links] + [exact.knife[n] for n in exact.knife]
    t0 = time.perf_counter()
    grids = [PartGrid(p.points) for p in parts]
    print(f"precompute grids: {len(grids)} parts in {time.perf_counter() - t0:.1f} s; cells {sum(int(np.prod(g.shape)) for g in grids)}")
    tri_parts = [hull_of(p.points) for p in parts]

    # --- accuracy: random points within 10 mm of each part, against the exact signed distance (grid (b2) and triangles (b))
    rng = np.random.default_rng(0)
    errs, mism, mism_big = [], 0, 0
    mism_c_total, depth_err_c, out_viol_c = 0, [], []
    planes = [PartPlanes(p.points) for p in parts]
    errs_b, mism_b, mism_big_b = [], 0, 0
    worst = (0.0, "")
    per_part = [N_POINTS // len(parts)] * len(parts)
    t0 = time.perf_counter()
    for k, part in enumerate(parts):
        A, B, C, n, d = tri_parts[k]
        m = per_part[k]
        pick = rng.integers(0, A.shape[0], m)
        u = rng.random((m, 2))
        flip = u.sum(axis=1) > 1
        u[flip] = 1 - u[flip]
        surf = A[pick] + u[:, :1] * (B[pick] - A[pick]) + u[:, 1:] * (C[pick] - A[pick])
        dirs = rng.normal(size=(m, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        local = surf + dirs * rng.uniform(0.0, 0.010, m)[:, None]
        ref = reference_signed(exact, part, local)
        got = grids[k].lookup(local)
        diff = np.abs(got - ref)
        errs.append(diff)
        if diff.max() > worst[0]:
            worst = (float(diff.max()), part_names[k])
        wrong = np.sign(got) != np.sign(ref)
        mism += int(wrong.sum())
        mism_big += int((wrong & (np.abs(ref) >= SIGN_LIMIT_M)).sum())
        inside_ref, val_ref = reference_parts(exact, part, local)
        v_c = value_planes(planes, k, local)
        sign_c = int(np.sum((v_c < 0.0) != inside_ref))
        mism_c_total += sign_c
        depth_err = np.abs(-v_c[inside_ref] - val_ref[inside_ref]) if inside_ref.any() else np.zeros(0)
        depth_err_c.append(depth_err)
        out_viol = v_c[~inside_ref] - (val_ref[~inside_ref] + 1e-9)  # the lower-bound property: value <= distance (+1e-6 mm)
        out_viol_c.append(out_viol)
        got_b = triangle_value(local, A, B, C, n, d)
        errs_b.append(np.abs(got_b - ref))
        wrong_b = np.sign(got_b) != np.sign(ref)
        mism_b += int(wrong_b.sum())
        mism_big_b += int((wrong_b & (np.abs(ref) >= SIGN_LIMIT_M)).sum())
    errs = np.concatenate(errs)
    errs_b = np.concatenate(errs_b)
    print(f"accuracy on {sum(per_part)} points in {time.perf_counter() - t0:.1f} s")
    print(f"  (b2) grid:      max error {errs.max() * 1000:.4f} mm (part {worst[1]}), median {np.median(errs) * 1000:.4f} mm; sign mismatches {mism} (|d| >= 0.1 mm: {mism_big})")
    print(f"  (b)  triangles: max error {errs_b.max() * 1000:.4f} mm, median {np.median(errs_b) * 1000:.4f} mm; sign mismatches {mism_b} (|d| >= 0.1 mm: {mism_big_b})")
    de = np.concatenate(depth_err_c) if depth_err_c else np.zeros(1)
    ov = np.concatenate(out_viol_c) if out_viol_c else np.zeros(1)
    print(f"  (c)  planes:    sign mismatches {mism_c_total} (all points); inside depth error max {de.max() * 1000:.6f} mm; outside value above the distance by at most {max(ov.max(), 0.0) * 1000:.6f} mm")

    # --- cost per physics step: the plan's steps (the arms and the knife at the plan's poses), median and max over repeats
    steps16 = TG.planned_steps16(rows)
    probes = sorted(set([names.index("P2b"), names.index("P2b") + 5, names.index("R3b") + 4, names.index("R3b") + 9]
                        + list(range(10, len(names), 15))))
    times_grid, times_tri, times_planes = [], [], []
    for t in probes:
        s = t * 12 + 11
        q = steps16[s]
        lp = arm_poses.arm_link_poses(robot, q[0:7], q[7], BASE_WORLD_M["left"])
        rp = arm_poses.arm_link_poses(robot, q[8:15], q[15], BASE_WORLD_M["right"])
        from t2_knife_path import _knife_world

        kw = _knife_world(robot, q[8:15], T_knife)
        placed_grid, placed_tri = [], []
        for poses in (lp, rp):
            for k, name in enumerate(exact.links):
                T_ = poses.get(name)
                if T_ is not None:
                    placed_grid.append((k, T_))
                    placed_tri.append((k, T_))
        for j, name in enumerate(exact.knife):
            placed_grid.append((len(exact.links) + j, kw))
            placed_tri.append((len(exact.links) + j, kw))
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            probe_step_grid(grids, placed_grid, P_rig)
            ts.append(time.perf_counter() - t0)
        times_grid.append(np.median(ts))
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            probe_step_triangles(tri_parts, placed_tri, P_rig)
            ts.append(time.perf_counter() - t0)
        times_tri.append(np.median(ts))
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            probe_step_planes(planes, placed_tri, P_rig)
            ts.append(time.perf_counter() - t0)
        times_planes.append(np.median(ts))
    tg, tt = np.array(times_grid) * 1000.0, np.array(times_tri) * 1000.0
    print(f"steps measured {len(probes)}")
    print(f"(b2) grid: median per step {np.median(tg):.2f} ms, max {tg.max():.2f} ms (budget {BUDGET_MS} ms median)")
    print(f"(b)  triangles: median per step {np.median(tt):.2f} ms, max {tt.max():.2f} ms (budget {BUDGET_MS} ms median)")
    tp = np.array(times_planes) * 1000.0
    print(f"(c)  planes: median per step {np.median(tp):.2f} ms, max {tp.max():.2f} ms (budget {BUDGET_MS} ms median)")


TWOARM_HULLS = HERE / "collider_hulls.npz"


def _setup():
    """The solver's particles (its frame and the rig frame), the plan's rows and steps, the robot, the knife mount, the exact object (stl), its
    parts and their planes, and the solver-to-rig map the pruned probe uses."""
    import elrobot_kin as ek
    import t2_knife_path as K
    import t2_kitchen as KI
    import t2_layout as L
    import t2_mpm_tofu as M
    import t2_two_arm_gap as TG
    from exact_clearance import ExactClearance

    layout, _ = L.load_pinned_layout()
    plan = KI.kitchen_plan(layout)
    sim, _c, _k, S = M.build_run_solver(plan, "knife", "cpu", plan["board_top_kitchen_m"], coupler_factory=lambda c, k: None)
    ts, raw = [], None
    for _ in range(5):
        t0 = time.perf_counter()
        raw = sim.positions()
        ts.append(time.perf_counter() - t0)
    fr = M.Frame(S)
    rig_t = np.asarray(plan["rig_t"], dtype=float)
    rig_from_solver = np.eye(4)
    rig_from_solver[:3, :3] = fr.world_from_solver[:3, :3]
    rig_from_solver[:3, 3] = fr.world_from_solver[:3, 3] - rig_t
    P_raw = np.ascontiguousarray(np.asarray(raw, dtype=float))
    tw = []
    for _ in range(5):
        t0 = time.perf_counter()
        P_rig = np.ascontiguousarray(fr.to_world(P_raw) - rig_t)  # the earlier route: the particles moved to the rig frame every step
        tw.append(time.perf_counter() - t0)
    frame_err = float(np.max(np.abs(P_raw @ rig_from_solver[:3, :3].T + rig_from_solver[:3, 3] - P_rig)))
    rows, names = L.load_plan_rows(64, "top")
    robot = ek.Robot()
    T_knife = K.load_t_knife()
    exact = ExactClearance(TWOARM_HULLS, T_G_knife=T_knife, shape="stl")
    parts = [exact.links[n] for n in exact.links] + [exact.knife[n] for n in exact.knife]
    return dict(P_raw=P_raw, P_rig=P_rig, rig_from_solver=rig_from_solver, frame_err=frame_err, rows=rows, names=names, robot=robot,
                T_knife=T_knife, exact=exact, parts=parts, planes=[PartPlanes(p.points) for p in parts], n_links=len(exact.links),
                steps16=TG.planned_steps16(rows), pos_ms=float(np.median(ts)) * 1000.0, pos_type=type(raw).__name__,
                to_world_ms=float(np.median(tw)) * 1000.0, dtype=str(np.asarray(raw).dtype))


def _placed_at(env, s):
    """The placed parts (part index, pose in the rig frame) at the 0-based physics step s: both arms' links, then the knife."""
    import arm_poses
    from arm_ik import BASE_WORLD_M
    from t2_knife_path import _knife_world

    q = env["steps16"][s]
    lp = arm_poses.arm_link_poses(env["robot"], q[0:7], q[7], BASE_WORLD_M["left"])
    rp = arm_poses.arm_link_poses(env["robot"], q[8:15], q[15], BASE_WORLD_M["right"])
    placed = []
    for poses in (lp, rp):
        for k, name in enumerate(env["exact"].links):
            Tn = poses.get(name)
            if Tn is not None:
                placed.append((k, Tn))
    kw = _knife_world(env["robot"], q[8:15], env["T_knife"])
    for j, _name in enumerate(env["exact"].knife):
        placed.append((env["n_links"] + j, kw))
    return placed


def accuracy_pruned(exact, parts, planes):
    """The pruned probe on the accuracy points of the same draw as before (each part alone, at the identity pose), against the exact signed
    distance (reference_signed: planes inside, GJK outside), and against the reference on the same points.

    The three lines for method (c), set by the code lead: (i) no sign mismatch; (ii) the depth inside is within 0.01 mm of the exact depth; (iii)
    the value outside never exceeds the exact distance (a lower bound). The outside gap (distance minus value) is recorded as the slack.
    """
    rng = np.random.default_rng(0)
    per_part = N_POINTS // len(parts)
    I4 = np.eye(4)
    sign_mm, inside_err, out_over, out_slack, vs_unp, total = 0, [], [], [], 0.0, 0
    for k, part in enumerate(parts):
        A, B, C, n, d = hull_of(part.points)
        m = per_part
        pick = rng.integers(0, A.shape[0], m)
        u = rng.random((m, 2))
        flip = u.sum(axis=1) > 1
        u[flip] = 1 - u[flip]
        surf = A[pick] + u[:, :1] * (B[pick] - A[pick]) + u[:, 1:] * (C[pick] - A[pick])
        dirs = rng.normal(size=(m, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        local = surf + dirs * rng.uniform(0.0, 0.010, m)[:, None]
        ref = reference_signed(exact, part, local)
        got, _, _ = V.probe_step_pruned(planes, [(k, I4)], local, V.Cache())
        unp, _ = V.probe_step_unpruned_clamped(planes, [(k, I4)], local)
        inside = ref <= 0.0
        sign_mm += int((np.sign(got) != np.sign(ref)).sum())
        inside_err.append(np.abs(got - ref)[inside])
        out_over.append((got - ref)[~inside])
        out_slack.append((ref - got)[~inside])
        vs_unp = max(vs_unp, float(np.max(np.abs(got - unp))))
        total += m
    ie, oo, os_ = np.concatenate(inside_err), np.concatenate(out_over), np.concatenate(out_slack)
    return dict(points=total, sign=sign_mm, inside_max=float(ie.max()), outside_over=float(oo.max()), outside_slack=float(os_.max()),
                outside_n=int(os_.size), vs_unpruned=vs_unp)


def steps_report(env):
    """The plan's 14 steps, each with a fresh list, in the solver frame: the pruned probe against the reference in the rig frame; the stage
    medians; the box diagnostic for both frames."""
    names, P_rig, P_raw, RFS = env["names"], env["P_rig"], env["P_raw"], env["rig_from_solver"]
    planes = env["planes"]
    probes = sorted(set([names.index("P2b"), names.index("P2b") + 5, names.index("R3b") + 4, names.index("R3b") + 9]
                        + list(range(10, len(names), 15))))
    t_ref, t_pr, stage = [], [], {}
    dmax, mism, drop_rig, drop_solver = 0.0, 0, 0, 0
    for t in probes:
        placed = _placed_at(env, t * 12 + 11)
        placed_raw = [(pi, V.solver_pose(T, RFS)) for pi, T in placed]
        t0 = time.perf_counter()
        ref_b, ref_p = V.probe_step_unpruned_clamped(planes, placed, P_rig)
        t_ref.append(time.perf_counter() - t0)
        seconds, tm = [], {}
        pb, pp, _ = V.probe_step_timed(lambda P=P_raw: P, planes, placed_raw, V.Cache(), seconds, timing=tm)
        t_pr.append(seconds[0])
        for key, v in tm.items():
            stage.setdefault(key, []).append(v)
        dmax = max(dmax, float(np.max(np.abs(pb - ref_b))))
        mism += int(np.sum((pp != ref_p) & (ref_b < V.BAND_M)))
        nb = V.probe_step_nobox(planes, placed, P_rig)
        drop_rig += int(np.sum(nb < ref_b - 1e-12))
        drop_solver += int(np.sum(nb < pb - 1e-12))
    ms = lambda xs: np.median(xs) * 1000.0  # noqa: E731
    print(f"14 steps, a fresh list each: reference (rig frame) median {ms(t_ref):.2f} ms, max {max(t_ref) * 1000:.2f} ms; "
          f"pruned (solver frame, copy included) median {ms(t_pr):.2f} ms, max {max(t_pr) * 1000:.2f} ms")
    print(f"  pruned = reference: largest |difference| {dmax:.3e} m; part-index mismatches {mism} (where the value is inside the band)")
    print("  stage medians (ms): " + ", ".join(f"{k} {ms(v):.2f}" for k, v in sorted(stage.items())))
    total = len(probes) * P_rig.shape[0]
    print(f"  box diagnostic (no candidate box, all particles): particles the rig-frame box drops {drop_rig} of {total}; "
          f"the solver-frame box drops {drop_solver} of {total}")


def continuous_report(env, sigma_m, label):
    """180 physics steps (2 ticks before R3b and 13 after) in the solver frame, with one list reused and independent jitter of sigma_m per
    axis on each particle at each step. The reference is in the rig frame (the same particles moved there)."""
    names, P_raw0, RFS, planes = env["names"], env["P_raw"], env["rig_from_solver"], env["planes"]
    A, b = RFS[:3, :3], RFS[:3, 3]
    r3b = names.index("R3b")
    rng = np.random.default_rng(1)
    cache = V.Cache()
    t_ref, seconds, stage = [], [], {}
    dmax, mism, dp_max, dpart_max, particle_rebuilds = 0.0, 0, 0.0, 0.0, 0
    for s in range((r3b - 2) * 12, (r3b + 13) * 12):
        placed = _placed_at(env, s)
        placed_raw = [(pi, V.solver_pose(T, RFS)) for pi, T in placed]
        P_raw = P_raw0 + rng.normal(scale=sigma_m, size=P_raw0.shape)
        P_rig = P_raw @ A.T + b
        valid = cache.lists is not None and cache.ref_pi == [pi for pi, _ in placed_raw]
        if valid:
            dp, dpart = V._motion(planes, placed_raw, P_raw, cache)
            dp_max, dpart_max = max(dp_max, dp), max(dpart_max, dpart)
        t0 = time.perf_counter()
        ref_b, ref_p = V.probe_step_unpruned_clamped(planes, placed, P_rig)
        t_ref.append(time.perf_counter() - t0)
        tm = {}
        pb, pp, rebuilt = V.probe_step_timed(lambda P=P_raw: P, planes, placed_raw, cache, seconds, timing=tm)
        if rebuilt and valid and dp >= V.SLACK_M:
            particle_rebuilds += 1
        for key, v in tm.items():
            stage[key] = stage.get(key, 0.0) + v
        dmax = max(dmax, float(np.max(np.abs(pb - ref_b))))
        mism += int(np.sum((pp != ref_p) & (ref_b < V.BAND_M)))
    ms = lambda xs: np.median(xs) * 1000.0  # noqa: E731
    summary = V.step_time_summary(seconds, cache)
    print(f"continuous run, {label} (jitter sigma {sigma_m * 1000:.1f} mm per axis per step), {len(seconds)} steps, one list:")
    print(f"  reference (rig frame) median {ms(t_ref):.2f} ms, max {max(t_ref) * 1000:.2f} ms")
    print(f"  pruned (solver frame, copy included): median {summary['vis_particle_probe_median_ms']:.2f} ms, "
          f"max {summary['vis_particle_probe_max_ms']:.2f} ms over {summary['vis_particle_probe_steps']} steps; "
          f"list builds over the run {summary['vis_particle_probe_rebuilds']}")
    print(f"  builds {cache.rebuilds} (particles alone reached the slack on {particle_rebuilds}); largest particle displacement "
          f"{dp_max * 1000:.2f} mm, largest corner displacement {dpart_max * 1000:.2f} mm")
    print(f"  pruned = reference: largest |difference| {dmax:.3e} m; part-index mismatches {mism}")
    print("  stage totals over the run (ms): " + ", ".join(f"{k} {v * 1000:.1f}" for k, v in sorted(stage.items())))


def pruning_report():
    """The probe's report: the frame check, the accuracy lines, the 14 steps, and two continuous runs with the per-step time."""
    env = _setup()
    P_raw = env["P_raw"]
    print(f"particles {P_raw.shape[0]} ({env['dtype']} from the solver); solver positions() on the CPU backend: median {env['pos_ms']:.2f} ms "
          f"over 5 calls, returns {env['pos_type']}; host copy {P_raw.shape[0] * 3 * 4} bytes as float32; GPU copy not measured")
    print(f"frame check: solver-frame affine against the earlier to_world route, largest difference {env['frame_err']:.3e} m; "
          f"the earlier per-step to_world took {env['to_world_ms']:.2f} ms (no longer in the probe)")
    acc = accuracy_pruned(env["exact"], env["parts"], env["planes"])
    print(f"accuracy, pruned, {acc['points']} points (each part alone, identity pose):")
    print(f"  (i)   sign mismatches {acc['sign']} (limit 0)")
    print(f"  (ii)  inside depth error, largest {acc['inside_max'] * 1000:.6f} mm (limit 0.01 mm)")
    print(f"  (iii) outside, largest value above the exact distance {acc['outside_over'] * 1000:.6f} mm (limit 0, a lower bound); "
          f"outside slack (distance minus value) largest {acc['outside_slack'] * 1000:.4f} mm over {acc['outside_n']} points")
    print(f"  pruned = reference (c): largest |difference| {acc['vs_unpruned']:.3e} m")
    steps_report(env)
    continuous_report(env, 0.0003, "nominal")
    continuous_report(env, 0.0010, "stress")


if __name__ == "__main__":
    if "--pruning" in sys.argv:
        pruning_report()
    else:
        main()
