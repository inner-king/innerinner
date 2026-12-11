# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D causal r1: bind Gaussians by the cut fields known at each tick, not by the last tick's pieces
(GATES_proto_causal_r1_ko.md).

The solver splits particles into fields at begin_cut by the side of the blade plane and never relabels them
(mpm.py begin_cut). So the labels a renderer may use at world tick kw are the fields of the cuts begun by kw:
one body before the first cut, P1 after it, P2 after the second. The replay recorded only the merged groups
(piece_groups()[pieces()]), which change when a cut completes; for a run whose cuts all completed, the groups right
after the c-th completion are the fields after the c-th begin_cut (checked by C0 against the blade plane). A runner
that records sim.pieces() per tick gives these labels directly.
"""
import json
import numpy as np


def field_schedule(piece_by_tick, began_ticks):
    """[(from_tick, labels)] for kw >= from_tick: one body, then the groups after each completed cut.

    Args:
        piece_by_tick: (T, N) group labels of the replay.
        began_ticks: world ticks at which each cut began (cut_timing_r1.py, cut_began_tick).
    """
    pc = np.asarray(piece_by_tick)
    changes = [k for k in range(1, len(pc)) if not np.array_equal(pc[k], pc[k - 1])]
    if len(changes) != len(began_ticks):
        raise ValueError(f"{len(changes)} group changes for {len(began_ticks)} begun cuts: a cut did not complete")
    sched = [(0, np.zeros(pc.shape[1], dtype=int))]
    for b, c in zip(began_ticks, changes):
        sched.append((int(b), pc[c].astype(int)))
    return sched, changes


def labels_at(sched, kw):
    lab = sched[0][1]
    for t, l in sched:
        if kw >= t:
            lab = l
    return lab


def plane_agreement(x_b, knife_world_b, field_before, labels_after):
    """C0: share of the particles in the field the cut split whose blade-plane side matches labels_after.

    The solver's split: side = sign((x - o) . e_v), o and e_v the knife frame's origin and y axis at begin_cut.
    """
    o = knife_world_b[:3, 3]; e_v = knife_world_b[:3, 1]
    side = (np.asarray(x_b) - o) @ e_v >= 0.0
    out = []
    for f in np.unique(field_before):
        m = field_before == f
        la = labels_after[m]
        if len(np.unique(la)) < 2:
            continue                                           # this field was not split by the cut
        q = la == np.max(la)                                   # the new field (the solver gives it the higher number)
        agree = max(float(np.mean(q == side[m])), float(np.mean(q != side[m])))
        out.append({"field": int(f), "n": int(m.sum()), "agree": round(agree, 5)})
    return out


def neighbour_distances(Gd):
    """The same KD-tree queries the constructors ran (gs_food_r1.SKIN_K for discs, gs_food_dense_r1.SUB_K for small
    Gaussians), so weights recomputed from them are bit-identical to the constructors' for the same labels."""
    from scipy.spatial import cKDTree
    import gs_food_r1 as G
    b = Gd.base
    tree = cKDTree(b.x0)
    ds, idx_s = tree.query(b.s0, k=G.SKIN_K)
    dg, idx_g = cKDTree(b.x0).query(Gd.X0, k=Gd.sub_idx.shape[1])
    assert np.array_equal(idx_s, b.bind_idx) and np.array_equal(idx_g, Gd.sub_idx)
    return ds, dg


def rebind(Gd, labels, dists):
    """Recompute the skin-disc and small-Gaussian binding weights of a DenseFoodGaussians for these labels
    (same formula as at construction: w ∝ 1/(d + h/4), zero across labels, reference = nearest particle / parent)."""
    b = Gd.base; h = b.h; lab = np.asarray(labels); ds, dg = dists
    idx = b.bind_idx
    w = np.where(lab[idx] == lab[idx[:, :1]], 1.0 / (ds + 0.25 * h), 0.0)
    b.bind_w = w / w.sum(1, keepdims=True)
    si = Gd.sub_idx
    w = np.where(lab[si] == lab[Gd.parent][:, None], 1.0 / (dg + 0.25 * h), 0.0)
    Gd.sub_w = w / w.sum(1, keepdims=True)


class CausalBinder:
    """Keeps a DenseFoodGaussians bound to the fields of tick kw; rebinding only when the labels change."""

    def __init__(self, Gd, sched):
        self.Gd, self.sched, self.cur = Gd, sched, None
        self.dists = neighbour_distances(Gd)
        self.n_rebind = 0

    def set_tick(self, kw):
        lab = labels_at(self.sched, kw)
        key = id(lab)
        if key != self.cur:
            rebind(self.Gd, lab, self.dists)
            self.cur = key; self.n_rebind += 1
        return lab

    def set_labels(self, lab):
        rebind(self.Gd, lab, self.dists); self.cur = None; self.n_rebind += 1


def load_began(path):
    return json.loads(open(path).read())["cut_began_tick"]
