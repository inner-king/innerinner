# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D dense r1: eight interior Gaussians per MPM particle on a 1 mm grid (GATES_proto_dense_r1_ko.md).

The simulation is untouched. Each particle's cell (spacing h) is split into sub^3 small Gaussians at rest positions
X_g = X_p + offsets, sigma = INSIDE_SIGMA * h / sub (the same overlap ratio as one Gaussian per particle). A small
Gaussian follows the same-piece particles nearest to it (DESIGN_D_r2 section 3.2, D-2):
    x_g = sum_i w_i (x_i + F_i (X_g - X_i)),   F_g = sum_i w_i F_i,   Sigma'_g = F_g Sigma F_g^T,
w_i ∝ 1 / (|X_g - X_i| + h/4), zero for particles of another piece. The skin discs, colours of the skin and the
v2 stand-in come from the wrapped FoodGaussians unchanged.
"""
import numpy as np
from scipy.spatial import cKDTree

import gs_food_r1 as G

SUB = 2     # small Gaussians per axis and particle
SUB_K = 8   # particles a small Gaussian follows


def cross_section_albedo_at(Xq, x0, skin, appearance, parent):
    """G.cross_section_albedo evaluated at query points Xq (the small Gaussians' rest positions) instead of at the
    particles: the axis comes from the particles, d is the distance from Xq to the nearest skin particle, and the
    small Gaussians of a skin particle take the outermost ring as the skin particle itself does."""
    x0 = np.asarray(x0, float); skin = np.asarray(skin, bool); Xq = np.asarray(Xq, float)
    c = x0.mean(0); U = np.linalg.svd(x0 - c, full_matrices=False)[2]
    ax, e1, e2 = U[0], U[1], U[2]
    v = Xq - c; v_perp = v - np.outer(v @ ax, ax)
    r = np.linalg.norm(v_perp, axis=1)
    d = cKDTree(x0[skin]).query(Xq)[0] if skin.any() else np.full(len(Xq), r.max())
    rr = np.clip(r / np.maximum(r + d, 1e-9), 0.0, 1.0)
    rr[skin[parent]] = 0.999
    th = np.mod(np.arctan2(v_perp @ e2, v_perp @ e1), 2 * np.pi)
    edges = np.asarray(appearance["ring_edges"], float); ring = np.asarray(appearance["ring_lin"], float)
    mids = 0.5 * (edges[:-1] + edges[1:])
    base = np.stack([np.interp(rr, mids, ring[:, k]) for k in range(3)], 1)
    res = np.asarray(appearance["polar_residual"], float); NR, NA = res.shape[:2]
    fi = np.clip(rr * NR - 0.5, 0, NR - 1); fj = th / (2 * np.pi) * NA
    i0 = np.floor(fi).astype(int); i1 = np.minimum(i0 + 1, NR - 1); di = (fi - i0)[:, None]
    j0 = np.floor(fj).astype(int) % NA; j1 = (j0 + 1) % NA; dj = (fj - np.floor(fj))[:, None]
    tex = (res[i0, j0] * (1 - di) * (1 - dj) + res[i1, j0] * di * (1 - dj) + res[i0, j1] * (1 - di) * dj + res[i1, j1] * di * dj)
    return np.clip(base * tex, 0, 1), rr


class DenseFoodGaussians:
    """Wraps a FoodGaussians: same skin discs, interior split into sub^3 small Gaussians per particle.

    Attributes the render code reads: n_in (interior Gaussian count), parent (particle of each small Gaussian),
    per_gauss(arr) (a per-particle array expanded to the small Gaussians; a per-Gaussian one passes through).
    Anything not defined here (s0, skin_col, normals, points_v2, alb_v2, ...) is the wrapped object's.
    """

    def __init__(self, base, final_piece, sub=SUB, k=SUB_K):
        self.base = base
        x0, h = base.x0, base.h
        g = ((np.arange(sub) + 0.5) / sub - 0.5) * h
        off = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        self.parent = np.repeat(np.arange(base.N), len(off))
        self.X0 = (x0[:, None, :] + off[None]).reshape(-1, 3)
        self.n_in = len(self.X0)
        d, idx = cKDTree(x0).query(self.X0, k=k)
        fp = np.asarray(final_piece)
        same = fp[idx] == fp[self.parent][:, None]
        w = np.where(same, 1.0 / (d + 0.25 * h), 0.0)
        self.sub_idx, self.sub_w = idx, w / w.sum(1, keepdims=True)
        self.sub_cov0 = (G.INSIDE_SIGMA * h / sub) ** 2 * np.eye(3)

    def __getattr__(self, name):
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def per_gauss(self, arr):
        arr = np.asarray(arr)
        return arr if len(arr) == self.n_in else arr[self.parent]

    def at(self, x, F):
        """Means, covariances, colours, opacities: n_in small interior Gaussians, then the skin discs."""
        N = self.base.N
        mb, cb, colb, ob = self.base.at(x, F)            # skin part, and sets base.normals for shading
        x = np.asarray(x, float); Fc = G.clamp_F(np.asarray(F, float))
        xi, Fi = x[self.sub_idx], Fc[self.sub_idx]         # (S,K,3), (S,K,3,3)
        off = self.X0[:, None, :] - self.base.x0[self.sub_idx]
        mu = (self.sub_w[..., None] * (xi + np.einsum("skij,skj->ski", Fi, off))).sum(1)
        Fg = G.clamp_F(np.einsum("sk,skij->sij", self.sub_w, Fi))
        cov = np.einsum("nij,jk,nlk->nil", Fg, self.sub_cov0, Fg)
        col = self.per_gauss(self.alb_in)
        opa = np.full(self.n_in, float(ob[0]))
        return (np.concatenate([mu, mb[N:]]), np.concatenate([cov, cb[N:]]),
                np.concatenate([col, colb[N:]]), np.concatenate([opa, ob[N:]]))
