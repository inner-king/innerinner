# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D skin fit r1: load fitted skin discs into a DenseFoodGaussians (GATES_proto_skin_fit_r1_ko.md).

The fit (fit/run_pkg/fit_train_r1.py, gsplat on Colab) learned, per disc and at rest: position (moved along its
normal), covariance (tangential size; thickness fixed), colour (texture-linear, the space of skin_col) and opacity.
Here they replace the base's s0 / skin_cov0 / skin_col and the constant 0.95 disc opacity, and the disc binding is
rebuilt at the new positions with the constructor's own formula (gs_food_r1.FoodGaussians.__init__), so the causal
binder's KD-tree check (causal_bind_r1.neighbour_distances) holds. Interior Gaussians, normals, shading and tone
are untouched.
"""
import numpy as np
from scipy.spatial import cKDTree

import gs_food_r1 as G


def apply_fit(Gd, path, labels):
    f = np.load(path)
    b = Gd.base
    n = len(b.s0)
    if len(f["disc_s0"]) != n:
        raise ValueError(f"fit has {len(f['disc_s0'])} discs, the scene {n}")
    b.s0 = np.asarray(f["disc_s0"], float)
    b.skin_cov0 = np.asarray(f["disc_cov"], float)
    b.skin_col = np.asarray(f["disc_col"], float)
    opa = np.asarray(f["disc_opa"], float)
    lab = np.asarray(labels)
    d, idx = cKDTree(b.x0).query(b.s0, k=G.SKIN_K)
    w = np.where(lab[idx] == lab[idx[:, :1]], 1.0 / (d + 0.25 * b.h), 0.0)
    b.bind_idx, b.bind_w = idx, w / w.sum(1, keepdims=True)
    cls_at = type(b).at

    def at(x, F, _b=b):
        # FoodGaussians.at writes one opacity (0.95) for every disc; the fit has one per disc
        m, c, col, o = cls_at(_b, x, F)
        o = o.copy(); o[_b.N:] = opa
        return m, c, col, o

    b.at = at   # instance attribute: DenseFoodGaussians.at calls self.base.at
    return {"path": str(path), "n_disc": n, "opa_p50": float(np.median(opa)),
            "sigma_t_mm_p50": float(np.median(f["sigma_t_m"]) * 1000) if "sigma_t_m" in f else None,
            "delta_mm_p50": float(np.median(f["delta_m"]) * 1000) if "delta_m" in f else None}
