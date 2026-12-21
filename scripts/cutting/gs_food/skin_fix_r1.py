# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D skin r1: where the dense interior Gaussians sit against the skin, and the two fixes of
GATES_proto_skin_r1_ko.md.

The skin discs lie on the food mesh (gs_food_r1.FoodGaussians); the interior Gaussians sit on a 2 mm particle grid
split into 1 mm cells, so near the skin some centres fall outside the mesh. The rasteriser sorts by centre depth,
so such a Gaussian is drawn in front of the disc layer and its cross-section colour (the outer ring) shows on the skin.

  rest_geometry   signed distance of every small Gaussian's rest centre to the mesh (+ outside), the closest point,
                  the face's outward normal, and the distance to the nearest kept skin disc
  select          the skin-side small Gaussians: s > -sigma_g and a kept disc within 1.5 mm
  apply_pull      method A: move them to sigma_g inside the mesh; rebind (8 nearest particles) and recolour there
  apply_colour    method B: keep them in place, give them the nearest disc's texture colour on the skin's tone curve
"""
import numpy as np
from scipy.spatial import cKDTree

import gs_food_r1 as G
import gs_food_dense_r1 as GD

DISC_NEAR = 0.0015   # m: a kept skin disc this close means the surface here is the source's skin
FILTER = 0.004       # m: only centres this close to the surface samples get an exact closest-point query


def sigma_g(Gd):
    return float(np.sqrt(Gd.sub_cov0[0, 0]))


def rest_geometry(Gd, mesh):
    """s (+ outside), closest point, outward normal, nearest kept disc distance and index, per small Gaussian."""
    import trimesh
    X = np.asarray(Gd.X0, float); n = len(X)
    dd, di = cKDTree(Gd.s0).query(X)
    surf = trimesh.sample.sample_surface_even(mesh, 200000, seed=3)[0]
    near = cKDTree(surf).query(X)[0] < FILTER
    s = np.full(n, -np.inf); cp = np.zeros((n, 3)); nout = np.zeros((n, 3))
    idx = np.flatnonzero(near)
    c_, dist, tri = trimesh.proximity.closest_point(mesh, X[idx])
    nf = mesh.face_normals[tri]
    sign = np.where(np.einsum("ij,ij->i", X[idx] - c_, nf) > 0, 1.0, -1.0)
    s[idx] = sign * dist; cp[idx] = c_; nout[idx] = nf
    return dict(s=s, cp=cp, nout=nout, disc_d=dd, disc_i=di, exact=near)


def select(Gd, geo):
    return (geo["s"] > -sigma_g(Gd)) & (geo["disc_d"] <= DISC_NEAR)


def rebuild_binding(Gd, labels, k=GD.SUB_K):
    """Same formula as DenseFoodGaussians.__init__, at the current X0."""
    b = Gd.base
    d, idx = cKDTree(b.x0).query(Gd.X0, k=k)
    lab = np.asarray(labels)
    w = np.where(lab[idx] == lab[Gd.parent][:, None], 1.0 / (d + 0.25 * b.h), 0.0)
    Gd.sub_idx, Gd.sub_w = idx, w / w.sum(1, keepdims=True)


def apply_pull(Gd, sel, geo, labels, x0w, skin, XS):
    sg = sigma_g(Gd)
    X = Gd.X0.copy()
    X[sel] = geo["cp"][sel] - sg * geo["nout"][sel]
    Gd.X0 = X
    rebuild_binding(Gd, labels)
    Gd.alb_in, _ = GD.cross_section_albedo_at(Gd.X0, x0w, skin, XS, Gd.parent)
    Gd.photo_in = Gd.alb_in.copy()


def apply_colour(Gd, sel, geo):
    Gd.photo_skin_mask = np.asarray(sel, bool)
    Gd.photo_skin_col = Gd.skin_col[geo["disc_i"]]


def class_of(Gd, geo):
    """0 = interior outside the mesh, 1 = interior inside, 2 = skin disc; per Gaussian of Gd.at()."""
    return np.concatenate([np.where(geo["s"] > 0, 0, 1), np.full(len(Gd.s0), 2)])
