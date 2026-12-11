# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D skin fit r3: the skin floor rule (user 05:40 "진행해", order 1: keep the outline + clean the floor).

Every small interior Gaussian whose rest centre is outside the food mesh or less than k sigma_g below its surface
moves to k sigma_g below the closest surface point (along the inward normal); binding is rebuilt and the
cross-section colour re-read at the new place. The same as skin_inside_r3.inside_rule (k = 1, outside only)
but with a depth k and a band: the skin discs are then the only thing within k sigma_g of the outer surface.
"""
import numpy as np

import gs_food_dense_r1 as GD
import skin_fix_r1 as SF


def floor_rule(Gd, mesh, labels, recolour=None, k=2.0):
    geo = SF.rest_geometry(Gd, mesh)
    sg = SF.sigma_g(Gd)
    sel = geo["s"] > -k * sg
    X = Gd.X0.copy(); X[sel] = geo["cp"][sel] - k * sg * geo["nout"][sel]; Gd.X0 = X
    SF.rebuild_binding(Gd, labels)
    if recolour is not None:
        x0w, skin, XS = recolour
        Gd.alb_in, _ = GD.cross_section_albedo_at(Gd.X0, x0w, skin, XS, Gd.parent)
        if getattr(Gd, "photo_in", None) is not None:
            Gd.photo_in = Gd.alb_in.copy()
    return {"k": float(k), "depth_m": float(k * sg), "n_moved": int(sel.sum()), "n_outside": int((geo["s"] > 0).sum()),
            "frac_moved": round(float(sel.mean()), 4)}
