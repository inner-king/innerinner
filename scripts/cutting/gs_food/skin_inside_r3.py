# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D skin r3 [post hoc]: the inside-mesh rule of GATES_proto_skin_r3_inside_posthoc_ko.md.

Every small interior Gaussian whose rest centre lies outside the food mesh (the mesh the skin discs are sampled on)
moves to sigma_g inside it, along the closest face's inward normal; its binding (8 nearest particles of the same
field) is rebuilt there, and with a cross-section appearance its colour is re-read there. Nothing else changes.
"""
import numpy as np

import gs_food_dense_r1 as GD
import skin_fix_r1 as SF


def inside_rule(Gd, mesh, labels, recolour=None):
    """Apply the rule in place. recolour: (x0_world, skin, appearance) to re-read cross-section colours, or None.

    Returns a summary dict (moved count, depth, the largest outside distance before the move)."""
    geo = SF.rest_geometry(Gd, mesh)
    sel = geo["s"] > 0
    sg = SF.sigma_g(Gd)
    X = Gd.X0.copy()
    X[sel] = geo["cp"][sel] - sg * geo["nout"][sel]
    Gd.X0 = X
    SF.rebuild_binding(Gd, labels)
    if recolour is not None:
        x0w, skin, XS = recolour
        Gd.alb_in, _ = GD.cross_section_albedo_at(Gd.X0, x0w, skin, XS, Gd.parent)
        if getattr(Gd, "photo_in", None) is not None:
            Gd.photo_in = Gd.alb_in.copy()
    return {"n_moved": int(sel.sum()), "depth_m": sg, "max_outside_m": float(geo["s"][sel].max()) if sel.any() else 0.0}
