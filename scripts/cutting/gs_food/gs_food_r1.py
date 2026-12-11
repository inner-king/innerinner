# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D prototype r1: Gaussians bound to MPM particles (PhysGaussian-style, design D-2), any food.

Two kinds of Gaussians, both moved by the solver's own particles and deformation gradients:
  * inside: one per particle, isotropic at rest (sigma = INSIDE_SIGMA x particle spacing), Sigma' = F Sigma F^T,
    coloured by the runner's material albedo (food_albedo.material_albedo: skin, then outer -> inner flesh). These
    are what a cut exposes, so a cut face shows flesh without knowing the knife plane in advance.
  * skin: flat discs sampled on the food's own mesh surface, coloured from the reconstruction's texture when the
    food has one (else the material's skin colour), each bound to its nearest particles of the same final piece:
    mu' = sum_k w_k (x_k + F_k (mu0 - x0_k)), Sigma' = F_j Sigma0 F_j^T (j = nearest particle).
Nothing here names a food: the material table and the food's mesh/texture come from the run's own inputs.
"""
import json, math, os, sys
import numpy as np
from scipy.spatial import cKDTree

WT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))  # this repository
for _p in (WT, os.path.join(WT, "scripts", "cutting")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

INSIDE_SIGMA = 0.55     # x particle spacing: neighbours overlap, no holes at the wrist camera's ~1 px/mm
SKIN_SPACING = 0.0006   # m between skin discs
SKIN_SIGMA_T = 0.00045  # m, disc radius (1 sigma) in the surface
SKIN_SIGMA_N = 0.00008  # m, disc thickness (1 sigma)
SKIN_K = 6              # particles a disc is bound to
SKIN_MAX_DIST = 0.010   # m: the piece mesh is a remeshed copy (median 5.5 mm off the source surface); the cap is >10 mm in


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def similarity(A, B):
    """s, R, t with B ~ s R A + t (Umeyama) for corresponding rows."""
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A))
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


def texture_colors(points_canon, textured_mesh):
    """Linear RGB of the texture at the closest surface point of a textured trimesh (UV, bilinear)."""
    import trimesh
    cp, dist, tri = trimesh.proximity.closest_point(textured_mesh, points_canon)
    f = textured_mesh.faces[tri]
    bary = trimesh.triangles.points_to_barycentric(textured_mesh.vertices[f], cp)
    uv = np.einsum("nk,nkj->nj", bary, textured_mesh.visual.uv[f])
    mat = textured_mesh.visual.material
    img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    tex = np.asarray(img.convert("RGB"), float) / 255.0
    H, W = tex.shape[:2]
    u = np.mod(uv[:, 0], 1.0) * (W - 1); v = (1.0 - np.mod(uv[:, 1], 1.0)) * (H - 1)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    u1, v1 = np.minimum(u0 + 1, W - 1), np.minimum(v0 + 1, H - 1)
    du, dv = (u - u0)[:, None], (v - v0)[:, None]
    c = (tex[v0, u0] * (1 - du) * (1 - dv) + tex[v0, u1] * du * (1 - dv) + tex[v1, u0] * (1 - du) * dv + tex[v1, u1] * du * dv)
    if mat is not None and getattr(mat, "baseColorFactor", None) is not None:
        c = c * (np.asarray(mat.baseColorFactor[:3], float) / 255.0 if np.max(mat.baseColorFactor) > 1 else np.asarray(mat.baseColorFactor[:3], float))
    return srgb_to_linear(c), dist, textured_mesh.face_normals[tri]


def cross_section_albedo(x0, skin, appearance, skin_rgb=None):
    """Interior albedo from a real cross-section (r2): ring colour at r/R times the polar residual texture.

    r/R = r / (r + d): r is the distance to the food's main axis (first PCA axis of the rest particles), d the
    distance to the nearest skin particle, so 1 at the skin and 0 on the axis for an elongated food. The angle is
    taken about the same axis. Skin particles get the outermost ring's colour (their discs carry the texture).

    Args:
        x0: (N,3) rest positions. skin: (N,) bool. appearance: np.load of slice_appearance_r2.npz.

    Returns:
        (N,3) linear albedo, and (N,) r/R.
    """
    x0 = np.asarray(x0, float); skin = np.asarray(skin, bool)
    c = x0.mean(0); U = np.linalg.svd(x0 - c, full_matrices=False)[2]
    ax, e1, e2 = U[0], U[1], U[2]
    v = x0 - c; v_perp = v - np.outer(v @ ax, ax)
    r = np.linalg.norm(v_perp, axis=1)
    d = cKDTree(x0[skin]).query(x0)[0] if skin.any() else np.full(len(x0), r.max())
    rr = np.clip(r / np.maximum(r + d, 1e-9), 0.0, 1.0)
    rr[skin] = 0.999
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


def set_skin_from_texture(Gs, skin):
    """r2c: the skin particles' own Gaussians take the colour of their nearest texture disc (not the cross-section's
    outer ring), so they do not shine through the skin discs brighter than the skin itself."""
    idx = cKDTree(Gs.s0).query(Gs.x0)[1]
    Gs.photo_skin_mask = np.asarray(skin, bool)
    Gs.photo_skin_col = Gs.skin_col[idx]


def estimate_F(x0, x, piece, h, k=12):
    """Per-particle deformation gradient from rest and current positions alone (no solver state).

    F_i = argmin sum_j w_ij |(x_j - x_i) - F (X_j - X_i)|^2 over the k nearest rest neighbours of the same piece:
    what a runner that records only positions and pieces can still give the Gaussians.
    """
    tree = cKDTree(x0)
    d, idx = tree.query(x0, k=k + 1)
    d, idx = d[:, 1:], idx[:, 1:]
    w = np.where((piece[idx] == piece[:, None]) & (d < 1.8 * h), np.exp(-(d / h) ** 2), 0.0)
    dX = x0[idx] - x0[:, None]; dx = x[idx] - x[:, None]
    A = np.einsum("nk,nki,nkj->nij", w, dX, dX) + 1e-9 * np.eye(3)
    Bm = np.einsum("nk,nki,nkj->nij", w, dx, dX)
    F = Bm @ np.linalg.inv(A)
    bad = (w > 0).sum(1) < 4
    F[bad] = np.eye(3)
    return F


F_SV_RANGE = (0.6, 1.6)   # singular values kept within this: a particle at a crack face has neighbours that moved
                           # apart, and an unclamped estimate smears its Gaussian across the gap (seen in ep 1, 00:5x)


def clamp_F(F, lo=F_SV_RANGE[0], hi=F_SV_RANGE[1]):
    U, S, Vt = np.linalg.svd(F)
    return U @ (np.clip(S, lo, hi)[..., None] * Vt)


class FoodGaussians:
    """Rest-state Gaussians of one food, and their pose at any recorded tick."""

    def __init__(self, x0_world, h, albedo, food_mesh_world, textured_canon=None, canon_from_world=None,
                 final_piece=None, skin_rgb=None):
        """
        Args:
            x0_world: (N,3) rest particle positions in the episode's world [m].
            h: particle spacing [m].
            albedo: (N,3) linear albedo of each particle (the runner's material albedo).
            food_mesh_world: the food's watertight mesh in the episode's world at rest (trimesh).
            textured_canon: the food's textured source mesh in its own frame, or None (skin_rgb everywhere).
            canon_from_world: 4x4 map from episode-world points into textured_canon's frame.
            final_piece: (N,) piece id of each particle at the last tick (binds skin discs within one piece).
            skin_rgb: linear skin colour used when there is no texture.
        """
        import trimesh
        self.x0 = np.asarray(x0_world, float)
        self.N = len(self.x0)
        self.h = float(h)
        self.alb_in = np.asarray(albedo, float)
        area = food_mesh_world.area
        n_skin = int(area / SKIN_SPACING ** 2)
        pts, fid = trimesh.sample.sample_surface_even(food_mesh_world, n_skin, radius=0.8 * SKIN_SPACING, seed=7)
        nrm = food_mesh_world.face_normals[fid]
        keep = np.ones(len(pts), bool)
        if textured_canon is not None:
            Rc = canon_from_world[:3, :3] / np.cbrt(np.linalg.det(canon_from_world[:3, :3]))
            pc = pts @ canon_from_world[:3, :3].T + canon_from_world[:3, 3]
            col, dist, ncanon = texture_colors(pc, textured_canon)
            # a disc is skin only where the source object's own surface is: close to it and facing the same way
            # (a face the scene's author cut off the source object, like end60's cap, is flesh, not skin)
            keep = (dist < SKIN_MAX_DIST) & (np.einsum("ij,ij->i", nrm @ Rc.T, ncanon) > 0.5)
        else:
            col = np.tile(np.asarray(skin_rgb, float), (len(pts), 1))
        pts, nrm, col = pts[keep], nrm[keep], col[keep]
        self.s0 = pts; self.n0 = nrm; self.skin_col = col
        tree = cKDTree(self.x0)
        d, idx = tree.query(pts, k=SKIN_K)
        same = (final_piece[idx] == final_piece[idx[:, :1]]) if final_piece is not None else np.ones_like(idx, bool)
        w = np.where(same, 1.0 / (d + 0.25 * self.h), 0.0)
        self.bind_idx, self.bind_w = idx, w / w.sum(1, keepdims=True)
        t1 = np.cross(nrm, np.where(np.abs(nrm[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True); t2 = np.cross(nrm, t1)
        Rm = np.stack([t1, t2, nrm], 2)
        Sd = np.diag([SKIN_SIGMA_T ** 2, SKIN_SIGMA_T ** 2, SKIN_SIGMA_N ** 2])
        self.skin_cov0 = Rm @ Sd @ Rm.transpose(0, 2, 1)
        self.in_cov0 = (INSIDE_SIGMA * self.h) ** 2 * np.eye(3)

    def at(self, x, F):
        """Means, covariances, colours, opacities at one tick (x: (N,3) world, F: (N,3,3) world)."""
        x = np.asarray(x, float); F = clamp_F(np.asarray(F, float))
        mu_in = x
        cov_in = np.einsum("nij,jk,nlk->nil", F, self.in_cov0, F)
        xi, Fi = x[self.bind_idx], F[self.bind_idx]          # (S,K,3), (S,K,3,3)
        off = self.s0[:, None, :] - self.x0[self.bind_idx]
        mu_s = (self.bind_w[..., None] * (xi + np.einsum("skij,skj->ski", Fi, off))).sum(1)
        Fj = Fi[:, 0]
        cov_s = np.einsum("nij,njk,nlk->nil", Fj, self.skin_cov0, Fj)
        n = np.einsum("nji,nj->ni", np.linalg.inv(Fj), self.n0)  # normals go with F^-T
        self.normals = n / np.linalg.norm(n, axis=1, keepdims=True)
        means = np.concatenate([mu_in, mu_s]); covs = np.concatenate([cov_in, cov_s])
        cols = np.concatenate([self.alb_in, self.skin_col])
        opa = np.concatenate([np.full(len(mu_in), 0.9), np.full(len(mu_s), 0.95)])
        return means, covs, cols, opa

    def points_v2(self, x):
        """The runner's v2 picture's stand-in: one small round Gaussian per particle in its material colour."""
        r = 1.6 * self.h / 2 / 2.0
        covs = np.tile((r ** 2) * np.eye(3), (self.N, 1, 1))
        return np.asarray(x, float), covs, getattr(self, "alb_v2", self.alb_in), np.full(self.N, 1.0)
