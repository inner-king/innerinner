# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D prototype: a small CPU Gaussian-splat rasteriser (EWA splatting, front-to-back alpha), no GPU.

The server GPUs are taken tonight (coordinator decision), so this is the gsplat-equivalent forward pass written
for numba: project each 3D Gaussian (mean, covariance) through a pinhole, add the 0.3 px^2 low-pass that 3DGS and
gsplat use, sort by depth and composite front to back. Colours are view-independent (SH degree 0) in r1.

Returns colour, alpha and expected depth, so a caller can composite over a frame and test occluders by depth.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _raster(uv, conic, rad, depth, order, col, opa, W, H, T_min):
    img = np.zeros((H, W, 3), np.float32)
    T = np.ones((H, W), np.float32)
    dep = np.zeros((H, W), np.float32)
    for k in range(order.shape[0]):
        i = order[k]
        r = rad[i]
        if r <= 0.0:
            continue
        cu, cv = uv[i, 0], uv[i, 1]
        x0 = max(int(cu - r), 0); x1 = min(int(cu + r) + 1, W)
        y0 = max(int(cv - r), 0); y1 = min(int(cv + r) + 1, H)
        a, b, c = conic[i, 0], conic[i, 1], conic[i, 2]
        for y in range(y0, y1):
            dy = y + 0.5 - cv
            for x in range(x0, x1):
                t = T[y, x]
                if t < T_min:
                    continue
                dx = x + 0.5 - cu
                pw = -0.5 * (a * dx * dx + 2.0 * b * dx * dy + c * dy * dy)
                if pw > 0.0:
                    continue
                al = opa[i] * np.exp(pw)
                if al < 1.0 / 255.0:
                    continue
                if al > 0.99:
                    al = 0.99
                w = al * t
                img[y, x, 0] += w * col[i, 0]; img[y, x, 1] += w * col[i, 1]; img[y, x, 2] += w * col[i, 2]
                dep[y, x] += w * depth[i]
                T[y, x] = t * (1.0 - al)
    return img, 1.0 - T, dep


def render(means, covs, colors, opac, K, T_world_cam_cv, W, H, T_min=1e-4, antialiased=True, sort_bias=None):
    """Render Gaussians.

    Args:
        means: (M,3) world positions [m].
        covs: (M,3,3) world covariances [m^2].
        colors: (M,3) linear RGB 0-1.
        opac: (M,) opacity 0-1.
        K: 3x3 intrinsics of the output image (OpenCV axes: x right, y down, z forward).
        T_world_cam_cv: 4x4 camera->world in OpenCV axes.
        W, H: image size [px].
        sort_bias: (M,) metres added to each depth for the front-to-back order only (skin r2: interior Gaussians
            sort behind skin discs that lie within the bias); the depth output and everything else use the true depth.

    Returns:
        (rgb (H,W,3) premultiplied, alpha (H,W), depth (H,W) alpha-weighted / alpha) as float32.
    """
    Rwc = T_world_cam_cv[:3, :3]; t = T_world_cam_cv[:3, 3]
    p = (means - t) @ Rwc                          # camera coords (rows): R^T (X - t)
    z = p[:, 2]
    ok = z > 1e-4
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    zs = np.where(ok, z, 1.0)
    u = fx * p[:, 0] / zs + cx; v = fy * p[:, 1] / zs + cy
    # J (2x3) of the projection, times the world->camera rotation
    J = np.zeros((len(p), 2, 3))
    J[:, 0, 0] = fx / zs; J[:, 0, 2] = -fx * p[:, 0] / zs ** 2
    J[:, 1, 1] = fy / zs; J[:, 1, 2] = -fy * p[:, 1] / zs ** 2
    Wm = Rwc.T
    Sc = np.einsum("ij,njk,lk->nil", Wm, covs, Wm)
    S2 = np.einsum("nij,njk,nlk->nil", J, Sc, J)
    det0 = S2[:, 0, 0] * S2[:, 1, 1] - S2[:, 0, 1] ** 2
    S2[:, 0, 0] += 0.3; S2[:, 1, 1] += 0.3
    det = S2[:, 0, 0] * S2[:, 1, 1] - S2[:, 0, 1] ** 2
    if antialiased:   # gsplat's rasterize_mode="antialiased" (Mip-Splatting): keep each Gaussian's integral when
        # the 0.3 px^2 low-pass widens it, or untrained sub-pixel Gaussians stacked through a solid swell its outline
        opac = opac * np.sqrt(np.clip(det0, 0, None) / np.maximum(det, 1e-12))
    ok &= det > 1e-12
    det = np.where(ok, det, 1.0)
    conic = np.stack([S2[:, 1, 1] / det, -S2[:, 0, 1] / det, S2[:, 0, 0] / det], 1)
    mid = 0.5 * (S2[:, 0, 0] + S2[:, 1, 1])
    lam = mid + np.sqrt(np.maximum(mid ** 2 - det, 0.1))
    rad = np.where(ok, np.ceil(3.0 * np.sqrt(lam)), 0.0)
    zs_order = z if sort_bias is None else z + np.asarray(sort_bias, float)
    order = np.argsort(np.where(ok, zs_order, np.inf)).astype(np.int64)
    img, al, dep = _raster(np.stack([u, v], 1).astype(np.float32), conic.astype(np.float32), rad.astype(np.float32),
                           z.astype(np.float32), order, colors.astype(np.float32), opac.astype(np.float32),
                           int(W), int(H), np.float32(T_min))
    dep = np.where(al > 1e-6, dep / np.maximum(al, 1e-6), 0.0).astype(np.float32)
    return img, al, dep
