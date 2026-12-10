# SPDX-License-Identifier: Apache-2.0
"""Measures the cutting board of a kitchen scene from capture frames, and checks a board mesh against the masks (pure numpy/cv2).

Steps (BOARD_REFIT_PLAN_codelead_ko.md, method 3-4; thresholds BOARD_REFIT_THRESHOLDS_ko.md):
- the board top height of a frame: the median scene height of the depth points inside the board mask (eroded, not on the
  knife, the tray or a hand);
- the board outline: the mask's boundary pixels, not next to the knife, tray or hand masks (dilated 5 px), back-projected
  to that height on the scene's horizontal plane;
- per frame the minimum-area rectangle of those points (centre, long side, yaw) and, over the frames, the medians;
- the residual of a board mesh's silhouette against each mask, in both directions, in RGB pixels.
"""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import capture_geometry as G

NEAR_PX = 5  # the knife, tray and hand masks are dilated by this many pixels before their boundary is dropped


def _dilate(mask, px):
    return ndimage.binary_dilation(mask, iterations=int(px)) if px > 0 else mask


def boundary(mask):
    return mask & ~ndimage.binary_erosion(mask)


def outline_pixels(board_mask, others, near_px=NEAR_PX):
    """Boundary pixels (v, u) of the board mask that are not next to any of the other masks."""
    b = boundary(board_mask)
    if others is not None and np.any(others):
        b = b & ~_dilate(others, near_px)
    return np.argwhere(b)[:, ::-1].astype(float)  # (u, v) pixel centres


def top_height(frame, M, board_mask, others, near_px=NEAR_PX):
    """Median scene height [m] of the depth points inside the board mask, away from the others; and its spread (MAD) and count."""
    pts, uv = G.depth_points_scene(frame, M)
    ui = np.clip(np.floor(uv[:, 0]).astype(int), 0, board_mask.shape[1] - 1)
    vi = np.clip(np.floor(uv[:, 1]).astype(int), 0, board_mask.shape[0] - 1)
    inside = ndimage.binary_erosion(board_mask, iterations=8)
    ok = inside[vi, ui]
    if others is not None and np.any(others):
        ok &= ~_dilate(others, near_px)[vi, ui]
    z = pts[ok, 2]
    if len(z) < 200:
        raise ValueError(f"only {len(z)} depth points on the board top: not enough to read its height")
    med = float(np.median(z))
    mad = float(np.median(np.abs(z - med)))
    return med, mad, int(len(z))


def rays_to_height(frame, M, uv, z_plane):
    """Scene points where the rays through RGB pixels meet the horizontal plane z = z_plane."""
    Wr, Hr = frame.rgb_wh
    K = frame.K
    d_cv = np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))]
    d_ark = d_cv * np.array([1.0, -1.0, -1.0])
    A = M @ frame.T
    origin = (A @ np.array([0.0, 0.0, 0.0, 1.0]))[:3]
    dirs = (np.c_[d_ark, np.zeros(len(uv))] @ A.T)[:, :3]
    t = (z_plane - origin[2]) / dirs[:, 2]
    return origin[None, :] + t[:, None] * dirs


def min_rectangle(xy):
    """Minimum-area rectangle of 2D points: centre (2,), long side length, short side length, yaw of the long side [rad]."""
    import cv2

    (cx, cy), (w, h), ang = cv2.minAreaRect(np.asarray(xy, np.float32))
    if w < h:
        w, h = h, w
        ang = ang + 90.0
    yaw = np.radians(ang)
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2  # folded into [-pi/2, pi/2): a board has no front or back
    return np.array([cx, cy]), float(w), float(h), float(yaw)


def fit_frame(frame, M, board_mask, others, near_px=NEAR_PX):
    """One frame's measurement: top height, the outline's rectangle (centre, long, short, yaw) and the counts behind it."""
    z_top, mad, n_depth = top_height(frame, M, board_mask, others, near_px)
    uv = outline_pixels(board_mask, others, near_px)
    xy = rays_to_height(frame, M, uv, z_top)[:, :2]
    centre, long_m, short_m, yaw = min_rectangle(xy)
    return {"frame": frame.frame_id, "z_top_m": z_top, "z_mad_m": mad, "n_depth": n_depth, "n_outline": int(len(uv)),
            "centre_xy": centre.tolist(), "long_m": long_m, "short_m": short_m, "yaw_rad": yaw}


def mesh_silhouette_uv(frame, M, verts_scene):
    """The convex hull outline (u, v) of a scene mesh's vertices projected into the frame, as a filled mask (RGB size)."""
    import cv2
    from scipy.spatial import ConvexHull

    uv, z = G.project_scene_points(frame, M, verts_scene)
    W, H = frame.rgb_wh
    mask = np.zeros((H, W), np.uint8)
    hull = ConvexHull(uv).vertices
    cv2.fillConvexPoly(mask, np.round(uv[hull]).astype(np.int32), 1)
    return mask.astype(bool), float(np.median(z))


def residual_px(silhouette, board_mask, others, near_px=NEAR_PX):
    """Distances in RGB pixels between the silhouette outline and the mask outline, both directions, leaving out the
    boundary pixels next to the others. Returns mean and max of each direction, and the fraction left out."""
    sil_b = boundary(silhouette)
    msk_b = boundary(board_mask)
    if others is not None and np.any(others):
        near = _dilate(others, near_px)
        keep_sil = sil_b & ~near
        keep_msk = msk_b & ~near
    else:
        keep_sil, keep_msk = sil_b, msk_b
    left_out = 1.0 - (keep_sil.sum() + keep_msk.sum()) / max(sil_b.sum() + msk_b.sum(), 1)
    sp = np.argwhere(keep_sil)[:, ::-1].astype(float)
    mp = np.argwhere(keep_msk)[:, ::-1].astype(float)
    d_sm, _ = cKDTree(mp).query(sp)  # silhouette outline -> mask outline
    d_ms, _ = cKDTree(sp).query(mp)  # mask outline -> silhouette outline
    return {"sil_to_mask_mean": float(d_sm.mean()), "sil_to_mask_max": float(d_sm.max()),
            "mask_to_sil_mean": float(d_ms.mean()), "mask_to_sil_max": float(d_ms.max()), "left_out_fraction": float(left_out)}
