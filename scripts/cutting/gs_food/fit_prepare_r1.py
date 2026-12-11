# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D skin fit r1, step 1 (CPU): ground-truth views and the fit package (GATES_proto_skin_fit_r1_ko.md).

Ground truth: rays from 32 views hit the sim food mesh (rest, world); each hit reads the reconstruction texture at
the closest point of the textured source mesh (gs_food_r1.texture_colors, the skin discs' own lookup), so the
outline is the sim mesh's and only the colour comes from the reconstruction. A pixel is skin where the discs'
keep rule holds (texture within 10 mm, normals agree > 0.5); other pixels are left out of the loss.
Writes fit/fit_package_r1.npz and fit/gt_views_r1.png (a contact sheet, linear -> sRGB).
"""
import json, os, sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gates_r2 as GR  # noqa: E402
import gates_skin_r1 as GS  # noqa: E402
import gs_food_r1 as G  # noqa: E402
import render_r1 as R  # noqa: E402

N_VIEWS, IMG, DIST, SPAN = 32, 128, 0.25, 0.85
HOLDOUT = [7, 15, 23, 31]


def disc_frames(n):
    t1 = np.cross(n, np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True); t2 = np.cross(n, t1)
    return t1, t2


def look_at(cam_pos, target, up=np.array([0, 0, 1.0])):
    """camera->world 4x4 in OpenCV axes (x right, y down, z forward)."""
    zf = target - cam_pos; zf /= np.linalg.norm(zf)
    if abs(zf @ up) > 0.95:
        up = np.array([1.0, 0, 0])
    xr = np.cross(zf, up); xr /= np.linalg.norm(xr); yd = np.cross(zf, xr)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = xr, yd, zf, cam_pos
    return T


def main():
    from PIL import Image
    out = HERE / "fit"; out.mkdir(exist_ok=True)
    S = GR.build(); XS = np.load(GR.XS)
    rs = S["rs"]; mesh = rs["food_ep"]
    tex, canon, _ = R.source_texture(rs, GR.TEX, GR.TEXF)
    Rc = canon[:3, :3] / np.cbrt(np.linalg.det(canon[:3, :3]))
    Gd, _ = GS.build(S, XS)
    b = Gd.base
    # rest state: interior means are X0, covariances sub_cov0 (F = I)
    n_in = Gd.n_in
    in_means = Gd.X0.copy(); in_sigma = float(np.sqrt(Gd.sub_cov0[0, 0]))
    in_cols = np.asarray(Gd.photo_in, float)          # what the picture puts there (photo-linear, k ~ 1 on the wrist)
    t1, t2 = disc_frames(b.n0)
    # cameras: Fibonacci directions with elevation above -30 deg, looking at the mesh centre
    c = mesh.bounds.mean(0); L = float(np.max(mesh.extents))
    f = SPAN * IMG * DIST / L
    K = np.array([[f, 0, IMG / 2], [0, f, IMG / 2], [0, 0, 1.0]])
    ga = np.pi * (3 - np.sqrt(5))
    zs = 1 - (np.arange(N_VIEWS) + 0.5) / N_VIEWS * 1.5          # z in (1, -0.5): elevation down to -30 deg
    dirs = np.stack([np.sqrt(1 - zs ** 2) * np.cos(ga * np.arange(N_VIEWS)), np.sqrt(1 - zs ** 2) * np.sin(ga * np.arange(N_VIEWS)), zs], 1)
    c2w = np.stack([look_at(c + DIST * d, c) for d in dirs])
    viewmats = np.linalg.inv(c2w)
    gt = np.zeros((N_VIEWS, IMG, IMG, 3), np.float32); hit_m = np.zeros((N_VIEWS, IMG, IMG), bool); skin_m = np.zeros_like(hit_m)
    uu, vv = np.meshgrid(np.arange(IMG) + 0.5, np.arange(IMG) + 0.5)
    pix = np.stack([(uu.ravel() - K[0, 2]) / f, (vv.ravel() - K[1, 2]) / f, np.ones(IMG * IMG)], 1)
    for i in range(N_VIEWS):
        d_w = pix @ c2w[i, :3, :3].T; d_w /= np.linalg.norm(d_w, axis=1, keepdims=True)
        o_w = np.tile(c2w[i, :3, 3], (len(d_w), 1))
        loc, ray, tri = mesh.ray.intersects_location(o_w, d_w, multiple_hits=False)
        col, dist, ncan = G.texture_colors(loc @ canon[:3, :3].T + canon[:3, 3], tex)
        keep = (dist < G.SKIN_MAX_DIST) & (np.einsum("ij,ij->i", mesh.face_normals[tri] @ Rc.T, ncan) > 0.5)
        flat = gt[i].reshape(-1, 3); flat[ray] = col
        hm = hit_m[i].reshape(-1); hm[ray] = True
        sm = skin_m[i].reshape(-1); sm[ray[keep]] = True
        print(i, int(hm.sum()), int(sm.sum()), flush=True)
    np.savez_compressed(out / "fit_package_r1.npz",
                        in_means=in_means.astype(np.float32), in_sigma=np.float32(in_sigma), in_cols=in_cols.astype(np.float32),
                        in_opa=np.float32(0.9), disc_s0=b.s0.astype(np.float32), disc_n=b.n0.astype(np.float32),
                        disc_t1=t1.astype(np.float32), disc_t2=t2.astype(np.float32), disc_col=b.skin_col.astype(np.float32),
                        disc_sigma_t=np.float32(G.SKIN_SIGMA_T), disc_sigma_n=np.float32(G.SKIN_SIGMA_N), disc_opa=np.float32(0.95),
                        viewmats=viewmats.astype(np.float32), K=K.astype(np.float32), img=np.int32(IMG),
                        gt=gt, hit=hit_m, skin=skin_m, holdout=np.array(HOLDOUT), n_in=np.int32(n_in))
    # CPU reference renders of the initial state (parity check for gsplat), views 0-3
    means = np.concatenate([in_means, b.s0]);
    Rm = np.stack([t1, t2, b.n0], 2)
    cov_d = Rm @ np.diag([G.SKIN_SIGMA_T ** 2, G.SKIN_SIGMA_T ** 2, G.SKIN_SIGMA_N ** 2]) @ Rm.transpose(0, 2, 1)
    covs = np.concatenate([np.tile(in_sigma ** 2 * np.eye(3), (n_in, 1, 1)), cov_d])
    cols = np.concatenate([in_cols, b.skin_col]); opa = np.concatenate([np.full(n_in, 0.9), np.full(len(b.s0), 0.95)])
    import splat_cpu_r1 as SP
    ref = np.stack([SP.render(means, covs, cols, opa, K, c2w[i], IMG, IMG)[0] for i in range(4)])
    np.save(out / "cpu_ref_init_views0-3.npy", ref.astype(np.float32))
    sheet = Image.new("RGB", (8 * IMG, 4 * 2 * IMG))
    for i in range(N_VIEWS):
        g = (np.clip(G.linear_to_srgb(gt[i]), 0, 1) * 255).astype(np.uint8); g[~skin_m[i] & hit_m[i]] = [255, 0, 255]
        sheet.paste(Image.fromarray(g), ((i % 8) * IMG, (i // 8) * 2 * IMG))
        if i < 4:
            sheet.paste(Image.fromarray((np.clip(G.linear_to_srgb(ref[i]), 0, 1) * 255).astype(np.uint8)), ((i % 8) * IMG, IMG))
    sheet.save(out / "gt_views_r1.png")
    print(json.dumps({"views": N_VIEWS, "img": IMG, "f_px": round(f, 1), "px_per_mm_centre": round(f / DIST / 1000, 2),
                      "food_extent_m": round(L, 4), "skin_px_total": int(skin_m.sum()), "hit_px_total": int(hit_m.sum()),
                      "holdout": HOLDOUT, "n_in": int(n_in), "n_disc": int(len(b.s0))}))


if __name__ == "__main__":
    main()
