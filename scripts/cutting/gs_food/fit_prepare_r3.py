# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D skin fit r3, step 1 (CPU): the fit package with (1) the skin floor rule and (2) a ray-cast ground truth.

(1) interior: skin_floor_r1.floor_rule(k=2) on the rest state (14 % of the small Gaussians move 2 sigma_g = 1.1 mm
    below the outer surface), cross-section colour re-read.
(2) gt_new: for each pixel that hits the sim food mesh, a line through the hit point along the sim surface normal is
    intersected with the textured reconstruction (canonical frame), the nearest crossing within 10 mm is used and
    the texture is read there. fit r1's ground truth read the closest point, which smears colour into fan-shaped
    stripes where the two meshes are 5.5 mm apart. Skin rule as before (crossing found within 10 mm, normals > 0.5).
gt_old (= fit r1's), cameras, hit and holdout are copied from fit/fit_package_r1.npz.
Writes fit/fit_package_r3.npz, fit/cpu_ref_init_r3_views0-3.npy, fit/gt_views_old_new_r3.png.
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
import skin_floor_r1 as FL  # noqa: E402


def ray_texture(p_canon, n_canon, tex, reach):
    """Colour where the line p + t n (|t| <= reach) first crosses tex; (rgb, found, face normal)."""
    o = p_canon + reach * n_canon
    loc, ray, tri = tex.ray.intersects_location(o, -n_canon, multiple_hits=True)
    n = len(p_canon)
    best = np.full(n, np.inf); bl = np.zeros((n, 3)); bt = np.full(n, -1)
    t = np.einsum("ij,ij->i", loc - p_canon[ray], n_canon[ray])          # signed offset along n
    ok = np.abs(t) <= reach
    for r_, l_, tr_, a in zip(ray[ok], loc[ok], tri[ok], np.abs(t[ok])):
        if a < best[r_]:
            best[r_] = a; bl[r_] = l_; bt[r_] = tr_
    found = bt >= 0
    col = np.zeros((n, 3)); fn = np.zeros((n, 3))
    if found.any():
        c, _, nn = G.texture_colors(bl[found], tex)
        col[found] = c; fn[found] = nn
    return col, found, fn


def main():
    from PIL import Image
    import splat_cpu_r1 as SP
    out = HERE / "fit"
    S = GR.build(); XS = np.load(GR.XS)
    rs = S["rs"]; mesh = rs["food_ep"]
    tex, canon, _ = R.source_texture(rs, GR.TEX, GR.TEXF)
    sc = float(np.cbrt(np.linalg.det(canon[:3, :3]))); Rc = canon[:3, :3] / sc
    Gd, _ = GS.build(S, XS)
    floor = FL.floor_rule(Gd, mesh, S["P"]["piece"][-1], (S["x0w"], S["skin"], XS), k=2.0)
    print("floor", floor, flush=True)
    old = dict(np.load(out / "fit_package_r1.npz"))
    N_V, IMG = old["gt"].shape[:2]
    K = old["K"].astype(float); f = K[0, 0]
    c2w = np.linalg.inv(old["viewmats"].astype(float))
    uu, vv = np.meshgrid(np.arange(IMG) + 0.5, np.arange(IMG) + 0.5)
    pix = np.stack([(uu.ravel() - K[0, 2]) / f, (vv.ravel() - K[1, 2]) / f, np.ones(IMG * IMG)], 1)
    gt_new = np.zeros_like(old["gt"]); skin_new = np.zeros_like(old["skin"]); stats = []
    for i in range(N_V):
        d_w = pix @ c2w[i, :3, :3].T; d_w /= np.linalg.norm(d_w, axis=1, keepdims=True)
        o_w = np.tile(c2w[i, :3, 3], (len(d_w), 1))
        loc, ray, tri = mesh.ray.intersects_location(o_w, d_w, multiple_hits=False)
        pc = loc @ canon[:3, :3].T + canon[:3, 3]
        nc = mesh.face_normals[tri] @ Rc.T
        col, found, fn = ray_texture(pc, nc, tex, G.SKIN_MAX_DIST * sc)
        keep = found & (np.einsum("ij,ij->i", nc, fn) > 0.5)
        flat = gt_new[i].reshape(-1, 3); flat[ray] = col
        sm = skin_new[i].reshape(-1); sm[ray[keep]] = True
        stats.append([int(old["skin"][i].sum()), int(skin_new[i].sum())])
        print(i, stats[-1], flush=True)
    b = Gd.base
    pkg = dict(old)
    pkg.update(in_means=Gd.X0.astype(np.float32), in_cols=np.asarray(Gd.photo_in, np.float32),
               gt_old=old["gt"], skin_old=old["skin"], gt_new=gt_new.astype(np.float32), skin_new=skin_new,
               floor_k=np.float32(2.0), floor_n_moved=np.int32(floor["n_moved"]))
    del pkg["gt"], pkg["skin"]
    np.savez_compressed(out / "fit_package_r3.npz", **pkg)
    # CPU reference of the initial state (floor on, discs as built) for the gsplat parity check
    t1, t2 = pkg["disc_t1"].astype(float), pkg["disc_t2"].astype(float)
    Rm = np.stack([t1, t2, b.n0], 2)
    cov_d = Rm @ np.diag([G.SKIN_SIGMA_T ** 2, G.SKIN_SIGMA_T ** 2, G.SKIN_SIGMA_N ** 2]) @ Rm.transpose(0, 2, 1)
    sig_in = float(pkg["in_sigma"]); n_in = len(Gd.X0)
    means = np.concatenate([Gd.X0, b.s0]); covs = np.concatenate([np.tile(sig_in ** 2 * np.eye(3), (n_in, 1, 1)), cov_d])
    cols = np.concatenate([np.asarray(Gd.photo_in, float), b.skin_col]); opa = np.concatenate([np.full(n_in, 0.9), np.full(len(b.s0), 0.95)])
    ref = np.stack([SP.render(means, covs, cols, opa, K, c2w[i], IMG, IMG)[0] for i in range(4)])
    np.save(out / "cpu_ref_init_r3_views0-3.npy", ref.astype(np.float32))
    sheet = Image.new("RGB", (8 * IMG, 4 * IMG), "white")
    for j, i in enumerate((1, 9, 17, 26)):
        for c, (g, m) in enumerate(((old["gt"][i], old["skin"][i]), (gt_new[i], skin_new[i]))):
            im = (np.clip(G.linear_to_srgb(np.clip(g, 0, 1)), 0, 1) * 255).astype(np.uint8); im[~m] = [255, 0, 255]
            sheet.paste(Image.fromarray(im).resize((2 * IMG, 2 * IMG), Image.NEAREST), ((2 * j) * IMG if c == 0 else (2 * j) * IMG, c * 2 * IMG))
    sheet.save(out / "gt_views_old_new_r3.png")
    print(json.dumps({"floor": floor, "skin_px_old_new": [int(old["skin"].sum()), int(skin_new.sum())]}))


if __name__ == "__main__":
    main()
