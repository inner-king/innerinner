# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D multi-vegetable r1, step 1 (CPU): one fit package per vegetable (GATES_multiveg_skin_r1_ko.md c8a7765b,
addendum 1 d648101f). Same settings for every vegetable; nothing is tuned per vegetable.

piece   : the stage-11 textured OBJ (metric), merged + holes filled; if its principal extent is > 60 mm, the 60 mm end
          piece on the positive side of the principal axis (largest |component| made positive), cap closed.
interior: h = 2 mm grid points inside the piece, 8 small Gaussians each (+-h/4, sigma 0.55 mm, opacity 0.9), only the
          ones within 6 mm of the surface kept (band). Colour: food_albedo flesh_in/flesh_out of the kind, blended by the
          depth to the nearest skin disc, normalised by the deepest small Gaussian of the full (unbanded) set.
floor   : k = 2: centres less than 2 sigma_g below the surface (or outside) move to 2 sigma_g below the closest point.
discs   : as gs_food_r1.FoodGaussians (0.6 mm even samples, seed 7), colour = texture at the closest point of the
          textured OBJ, kept where it is < 10 mm away and the normals agree > 0.5.
cameras : 32 Fibonacci views (elevation to -30 deg), holdout 7 15 23 31; IMG = clip(round(128 L / 0.06), 128, 384),
          distance 0.25 max(1, L / 0.06), f = 0.85 IMG distance / L.
truth   : a pixel's ray hits the piece (outline); the same ray read on the textured OBJ gives the colour (UV, bilinear);
          skin = the textured hit is within 10 mm of the piece hit and the normals agree > 0.5.
usage: python -I build_mv_r1.py <tag> [--band-check]   (tags in VEG below)
Writes pkg_<tag>.npz, meta_<tag>.json, gt_<tag>.png; with --band-check also band_check_<tag>.json and the CPU
reference cpu_ref_<tag>_views0-3.npy (the B state, for the gsplat parity check).
"""
import json, os, sys, time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PROTO = HERE.parent
WT = str(Path(__file__).resolve().parents[4])  # this repository
sys.path.insert(0, str(PROTO))
import gs_food_r1 as G  # noqa: E402

D = os.environ["SIMFOUNDRY_LOGS"] + "/final_veg/yt/runs/Data"
VEG = {   # tag: (run, iter, kind); from selection_mv_r1.json (40fe9579) and addendum 1
    "carrot": ("yt_carrot_AqheTkH9Bjc_r1", "iter_22", "carrot"),
    "tofu": ("yt_tofu_3RJpRrW1_-M_t10p5_r1", "iter_4", "tofu"),
    "zucchini": ("yt_zucchini_mBRy2DZCz_o_t10p5_v4sup_r1", "iter_2", "zucchini"),
    "cucumber_sup": ("yt_cucumber_6H-0zH5D2tk_r1", "iter_0", "cucumber"),
    "onion_sup": ("yt_onion_gvaenBbzkwk_t4p5_r1", "iter_0", "onion"),
    "ctrl": ("lidar_kitchen_f20293_da3_r1", "iter_3", "cucumber"),
}
H = 0.002; SUB = 2; SIG_G = G.INSIDE_SIGMA * H / SUB; BAND = 0.006; PIECE = 0.060; K_FLOOR = 2.0; FILTER = 0.004
N_VIEWS, HOLDOUT, IMG0, L0, DIST0, SPAN = 32, [7, 15, 23, 31], 128, 0.06, 0.25, 0.85


def visual_obj(run, name):
    info = json.load(open(f"{D}/{run}/s11_sim/scene_objects_info.json"))
    ent = next(e for e in info.values() if e["name"] == name)
    return f"{D}/{run}/s11_sim/objects/{ent['category']}/{ent['model']}/urdf/shape/visual/{ent['category']}_{ent['model']}_link_textured_mesh.obj", ent


def tex_image(mesh):
    mat = mesh.visual.material
    img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    return np.asarray(img.convert("RGB"), float) / 255.0


def sample_uv(tex, uv):
    Ht, Wt = tex.shape[:2]
    u = np.mod(uv[:, 0], 1.0) * (Wt - 1); v = (1.0 - np.mod(uv[:, 1], 1.0)) * (Ht - 1)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    u1, v1 = np.minimum(u0 + 1, Wt - 1), np.minimum(v0 + 1, Ht - 1)
    du, dv = (u - u0)[:, None], (v - v0)[:, None]
    c = tex[v0, u0] * (1 - du) * (1 - dv) + tex[v0, u1] * du * (1 - dv) + tex[v1, u0] * (1 - du) * dv + tex[v1, u1] * du * dv
    return G.srgb_to_linear(c)


def make_piece(vis):
    import trimesh
    g = trimesh.Trimesh(vis.vertices.copy(), vis.faces.copy(), process=True)
    g.merge_vertices(); trimesh.repair.fill_holes(g); trimesh.repair.fix_normals(g)
    assert g.is_watertight and g.volume > 0
    s = trimesh.sample.sample_surface_even(g, 20000, seed=0)[0]
    c = s.mean(0); a = np.linalg.svd(s - c, full_matrices=False)[2][0]
    a = a * np.sign(a[np.argmax(np.abs(a))])
    p = (g.vertices - c) @ a
    info = {"axis": a.tolist(), "extent_along_axis_m": float(p.max() - p.min()), "cut": False}
    if p.max() - p.min() > PIECE:
        o = c + (p.max() - PIECE) * a
        g = trimesh.intersections.slice_mesh_plane(g, plane_normal=a, plane_origin=o, cap=True)
        g.merge_vertices(); trimesh.repair.fix_normals(g)
        info.update(cut=True, plane_origin=o.tolist())
    info.update(watertight=bool(g.is_watertight), volume_m3=float(g.volume), extents_m=[float(x) for x in g.extents],
                area_m2=float(g.area))
    assert g.is_watertight, "piece is not watertight"
    return g, info


def flesh_colour(X, disc_pts, kind, dmax=None):
    sys.path.insert(0, WT)
    from simfoundry.cutting import food_albedo as FA
    _, f_in, f_out = (np.asarray(c, float) for c in FA.food_colors(kind if kind != "tofu" else "firm_tofu"))
    d = cKDTree(disc_pts).query(X)[0]
    dmax = float(d.max()) if dmax is None else dmax
    rr = 1.0 - np.clip(d / max(dmax, 1e-12), 0, 1)
    return f_in[None] * (1 - rr[:, None]) + f_out[None] * rr[:, None], dmax


def floor(X, piece, surf_tree, k=K_FLOOR):
    import trimesh
    X = X.copy()
    near = np.flatnonzero(surf_tree.query(X)[0] < FILTER)
    cp, dist, tri = trimesh.proximity.closest_point(piece, X[near])
    nf = piece.face_normals[tri]
    s = np.where(np.einsum("ij,ij->i", X[near] - cp, nf) > 0, 1.0, -1.0) * dist
    sel = s > -k * SIG_G
    X[near[sel]] = cp[sel] - k * SIG_G * nf[sel]
    return X, {"k": k, "depth_m": k * SIG_G, "n_moved": int(sel.sum()), "n_outside": int((s > 0).sum()), "frac_moved": round(float(sel.sum() / len(X)), 4)}


def look_at(cam_pos, target, up=np.array([0, 0, 1.0])):
    zf = target - cam_pos; zf /= np.linalg.norm(zf)
    if abs(zf @ up) > 0.95:
        up = np.array([1.0, 0, 0])
    xr = np.cross(zf, up); xr /= np.linalg.norm(xr); yd = np.cross(zf, xr)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = xr, yd, zf, cam_pos
    return T


def main():
    import trimesh
    from PIL import Image
    tag = sys.argv[1]; band_check = "--band-check" in sys.argv
    run, name, kind = VEG[tag]
    t0 = time.time()
    obj, ent = visual_obj(run, name)
    vis = trimesh.load(obj, force="mesh", process=False)
    tex = tex_image(vis)
    # the capped piece comes from piece_mv_r1.py (make_piece below, run where trimesh can triangulate the cap)
    piece = trimesh.load(HERE / f"piece_{tag}.ply", force="mesh", process=False)
    pinfo = json.load(open(HERE / f"piece_{tag}.json"))
    assert piece.is_watertight and abs(piece.volume - pinfo["volume_m3"]) < 1e-9, "piece file does not match its record"
    print(tag, "piece", json.dumps(pinfo), round(time.time() - t0, 1), flush=True)
    # skin discs (gs_food_r1.FoodGaussians rule on the piece)
    n_skin = int(piece.area / G.SKIN_SPACING ** 2)
    pts, fid = trimesh.sample.sample_surface_even(piece, n_skin, radius=0.8 * G.SKIN_SPACING, seed=7)
    nrm = piece.face_normals[fid]
    col, dist, ntex = G.texture_colors(pts, vis)
    keep = (dist < G.SKIN_MAX_DIST) & (np.einsum("ij,ij->i", nrm, ntex) > 0.5)
    pts, nrm, col = pts[keep], nrm[keep], col[keep]
    t1 = np.cross(nrm, np.where(np.abs(nrm[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True); t2 = np.cross(nrm, t1)
    print(tag, "discs", len(pts), "of", n_skin, round(time.time() - t0, 1), flush=True)
    # interior: grid particles inside, 8 small Gaussians each
    lo, hi = piece.bounds
    ax = [np.arange(lo[i] + H / 2, hi[i], H) for i in range(3)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    P = P[piece.contains(P)]
    g = ((np.arange(SUB) + 0.5) / SUB - 0.5) * H
    off = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    X_full = (P[:, None] + off[None]).reshape(-1, 3)
    surf = trimesh.sample.sample_surface_even(piece, 200000, seed=3)[0]
    st = cKDTree(surf)
    c_full, dmax = flesh_colour(X_full, pts, kind)
    dsurf = st.query(X_full)[0]
    band = dsurf <= BAND
    X0, C0 = X_full[band], c_full[band]
    print(tag, "particles", len(P), "small", len(X_full), "band", int(band.sum()), round(time.time() - t0, 1), flush=True)
    X2, finfo = floor(X0, piece, st)
    C2, _ = flesh_colour(X2, pts, kind, dmax)
    print(tag, "floor", finfo, round(time.time() - t0, 1), flush=True)
    # cameras
    c = piece.bounds.mean(0); L = float(np.max(piece.extents))
    IMG = int(np.clip(round(IMG0 * L / L0), IMG0, 384)); dist_c = DIST0 * max(1.0, L / L0)
    f = SPAN * IMG * dist_c / L
    K = np.array([[f, 0, IMG / 2], [0, f, IMG / 2], [0, 0, 1.0]])
    ga = np.pi * (3 - np.sqrt(5))
    zs = 1 - (np.arange(N_VIEWS) + 0.5) / N_VIEWS * 1.5
    dirs = np.stack([np.sqrt(1 - zs ** 2) * np.cos(ga * np.arange(N_VIEWS)), np.sqrt(1 - zs ** 2) * np.sin(ga * np.arange(N_VIEWS)), zs], 1)
    c2w = np.stack([look_at(c + dist_c * d, c) for d in dirs]); viewmats = np.linalg.inv(c2w)
    # ground truth
    uu, vv = np.meshgrid(np.arange(IMG) + 0.5, np.arange(IMG) + 0.5)
    pix = np.stack([(uu.ravel() - K[0, 2]) / f, (vv.ravel() - K[1, 2]) / f, np.ones(IMG * IMG)], 1)
    gt = np.zeros((N_VIEWS, IMG, IMG, 3), np.float32); hit = np.zeros((N_VIEWS, IMG, IMG), bool); skin = np.zeros_like(hit)
    uvv = vis.visual.uv
    for i in range(N_VIEWS):
        d_w = pix @ c2w[i, :3, :3].T; d_w /= np.linalg.norm(d_w, axis=1, keepdims=True)
        o_w = np.tile(c2w[i, :3, 3], (len(d_w), 1))
        loc, ray, tri = piece.ray.intersects_location(o_w, d_w, multiple_hits=False)
        tp = np.full(len(d_w), np.inf); tp[ray] = np.einsum("ij,ij->i", loc - o_w[ray], d_w[ray])
        npc = np.zeros((len(d_w), 3)); npc[ray] = piece.face_normals[tri]
        lv, rv, tv = vis.ray.intersects_location(o_w, d_w, multiple_hits=False)
        tvis = np.einsum("ij,ij->i", lv - o_w[rv], d_w[rv])
        f_ = vis.faces[tv]
        bary = trimesh.triangles.points_to_barycentric(vis.vertices[f_], lv)
        cv = sample_uv(tex, np.einsum("nk,nkj->nj", bary, uvv[f_]))
        ok = np.isfinite(tp[rv]) & (np.abs(tvis - tp[rv]) < G.SKIN_MAX_DIST) & (np.einsum("ij,ij->i", vis.face_normals[tv], npc[rv]) > 0.5)
        flat = gt[i].reshape(-1, 3); flat[rv[ok]] = cv[ok]
        hm = hit[i].reshape(-1); hm[ray] = True
        sm = skin[i].reshape(-1); sm[rv[ok]] = True
    print(tag, "gt", int(hit.sum()), int(skin.sum()), round(time.time() - t0, 1), flush=True)
    pkg = dict(in_means_k0=X0.astype(np.float32), in_cols_k0=C0.astype(np.float32), in_means_k2=X2.astype(np.float32),
               in_cols_k2=C2.astype(np.float32), in_sigma=np.float32(SIG_G), in_opa=np.float32(0.9),
               disc_s0=pts.astype(np.float32), disc_n=nrm.astype(np.float32), disc_t1=t1.astype(np.float32),
               disc_t2=t2.astype(np.float32), disc_col=col.astype(np.float32), disc_sigma_t=np.float32(G.SKIN_SIGMA_T),
               disc_sigma_n=np.float32(G.SKIN_SIGMA_N), disc_opa=np.float32(0.95), viewmats=viewmats.astype(np.float32),
               K=K.astype(np.float32), img=np.int32(IMG), gt=gt, hit=hit, skin=skin, holdout=np.array(HOLDOUT))
    np.savez_compressed(HERE / f"pkg_{tag}.npz", **pkg)
    meta = {"tag": tag, "run": run, "name": name, "category": ent["category"], "kind": kind, "obj": obj, "piece": pinfo,
            "n_disc": int(len(pts)), "n_disc_sampled": n_skin, "n_particles": int(len(P)), "n_small_full": int(len(X_full)),
            "n_small_band": int(band.sum()), "floor": finfo, "img": IMG, "f_px": f, "dist_m": dist_c, "L_m": L,
            "px_mm_centre": dist_c / f * 1000, "hit_px": int(hit.sum()), "skin_px": int(skin.sum()),
            "skin_px_holdout": [int(skin[i].sum()) for i in HOLDOUT], "dmax_m": dmax, "build_s": round(time.time() - t0, 1)}
    if band_check:
        import splat_cpu_r1 as SP
        Rm = np.stack([t1, t2, nrm], 2)
        cov_d = Rm @ np.diag([G.SKIN_SIGMA_T ** 2, G.SKIN_SIGMA_T ** 2, G.SKIN_SIGMA_N ** 2]) @ Rm.transpose(0, 2, 1)

        def cpu(Xi, Ci, i):
            means = np.concatenate([Xi, pts]); covs = np.concatenate([np.tile(SIG_G ** 2 * np.eye(3), (len(Xi), 1, 1)), cov_d])
            cols = np.concatenate([Ci, col]); opa = np.concatenate([np.full(len(Xi), 0.9), np.full(len(pts), 0.95)])
            return SP.render(means, covs, cols, opa, K, c2w[i], IMG, IMG)[0]
        ref_b = np.stack([cpu(X0, C0, i) for i in range(4)])
        ref_f = np.stack([cpu(X_full, c_full, i) for i in range(4)])
        dd = np.abs(ref_b - ref_f)
        bc = {"mean_abs": float(dd.mean()), "max_abs": float(dd.max()), "pass": bool(dd.mean() <= 1e-3 and dd.max() <= 0.02)}
        json.dump(bc, open(HERE / f"band_check_{tag}.json", "w"), indent=1)
        np.save(HERE / f"cpu_ref_{tag}_views0-3.npy", ref_b.astype(np.float32))
        meta["band_check"] = bc
        print(tag, "band check", bc, flush=True)
    json.dump(meta, open(HERE / f"meta_{tag}.json", "w"), indent=1)
    sheet = Image.new("RGB", (8 * IMG, 4 * IMG), "white")
    for j in range(N_VIEWS):
        im = (np.clip(G.linear_to_srgb(np.clip(gt[j], 0, 1)), 0, 1) * 255).astype(np.uint8); im[hit[j] & ~skin[j]] = [255, 0, 255]
        im[~hit[j]] = 255
        sheet.paste(Image.fromarray(im), ((j % 8) * IMG, (j // 8) * IMG))
    sheet.save(HERE / f"gt_{tag}.png")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("obj",)}), flush=True)
    print("BUILD DONE", tag, flush=True)


if __name__ == "__main__":
    main()
