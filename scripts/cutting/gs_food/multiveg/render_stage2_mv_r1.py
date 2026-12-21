# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D multi-vegetable stage 2 r1, step 2 (CPU): T3_mv and S3_ep of dense r1 (B) vs fit r3d (M) on one vegetable's
replayed cut (GATES_multiveg_stage2_r1_ko.md 6538bcf8).

Gaussians: the MPM particles of stage2/particles_<tag>.npz (rest x0_world, h = dx/2) carry dense r1's 8 small interior
Gaussians each (gs_food_dense_r1.DenseFoodGaussians); the skin discs are stage 1's (pkg_<tag>.npz for B, the fit
fit_<tag>.npz for M), moved into the world with the replay's lay-down and world maps and bound to the 6 nearest
same-piece particles as gs_food_r1.FoodGaussians binds them. Interior colour: the kind's flesh_in/flesh_out blended by
the depth to the nearest disc (stage 1's rule). M also gets the floor rule k = 2 (skin_floor_r1.floor_rule) on the
piece mesh at rest. No shading and no tone: linear colour -> sRGB.
Cameras and knife: ep_v2_s0's top and wrist cameras (cams_r1.load) and the replay's own knife poses, at the state
index kw of each counted tick (the same index for state, camera and knife).
Counted ticks: from the first tick whose particles carry >= 2 pieces (each >= 5 % of the particles), every 4th tick,
plus the last tick; a tick counts only with >= 50 visible cut pixels on the wrist.
usage: python -I render_stage2_mv_r1.py <tag>   -> stage2/stage2_<tag>.json, stage2/wrist_final_<tag>_B_M.png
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
import gs_food_dense_r1 as GD  # noqa: E402
import render_r1 as R  # noqa: E402
import cams_r1  # noqa: E402
import skin_floor_r1 as FL  # noqa: E402

KIND = {"carrot": "carrot", "cucumber_sup": "cucumber", "ctrl": "cucumber", "tofu": "firm_tofu", "zucchini": "zucchini", "onion_sup": "onion"}
EP = PROTO / "ep_v2_s0"


def to_world(p, Z):
    Rw, Wt = Z["world_from_sim"][:3, :3], Z["world_from_sim"][:3, 3]
    box = (np.asarray(p, float) - Z["lay_c"]) @ Z["lay_R"].T - Z["lay_lo"]
    return (box + Z["block_min_sim"]) @ Rw.T + Wt


def rot_world(v, Z):
    return (np.asarray(v, float) @ Z["lay_R"].T) @ Z["world_from_sim"][:3, :3].T


def flesh(kind):
    sys.path.insert(0, WT)
    from simfoundry.cutting import food_albedo as FA
    _, f_in, f_out = (np.asarray(c, float) for c in FA.food_colors(kind))
    return f_in, f_out


def build(tag, state, Z, pk, fit, labels):
    x0w = Z["x0_world"].astype(float); h = float(Z["dx"]) / 2
    b = object.__new__(G.FoodGaussians)
    b.x0, b.N, b.h = x0w, len(x0w), h
    b.alb_in = np.zeros((len(x0w), 3))
    nrm = rot_world(pk["disc_n"], Z); t1 = rot_world(pk["disc_t1"], Z); t2 = rot_world(pk["disc_t2"], Z)
    if state == "B":
        s0 = to_world(pk["disc_s0"], Z); col = pk["disc_col"].astype(float)
        st = np.full(len(s0), float(pk["disc_sigma_t"])); opa = np.full(len(s0), 0.95)
    else:
        s0 = to_world(fit["disc_s0"], Z); col = fit["disc_col"].astype(float)
        st = fit["sigma_t_m"].astype(float); opa = fit["disc_opa"].astype(float)
    sn = float(pk["disc_sigma_n"])
    b.s0, b.n0, b.skin_col = s0, nrm, col
    d, idx = cKDTree(x0w).query(s0, k=G.SKIN_K)
    same = labels[idx] == labels[idx[:, :1]]
    w = np.where(same, 1.0 / (d + 0.25 * h), 0.0)
    b.bind_idx, b.bind_w = idx, w / w.sum(1, keepdims=True)
    Rm = np.stack([t1, t2, nrm], 2)
    S = np.zeros((len(s0), 3, 3)); S[:, 0, 0] = st ** 2; S[:, 1, 1] = st ** 2; S[:, 2, 2] = sn ** 2
    b.skin_cov0 = Rm @ S @ Rm.transpose(0, 2, 1)
    b.in_cov0 = (G.INSIDE_SIGMA * h) ** 2 * np.eye(3)
    cls_at = G.FoodGaussians.at

    def at(x, F, _b=b, _o=opa):
        m, c, cl, o = cls_at(_b, x, F)
        o = o.copy(); o[_b.N:] = _o
        return m, c, cl, o
    b.at = at
    Gd = GD.DenseFoodGaussians(b, labels)
    info = {"n_disc": int(len(s0)), "n_in": int(Gd.n_in)}
    if state == "M":
        import trimesh
        piece = trimesh.load(HERE / f"piece_{tag}.ply", force="mesh", process=False)
        mw = piece.copy(); mw.vertices = to_world(piece.vertices, Z)
        if np.linalg.det(Z["lay_R"]) < 0:
            mw.invert()
        info["floor"] = FL.floor_rule(Gd, mw, labels, None, k=2.0)
    f_in, f_out = flesh(KIND[tag])
    dd = cKDTree(s0).query(Gd.X0)[0]
    rr = 1.0 - np.clip(dd / max(dd.max(), 1e-12), 0, 1)
    Gd.alb_in = f_in[None] * (1 - rr[:, None]) + f_out[None] * rr[:, None]
    return Gd, info


def splat(cam, m, c, col, o):
    img, a, d = R.splat(cam, m, c, col, o, cam.W, cam.H)[:3]
    return img, a, d


def measure(cam, Gd, x, F, nc, kX, refs):
    m, c, col, o = Gd.at(x, F)
    img, aD, dD = splat(cam, m, c, col, o)
    n_in = Gd.n_in
    sel = np.flatnonzero(nc[Gd.parent])
    _, aS, dS = splat(cam, m[sel], c[sel], col[sel], o[sel])
    kz = R.zbuffer(cam, kX, cam.W, cam.H)
    kf = (kz < dD - 0.001) & (aD > 0.01)
    vis = (aS > 0.5) & (dS <= dD + 0.001) & ~kf
    sk = np.arange(n_in, len(m))
    _, aK, dK = splat(cam, m[sk], c[sk], col[sk], o[sk])
    skin_vis = (aK > 0.5) & (dK <= dD + 0.001) & ~kf & ~vis
    cs = np.zeros_like(col); cs[:n_in] = 1.0
    sh, _, _ = splat(cam, m, c, cs, o)
    srgb = np.clip(G.linear_to_srgb(np.clip(img, 0, 1)), 0, 1)
    px = srgb[vis]
    t3 = float((np.linalg.norm(px - refs["flesh"], axis=1) < np.linalg.norm(px - refs["skin"], axis=1)).mean()) if vis.sum() else float("nan")
    s3 = float(sh[..., 0][skin_vis].mean()) if skin_vis.sum() else float("nan")
    return {"T3_mv": t3, "S3_ep": s3, "n_cut_px": int(vis.sum()), "n_skin_px": int(skin_vis.sum())}, srgb, aD


def main():
    from PIL import Image
    tag = sys.argv[1]
    t0 = time.time()
    Z = dict(np.load(HERE / "stage2" / f"particles_{tag}.npz", allow_pickle=False))
    pk = np.load(HERE / f"pkg_{tag}.npz"); fit = np.load(HERE / "run_pkg" / "out" / f"fit_{tag}.npz")
    x0w = Z["x0_world"].astype(float); h = float(Z["dx"]) / 2
    T = len(Z["t"]); labels = Z["piece"][-1].astype(int)
    top, wrists = cams_r1.load(str(EP / "setup.json"), str(EP / "ep_00000.npz"))
    sys.path[:0] = [WT, WT + "/scripts/cutting"]
    import elrobot_knife as EK
    setup = json.loads((EP / "setup.json").read_text())
    import ast
    args = setup["args"] if isinstance(setup["args"], dict) else ast.literal_eval(setup["args"])
    kp = R.knife_points(EK.get(args["knife"])["mpm"]["geometry"])
    # counted ticks
    big = []
    for k in range(T):
        u, cnt = np.unique(Z["piece"][k], return_counts=True)
        big.append(int((cnt >= 0.05 * len(x0w)).sum()))
    first = next((k for k in range(T) if big[k] >= 2), None)
    res = {"tag": tag, "criteria": "GATES_multiveg_stage2_r1_ko.md 6538bcf8", "n_particles": int(len(x0w)), "n_cuts": int(Z["n_cuts"]),
           "pieces_final": big[-1], "first_split_tick": first, "coupling_log": json.loads(str(Z["coupling_log"]))}
    if first is None:
        res["verdict_note"] = "no tick with >= 2 pieces: not judgeable"
        json.dump(res, open(HERE / "stage2" / f"stage2_{tag}.json", "w"), indent=1)
        print(json.dumps(res), flush=True); print("STAGE2 DONE", tag); return
    ticks = sorted(set(list(range(first, T, 4)) + [T - 1]))
    nc = GR_near_cut(x0w, labels, h)
    f_in, f_out = flesh(KIND[tag])
    Gs = {}
    for s in ("B", "M"):
        Gs[s], res[f"build_{s}"] = build(tag, s, Z, pk, fit, labels)
    refs = {s: {"flesh": np.clip(G.linear_to_srgb(0.5 * (f_in + f_out)), 0, 1),
                "skin": np.clip(G.linear_to_srgb(Gs[s].base.skin_col.mean(0)), 0, 1)} for s in Gs}
    rows = []
    kn = Z["knife_world"]; ts = Z["tick_step"]
    for k in ticks:
        x = Z["x"][k].astype(float); F = Z["F_world"][k].astype(float)
        Kw = kn[int(ts[k])].astype(float); kX = kp @ Kw[:3, :3].T + Kw[:3, 3]
        row = {"tick": int(k), "pieces": big[k]}
        cams = [("wrist", cams_r1.Pinhole(wrists[k].T, wrists[k].f, wrists[k].W, wrists[k].H))]
        if k == T - 1:
            cams.append(("top", top))
        for name, cam in cams:
            for s in ("B", "M"):
                r, img, a = measure(cam, Gs[s], x, F, nc, kX, refs[s])
                row[f"{name}_{s}"] = r
                if k == T - 1 and name == "wrist":
                    row[f"_img_{s}"] = (img, a)
        rows.append(row)
        print(tag, k, {kk: (round(v["T3_mv"], 3), round(v["S3_ep"], 3), v["n_cut_px"]) for kk, v in row.items() if isinstance(v, dict)},
              round(time.time() - t0, 1), flush=True)
    last = rows[-1]
    ims = [last.pop("_img_B"), last.pop("_img_M")]
    W_, H_ = ims[0][0].shape[1], ims[0][0].shape[0]
    sheet = Image.new("RGB", (2 * W_, H_), "white")
    for j, (img, a) in enumerate(ims):
        im = img * a[..., None] + (1 - a[..., None])
        sheet.paste(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)), (j * W_, 0))
    sheet.save(HERE / "stage2" / f"wrist_final_{tag}_B_M.png")
    cnt = [r for r in rows if r["wrist_B"]["n_cut_px"] >= 50 and r["wrist_M"]["n_cut_px"] >= 50]
    med = lambda s, k: float(np.median([r[f"wrist_{s}"][k] for r in cnt])) if cnt else float("nan")
    res.update(ticks=ticks, rows=rows, n_counted=len(cnt), T3_med_B=med("B", "T3_mv"), T3_med_M=med("M", "T3_mv"),
               S3_med_M=med("M", "S3_ep"), S3_med_B=med("B", "S3_ep"),
               T3_final_M=last["wrist_M"]["T3_mv"], T3_final_B=last["wrist_B"]["T3_mv"],
               final_counted=bool(last["wrist_M"]["n_cut_px"] >= 50))
    res["pass"] = {"P1_T3_not_worse": bool(res["T3_med_M"] >= res["T3_med_B"] - 0.02),
                   "P2_T3_final": bool(res["T3_final_M"] >= 0.80), "P3_S3": bool(res["S3_med_M"] <= 0.10)}
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(HERE / "stage2" / f"stage2_{tag}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "coupling_log")}), flush=True)
    print("STAGE2 DONE", tag, flush=True)


def GR_near_cut(x0w, piece, h):   # gates_r2.near_cut, unchanged
    nb = cKDTree(x0w).query_ball_point(x0w, 1.005 * h)
    return np.array([any(piece[j] != piece[i] for j in js) for i, js in enumerate(nb)])


if __name__ == "__main__":
    main()
