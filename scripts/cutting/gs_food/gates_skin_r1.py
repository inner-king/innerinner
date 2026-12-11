# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D skin r1: diagnosis (H1) and the fix gates of GATES_proto_skin_r1_ko.md (+ addendum 1).

  --stage diag            H1: share of the skin pixels' colour from interior Gaussians outside the mesh (W_out),
                          leaking through the discs (W_leak), or where no disc is (W_hole), and the brightness link
  --stage fix --method A  (or B) S1-S3 and K1-K4 for the fixed dense render and, in the same run, for dense as is
Dense r1 objects with r2b colours and causal r1 binding; the same tones, ticks and methods as gates_causal_r1.py.
"""
import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gates_r2 as GR  # noqa: E402
import gates_dense_r1 as GDR  # noqa: E402
import gs_food_r1 as G  # noqa: E402
import gs_food_dense_r1 as GD  # noqa: E402
import causal_bind_r1 as CB  # noqa: E402
import skin_fix_r1 as SF  # noqa: E402
import render_r1 as R  # noqa: E402

OUT = HERE / "skin"
DIAG_TICKS = (80, 123, 129)
R1_SKIN_L, R1_SKIN_STD = 20.69, 5.31     # r2/gates_r2c_measure.json 570cd551, summary_r1


def build(S, XS):
    z, P, x0w, skin = S["z"], S["P"], S["x0w"], S["skin"]
    out = []
    for base, fp in ((S["Gs"], P["piece"][-1]), (S["Gf"], z["final_piece"])):
        GR.set_version(base, S, "r2b")
        Gx = GD.DenseFoodGaussians(base, fp)
        Gx.alb_in, _ = GD.cross_section_albedo_at(Gx.X0, x0w, skin, XS, Gx.parent)
        Gx.photo_in = Gx.alb_in.copy(); Gx.photo_board = S["board"]; Gx.photo_skin_mask = None
        out.append(Gx)
    return out


def make_variant(S, XS, method, geo, sched):
    Gd, Gf = build(S, XS)
    sel = None
    if method in ("A", "B"):
        sel = SF.select(Gd, geo)
        for Gx, fp in ((Gd, S["P"]["piece"][-1]), (Gf, S["z"]["final_piece"])):
            if method == "A":
                SF.apply_pull(Gx, sel, geo, fp, S["x0w"], S["skin"], XS)
            else:
                SF.apply_colour(Gx, sel, geo)
    return Gd, Gf, CB.CausalBinder(Gd, sched), sel


def classes(Gd, mesh, method, sel, geo):
    """Per Gaussian of Gd.at(): 0 interior with cross-section colour outside the mesh, 1 interior otherwise, 2 disc
    (addendum 1: B's recoloured Gaussians count as discs; A's are classified at their moved centres)."""
    if method == "A":
        s = SF.rest_geometry(Gd, mesh)["s"]
    else:
        s = geo["s"]
    c = np.where(s > 0, 0, 1)
    if method == "B":
        c = np.where(sel, 2, c)
    return np.concatenate([c, np.full(len(Gd.s0), 2)])


def tones_of(S):
    from PIL import Image
    z = S["z"]; kl = len(z["t"]) - 1
    xl, Fl, _, _ = GR.state_at(S, kl, final=True)
    GR.set_version(S["Gf"], S, "r2b")
    tones = {}
    for name in ("top", "wrist"):
        cam = GR.cam_for(S, name, kl)
        fr = z["images_top"][kl] if name == "top" else np.asarray(Image.fromarray(z["images_wrist"][kl]).resize((cam.W, cam.H), Image.BILINEAR))
        tones[name] = R.composite(fr, cam, S["Gf"], xl, Fl, GR.knife_X(S, kl), cam.W, cam.H)[3]
    return tones


def diag(S, Gd, binder, cls, tones, tag, save=True):
    """Shares of the skin region's colour by Gaussian class at DIAG_TICKS (wrist)."""
    from PIL import Image
    from skimage import color
    z, P = S["z"], S["P"]
    nc = GR.near_cut(S["x0w"], P["piece"][-1], S["h"])
    pool = {"out": [], "leak": [], "hole": [], "disc": [], "L": []}
    per = []
    onehot = np.eye(3)[cls]
    for k in DIAG_TICKS:
        x, F, _, kw = GR.state_at(S, k, False)
        binder.set_tick(kw)
        cam = GR.cam_for(S, "wrist", kw); kX = GR.knife_X(S, kw)
        m, c, col, o = Gd.at(x, F)
        rgb, aD, dD = R.splat(cam, m, c, onehot, o, cam.W, cam.H)
        f = rgb / np.maximum(aD[..., None], 1e-6)
        sk = np.arange(Gd.n_in, len(m))
        _, aK, _ = R.splat(cam, m[sk], c[sk], col[sk], o[sk], cam.W, cam.H)
        vis, _ = GDR.visible_cut(cam, Gd, x, F, nc, kX)
        kz = R.zbuffer(cam, kX, cam.W, cam.H); kf = (kz < dD - 0.001) & (aD > 0.01)
        reg = (aD > 0.5) & ~vis & ~kf
        big = np.asarray(Image.fromarray(z["images_wrist"][k]).resize((cam.W, cam.H), Image.BILINEAR))
        comp = R.composite(big, cam, Gd, x, F, kX, cam.W, cam.H, tones["wrist"], True)[0]
        L = color.rgb2lab(comp.astype(float) / 255.0)[..., 0]
        fo, fi, fd = f[..., 0][reg], f[..., 1][reg], f[..., 2][reg]
        disc_ok = aK[reg] >= 0.5
        pool["out"].append(fo); pool["leak"].append(fi * disc_ok); pool["hole"].append(fi * ~disc_ok); pool["disc"].append(fd); pool["L"].append(L[reg])
        per.append({"tick": k, "world_tick": kw, "n_px": int(reg.sum()), "W_out": round(float(fo.mean()), 4),
                    "W_leak": round(float((fi * disc_ok).mean()), 4), "W_hole": round(float((fi * ~disc_ok).mean()), 4)})
        if save:
            fm = np.where(reg[..., None], np.clip(f, 0, 1), 0.0)
            Image.fromarray(np.concatenate([comp, (fm * 255).astype(np.uint8)], 1)).save(OUT / f"diag_{tag}_t{k:03d}.png")
    fo = np.concatenate(pool["out"]); lk = np.concatenate(pool["leak"]); ho = np.concatenate(pool["hole"])
    fd = np.concatenate(pool["disc"]); L = np.concatenate(pool["L"])
    hi, lo = fo >= 0.5, fd >= 0.8
    dL = float(np.median(L[hi]) - np.median(L[lo])) if hi.sum() > 20 and lo.sum() > 20 else float("nan")
    res = {"per_tick": per, "W_out": round(float(fo.mean()), 4), "W_leak": round(float(lk.mean()), 4), "W_hole": round(float(ho.mean()), 4),
           "W_disc": round(float(fd.mean()), 4), "n_px": int(len(fo)), "n_px_out_ge_0.5": int(hi.sum()), "n_px_disc_ge_0.8": int(lo.sum()),
           "L_median_out_ge_0.5": round(float(np.median(L[hi])), 2) if hi.sum() else None,
           "L_median_disc_ge_0.8": round(float(np.median(L[lo])), 2) if lo.sum() else None, "dL": round(dL, 2)}
    return res


def gates(S, Gd, Gf, binder, tones, tag):
    """K1-K3 (dense r1 G2-G5 with causal binding) and S1-S2 (r2 R5/R6 skin), as gates_causal_r1.py's C3."""
    import cv2
    from PIL import Image
    from scipy import ndimage
    from skimage import color
    z, P, x0w, skin = S["z"], S["P"], S["x0w"], S["skin"]
    T = len(z["t"]); kl = T - 1
    chosen = json.loads((HERE / "r2" / "cut_visible_ticks_r2.json").read_text())["chosen"]
    flesh_lin = Gf.alb_in[~skin[Gf.parent]].mean(0)
    rows = []
    binder.cur = None
    for k, final in [(t, False) for t in chosen] + [(kl, True)]:
        x, F, pc_, kw = GR.state_at(S, k, final)
        nc = GR.near_cut(x0w, pc_, S["h"]) if final else GR.near_cut(x0w, P["piece"][-1], S["h"])
        kX = GR.knife_X(S, kw)
        Gx = Gf if final else Gd
        row = {"tick": k, "final_recorded": final}
        t0 = time.time()
        if not final:
            binder.set_tick(kw)
        m, c, col, o = Gx.at(x, F)
        for nm in ("top", "wrist"):
            cc = GR.cam_for(S, nm, kw)
            R.splat(cc, m, c, col, o, cc.W, cc.H)
        row["render_s"] = round(time.time() - t0, 3)
        for name in ("wrist", "top"):
            cam = GR.cam_for(S, name, kw)
            fr = z["images_top"][k] if name == "top" else np.asarray(Image.fromarray(z["images_wrist"][k]).resize((cam.W, cam.H), Image.BILINEAR))
            o_img, aP, aD, gain, kf, _ = R.composite(fr, cam, Gx, x, F, kX, cam.W, cam.H, tones[name], not final)
            o_ = o_img.astype(float) / 255.0
            vis, skin_vis = GDR.visible_cut(cam, Gx, x, F, nc, kX)
            ew, _ = GDR.edge_width(aD)
            flesh_ref = G.linear_to_srgb(np.asarray(tones[name][2]) * flesh_lin)
            skin_ref = G.linear_to_srgb(tones[name][0] * np.maximum(Gx.skin_col.mean(0) * 0.75, 1e-6) ** tones[name][1])
            cut_px = o_[vis]
            t3 = float((np.linalg.norm(cut_px - flesh_ref, axis=1) < np.linalg.norm(cut_px - skin_ref, axis=1)).mean()) if vis.sum() else float("nan")
            if vis.sum() > 10 and skin_vis.sum() > 10:
                lc = color.rgb2lab(np.median(cut_px, 0)[None, None])[0, 0]; ls = color.rgb2lab(np.median(o_[skin_vis], 0)[None, None])[0, 0]
                de = float(color.deltaE_ciede2000(lc, ls))
            else:
                de = float("nan")
            sL = color.rgb2lab(o_[skin_vis][None])[0][:, 0] if skin_vis.sum() > 10 else np.array([np.nan])
            r = {"edge_width_px": round(ew, 3), "T3": round(t3, 3), "dE00_cut_vs_skin": round(de, 2), "n_cut_px": int(vis.sum()),
                 "skin_L_median": round(float(np.median(sL)), 2), "skin_L_std": round(float(np.std(sL)), 2), "n_skin_px": int(skin_vis.sum())}
            if final:
                hsv = cv2.cvtColor(fr, cv2.COLOR_RGB2HSV)
                hue = hsv[..., 0].astype(float) * 2; sat = hsv[..., 1] / 255.0
                food_px = (hue >= 40) & (hue <= 160) & (sat >= 0.25)
                dm = aD > 0.5
                ys, xs = np.nonzero(dm)
                roi = np.zeros_like(dm)
                roi[max(ys.min() - 10, 0):ys.max() + 11, max(xs.min() - 10, 0):xs.max() + 11] = True
                A, Bm = dm & roi, food_px & roi
                r["T2_iou"] = round(float((A & Bm).sum() / max((A | Bm).sum(), 1)), 3)
                region = ndimage.binary_fill_holes(cv2.morphologyEx(dm.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0) & ~kf
                r["T4_hole_frac"] = round(float((region & (aD < 0.5)).sum() / max(region.sum(), 1)), 4)
            row[name] = r
            if name == "wrist" and k in DIAG_TICKS and not final:
                Image.fromarray(o_img).save(OUT / f"wrist_{tag}_t{k:03d}.png")
        rows.append(row)
        print(tag, k, row["wrist"]["skin_L_median"], row["wrist"]["skin_L_std"], row["wrist"]["T3"], row["render_s"], flush=True)
    rs_ = [r for r in rows if not r["final_recorded"]]; fin = [r for r in rows if r["final_recorded"]][0]
    s = {"S1_skin_L_median": float(np.nanmedian([r["wrist"]["skin_L_median"] for r in rs_])),
         "S2_skin_L_std_median": float(np.nanmedian([r["wrist"]["skin_L_std"] for r in rs_])),
         "G2_wrist_edge_median": float(np.nanmedian([r["wrist"]["edge_width_px"] for r in rs_])), "G2_wrist_edge_final": fin["wrist"]["edge_width_px"],
         "G3_T2_top_final": fin["top"]["T2_iou"], "G3_T2_wrist_final": fin["wrist"]["T2_iou"], "G3_T4_wrist_final": fin["wrist"]["T4_hole_frac"],
         "G4_R1_median_T3": float(np.nanmedian([r["wrist"]["T3"] for r in rs_])), "G4_R1_final_T3": fin["wrist"]["T3"],
         "G4_R2_median_dE00": float(np.nanmedian([r["wrist"]["dE00_cut_vs_skin"] for r in rs_])),
         "G5_render_s_median": float(np.median([r["render_s"] for r in rows])), "n_ticks": len(rs_)}
    return s, rows


def jumps(S, Gd, binder, tones, timing, sched, tag):
    """K4 (causal r1 C2): same state, old vs new labels at each begin_cut tick."""
    from PIL import Image
    z, P = S["z"], S["P"]
    out = []
    for b in timing["cut_began_tick"]:
        x = P["x"][b].astype(float); F = P["F_world"][b].astype(float)
        binder.set_labels(CB.labels_at(sched, b - 1)); m0 = Gd.at(x, F)[0]
        cam = GR.cam_for(S, "wrist", b)
        fr = np.asarray(Image.fromarray(z["images_wrist"][b + GR.LAG]).resize((cam.W, cam.H), Image.BILINEAR))
        kX = GR.knife_X(S, b)
        o0, _, a0, _, _, _ = R.composite(fr, cam, Gd, x, F, kX, cam.W, cam.H, tones["wrist"], True)
        binder.set_labels(CB.labels_at(sched, b)); m1 = Gd.at(x, F)[0]
        o1, _, a1, _, _, _ = R.composite(fr, cam, Gd, x, F, kX, cam.W, cam.H, tones["wrist"], True)
        dmm = np.linalg.norm(m1 - m0, axis=1) * 1000
        food = (a0 > 0.5) | (a1 > 0.5)
        bigc = (np.abs(o1.astype(int) - o0.astype(int)).max(-1) > 10) & food
        out.append({"world_tick": b, "jump_mm_p99": round(float(np.percentile(dmm, 99)), 4), "jump_mm_max": round(float(dmm.max()), 4),
                    "changed_px_frac": round(float(bigc.sum() / max(food.sum(), 1)), 5)})
    binder.cur = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["diag", "fix"], required=True)
    ap.add_argument("--method", choices=["A", "B"])
    ap.add_argument("--timing", type=Path, default=HERE / "causal" / "cut_timing_ep0.json")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    timing = json.loads(a.timing.read_text())
    S = GR.build()
    XS = np.load(GR.XS)
    mesh = S["rs"]["food_ep"]
    sched, _ = CB.field_schedule(S["P"]["piece"], timing["cut_began_tick"])
    Gd0, _ = build(S, XS)
    t0 = time.time()
    geo = SF.rest_geometry(Gd0, mesh)
    sg = SF.sigma_g(Gd0)
    geo_stats = {"n_small": int(len(geo["s"])), "n_exact": int(geo["exact"].sum()), "n_outside": int((geo["s"] > 0).sum()),
                 "n_within_sigma": int(((geo["s"] > -sg) & (geo["s"] <= 0)).sum()), "n_selected": int(SF.select(Gd0, geo).sum()),
                 "outside_mm_p50_p90_max": [round(float(v) * 1000, 3) for v in np.percentile(geo["s"][geo["s"] > 0], [50, 90, 100])] if (geo["s"] > 0).any() else None,
                 "sigma_g_mm": round(sg * 1000, 3), "geometry_s": round(time.time() - t0, 1)}
    print("geometry", json.dumps(geo_stats), flush=True)
    tones = tones_of(S)
    if a.stage == "diag":
        Gd, Gf, binder, _ = make_variant(S, XS, "none", geo, sched)
        d = diag(S, Gd, binder, classes(Gd, mesh, "none", None, geo), tones, "dense")
        h1 = {"W_out_ge_0.10": d["W_out"] >= 0.10, "W_out_ge_leak_plus_hole": d["W_out"] >= d["W_leak"] + d["W_hole"],
              "dL_ge_5": bool(d["dL"] >= 5)}
        res = {"gates": "GATES_proto_skin_r1_ko.md ff7df96e + addendum1 c178571b", "geometry": geo_stats, "diag_dense": d, "H1": h1,
               "H1_confirmed": all(h1.values())}
        (OUT / "diag_r1.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items()}, indent=1))
        return
    res = {"gates": "GATES_proto_skin_r1_ko.md ff7df96e + addendum1 c178571b", "method": a.method, "geometry": geo_stats}
    for tag, method in (("dense", "none"), (a.method, a.method)):
        Gd, Gf, binder, sel = make_variant(S, XS, method, geo, sched)
        d = diag(S, Gd, binder, classes(Gd, mesh, method, sel, geo), tones, tag)
        s, rows = gates(S, Gd, Gf, binder, tones, tag)
        j = jumps(S, Gd, binder, tones, timing, sched, tag) if method != "none" else None
        res[tag] = {"diag": d, "summary": s, "rows": rows, "K4": j, "n_selected": None if sel is None else int(sel.sum())}
    s, d0, d1, j = res[a.method]["summary"], res["dense"]["diag"], res[a.method]["diag"], res[a.method]["K4"]
    p = {"S1": R1_SKIN_L - 3 <= s["S1_skin_L_median"] <= R1_SKIN_L + 3, "S2": s["S2_skin_L_std_median"] <= R1_SKIN_STD * 1.2,
         "S3": d1["W_out"] <= 0.3 * d0["W_out"],
         "K1": s["G4_R1_median_T3"] >= 0.80 and s["G4_R1_final_T3"] >= 0.80 and s["G4_R2_median_dE00"] >= 15,
         "K2": s["G2_wrist_edge_median"] <= 2.049 and s["G2_wrist_edge_final"] <= 1.938 and s["G3_T2_top_final"] >= 0.685
               and s["G3_T2_wrist_final"] >= 0.887 and s["G3_T4_wrist_final"] <= 0.02,
         "K3": s["G5_render_s_median"] <= 2.0,
         "K4": all(r["jump_mm_p99"] <= 0.5 and r["jump_mm_max"] <= 2.0 and r["changed_px_frac"] <= 0.02 for r in j)}
    res["pass"] = {k: bool(v) for k, v in p.items()}; res["pass_all"] = all(p.values())
    (OUT / f"fix_{a.method}_r1.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"pass": res["pass"], "pass_all": res["pass_all"], "dense": res["dense"]["summary"], a.method: s,
                      "W_out": [d0["W_out"], d1["W_out"]], "K4": j}, indent=1))


if __name__ == "__main__":
    main()
