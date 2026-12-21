# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D skin r2 [post hoc]: the gates of GATES_proto_skin_r2_posthoc_ko.md for the skin-first sort order
(interior Gaussians sorted 2 sigma behind the skin discs; render_r1.interior_sort_bias).

Variants measured in one run, same ticks and tones:
  r1      prototype r1 (material albedo, one Gaussian per particle, final-piece binding) - the skin target (S1/S2, V1)
  dense   dense r1 + causal binding, method off - V2 (must equal causal r1's C3) and the S3 baseline
  skinr2  dense r1 + causal binding + skin-first order - S1-S3, G1-G5, C2
C1 compares the two full-episode renders of the method (causal vs final-piece binding); G6 reads the two stills.
"""
import json, os, sys, time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gates_r2 as GR  # noqa: E402
import gates_dense_r1 as GDR  # noqa: E402
import gs_food_r1 as G  # noqa: E402
import causal_bind_r1 as CB  # noqa: E402
import gates_skin_r1 as GS  # noqa: E402
import render_r1 as R  # noqa: E402

OUT = HERE / "skin"
R1_SKIN_L, R1_SKIN_STD = 20.69, 5.31          # r2/gates_r2c_measure.json 570cd551, summary_r1
CAUSAL_C3 = HERE / "causal" / "gates_causal_r1.json"


def masks(cam, Gx, x, F, nc, kX):
    """vis, R5 skin pixels, the away-from-cut skin region, D alpha, knife mask - all in the picture's own order."""
    import cv2
    vis, skin_vis = GDR.visible_cut(cam, Gx, x, F, nc, kX)
    m, c, col, o = Gx.at(x, F)
    sb = getattr(Gx, "sort_bias", None)
    par = getattr(Gx, "parent", np.arange(len(x))); n_in = getattr(Gx, "n_in", len(x))
    ncg = np.concatenate([nc[par], np.zeros(len(m) - n_in, bool)]).astype(float)
    rgbN, aD, dD = R.splat(cam, m, c, np.repeat(ncg[:, None], 3, 1), o, cam.W, cam.H, sort_bias=sb)
    ncf = rgbN[..., 0] / np.maximum(aD, 1e-6)
    kz = R.zbuffer(cam, kX, cam.W, cam.H); kf = (kz < dD - 0.001) & (aD > 0.01)
    reg = (aD > 0.5) & ~vis & ~kf
    cutish = cv2.dilate((vis | (ncf > 0.05)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return vis, skin_vis, reg & ~cutish, (m, c, col, o, sb, n_in)


def interior_share(S, Gx, binder, regions_of):
    """S3: mean share of the colour from interior Gaussians at DIAG_TICKS in both regions."""
    pools = {"R5": [], "away": []}
    nc = GR.near_cut(S["x0w"], S["P"]["piece"][-1], S["h"])
    for k in GS.DIAG_TICKS:
        x, F, _, kw = GR.state_at(S, k, False)
        if binder is not None:
            binder.set_tick(kw)
        cam = GR.cam_for(S, "wrist", kw); kX = GR.knife_X(S, kw)
        vis, skin_vis, away, (m, c, col, o, sb, n_in) = regions_of(cam, Gx, x, F, nc, kX)
        ind = np.zeros((len(m), 3)); ind[:n_in, 0] = 1.0
        rgb, a, _ = R.splat(cam, m, c, ind, o, cam.W, cam.H, sort_bias=sb)
        f = rgb[..., 0] / np.maximum(a, 1e-6)
        pools["R5"].append(f[skin_vis]); pools["away"].append(f[away])
    if binder is not None:
        binder.cur = None
    return {k: round(float(np.concatenate(v).mean()), 4) for k, v in pools.items()}


def measure(S, Gd, Gf, binder, tones, tag):
    """Per tick: G2-G5 numbers exactly as gates_causal_r1.py's C3, plus skin L* in both regions."""
    import cv2
    from PIL import Image
    from scipy import ndimage
    from skimage import color
    z, P, x0w, skin = S["z"], S["P"], S["x0w"], S["skin"]
    T = len(z["t"]); kl = T - 1
    chosen = json.loads((HERE / "r2" / "cut_visible_ticks_r2.json").read_text())["chosen"]
    flesh_lin = Gf.alb_in[~skin[Gf.parent]].mean(0) if hasattr(Gf, "parent") else None
    rows = []
    if binder is not None:
        binder.cur = None
    for k, final in [(t, False) for t in chosen] + [(kl, True)]:
        x, F, pc_, kw = GR.state_at(S, k, final)
        nc = GR.near_cut(x0w, pc_, S["h"]) if final else GR.near_cut(x0w, P["piece"][-1], S["h"])
        kX = GR.knife_X(S, kw)
        Gx = Gf if final else Gd
        row = {"tick": k, "final_recorded": final}
        t0 = time.time()
        if binder is not None and not final:
            binder.set_tick(kw)
        m, c, col, o = Gx.at(x, F)
        sb = getattr(Gx, "sort_bias", None)
        for nm in ("top", "wrist"):
            cc = GR.cam_for(S, nm, kw)
            R.splat(cc, m, c, col, o, cc.W, cc.H, sort_bias=sb)
        row["render_s"] = round(time.time() - t0, 3)
        for name in ("wrist", "top"):
            cam = GR.cam_for(S, name, kw)
            fr = z["images_top"][k] if name == "top" else np.asarray(Image.fromarray(z["images_wrist"][k]).resize((cam.W, cam.H), Image.BILINEAR))
            o_img, aP, aD, gain, kf, _ = R.composite(fr, cam, Gx, x, F, kX, cam.W, cam.H, tones[name], not final)
            o_ = o_img.astype(float) / 255.0
            vis, skin_vis, away, _ = masks(cam, Gx, x, F, nc, kX)
            ew, _ = GDR.edge_width(aD)
            if getattr(Gx, "photo_in", None) is not None:
                flesh_ref = G.linear_to_srgb(np.asarray(tones[name][2]) * flesh_lin)
            else:
                flesh_ref = G.linear_to_srgb(tones[name][0] * np.maximum(0.85 * S["alb"]["r1"][~skin].mean(0), 1e-6) ** tones[name][1])
            skin_ref = G.linear_to_srgb(tones[name][0] * np.maximum(Gx.skin_col.mean(0) * 0.75, 1e-6) ** tones[name][1])
            cut_px = o_[vis]
            t3 = float((np.linalg.norm(cut_px - flesh_ref, axis=1) < np.linalg.norm(cut_px - skin_ref, axis=1)).mean()) if vis.sum() else float("nan")
            if vis.sum() > 10 and skin_vis.sum() > 10:
                lc = color.rgb2lab(np.median(cut_px, 0)[None, None])[0, 0]; ls = color.rgb2lab(np.median(o_[skin_vis], 0)[None, None])[0, 0]
                de = float(color.deltaE_ciede2000(lc, ls))
            else:
                de = float("nan")
            sL = color.rgb2lab(o_[skin_vis][None])[0][:, 0] if skin_vis.sum() > 10 else np.array([np.nan])
            aL = color.rgb2lab(o_[away][None])[0][:, 0] if away.sum() > 10 else np.array([np.nan])
            r = {"edge_width_px": round(ew, 3), "T3": round(t3, 3), "dE00_cut_vs_skin": round(de, 2), "n_cut_px": int(vis.sum()),
                 "skin_L_median": round(float(np.median(sL)), 2), "skin_L_std": round(float(np.std(sL)), 2), "n_skin_px": int(skin_vis.sum()),
                 "away_L_median": round(float(np.median(aL)), 2), "away_L_std": round(float(np.std(aL)), 2), "n_away_px": int(away.sum())}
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
            if name == "wrist" and k in GS.DIAG_TICKS and not final:
                Image.fromarray(o_img).save(OUT / f"r2_wrist_{tag}_t{k:03d}.png")
        rows.append(row)
        print(tag, k, row["wrist"]["skin_L_median"], row["wrist"]["away_L_median"], row["wrist"]["T3"], row["render_s"], flush=True)
    rs_ = [r for r in rows if not r["final_recorded"]]; fin = [r for r in rows if r["final_recorded"]][0]
    med = lambda key: float(np.nanmedian([r["wrist"][key] for r in rs_]))
    s = {"R5_L_median": med("skin_L_median"), "R5_L_std_median": med("skin_L_std"),
         "away_L_median": med("away_L_median"), "away_L_std_median": med("away_L_std"),
         "G2_wrist_edge_median": med("edge_width_px"), "G2_wrist_edge_final": fin["wrist"]["edge_width_px"],
         "G3_T2_top_final": fin["top"]["T2_iou"], "G3_T2_wrist_final": fin["wrist"]["T2_iou"], "G3_T4_wrist_final": fin["wrist"]["T4_hole_frac"],
         "G4_R1_median_T3": med("T3"), "G4_R1_final_T3": fin["wrist"]["T3"], "G4_R2_median_dE00": med("dE00_cut_vs_skin"),
         "G5_render_s_median": float(np.median([r["render_s"] for r in rows])), "n_ticks": len(rs_)}
    return s, rows


def main():
    timing = json.loads((HERE / "causal" / "cut_timing_ep0.json").read_text())
    OUT.mkdir(exist_ok=True)
    S = GR.build(); XS = np.load(GR.XS)
    sched, _ = CB.field_schedule(S["P"]["piece"], timing["cut_began_tick"])
    tones = GS.tones_of(S)
    res = {"gates": "GATES_proto_skin_r2_posthoc_ko.md e9263315"}
    # r1
    GR.set_version(S["Gs"], S, "r1"); GR.set_version(S["Gf"], S, "r1")
    s, rows = measure(S, S["Gs"], S["Gf"], None, tones, "r1")
    res["r1"] = {"summary": s, "rows": rows}
    # dense (method off) and the method, both causal
    for tag in ("dense", "skinr2"):
        Gd, Gf, binder, _ = GS.make_variant(S, XS, "none", None, sched)
        if tag == "skinr2":
            Gd.sort_bias = R.interior_sort_bias(Gd); Gf.sort_bias = R.interior_sort_bias(Gf)
        sh = interior_share(S, Gd, binder, masks)
        s, rows = measure(S, Gd, Gf, binder, tones, tag)
        j = GS.jumps(S, Gd, binder, tones, timing, sched, tag) if tag == "skinr2" else None
        res[tag] = {"summary": s, "interior_share": sh, "rows": rows, "C2": j, "n_in": int(Gd.n_in), "n_skin": int(len(Gd.s0))}
    r1, d, m = res["r1"]["summary"], res["dense"]["summary"], res["skinr2"]["summary"]
    # C1 and G6 read renders made by a separate job: wait for its DONE lines (at most 40 min)
    logs = [OUT / "render_causal.log", OUT / "render_final.log", OUT / "g6_firm_tofu.log", OUT / "g6_carrot.log"]
    t_wait = time.time()
    while not all(p_.exists() and "DONE rc" in p_.read_text() for p_ in logs):
        if time.time() - t_wait > 2400:
            raise TimeoutError("renders for C1/G6 did not finish")
        time.sleep(10)
    # C1: the method's two full-episode renders agree after the last begin_cut
    b_last = max(timing["cut_began_tick"]); same, diff = 0, []
    A_, B_ = OUT / "ep0_skinr2_causal_render", OUT / "ep0_skinr2_final_render"
    for k in range(1, len(S["z"]["t"])):
        if k - 1 < b_last:
            continue
        for f in (f"top_t{k:03d}_D.png", f"wrist_t{k:03d}_D.png", f"top_t{k:03d}_D_alpha.png", f"wrist_t{k:03d}_D_alpha.png"):
            (same := same + 1) if (A_ / f).read_bytes() == (B_ / f).read_bytes() else diff.append(f)
    res["C1"] = {"compared": same + len(diff), "identical": same, "different": diff[:20]}
    # G6
    g6 = {}
    for mat in ("firm_tofu", "carrot"):
        log = (OUT / f"g6_{mat}.log").read_text()
        meta = json.loads((OUT / f"still_final_T7_{mat}" / "render_meta.json").read_text()) if (OUT / f"still_final_T7_{mat}" / "render_meta.json").exists() else {}
        g6[mat] = {"rc0": "DONE rc 0" in log, "n_in": (meta.get("dense") or {}).get("n_in"), "sort_bias_m": meta.get("skin_sort_bias_m")}
    res["G6"] = g6
    c3 = json.loads(CAUSAL_C3.read_text())["C3"]
    v2_keys = ("G2_wrist_edge_median", "G2_wrist_edge_final", "G4_R1_median_T3", "G4_R1_final_T3", "G4_R2_median_dE00",
               "G3_T2_top_final", "G3_T2_wrist_final", "G3_T4_wrist_final")
    res["V2"] = {k: [d[k], c3[k]] for k in v2_keys}
    sh_d, sh_m = res["dense"]["interior_share"], res["skinr2"]["interior_share"]
    p = {"S1_R5": R1_SKIN_L - 3 <= m["R5_L_median"] <= R1_SKIN_L + 3,
         "S1_away": r1["away_L_median"] - 3 <= m["away_L_median"] <= r1["away_L_median"] + 3,
         "S2_R5": m["R5_L_std_median"] <= R1_SKIN_STD * 1.2,
         "S2_away": m["away_L_std_median"] <= r1["away_L_std_median"] * 1.2,
         "S3_R5": sh_m["R5"] <= 0.10, "S3_away": sh_m["away"] <= 0.10,
         "G1": res["skinr2"]["n_in"] == 66168 and res["skinr2"]["n_skin"] == 12103,
         "G2": m["G2_wrist_edge_median"] <= 2.049 and m["G2_wrist_edge_final"] <= 1.938,
         "G3": m["G3_T2_top_final"] >= 0.685 and m["G3_T2_wrist_final"] >= 0.887 and m["G3_T4_wrist_final"] <= 0.02,
         "G4": m["G4_R1_median_T3"] >= 0.80 and m["G4_R1_final_T3"] >= 0.80 and m["G4_R2_median_dE00"] >= 15,
         "G5": m["G5_render_s_median"] <= 2.0,
         "G6": all(v["rc0"] and v["n_in"] == 66168 and v["sort_bias_m"] for v in g6.values()),
         "C1": len(diff) == 0 and same > 0,
         "C2": all(r["jump_mm_p99"] <= 0.5 and r["jump_mm_max"] <= 2.0 and r["changed_px_frac"] <= 0.02 for r in res["skinr2"]["C2"]),
         "V1": abs(r1["R5_L_median"] - R1_SKIN_L) <= 0.05 and abs(r1["R5_L_std_median"] - R1_SKIN_STD) <= 0.05,
         "V2": all(abs(a - b) <= 0.0005 + 1e-9 for a, b in res["V2"].values())}
    p["C3"] = p["G2"] and p["G3"] and p["G4"] and p["G5"]
    res["pass"] = {k: bool(v) for k, v in p.items()}; res["pass_all"] = all(p.values())
    (OUT / "gates_skin_r2.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"pass": res["pass"], "pass_all": res["pass_all"], "r1": r1, "dense": d, "skinr2": m,
                      "share_dense": sh_d, "share_skinr2": sh_m, "C1": res["C1"], "C2": res["skinr2"]["C2"], "G6": g6, "V2": res["V2"]}, indent=1))


if __name__ == "__main__":
    main()
