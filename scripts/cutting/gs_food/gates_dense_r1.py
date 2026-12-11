# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D dense r1: measure G1-G5 of GATES_proto_dense_r1_ko.md for r2b and dense in one run.

Same 51 wrist ticks (r2/cut_visible_ticks_r2.json) and the recorded last tick as gates_r2.py; same fixed tone per
camera (fitted at the last tick, r2b colours) for both versions, so only the Gaussians differ.
  G2 edge width: (# px with 0.1 < alpha < 0.9) / (length of the alpha-0.5 contours), on the food-only alpha.
  G3 at the last tick: T2 and T4 as gates_r1.py measures them.
  G4: T3 and cut-vs-skin CIEDE2000 as gates_r2.py measures them.
  G5: Gaussians at the tick + top and wrist splats, wall seconds.
usage: gates_dense_r1.py --out dense/gates_dense_r1.json
"""
import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gates_r2 as GR  # noqa: E402
import gs_food_r1 as G  # noqa: E402
import gs_food_dense_r1 as GD  # noqa: E402
import render_r1 as R  # noqa: E402


def edge_width(a):
    import cv2
    band = int(((a > 0.1) & (a < 0.9)).sum())
    cs, _ = cv2.findContours((a > 0.5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    L = float(sum(cv2.arcLength(c, True) for c in cs))
    return band / L if L > 0 else float("nan"), L


def visible_cut(cam, Gx, x, F, nc, kX):
    m, c, col, o = Gx.at(x, F)
    n_in = getattr(Gx, "n_in", len(x)); par = getattr(Gx, "parent", np.arange(len(x)))
    sb = getattr(Gx, "sort_bias", None)   # skin r2: the picture's own order
    _, aD, dD = R.splat(cam, m, c, col, o, cam.W, cam.H, sort_bias=sb)
    sel = np.flatnonzero(nc[par])
    _, aS, dS = R.splat(cam, m[sel], c[sel], col[sel], o[sel], cam.W, cam.H, sort_bias=None if sb is None else sb[sel])
    kz = R.zbuffer(cam, kX, cam.W, cam.H)
    kf = (kz < dD - 0.001) & (aD > 0.01)
    vis = (aS > 0.5) & (dS <= dD + 0.001) & ~kf
    sk = np.arange(n_in, len(m))
    _, aK, dK = R.splat(cam, m[sk], c[sk], col[sk], o[sk], cam.W, cam.H, sort_bias=None if sb is None else sb[sk])
    skin_vis = (aK > 0.5) & (dK <= dD + 0.001) & ~kf & ~vis
    return vis, skin_vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import cv2
    from PIL import Image
    from scipy import ndimage
    from skimage import color
    S = GR.build()
    z = S["z"]; T = len(z["t"]); x0w = S["x0w"]; skin = S["skin"]
    XS = np.load(GR.XS)

    def make(base, piece, ver):
        if ver == "r2b":
            Gx = base
            GR.set_version(Gx, S, "r2b")
        else:
            GR.set_version(base, S, "r2b")
            Gx = GD.DenseFoodGaussians(base, piece)
            Gx.alb_in, _ = GD.cross_section_albedo_at(Gx.X0, x0w, skin, XS, Gx.parent)
            Gx.photo_in = Gx.alb_in.copy(); Gx.photo_board = S["board"]; Gx.photo_skin_mask = None
        return Gx

    vers = ("r2b", "dense")
    Gk = {v: make(S["Gs"], S["P"]["piece"][-1], v) for v in vers}        # replay ticks
    Gfin = {v: make(S["Gf"], z["final_piece"], v) for v in vers}         # recorded last tick
    # fixed tone per camera, fitted at the last tick with r2b colours (as gates_r2.py)
    kl = T - 1
    xl, Fl, _, _ = GR.state_at(S, kl, final=True)
    tones = {}
    for name in ("top", "wrist"):
        cam = GR.cam_for(S, name, kl)
        fr = z["images_top"][kl] if name == "top" else np.asarray(Image.fromarray(z["images_wrist"][kl]).resize((cam.W, cam.H), Image.BILINEAR))
        GR.set_version(S["Gf"], S, "r2b")
        tones[name] = R.composite(fr, cam, S["Gf"], xl, Fl, GR.knife_X(S, kl), cam.W, cam.H)[3]
    flesh_lin = {"r2b": S["alb"]["r2b"][~skin].mean(0),
                 "dense": Gfin["dense"].alb_in[~skin[Gfin["dense"].parent]].mean(0)}
    chosen = json.loads((HERE / "r2" / "cut_visible_ticks_r2.json").read_text())["chosen"]
    out = {"gates": "GATES_proto_dense_r1_ko.md", "chosen": chosen, "rows": [],
           "G1": {"n_particles": int(len(x0w)), "n_in_dense": int(Gfin["dense"].n_in), "n_in_r2b": int(len(x0w)),
                  "n_skin_discs_r2b": int(len(S["Gf"].s0)), "n_skin_discs_dense": int(len(Gfin["dense"].s0))}}
    for k, final in [(t, False) for t in chosen] + [(kl, True)]:
        x, F, pc, kw = GR.state_at(S, k, final)
        nc = GR.near_cut(x0w, pc, S["h"]) if final else GR.near_cut(x0w, S["P"]["piece"][-1], S["h"])
        kX = GR.knife_X(S, kw)
        row = {"tick": k, "final_recorded": final}
        for ver in vers:
            Gx = (Gfin if final else Gk)[ver]
            # G5: render time of one tick
            t0 = time.time()
            m, c, col, o = Gx.at(x, F)
            for nm in ("top", "wrist"):
                cc = GR.cam_for(S, nm, kw)
                R.splat(cc, m, c, col, o, cc.W, cc.H)
            row[f"{ver}_render_s"] = round(time.time() - t0, 3)
            for name in ("wrist", "top"):
                cam = GR.cam_for(S, name, kw)
                fr = z["images_top"][k] if name == "top" else np.asarray(Image.fromarray(z["images_wrist"][k]).resize((cam.W, cam.H), Image.BILINEAR))
                o_img, aP, aD, gain, kf, _ = R.composite(fr, cam, Gx, x, F, kX, cam.W, cam.H, tones[name], not final)
                o_ = o_img.astype(float) / 255.0
                vis, skin_vis = visible_cut(cam, Gx, x, F, nc, kX)
                ew, L = edge_width(aD)
                flesh_ref = G.linear_to_srgb(np.asarray(tones[name][2]) * flesh_lin[ver])
                skin_ref = G.linear_to_srgb(tones[name][0] * np.maximum(Gx.skin_col.mean(0) * 0.75, 1e-6) ** tones[name][1])
                cut_px = o_[vis]
                t3 = float((np.linalg.norm(cut_px - flesh_ref, axis=1) < np.linalg.norm(cut_px - skin_ref, axis=1)).mean()) if vis.sum() else float("nan")
                if vis.sum() > 10 and skin_vis.sum() > 10:
                    lc = color.rgb2lab(np.median(cut_px, 0)[None, None])[0, 0]; ls = color.rgb2lab(np.median(o_[skin_vis], 0)[None, None])[0, 0]
                    de = float(color.deltaE_ciede2000(lc, ls))
                else:
                    de = float("nan")
                cutL = color.rgb2lab(cut_px[None])[0][:, 0] if vis.sum() > 10 else np.array([np.nan])
                r = {"edge_width_px": round(ew, 3), "contour_px": round(L, 1), "T3": round(t3, 3), "dE00_cut_vs_skin": round(de, 2),
                     "n_cut_px": int(vis.sum()), "cut_L_std": round(float(np.std(cutL)), 2)}
                if final:   # G3: T2 and T4 as gates_r1.py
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
                row[f"{name}_{ver}"] = r
        out["rows"].append(row)
        print(k, {kk: (v["edge_width_px"], v["T3"], v["dE00_cut_vs_skin"]) for kk, v in row.items() if isinstance(v, dict)},
              {kk: v for kk, v in row.items() if kk.endswith("render_s")}, flush=True)
    for ver in vers:
        rs_ = [r for r in out["rows"] if not r["final_recorded"]]; fin = [r for r in out["rows"] if r["final_recorded"]][0]
        out[f"summary_{ver}"] = {
            "G2_wrist_edge_median": float(np.nanmedian([r[f"wrist_{ver}"]["edge_width_px"] for r in rs_])),
            "G2_wrist_edge_final": fin[f"wrist_{ver}"]["edge_width_px"],
            "top_edge_median": float(np.nanmedian([r[f"top_{ver}"]["edge_width_px"] for r in rs_])),
            "G3_T2_top_final": fin[f"top_{ver}"]["T2_iou"], "G3_T2_wrist_final": fin[f"wrist_{ver}"]["T2_iou"],
            "G3_T4_wrist_final": fin[f"wrist_{ver}"]["T4_hole_frac"],
            "G4_R1_median_T3": float(np.nanmedian([r[f"wrist_{ver}"]["T3"] for r in rs_])), "G4_R1_final_T3": fin[f"wrist_{ver}"]["T3"],
            "G4_R2_median_dE00": float(np.nanmedian([r[f"wrist_{ver}"]["dE00_cut_vs_skin"] for r in rs_])),
            "G5_render_s_median": float(np.median([r[f"{ver}_render_s"] for r in out["rows"]])),
            "cut_L_std_median": float(np.nanmedian([r[f"wrist_{ver}"]["cut_L_std"] for r in rs_])), "n_ticks": len(rs_)}
    out["tones"] = {n_: [np.round(np.asarray(t_), 4).tolist() for t_ in v] for n_, v in tones.items()}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k.startswith("summary") or k == "G1"}, indent=1))


if __name__ == "__main__":
    main()
