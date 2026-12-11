# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D multi-vegetable r1, step 3 (CPU): numbers and verdict (GATES_multiveg_skin_r1_ko.md c8a7765b, addendum 1
d648101f) from the Colab renders.

Holdout views, skin pixels. E: mean over views of the per-view CIEDE2000 median (linear -> sRGB -> Lab, as
gates_skin_fit_r3.view_metrics). PSNR: same pixels. PWR_mv_r1: mean over views of std(L*_render) / std(L*_truth).
H1 S3_mv: mean interior share on skin pixels (render with interior colour 1, disc colour 0). H2: IoU of alpha > 0.5
with the truth's hit mask. H3: edge width = gates_dense_r1.edge_width (copied below unchanged).
P1: M vs M0 on fit_package_r3.npz's gt_new must give +2.63 dB / 1.55 (gates_skin_fit_r3d.json) within +-0.10.
usage: python -I gates_mv_r1.py <out dir>   -> gates_mv_r1.json
"""
import json, math, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gs_food_r1 as G  # noqa: E402

MAIN = ["carrot", "tofu", "zucchini"]
SUP = ["cucumber_sup", "onion_sup"]
P1_REF = {"psnr_gain_mean": 2.6319465633484516, "dE_drop_mean": 1.5516519069335861}   # gates_skin_fit_r3d.json 7730399e
IOU_TOL, EDGE_TOL, S3_MAX, TOL_P1 = 0.01, 1.10, 0.10, 0.10


def edge_width(a):   # gates_dense_r1.py edge_width, unchanged
    import cv2
    band = int(((a > 0.1) & (a < 0.9)).sum())
    cs, _ = cv2.findContours((a > 0.5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    L = float(sum(cv2.arcLength(c, True) for c in cs))
    return band / L if L > 0 else float("nan"), L


def srgb(a):
    return np.clip(G.linear_to_srgb(np.clip(a, 0, 1)), 0, 1)


def state_numbers(gt, skin, hit, hold, img, alpha, share, views):
    from skimage import color
    out = {"psnr": [], "dE00_median": [], "pwr": [], "s3": [], "iou": [], "edge_px": []}
    for j, i in enumerate(views):
        m = skin[i]
        a, g = srgb(img[i].astype(float))[m], srgb(gt[i].astype(float))[m]
        out["psnr"].append(float(10 * np.log10(1.0 / max(((a - g) ** 2).mean(), 1e-12))))
        la, lg = color.rgb2lab(a[None])[0], color.rgb2lab(g[None])[0]
        out["dE00_median"].append(float(np.median(color.deltaE_ciede2000(la, lg))))
        out["pwr"].append(float(la[:, 0].std() / max(lg[:, 0].std(), 1e-9)))
        if share is not None and i in hold:
            out["s3"].append(float(share[hold.index(i)].astype(float)[m].mean()))
        al = alpha[i].astype(float)
        inter = ((al > 0.5) & hit[i]).sum(); uni = ((al > 0.5) | hit[i]).sum()
        out["iou"].append(float(inter / max(uni, 1)))
        out["edge_px"].append(float(edge_width(al)[0]))
    return {**out, **{f"{k}_mean": float(np.mean(v)) for k, v in out.items() if len(v)}}


def veg(out, tag):
    pk = np.load(HERE / f"pkg_{tag}.npz"); R = np.load(Path(out) / f"renders_{tag}.npz")
    gt, skin, hit, hold = pk["gt"], pk["skin"], pk["hit"], [int(i) for i in pk["holdout"]]
    train = [i for i in range(len(gt)) if i not in hold]
    res = {}
    for s in ("B", "M0", "M"):
        res[s] = state_numbers(gt, skin, hit, hold, R[f"{s}_img"], R[f"{s}_alpha"], R[f"{s}_share"], hold)
        res[s]["train_dE00_mean"] = state_numbers(gt, skin, hit, hold, R[f"{s}_img"], R[f"{s}_alpha"], None, train)["dE00_median_mean"]
    B, M = res["B"], res["M"]
    res["E_B"], res["E_M"], res["E_drop"] = B["dE00_median_mean"], M["dE00_median_mean"], B["dE00_median_mean"] - M["dE00_median_mean"]
    res["psnr_gain"] = M["psnr_mean"] - B["psnr_mean"]
    res["H"] = {"H1_S3": M["s3_mean"] <= S3_MAX, "H2_IoU": M["iou_mean"] >= B["iou_mean"] - IOU_TOL,
                "H3_edge": M["edge_px_mean"] <= EDGE_TOL * B["edge_px_mean"]}
    res["H"] = {k: bool(v) for k, v in res["H"].items()}
    res["E_lower"] = bool(res["E_M"] < res["E_B"])
    res["E_drop_ge_1"] = bool(res["E_drop"] >= 1.0)
    return res


def p1(out):
    from skimage import color
    pk = np.load(HERE.parent / "fit" / "run_pkg_r3" / "fit_package_r3.npz")
    R = np.load(Path(out) / "renders_p1.npz")
    gt, skin, hold = pk["gt_new"], pk["skin_new"], [int(i) for i in pk["holdout"]]
    r = {}
    for s in ("M0", "M"):
        ps, de = [], []
        for i in hold:
            m = skin[i]; a, g = srgb(R[f"{s}_img"][i].astype(float))[m], srgb(gt[i])[m]
            ps.append(float(10 * np.log10(1.0 / max(((a - g) ** 2).mean(), 1e-12))))
            de.append(float(np.median(color.deltaE_ciede2000(color.rgb2lab(a[None]), color.rgb2lab(g[None]))[0])))
        r[s] = {"psnr": ps, "dE": de}
    gain = float(np.mean(np.subtract(r["M"]["psnr"], r["M0"]["psnr"]))); drop = float(np.mean(np.subtract(r["M0"]["dE"], r["M"]["dE"])))
    return {"psnr_gain_mean": gain, "dE_drop_mean": drop, "ref": P1_REF,
            "pass": bool(abs(gain - P1_REF["psnr_gain_mean"]) <= TOL_P1 and abs(drop - P1_REF["dE_drop_mean"]) <= TOL_P1), "views": r}


def main():
    out = sys.argv[1]
    res = {"criteria": "GATES_multiveg_skin_r1_ko.md c8a7765b + addendum1 d648101f", "P1": p1(out)}
    for tag in MAIN + SUP + ["ctrl"]:
        if (Path(out) / f"renders_{tag}.npz").exists():
            res[tag] = veg(out, tag)
    n = len(MAIN); need = math.ceil(0.8 * n)
    have = [t for t in MAIN if t in res]
    n_lower = sum(res[t]["E_lower"] for t in have)
    all_h = all(all(res[t]["H"].values()) for t in have)
    res["verdict"] = {"P1_pass": res["P1"]["pass"], "n_main": n, "main_present": have, "need_E_lower": need, "n_E_lower": n_lower,
                      "n_E_drop_ge_1": sum(res[t]["E_drop_ge_1"] for t in have), "all_H_hold": all_h,
                      "improvement_confirmed": bool(res["P1"]["pass"] and len(have) == n and n_lower >= need and all_h)}
    json.dump(res, open(HERE / "gates_mv_r1.json", "w"), indent=1)
    short = {t: {"E_B": round(res[t]["E_B"], 3), "E_M": round(res[t]["E_M"], 3), "E_drop": round(res[t]["E_drop"], 3),
                 "psnr_gain": round(res[t]["psnr_gain"], 3), "PWR_B": round(res[t]["B"]["pwr_mean"], 3), "PWR_M": round(res[t]["M"]["pwr_mean"], 3),
                 "S3_M": round(res[t]["M"]["s3_mean"], 4), "IoU_B_M": [round(res[t]["B"]["iou_mean"], 4), round(res[t]["M"]["iou_mean"], 4)],
                 "edge_B_M": [round(res[t]["B"]["edge_px_mean"], 3), round(res[t]["M"]["edge_px_mean"], 3)], "H": res[t]["H"]}
             for t in MAIN + SUP + ["ctrl"] if t in res}
    print(json.dumps({"P1": {k: res["P1"][k] for k in ("psnr_gain_mean", "dE_drop_mean", "pass")}, "veg": short, "verdict": res["verdict"]}, indent=1))


if __name__ == "__main__":
    main()
