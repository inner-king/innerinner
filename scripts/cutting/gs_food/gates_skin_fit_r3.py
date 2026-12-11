# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D skin fit r3: the gates of GATES_proto_skin_fit_r3_ko.md (361e030d), per setting (r3a-r3d), as fit r1's.

Per setting the skin floor rule (k) is applied to both bindings before the fitted discs are loaded. The dense
baseline (V2) is fit r2's batch measurement (same code path, fit/r2/dense_batch.json); V0 is the r3 renderer with
--skin-floor off (fit/r3/v0_dense_t129). Held-out views are judged against the setting's own ground truth.

Same regions and measurements as skin r2/r3 (gates_skin_r2.masks, interior_share, measure); r1 targets from
skin/gates_skin_r2.json. Variants in one run: dense (fit off, V2) and fit (fitted discs), both with causal binding.
C1 compares the fit's two full-episode renders (causal vs final-piece binding); G6 reads two dense stills (fit off:
the fit belongs to this food). Held-out views (addendum 1): V1 PSNR and V2' CIEDE2000 on the skin pixels of the
4 views left out of training, from the fit's own before/after gsplat renders.
usage: python gates_skin_fit_r3.py <run_pkg_r3/out dir> <tag> [<tag> ...]
"""
import json, os, sys, time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gates_r2 as GR  # noqa: E402
import causal_bind_r1 as CB  # noqa: E402
import gates_skin_r1 as GS  # noqa: E402
import gates_skin_r2 as GS2  # noqa: E402
import gs_food_r1 as G  # noqa: E402
import skin_fit_r1 as SFT  # noqa: E402
import skin_floor_r1 as FL  # noqa: E402

SETTING = {"r3a": (2.0, "old", 0.0), "r3b": (2.0, "new", 0.0), "r3c": (1.0, "new", 0.0), "r3d": (2.0, "new", 8.0)}

OUT = HERE / "skin"
FIT = HERE / "fit"


def view_metrics(pk, R, which):
    from skimage import color
    gt, skin, hold = pk[f"gt_{which}"], pk[f"skin_{which}"], [int(i) for i in pk["holdout"]]
    srgb = lambda a: np.clip(G.linear_to_srgb(np.clip(a, 0, 1)), 0, 1)
    res = {}
    for name in ("before", "after"):
        ps, de = [], []
        for i in range(len(gt)):
            m = skin[i]
            a, g = srgb(R[name][i])[m], srgb(gt[i])[m]
            ps.append(float(10 * np.log10(1.0 / max(((a - g) ** 2).mean(), 1e-12))))
            de.append(float(np.median(color.deltaE_ciede2000(color.rgb2lab(a[None]), color.rgb2lab(g[None]))[0])))
        res[name] = {"psnr": ps, "dE00_median": de}
    dp = [res["after"]["psnr"][i] - res["before"]["psnr"][i] for i in hold]
    dd = [res["before"]["dE00_median"][i] - res["after"]["dE00_median"][i] for i in hold]
    train = [i for i in range(len(gt)) if i not in hold]
    res.update(holdout=hold, holdout_psnr_gain=dp, holdout_dE_drop=dd,
               holdout_psnr_gain_mean=float(np.mean(dp)), holdout_dE_drop_mean=float(np.mean(dd)),
               train_psnr_gain_mean=float(np.mean([res["after"]["psnr"][i] - res["before"]["psnr"][i] for i in train])),
               train_dE_drop_mean=float(np.mean([res["before"]["dE00_median"][i] - res["after"]["dE00_median"][i] for i in train])))
    return res


def same_bytes(A, B, names):
    return {f: (A / f).read_bytes() == (B / f).read_bytes() for f in names}


def main():
    outdir, tags = Path(sys.argv[1]), sys.argv[2:]
    timing = json.loads((HERE / "causal" / "cut_timing_ep0.json").read_text())
    S = GR.build(); XS = np.load(GR.XS)
    sched, _ = CB.field_schedule(S["P"]["piece"], timing["cut_began_tick"])
    tones = GS.tones_of(S)
    r1 = json.loads((OUT / "gates_skin_r2.json").read_text())["r1"]["summary"]
    pk = np.load(FIT / "fit_package_r3.npz")
    base = {"gates": "GATES_proto_skin_fit_r3_ko.md 361e030d", "r1_from": "skin/gates_skin_r2.json 32a4b480", "r1": r1}
    dense_path = FIT / "r2" / "dense_batch.json"
    if dense_path.exists():
        dres = json.loads(dense_path.read_text())
        names = ["top_t129_D.png", "wrist_t129_D.png", "top_t129_D_alpha.png", "wrist_t129_D_alpha.png"]
        dres["V0"] = same_bytes(FIT / "r3" / "v0_dense_t129", HERE / "dense" / "ep0_dense_render", names)
    else:
        Gd, Gf = GS.build(S, XS)
        binder = CB.CausalBinder(Gd, sched)
        s_, rows = GS2.measure(S, Gd, Gf, binder, tones, "fit2dense")
        dres = {"summary": s_, "interior_share": GS2.interior_share(S, Gd, binder, GS2.masks), "rows": rows}
        names = ["top_t129_D.png", "wrist_t129_D.png", "top_t129_D_alpha.png", "wrist_t129_D_alpha.png"]
        dres["V0"] = same_bytes(FIT / "r2" / "v0_dense_t129", HERE / "dense" / "ep0_dense_render", names)
        c3 = json.loads((HERE / "causal" / "gates_causal_r1.json").read_text())["C3"]
        v2_keys = ("G2_wrist_edge_median", "G2_wrist_edge_final", "G4_R1_median_T3", "G4_R1_final_T3", "G4_R2_median_dE00",
                   "G3_T2_top_final", "G3_T2_wrist_final", "G3_T4_wrist_final")
        dres["V2"] = {k: [s_[k], c3[k]] for k in v2_keys}
        dense_path.write_text(json.dumps(dres, indent=1))
    v0_ok = all(dres["V0"].values()); v2_ok = all(abs(a - b) <= 0.0005 + 1e-9 for a, b in dres["V2"].values())
    for tag in tags:
        fit_npz = outdir / f"fit_result_{tag}.npz"
        res = dict(base, tag=tag, fit_npz=str(fit_npz), dense=dres["summary"], dense_share=dres["interior_share"], V0=dres["V0"], V2=dres["V2"])
        kfl, gname, lam = SETTING[tag]
        Rn = np.load(outdir / f"renders_{tag}.npz")
        res["heldout"] = view_metrics(pk, Rn, gname)
        res["heldout_other_gt"] = view_metrics(pk, Rn, "old" if gname == "new" else "new")
        res["setting"] = {"floor_k": kfl, "gt": gname, "lambda": lam}
        Gd, Gf = GS.build(S, XS)
        res["floor_Gd"] = FL.floor_rule(Gd, S["rs"]["food_ep"], S["P"]["piece"][-1], (S["x0w"], S["skin"], XS), k=kfl)
        res["floor_Gf"] = FL.floor_rule(Gf, S["rs"]["food_ep"], S["z"]["final_piece"], (S["x0w"], S["skin"], XS), k=kfl)
        res["load_Gd"] = SFT.apply_fit(Gd, fit_npz, S["P"]["piece"][-1])
        res["load_Gf"] = SFT.apply_fit(Gf, fit_npz, S["z"]["final_piece"])
        binder = CB.CausalBinder(Gd, sched)
        sh = GS2.interior_share(S, Gd, binder, GS2.masks)
        m, rows = GS2.measure(S, Gd, Gf, binder, tones, "fit" + tag)
        j = GS.jumps(S, Gd, binder, tones, timing, sched, tag)
        res["fit"] = {"summary": m, "interior_share": sh, "rows": rows, "C2": j, "n_in": int(Gd.n_in), "n_skin": int(len(Gd.s0))}
        R = FIT / "r3"
        logs = [R / f"{tag}_render_causal.log", R / f"{tag}_render_final.log", R / f"{tag}_g6_firm_tofu.log", R / f"{tag}_g6_carrot.log"]
        t_wait = time.time()
        while not all(p_.exists() and "DONE rc" in p_.read_text() for p_ in logs):
            if time.time() - t_wait > 3600:
                raise TimeoutError("renders for C1/G6 did not finish")
            time.sleep(10)
        b_last = max(timing["cut_began_tick"]); same, diff = 0, []
        A_, B_ = R / f"ep0_{tag}_causal_render", R / f"ep0_{tag}_final_render"
        for k in range(1, len(S["z"]["t"])):
            if k - 1 < b_last:
                continue
            for f in (f"top_t{k:03d}_D.png", f"wrist_t{k:03d}_D.png", f"top_t{k:03d}_D_alpha.png", f"wrist_t{k:03d}_D_alpha.png"):
                if (A_ / f).read_bytes() == (B_ / f).read_bytes():
                    same += 1
                else:
                    diff.append(f)
        res["C1"] = {"compared": same + len(diff), "identical": same, "different": diff[:20]}
        g6 = {}
        for mat in ("firm_tofu", "carrot"):
            log = (R / f"{tag}_g6_{mat}.log").read_text()
            mp = R / f"{tag}_still_final_T7_{mat}" / "render_meta.json"
            meta = json.loads(mp.read_text()) if mp.exists() else {}
            g6[mat] = {"rc0": "DONE rc 0" in log, "n_in": (meta.get("dense") or {}).get("n_in")}
        res["G6"] = g6
        sh_m = sh; hv = res["heldout"]
        p = {"S1_R5": r1["R5_L_median"] - 3 <= m["R5_L_median"] <= r1["R5_L_median"] + 3,
             "S1_away": r1["away_L_median"] - 3 <= m["away_L_median"] <= r1["away_L_median"] + 3,
             "S2_R5": m["R5_L_std_median"] <= r1["R5_L_std_median"] * 1.2,
             "S2_away": m["away_L_std_median"] <= r1["away_L_std_median"] * 1.2,
             "S3_R5": sh_m["R5"] <= 0.10, "S3_away": sh_m["away"] <= 0.10,
             "G1": res["fit"]["n_in"] == 66168 and res["fit"]["n_skin"] == 12103,
             "G2": m["G2_wrist_edge_median"] <= 2.049 and m["G2_wrist_edge_final"] <= 1.938,
             "G3": m["G3_T2_top_final"] >= 0.685 and m["G3_T2_wrist_final"] >= 0.887 and m["G3_T4_wrist_final"] <= 0.02,
             "G4": m["G4_R1_median_T3"] >= 0.80 and m["G4_R1_final_T3"] >= 0.80 and m["G4_R2_median_dE00"] >= 15,
             "G5": m["G5_render_s_median"] <= 2.0,
             "G6": all(v["rc0"] and v["n_in"] == 66168 for v in g6.values()),
             "C1": len(diff) == 0 and same > 0,
             "C2": all(r["jump_mm_p99"] <= 0.5 and r["jump_mm_max"] <= 2.0 and r["changed_px_frac"] <= 0.02 for r in j),
             "V0": v0_ok, "V2": v2_ok}
        p["C3"] = p["G2"] and p["G3"] and p["G4"] and p["G5"]
        held = {"V1_psnr": hv["holdout_psnr_gain_mean"] >= 1.0 and min(hv["holdout_psnr_gain"]) >= 0.0,
                "V2p_dE": hv["holdout_dE_drop_mean"] >= 1.0}
        res["pass"] = {k: bool(v) for k, v in p.items()}; res["heldout_pass"] = {k: bool(v) for k, v in held.items()}
        res["n_pass_19"] = int(sum(res["pass"].values()) + sum(res["heldout_pass"].values()))
        res["pass_all"] = all(p.values())
        res["verdict"] = ("통과" if all(held.values()) else "부분 통과") if res["pass_all"] else "실패"
        (R / f"gates_skin_fit_{tag}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({"tag": tag, "verdict": res["verdict"], "n_pass_19": res["n_pass_19"], "pass": res["pass"],
                          "heldout_pass": res["heldout_pass"], "fit": m, "share": sh_m,
                          "heldout": {k: hv[k] for k in ("holdout_psnr_gain_mean", "holdout_dE_drop_mean")}}), flush=True)
    print("GATES R3 DONE", flush=True)


if __name__ == "__main__":
    main()
