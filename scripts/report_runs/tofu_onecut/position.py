# SPDX-License-Identifier: Apache-2.0
"""Cut-position failures of the (나) image ACT (plan_ko.md, written before this ran): where the cut line falls in
the tofu's frame, and whether it follows the tofu's drawn shift and turn and the knife's start jitter.

Per episode (episode files only, no simulation): the tofu frame at t = 0 from the npz `block` (centre, yaw, size;
the solver's x is the long side the expert cuts along, y is the direction that splits the pieces); the knife edge's
lowest point over the bottom phase (within 5 mm of the tofu bottom) in that frame (u, v); a line v = v0 + theta*u;
f_geom = 0.5 - |v0| / W_y. Pooled fits with a bootstrap over evaluation seeds (the settings share one draw per seed).
Writes results.json and figures under this folder; prints the plan's readings.
"""
import glob
import json
import math
from pathlib import Path

import numpy as np

E = Path("<LOGS>/tofu_policy/evals_lidar")
DEMOS = Path("<LOGS>/tofu_policy/demos_lidar/accepted.txt")
OUT = Path("<LOGS>/final_veg/policy_design/position")
MAIN = {"기준 s0": "merged_fix2_image_lidar", "기준 s1": "merged_image_s1", "기준 s2": "merged_image_s2",
        "D3 s0": "merged_d3_image_s0", "D3 s1": "merged_d3_image_s1", "D3 s2": "merged_d3_image_s2",
        "D1 s0": "merged_d1_image_s0", "D1 s1": "merged_d1_image_s1", "D1 s2": "merged_d1_image_s2"}
EXTRA = {"C1 s0": "merged_c1_image_s0", "C1 s1": "merged_c1_image_s1", "C1 s2": "merged_c1_image_s2",
         "C2 s0": "merged_c2_image_s0", "C2 s1": "merged_c2_image_s1"}
ALWAYS = (1010, 1028, 1044)
N_BOOT = 10000
rng = np.random.default_rng(0)


def tofu_axes(yaw):
    return np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])


def episode(npz):
    z = np.load(npz)
    j = json.loads(Path(str(npz).replace(".npz", ".json")).read_text())
    blk = z["block"].astype(float)
    c, yaw, size = blk[:3], blk[3], blk[4:7]
    ax, ay = tofu_axes(yaw)
    st = z["steps"].astype(float)
    bottom = c[2] - size[2] / 2
    h = 1e3 * (st[:, 6] - bottom)
    m = np.isfinite(h) & (h < 5.0) & np.isfinite(st[:, 8]) & np.isfinite(st[:, 9])
    d = st[m][:, 8:10] - c[:2]
    u, v = d @ ax, d @ ay
    if len(u) >= 12 and np.ptp(u) >= 0.010:
        theta, v0 = np.polyfit(u, v, 1)
    elif len(u):
        v0, theta = float(np.median(v)), math.nan
    else:
        v0, theta = math.nan, math.nan
    o, dr = j["outcome"], j["draw"]
    frac = o.get("smallest_piece_frac", o.get("second_piece_frac"))
    basic = bool(o["cut_complete"] and o["connected_pieces"] >= 2 and o["second_piece_frac"] >= 0.2)
    shift, start = np.array(dr["shift_m"]), np.array(dr["start_m"])[:2]
    return dict(seed=j["seed"], v0_mm=1e3 * v0, theta_rad=float(theta), n_bottom=int(len(u)),
                u_span_mm=1e3 * float(np.ptp(u)) if len(u) else 0.0, W_y_mm=1e3 * size[1], W_x_mm=1e3 * size[0],
                f_geom=max(0.0, 0.5 - abs(v0) / size[1]) if np.isfinite(v0) else math.nan, frac=frac, basic=basic,
                cut=bool(o["cut_complete"]), s_y_mm=1e3 * float(shift @ ay), s_x_mm=1e3 * float(shift @ ax),
                psi_rad=math.radians(dr["yaw_deg"]), j_y_mm=1e3 * float(start @ ay), j_x_mm=1e3 * float(start @ ax),
                tilt_deg=dr["tilt_deg"], descend=dr["descend_m_s"])


def load(dirs):
    rows = []
    for label, d in dirs.items():
        for p in sorted((E / d).glob("ep_*.npz")):
            r = episode(p)
            r["setting"] = label
            rows.append(r)
    return rows


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def boot_by_seed(rows, fit):
    """fit(rows) -> vector; 95 % intervals from resampling evaluation seeds with all their episodes."""
    seeds = sorted({r["seed"] for r in rows})
    by = {s: [r for r in rows if r["seed"] == s] for s in seeds}
    est = fit(rows)
    reps = []
    for _ in range(N_BOOT):
        pick = rng.choice(seeds, len(seeds), replace=True)
        reps.append(fit([r for s in pick for r in by[s]]))
    reps = np.array(reps)
    return est, np.percentile(reps, 2.5, axis=0), np.percentile(reps, 97.5, axis=0)


def fit_v0(rows):
    ok = [r for r in rows if np.isfinite(r["v0_mm"])]
    X = np.array([[1.0, r["s_y_mm"], r["psi_rad"], r["j_y_mm"]] for r in ok])
    return ols(X, np.array([r["v0_mm"] for r in ok]))  # a [mm], b_s, b_psi [mm/rad], b_j


def fit_theta(rows):
    ok = [r for r in rows if np.isfinite(r["theta_rad"])]
    X = np.array([[1.0, r["psi_rad"]] for r in ok])
    return ols(X, np.array([r["theta_rad"] for r in ok]))


def mean_v0(rows):
    return np.array([np.nanmean([r["v0_mm"] for r in rows])])


def cls_s(b):
    return "대부분 무시함" if b <= -0.5 else ("일부만 따라감" if b <= -0.2 else "따라감")


def cls_t(b):
    return "두부와 함께 돌지 않음" if b <= -0.5 else ("일부" if b <= -0.2 else "함께 돎")


def run():
    """The analysis of plan_ko.md (the functions above are also used by d1t/d1t_analyze.py)."""
    main, extra = load(MAIN), load(EXTRA)
    res = {"n_main": len(main), "n_extra": len(extra)}

    # 1. measurement check
    ok = [r for r in main if np.isfinite(r["f_geom"]) and r["cut"]]
    fg, fr = np.array([r["f_geom"] for r in ok]), np.array([r["frac"] for r in ok])
    res["check"] = dict(n=len(ok), corr=float(np.corrcoef(fg, fr)[0, 1]), median_abs=float(np.median(np.abs(fg - fr))),
                        passes=bool(np.corrcoef(fg, fr)[0, 1] >= 0.8 and np.median(np.abs(fg - fr)) <= 0.03),
                        line_fit_share=float(np.mean([np.isfinite(r["theta_rad"]) for r in main])))

    # 2-4. pooled fits with seed bootstrap
    est, lo, hi = boot_by_seed(main, fit_v0)
    res["v0_fit"] = {k: dict(est=float(est[i]), lo=float(lo[i]), hi=float(hi[i])) for i, k in enumerate(("a_mm", "b_s", "b_psi_mm_per_rad", "b_j"))}
    res["v0_fit"]["reading_b_s"] = cls_s(est[1])
    res["v0_fit"]["reading_b_j"] = ("시작 흔들림이 남음" if abs(est[3]) >= 0.3 and (lo[3] > 0 or hi[3] < 0) else "남지 않음")
    est_t, lo_t, hi_t = boot_by_seed(main, fit_theta)
    res["theta_fit"] = dict(c_rad=float(est_t[0]), b_theta=float(est_t[1]), lo=float(lo_t[1]), hi=float(hi_t[1]), reading=cls_t(est_t[1]))
    # 5. constant bias
    est_m, lo_m, hi_m = boot_by_seed(main, mean_v0)
    res["bias"] = dict(mean_mm=float(est_m[0]), lo=float(lo_m[0]), hi=float(hi_m[0]),
                       reading=("일정한 치우침" if abs(est_m[0]) >= 2.0 and (lo_m[0] > 0 or hi_m[0] < 0) else "없음"))
    # per setting
    per = {}
    for label in MAIN:
        rs = [r for r in main if r["setting"] == label]
        b = fit_v0(rs)
        per[label] = dict(n=len(rs), basic=int(sum(r["basic"] for r in rs)), v0_mean=float(np.nanmean([r["v0_mm"] for r in rs])),
                          v0_sd=float(np.nanstd([r["v0_mm"] for r in rs])), b_s=float(b[1]), b_j=float(b[3]),
                          theta_sd_deg=float(np.degrees(np.nanstd([r["theta_rad"] for r in rs]))))
    res["per_setting"] = per

    # 6. always-failing seeds against the training demos' draws
    demo = []
    for line in DEMOS.read_text().split():
        p = Path(line)
        j = json.loads(p.with_suffix(".json").read_text())
        blk = np.load(p)["block"].astype(float)
        ax, ay = tofu_axes(blk[3])
        dr = j["draw"]
        demo.append(dict(s_y=1e3 * float(np.array(dr["shift_m"]) @ ay), psi=math.radians(dr["yaw_deg"]),
                         j_y=1e3 * float(np.array(dr["start_m"])[:2] @ ay)))
    D = {k: np.abs(np.array([d[k] for d in demo])) for k in ("s_y", "psi", "j_y")}
    expert = {json.loads(p.read_text())["seed"]: json.loads(p.read_text())["outcome"] for p in (E / "expert").glob("ep_*.json")}
    fails = {}
    for s in ALWAYS:
        r = next(r for r in main if r["seed"] == s)
        vals = dict(s_y=r["s_y_mm"], psi=r["psi_rad"], j_y=r["j_y_mm"])
        pct = {k: float(100.0 * np.mean(D[k] < abs(vals[k]))) for k in vals}
        v0s = [x["v0_mm"] for x in main if x["seed"] == s]
        ex = expert.get(s, {})
        fails[s] = dict(s_y_mm=vals["s_y"], psi_deg=math.degrees(vals["psi"]), j_y_mm=vals["j_y"], pct_abs=pct,
                        v0_mm_9=[round(x, 2) for x in v0s], frac_9=[round(x["frac"], 3) for x in main if x["seed"] == s],
                        expert_frac=ex.get("smallest_piece_frac", ex.get("second_piece_frac")), expert_cut=ex.get("cut_complete"))
    res["always_failing"] = fails
    res["tails"] = {k: all(fails[s]["pct_abs"][k] > 90.0 for s in ALWAYS) for k in ("s_y", "psi", "j_y")}
    res["expert_margin"] = {s: (fails[s]["expert_frac"] is not None and fails[s]["expert_frac"] >= 0.3) for s in ALWAYS}
    res["expert_frac_all"] = dict(min=float(min(o.get("smallest_piece_frac", o.get("second_piece_frac")) for o in expert.values())),
                                  median=float(np.median([o.get("smallest_piece_frac", o.get("second_piece_frac")) for o in expert.values()])))
    # 8. supplementary settings
    est_x, lo_x, hi_x = boot_by_seed(extra, fit_v0)
    res["extra_v0_fit"] = dict(b_s=float(est_x[1]), lo=float(lo_x[1]), hi=float(hi_x[1]), reading=cls_s(est_x[1]),
                               same_class=cls_s(est_x[1]) == res["v0_fit"]["reading_b_s"])
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    (OUT / "episodes.json").write_text(json.dumps(main + extra, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("n_main", "n_extra", "check", "v0_fit", "theta_fit", "bias", "tails", "expert_margin", "expert_frac_all", "extra_v0_fit")}, ensure_ascii=False, indent=1))
    for s, f in fails.items():
        print(s, json.dumps(f, ensure_ascii=False))
    for k, p in per.items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in p.items()})


if __name__ == "__main__":
    run()
