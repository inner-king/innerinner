"""Independent recount of DEFINITION_ko.md (post hoc). Run: python -I recount.py"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import collections, glob, json
import numpy as np
from scipy.optimize import linprog

ROOT = "<LOGS>/final_report_2026-12/exp_analysis_20261217"
DEMO = ("<LOGS_OVERFLOW>/remote_collect_20261211/<server>/data/"
        "simfoundry_train_20261210/food_runs/luncheon_jiwoo_v2")
DT = 1 / 120.
NB, RNG = 2000, 20261218
FOOD = ["box_standin", "cucumber_recon_end60_v1", "cucumber_recon_end60_v2",
        "luncheon_jiwoo_v1", "luncheon_jiwoo_v2"]
DICE = ["control_pos_act", "tofu_dp", "tofu_seed0", "tofu_seed1", "tofu_smolvla"]
LEARN = ("kitchen_mesh", "kitchen_p1")
BGS = ["kitchen_mesh", "kitchen_p1", "mailbox", "droid2_270"]


def episode(path):
    z = np.load(path[:-5] + ".npz"); j = json.load(open(path))
    b = z["block"].astype(float); s = z["steps"].astype(float); d = j["draw"]
    e = dict(path=path, seed=j["seed"], bg=j["background"]["id"], thick=b[6] * 1e3, yaw=b[3],
             counts=j["outcome"]["dice_plan"]["counts"], t=s[:, 0] - s[0, 0], phase=z["step_phase"].astype(str),
             h=(s[:, 6] - (b[2] - b[6] / 2)) * 1e3, floor=float(b[2] - b[6] / 2) * 1e3,
             contact=z["step_board_contact"], tipz=s[:, 6] * 1e3)
    first = e["counts"][0] != 0
    ang = b[3] + (np.pi / 2 if first else 0.)
    n = np.array([np.cos(ang), np.sin(ang)]); u = np.array([-n[1], n[0]])
    rel = (s[:, 8:10] - b[:2]) * 1e3
    e["v"], e["u"] = rel @ n, rel @ u
    e["half_n"], e["half_u"] = (b[5] / 2e-3, b[4] / 2e-3) if first else (b[4] / 2e-3, b[5] / 2e-3)
    e["shift"] = float(np.dot(d["shift_m"], n)) * 1e3
    e["start"] = float(np.dot(d["start_m"][:2], n)) * 1e3
    e["start_rel"] = e["v"][0]
    # whole edge: straight, 97 mm, along x of the knife frame (both ends found from the data: -80 and +17 mm, z = 0).
    # steps holds only its lowest end, so the rest comes from the commanded blade direction.
    M = z["cmd_steps"].astype(float)[:, :3, :3] @ np.array(j["knife_in_eef"])[:3, 0]
    M *= np.where(M[:, 2:] < 0, -1., 1.)                       # from the lowest end upwards
    q = np.linspace(0, 97., 195)[None, :]
    en = e["v"][:, None] + q * (M[:, :2] @ n)[:, None]; eu = e["u"][:, None] + q * (M[:, :2] @ u)[:, None]
    # v where the edge line passes the food centre (u = 0): the tip is up to 97 mm away, so a yaw error moves it
    e["v0"] = e["v"] - e["u"] * (M[:, :2] @ n) / (M[:, :2] @ u)
    e["blade_yaw_err"] = np.degrees(np.arctan((M[:, :2] @ n) / (M[:, :2] @ u)))
    eh = e["h"][:, None] + q * M[:, 2:]
    eh = np.where((np.abs(en) <= e["half_n"]) & (np.abs(eu) <= e["half_u"]), eh, np.inf)
    e["hf"] = eh.min(1)                                        # height of the edge inside the food's outline (inf: none)
    K = z["cmd_steps"].astype(float) @ np.array(j["knife_in_eef"])   # commanded knife: lowest of the two edge ends
    e["hcmd"] = (np.minimum(*[K[:, 2, 3] + x * K[:, 2, 0] for x in (-.080, .017)]) - (b[2] - b[6] / 2)) * 1e3
    e["force"] = np.linalg.norm(np.clip(s[:, 1:4], -1e6, 1e6), axis=1)
    e["blown"], e["ncut"], e["pieces"] = j["outcome"]["sim_blown"], j["outcome"]["n_cuts"], j["outcome"]["dice"]["pieces"]
    # position in food-independent axes (nominal yaw), for a fixed-axis check
    e["world"] = s[:, 8:10] * 1e3
    e["shift_xy"] = np.array(d["shift_m"]) * 1e3; e["start_xy"] = np.array(d["start_m"][:2]) * 1e3; e["n"] = n
    return e


def runs(m):
    d = np.diff(np.r_[0, m.astype(int), 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def first_stroke(e, thr=8., over_food=False, at="median", key="v"):
    """v [mm] in the first unbroken run with tip height < thr."""
    m = e["h"] < thr
    for a, b in runs(m):
        v = float(np.median(e[key][a:b])) if at == "median" else float(e["v"][a:b][np.argmin(e["h"][a:b])])
        if over_food and abs(v) > e["half_n"]:
            continue
        return v
    return None


def lad(X, y):
    """Exact least absolute error as a linear programme (HiGHS)."""
    n, k = X.shape; I = np.eye(n)
    r = linprog(np.r_[np.zeros(k), np.ones(2 * n)], A_eq=np.hstack([X, I, -I]), b_eq=y,
                bounds=[(None, None)] * k + [(0, None)] * (2 * n), method="highs")
    if r.status != 0: raise RuntimeError(r.message)
    return r.x[:k]


def design(rows, cells):
    X = np.zeros((len(rows), len(cells) + 3))
    for i, r in enumerate(rows):
        X[i, cells.index(r["cell"])] = 1
        X[i, -3:] = r["shift"], r["yawc"], r["start"]
    return X


def follow(rows, nb=NB, boot_lad=True):
    cells = sorted({r["cell"] for r in rows}); X = design(rows, cells); y = np.array([r["v"] for r in rows])
    ols = np.linalg.lstsq(X, y, rcond=None)[0]; l1 = lad(X, y)
    by = collections.defaultdict(list)
    for i, r in enumerate(rows): by[r["seed"]].append(i)
    S = sorted(by); rng = np.random.default_rng(RNG); B = []
    for _ in range(nb):
        idx = np.concatenate([by[S[k]] for k in rng.integers(len(S), size=len(S))])
        Xi = X[idx]; Xi = Xi[:, np.abs(Xi).sum(0) > 0]
        if np.linalg.matrix_rank(Xi) < Xi.shape[1]: continue
        B.append((1 + np.linalg.lstsq(Xi, y[idx], rcond=None)[0][-3],
                  1 + (lad(Xi, y[idx])[-3] if boot_lad else np.nan)))
    B = np.array(B)
    ci = np.percentile(B, [2.5, 97.5], axis=0) if len(B) else np.full((2, 2), np.nan)
    return dict(n=len(rows), seeds=len(S), ols=1 + ols[-3], ols_ci=ci[:, 0], lad=1 + l1[-3], lad_ci=ci[:, 1],
                b_yaw=ols[-2], b_j=ols[-1], rsd=float(np.std(y - X @ ols)), nb=len(B))


def show(tag, r):
    f = lambda x: f"{100*x:.0f}"
    print(f"{tag:46s} n={r['n']:3d} seeds={r['seeds']:2d} OLS {f(r['ols'])} [{f(r['ols_ci'][0])}, {f(r['ols_ci'][1])}]"
          f"  LAD {f(r['lad'])} [{f(r['lad_ci'][0])}, {f(r['lad_ci'][1])}]  b_yaw={r['b_yaw']:.3f} mm/deg b_j={r['b_j']:.3f} resid_sd={r['rsd']:.1f} boots={r['nb']}", flush=True)


def rows_of(eps, **kw):
    out = []
    for e in eps:
        v = first_stroke(e, **kw)
        if v is None: continue
        out.append(dict(cell=e["pol"] + "|" + e["bg"], seed=e["seed"], v=v, shift=e["shift"],
                        yawc=np.degrees(e["yaw"]) - 83.956, start=e["start"], e=e))
    return out


def polname(f):
    for p in FOOD:
        if f.startswith("veg_" + p): return p
    for p in DICE:
        if f.startswith(p): return p
    raise KeyError(f)


def classify(e):
    """Sort an episode by where the edge itself went relative to the food box as placed."""
    if e["h"].min() < 8: return "0 tip within 8 mm"
    if e["hf"].min() < e["thick"] - 1: return "1 edge went into food, stopped above 8 mm"
    if not np.isfinite(e["hf"]).any(): return "4 edge never over the food"
    if e["h"].min() < e["thick"] - 1: return "3 low only beside the food"
    return "2 over the food, never below its top"


if __name__ == "__main__":
    P = json.load(open(ROOT + "/dice_paths.json")); ev = []
    for k, p in P.items():
        f, bg, s = k.split("|"); e = episode(p); e["pol"] = polname(f); e["food"] = f.startswith("veg_")
        assert e["bg"] == bg and e["seed"] == int(s), k
        ev.append(e)
    food = [e for e in ev if e["food"]]
    print("== 1 height: n, h_min>=8, h_min>=thickness, median h_min, (stroke-run only over food)")
    for grp, pols in (("food", FOOD), ("dice", DICE)):
        for p in pols:
            for bg in BGS:
                E = [e for e in ev if e["pol"] == p and e["bg"] == bg]
                if E:
                    h = np.array([e["h"].min() for e in E]); t = E[0]["thick"]
                    print(f"{p:26s}{bg:13s} n={len(E):3d} >=8: {sum(h>=8):3d}  >=thick({t:.1f}): {sum(h>=t-1e-9):3d}  med {np.median(h):6.1f} min {h.min():6.1f} max {h.max():6.1f}")
        for nm, fl in (("learned", True), ("new", False)):
            E = [e for e in ev if e["food"] == (grp == "food") and (e["bg"] in LEARN) == fl]
            h = np.array([e["h"].min() for e in E]); t = np.array([e["thick"] for e in E])
            print(f"TOTAL {grp} {nm}: n={len(E)} >=8: {sum(h>=8)} >=thick: {sum(h>=t-1e-9)} |",
                  "threshold sweep", {x: int(sum(h >= x)) for x in (2, 4, 5, 6, 7, 8, 9, 10, 12, 15)})
    print("== 1b same counts vs fraction of thickness, food")
    for nm, fl in (("learned", True), ("new", False)):
        E = [e for e in food if (e["bg"] in LEARN) == fl]
        print(nm, {x: sum(e["h"].min() >= x * e["thick"] for e in E) for x in (.25, .5, .75, 1.)})
    print("== floor check: tip z [mm] at board contact, by background")
    for bg in BGS:
        E = [e for e in ev if e["bg"] == bg and e["contact"].any()]
        a = np.array([e["tipz"][np.where(e["contact"])[0][0]] for e in E])
        print(bg, "episodes with contact", len(E), "tip z at first contact median/min/max", np.round([np.median(a), a.min(), a.max()], 2), "recorded food floor", sorted({round(e["floor"], 3) for e in ev if e["bg"] == bg}))
    print("== episode length, food:", {(e["pol"]): None for e in food} and
          {p: dict(collections.Counter(len(e["h"]) for e in food if e["pol"] == p)) for p in FOOD})

    print("== 4 what the non-reaching episodes did (h_min>=8)")
    for nm, fl in (("learned", True), ("new", False)):
        for p in FOOD:
            for bg in BGS:
                E = [e for e in food if e["pol"] == p and e["bg"] == bg and (bg in LEARN) == fl]
                if E: print(f"{p:26s}{bg:13s}", dict(collections.Counter(classify(e) for e in E)))
        E = [e for e in food if (e["bg"] in LEARN) == fl]
        print("TOTAL", nm, dict(collections.Counter(classify(e) for e in E)))
    for nm, fl in (("learned", True), ("new", False)):
        E = [e for e in food if (e["bg"] in LEARN) == fl and e["h"].min() >= 8]
        print(nm, "n", len(E), "| lowest moment in the last 0.5 s:", sum(len(e["h"]) - np.argmin(e["h"]) < 60 for e in E),
              "| still falling >2 mm in last 0.5 s and within 5 mm of min:", sum(e["h"][-60] - e["h"][-1] > 2 and e["h"][-1] - e["h"].min() < 5 for e in E),
              "| food contact force >0.05 N:", sum(e["force"].max() > .05 for e in E), "| sim_blown:", sum(e["blown"] for e in E),
              "| blade plane crosses food at lowest moment (|v|<=half):", sum(abs(e["v"][np.argmin(e["h"])]) <= e["half_n"] for e in E),
              "| came down >=20 mm from its highest earlier point:", sum((np.maximum.accumulate(e["h"]) - e["h"]).max() >= 20 for e in E),
              "| pieces==1:", sum(e["pieces"] == 1 for e in E),
              "| time of lowest moment / length, median:", np.round(np.median([np.argmin(e["h"]) / len(e["h"]) for e in E]), 2),
              "| height at end, median mm:", np.round(np.median([e["h"][-1] for e in E]), 1),
              "| rise after lowest moment, median mm:", np.round(np.median([e["h"][np.argmin(e["h"]):].max() - e["h"].min() for e in E]), 1))
    for nm, fl in (("learned", True), ("new", False)):
        E = [e for e in food if (e["bg"] in LEARN) == fl]; hf = np.array([e["hf"].min() for e in E]); t = np.array([e["thick"] for e in E])
        print(nm, "edge height INSIDE the food outline: >=8 mm", sum(hf >= 8), ", >= thickness", sum(hf >= t), ", tip <8 but edge in food >=8", sum((hf >= 8) & (np.array([e["h"].min() for e in E]) < 8)))
    print("first time tip <8 mm, s (median, max):", {p: [np.round(f([np.argmax(e["h"] < 8) * DT for e in food if e["pol"] == p and e["bg"] in LEARN and e["h"].min() < 8]), 1) for f in (np.median, np.max)] for p in FOOD})
    print("box height at start, by background:", {b: np.round(np.median([e["h"][0] for e in food if e["bg"] == b]), 1) for b in BGS if b != "kitchen_p1"})
    print("pol,bg,seed,class,len_s,h_min,t_hmin,edge_min_in_food,thick,v_at_min,half_n,Fmax,n_cuts,pieces,h_end")
    for e in sorted(food, key=lambda e: (e["pol"], e["bg"], e["seed"])):
        if e["h"].min() >= 8:
            i = int(np.argmin(e["h"]))
            print(f"{e['pol']},{e['bg']},{e['seed']},{classify(e)[0]},{len(e['h'])*DT:.1f},{e['h'][i]:.1f},{i*DT:.1f},{e['hf'].min():.1f},{e['thick']:.1f},{e['v'][i]:.0f},{e['half_n']:.0f},{e['force'].max():.2f},{e['ncut']},{e['pieces']},{e['h'][-1]:.0f}")

    print("== 5 was the knife held back, or never sent down? (commanded edge height)")
    for nm, fl in (("learned", True), ("new", False)):
        E = [e for e in food if (e["bg"] in LEARN) == fl and e["h"].min() >= 8]
        d = np.array([e["h"].min() - e["hcmd"].min() for e in E])
        print(nm, "not reached", len(E), "| command itself stayed >=8 mm:", sum(e["hcmd"].min() >= 8 for e in E), "| measured minus commanded minimum, median/max mm", np.round([np.median(d), d.max()], 1))
        for p in FOOD: print("   ", p, sum(e["pol"] == p for e in E), "command >=8:", sum(e["pol"] == p and e["hcmd"].min() >= 8 for e in E))
        for c in ("1", "2"): print("    class", c, sum(classify(e)[0] == c for e in E), "touched (>0.05 N)", sum(classify(e)[0] == c and e["force"].max() > .05 for e in E))
    print("all food, commanded minimum >=8 mm: learned", sum(e["hcmd"].min() >= 8 for e in food if e["bg"] in LEARN), "/100, new", sum(e["hcmd"].min() >= 8 for e in food if e["bg"] not in LEARN), "/200")
    print("command check on reaching demos-like episodes: measured-commanded min, median", np.round(np.median([e["h"].min() - e["hcmd"].min() for e in food if e["h"].min() < 8]), 2))
    print("== 6 dice episodes cut to the food episode lengths: h_min>=8 within the first T s")
    for T in (12.9, 17.1, 18.0):
        print(T, {nm: f"{sum(e['h'][:int(T / DT)].min() >= 8 for e in ev if not e['food'] and (e['bg'] in LEARN) == fl)}/{sum(not e['food'] and (e['bg'] in LEARN) == fl for e in ev)}" for nm, fl in (("learned", True), ("new", False))})
    print("== 3 positive control: demos")
    demo = []
    for f in sorted(glob.glob(DEMO + "/**/ep_*.npz", recursive=True)):
        if "_track" in f: continue
        e = episode(f[:-4] + ".json"); e["pol"] = "demo"; demo.append(e)
    print("demos", len(demo), "duplicate seeds", len(demo) - len({e["seed"] for e in demo}), "never reach 8 mm", sum(e["h"].min() >= 8 for e in demo),
          "of those without a stroke phase", sum("stroke" not in e["phase"] for e in demo if e["h"].min() >= 8))
    R = rows_of(demo); show("demo, definition", follow(R)); show("demo, v at food centre", follow(rows_of(demo, key="v0"))); print("  v median", np.median([r["v"] for r in R]), "range", np.ptp([r["v"] for r in R]))
    # negative control: keep each knife path, give it another episode's food; expected 0 on average
    rng = np.random.default_rng(1); D = [r["e"] for r in R]; got = []
    tip = [np.median(e["world"][slice(*runs(e["h"] < 8)[0])], axis=0) for e in D]
    cen = [g["world"][0] - g["v"][0] * g["n"] - g["u"][0] * np.array([-g["n"][1], g["n"][0]]) for g in D]
    for _ in range(300):
        q = rng.permutation(len(D))
        neg = [dict(cell="x", v=float((tip[i] - cen[k]) @ D[k]["n"]), shift=D[k]["shift"], yawc=np.degrees(D[k]["yaw"]) - 83.956,
                    start=float(D[i]["start_xy"] @ D[k]["n"])) for i, k in enumerate(q)]
        got.append(1 + np.linalg.lstsq(design(neg, ["x"]), np.array([r["v"] for r in neg]), rcond=None)[0][-3])
    print(f"negative control, shuffled food, 300 shuffles: OLS follow mean {100*np.mean(got):.0f}, sd {100*np.std(got):.0f} (expected 0)")

    print("== 2 follow rate, five food policies")
    for nm, fl in (("learned", True), ("new", False)):
        E = [e for e in food if (e["bg"] in LEARN) == fl]
        R = rows_of(E); show(nm + ", definition", follow(R))
        print("  episodes per cell", dict(collections.Counter(r["cell"] for r in R)))
        print("  blade plane outside food (|v|>half)", sum(abs(r["v"]) > r["e"]["half_n"] for r in R), "shift sd", np.std([r["shift"] for r in R]).round(2))
        show("  only strokes crossing food", follow(rows_of(E, over_food=True)))
        for thr in (5, 6, 10, 12, 15): show(f"  threshold {thr} mm", follow(rows_of(E, thr=thr), 500))
        ye = [np.median(r["e"]["blade_yaw_err"][slice(*runs(r["e"]["h"] < 8)[0])]) for r in R]
        print("  blade yaw minus food axis in the first stroke, deg: median", np.round(np.median(ye), 1), "sd", np.round(np.std(ye), 1), "max abs", np.round(np.max(np.abs(ye)), 1))
        R0 = rows_of(E, key="v0"); show("  v where the edge passes the food centre", follow(R0))
        show("  same, without box_standin", follow([r for r in R0 if not r["cell"].startswith("box")], 500))
        show("  definition, without box_standin", follow([r for r in R if not r["cell"].startswith("box")], 500))
        for p in FOOD:
            r = [x for x in R0 if x["cell"].startswith(p)]
            if len(r) >= 12: show("    centre v, " + p, follow(r, 500))
        show("  v at lowest point", follow(rows_of(E, at="low"), 500))
        for p in FOOD:
            r = [x for x in R if x["cell"].startswith(p)]
            if len(r) >= 10: show("  " + p, follow(r, 500))
            else: print("  ", p, "only", len(r), "episodes")
        for bg in BGS:
            r = [x for x in R if x["cell"].endswith(bg)]
            if len(r) >= 10 and not fl: show("  " + bg, follow(r, 500))

    print("== 7 lowest point jumps between the two edge ends (tip below 30 mm); learned minus new")
    a = []
    for e in food:
        m = e["h"] < 30
        for i in np.where((np.abs(np.diff(e["u"])) > 60) & m[1:] & m[:-1])[0]:
            a.append((abs(e["v"][i + 1] - e["v"][i]), abs(e["v0"][i + 1] - e["v0"][i])))
    a = np.array(a); print("jumps", len(a), "|dv| median/p90 mm", np.percentile(a[:, 0], [50, 90]).round(2), "|dv at food centre|", np.percentile(a[:, 1], [50, 90]).round(2))
    ols = lambda rows: 1 + np.linalg.lstsq(design(rows, sorted({q["cell"] for q in rows})), np.array([q["v"] for q in rows]), rcond=None)[0][-3]
    for key in ("v", "v0"):
        RR = [rows_of([e for e in food if (e["bg"] in LEARN) == fl], key=key) for fl in (True, False)]; rng = np.random.default_rng(5); D = []
        for _ in range(NB):
            o = []
            for R in RR:
                by = collections.defaultdict(list)
                for q in R: by[q["seed"]].append(q)
                S = sorted(by); o.append(ols([q for s in rng.choice(S, len(S)) for q in by[s]]))
            D.append(o[0] - o[1])
        print(key, "learned minus new, OLS, points:", round(100 * (ols(RR[0]) - ols(RR[1]))), "95 %", np.percentile(D, [2.5, 97.5]).round(2) * 100)
