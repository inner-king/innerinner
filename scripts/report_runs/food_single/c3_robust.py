#!/usr/bin/env python3
"""Check C step 3: robustness of the c2 follow ratios (measure A, deep strokes), read-only on the runs.

  R1  two-deep subset: only episodes with >= 2 deep strokes; slot = order of the first two deep strokes (no clustering).
  R2  + start jitter: R-primary with draw.start_m projected on the cut axis as an extra regressor (the knife's start jitter, an independent draw).
  R3  leave-one-seed-out range of the primary follow ratio.
  R4  pieces (P) restricted to the seeds R1 uses, slot by order of the boundaries.
Bootstrap as in c2 (seeds, 10,000, default_rng(20261219)).
"""
import json, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import c2_follow as C2  # noqa: E402


def collect():
    import glob
    R = C2.runs(); data = {}
    for (f, side), run in R.items():
        eps = {int(Path(p).stem[3:]): p for p in glob.glob(run + "/**/ep_*.json", recursive=True) if Path(p).stem[3:].isdigit()}
        for s in range(900, 920):
            d = json.load(open(eps[s])); z = np.load(eps[s][:-5] + ".npz")
            blk = z["block"].astype(float)
            st = C2.strokes(z["steps"], z["cmd_steps"], np.asarray(d["knife_in_eef"], float), blk)
            data[(f, side, s)] = dict(blk=blk, sh=np.array(d["draw"]["shift_m"]), start=np.array(d["draw"]["start_m"]), yaw=d["draw"]["yaw_deg"],
                                     st=st, xw=z["final_x_world"].astype(float), pc=z["final_piece"])
    return data


def main():
    data = collect(); out = {}
    for f in C2.FOODS:
        k = {st["axis"] for (ff, _, _), e in data.items() if ff == f for st in e["st"]}.pop()
        for side in ("blind", "policy"):
            prim, two, pieces2 = [], [], []
            for s in range(900, 920):
                e = data[(f, side, s)]; blk = e["blk"]
                a = np.array([np.cos(blk[3]), np.sin(blk[3])]) if k == 0 else np.array([-np.sin(blk[3]), np.cos(blk[3])])
                x = e["sh"] @ a; st_al = e["start"][:2] @ a
                deep = [st for st in e["st"] if st["bottom_mm"] <= C2.DEEP_MM]
                for st in deep:
                    prim.append(dict(seed=s, x=x, w=x + 1e-3 * st["at_mm"] - blk[4 + k] / 2, start=st_al))
                if len(deep) >= 2:
                    for i, st in enumerate(deep[:2]):
                        two.append(dict(seed=s, x=x, w=x + 1e-3 * st["at_mm"] - blk[4 + k] / 2, slot=i))
                    b, ng = C2.piece_bounds(e["xw"], e["pc"], blk[:3], np.array([a[0], a[1], 0.0]))
                    if len(b) == 2:
                        for i, bd in enumerate(b):
                            pieces2.append(dict(seed=s, x=x, w=x + bd, slot=i))
            C2.assign_slots(prim)
            res = {}
            for name, rows, extra in (("R1_two_deep_by_order", two, ()), ("R2_primary_plus_start_jitter", prim, ("start",)),
                                      ("R4_pieces_two_deep_seeds_3pieces", pieces2, ())):
                if len(rows) < 4:
                    res[name] = {"n": len(rows)}; continue
                coef, sd, n, slots = C2.fit(rows, extra)
                ci, nb = C2.boot(rows, np.random.default_rng(C2.SEED), extra)
                res[name] = {"n_strokes": n, "n_seeds": len({r["seed"] for r in rows}), "follow": round(float(coef[len(slots)]), 4),
                             "ci95": [round(v, 4) for v in ci], "resid_sd_mm": round(1e3 * sd, 2),
                             **({"d_w_d_start_along": round(float(coef[len(slots) + 1]), 4)} if extra else {})}
            seeds = sorted({r["seed"] for r in prim}); lo = []
            for s in seeds:
                rr = [r for r in prim if r["seed"] != s]
                coef, *_ = C2.fit(rr); lo.append(float(coef[len({r['slot'] for r in rr})]))
            res["R3_leave_one_seed_out"] = {"min": round(min(lo), 4), "max": round(max(lo), 4), "dropped_seed_at_min": seeds[int(np.argmin(lo))],
                                            "dropped_seed_at_max": seeds[int(np.argmax(lo))]}
            out[f"{f}|{side}"] = res
            print(f, side, json.dumps(res))
    (OUT / "c3_results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
