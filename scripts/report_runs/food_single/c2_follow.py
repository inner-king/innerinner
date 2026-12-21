#!/usr/bin/env python3
"""Check C step 2 (independent auditor, 2026-12-19): E1 follow ratio of the cut position to the food shift, blind replay vs ACT policy.

Read-only on the runs. For each food (luncheon, box, zucchini), side (blind, policy) and seed 900-919:
  * placement: npz ``block`` = (cx, cy, cz, yaw, sx, sy, sz) of the food as placed (tofu_policy_episodes.py:2821-2822);
    the draw ``draw.shift_m`` / ``draw.yaw_deg`` from the episode json (tofu_policy_episodes.py:86-95, applied at :2535 via planar() :146-151).
    The nominal centre c_nom = block[:2] - shift_m must be the same in every episode (checked; dice_plan.food_shift_mm must be 0).
  * strokes: recomputed here from the raw npz (steps[:,0] t, steps[:,6] edge_z, cmd_steps, block) and json knife_in_eef with the same
    definition as elrobot_strokes.knife_strokes (elrobot_strokes.py:24-66), and checked against the json outcome.knife_strokes at_mm/axis/bottom_mm.
  * cut axis a_k: the block axis the blade-plane normal is most aligned with (k = stroke 'axis'); a_0 = (cos yaw, sin yaw), a_1 = (-sin yaw, cos yaw).
Measures (world cut position along the cut axis, relative to the nominal food centre):
  A  (food axis):  x = shift . a_k(episode yaw);  w = x + (at - size_k/2)  [at from the stroke = blade plane crossing of the food's axis line]
  B  (fixed axis): u = a_k at draw yaw 0; x = shift . u;  w = crossing of the blade plane with the line c_nom + t u (at block-centre height)
  P  (pieces):     boundaries between adjacent pieces (final_x_world / final_piece, tofu_policy_episodes.py:1545-1546) along a_k,
                   midpoint of the lower piece's 99th and the upper piece's 1st percentile; x as in A.
Follow ratio = slope of w on x with one intercept per cut slot (slot = which of the 2 planned cuts; assigned by nearest fitted line).
Bootstrap: seeds resampled with replacement, 10,000 resamples, numpy default_rng(20261219), percentile 95 % CI.
"""
import glob, json, sys
from pathlib import Path
import numpy as np

X = "<LOGS>/onearm_dice_policy/exp_e1_blind_r1/"
OUT = Path(__file__).resolve().parent
ARM_M = 0.008
DEEP_MM = 1.0   # primary: a stroke whose lowest edge point came within 1 mm of the food's bottom face (bottom_mm <= 1.0)
NB, SEED = 10000, 20261219
FOODS = ["luncheon", "box", "zucchini"]


def runs():
    C = json.load(open(X + "conditions.json")); S = json.load(open(X + "summary_e1_r1.json"))["conditions"]
    return {(f, side): run for f in FOODS for side, run in (("blind", S[f]["run"]), ("policy", C[f]["policies"]["act_v1"]))}


def strokes(steps, cmd_steps, K, block):
    """Own re-implementation of the stroke definition (elrobot_strokes.py:24-66), returning the step index and plane too."""
    c, yaw, size = block[:3], block[3], block[4:7]
    top, bottom = c[2] + size[2] / 2, c[2] - size[2] / 2
    axes = [np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])]
    edge = steps[:, 6].astype(float)
    out, armed, i, n = [], False, 0, len(edge)
    while i < n:
        if np.isfinite(edge[i]) and edge[i] > top + ARM_M:
            armed = True
        elif armed and np.isfinite(edge[i]) and edge[i] < top:
            j = i
            while j + 1 < n and not (np.isfinite(edge[j + 1]) and edge[j + 1] > top + ARM_M):
                j += 1
            b = i + int(np.nanargmin(edge[i:j + 1]))
            pose = cmd_steps[b].astype(float) @ K
            o, nrm = pose[:3, 3], pose[:3, 1]
            k = int(np.argmax([abs(nrm @ a) for a in axes]))
            at = (o - c) @ nrm / (axes[k] @ nrm) + size[k] / 2
            out.append(dict(b=b, t=float(steps[b, 0]), bottom_mm=1e3 * (edge[b] - bottom), at_mm=1e3 * at, axis=k, origin=o, normal=nrm))
            armed, i = False, j + 1
            continue
        i += 1
    return out


def piece_bounds(xw, piece, c, a, n_expected=3, min_frac=0.05):
    """Boundaries between adjacent major pieces along a (m, relative to c)."""
    q = (xw - c) @ a
    groups = [g for g in np.unique(piece) if (piece == g).sum() >= min_frac * len(piece)]
    groups.sort(key=lambda g: np.median(q[piece == g]))
    out = []
    for g0, g1 in zip(groups, groups[1:]):
        out.append(0.5 * (np.percentile(q[piece == g0], 99) + np.percentile(q[piece == g1], 1)))
    return out, len(groups)


def fit(rows, extra=()):
    """OLS of w on [slot dummies, x, extra columns]; returns coef, residual sd, n."""
    slots = sorted({r["slot"] for r in rows})
    A = np.array([[1.0 * (r["slot"] == s) for s in slots] + [r["x"]] + [r[e] for e in extra] for r in rows])
    y = np.array([r["w"] for r in rows])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    dof = max(len(y) - A.shape[1], 1)
    return coef, float(np.sqrt(res @ res / dof)), len(y), slots


def assign_slots(rows):
    """Slot = nearer of two lines w = alpha_j + beta x; start from the median split of the food-frame position, iterate to a fixed point."""
    s = np.array([r["w"] - r["x"] for r in rows])
    lab = (s > np.median(s)).astype(int) if len(rows) > 1 else np.zeros(len(rows), int)
    for _ in range(50):
        for r, l in zip(rows, lab):
            r["slot"] = int(l)
        if len(set(lab)) < 2:
            break
        coef, *_ = fit(rows)
        pred = np.array([[coef[0] + coef[2] * r["x"], coef[1] + coef[2] * r["x"]] for r in rows])
        new = np.argmin(np.abs(pred - np.array([r["w"] for r in rows])[:, None]), axis=1)
        if (new == lab).all():
            break
        lab = new
    return rows


def boot(rows, rng, extra=()):
    seeds = sorted({r["seed"] for r in rows})
    by = {s: [r for r in rows if r["seed"] == s] for s in seeds}
    bs = []
    for _ in range(NB):
        pick = rng.choice(seeds, len(seeds), replace=True)
        rr = [r for s in pick for r in by[s]]
        xs = np.array([r["x"] for r in rr])
        if len({r["slot"] for r in rr}) < 1 or np.ptp(xs) < 1e-6:
            continue
        coef, *_ = fit(rr, extra)
        nslot = len({r["slot"] for r in rr})
        bs.append(coef[nslot])
    bs = np.array(bs)
    return np.percentile(bs, [2.5, 97.5]).tolist(), len(bs)


def main():
    R = runs()
    rng = np.random.default_rng(SEED)
    episodes, checks = {}, {"at_mm_max_abs_diff": 0.0, "bottom_mm_max_abs_diff": 0.0, "axis_mismatch": 0, "count_mismatch": [],
                            "c_nom_spread_mm": {}, "psi_spread_deg": {}, "dice_shift_nonzero": []}
    for (f, side), run in R.items():
        eps = {int(Path(p).stem[3:]): p for p in glob.glob(run + "/**/ep_*.json", recursive=True) if Path(p).stem[3:].isdigit()}
        cn, ps = [], []
        for seed in range(900, 920):
            jp = eps[seed]; d = json.load(open(jp)); o = d["outcome"]
            z = np.load(jp[:-5] + ".npz")
            blk = z["block"].astype(float)
            sh = np.array(d["draw"]["shift_m"], float); yaw_d = np.radians(d["draw"]["yaw_deg"])
            if any(abs(v) > 0 for v in (o.get("dice_plan") or {}).get("food_shift_mm", [0, 0])):
                checks["dice_shift_nonzero"].append(f"{f}|{side}|{seed}")
            cn.append(blk[:2] - sh); ps.append(blk[3] - yaw_d)
            K = np.asarray(d["knife_in_eef"], float)
            st = strokes(z["steps"], z["cmd_steps"], K, blk)
            js = o.get("knife_strokes") or []
            if len(st) != len(js):
                checks["count_mismatch"].append(f"{f}|{side}|{seed}: {len(st)} vs {len(js)}")
            for a_, b_ in zip(st, js):
                checks["at_mm_max_abs_diff"] = max(checks["at_mm_max_abs_diff"], abs(a_["at_mm"] - b_["at_mm"]))
                checks["bottom_mm_max_abs_diff"] = max(checks["bottom_mm_max_abs_diff"], abs(a_["bottom_mm"] - b_["bottom_mm"]))
                checks["axis_mismatch"] += int(a_["axis"] != b_["axis"])
            episodes[(f, side, seed)] = dict(d=d, z={k: z[k] for k in ("final_x_world", "final_piece") if k in z.files}, blk=blk, sh=sh,
                                             yaw_d=yaw_d, st=st, cc=(o.get("dice") or {}).get("cut_complete"),
                                             pieces=(o.get("dice") or {}).get("pieces"), basic=o.get("dice_basic"))
        cn, ps = np.array(cn), np.array(ps)
        checks["c_nom_spread_mm"][f"{f}|{side}"] = float(1e3 * np.ptp(cn, axis=0).max())
        checks["psi_spread_deg"][f"{f}|{side}"] = float(np.degrees(np.ptp(ps)))
    # nominal centre and psi per food (same for both sides, checked below)
    results, table = {}, []
    for f in FOODS:
        cnom = {side: np.mean([episodes[(f, side, s)]["blk"][:2] - episodes[(f, side, s)]["sh"] for s in range(900, 920)], axis=0) for side in ("blind", "policy")}
        assert np.allclose(cnom["blind"], cnom["policy"], atol=1e-6), f
        ks = {s_["axis"] for side in ("blind", "policy") for s in range(900, 920) for s_ in episodes[(f, side, s)]["st"]}
        assert len(ks) == 1, (f, ks)
        k = ks.pop()
        for side in ("blind", "policy"):
            rowsA, rowsB, rowsAall, rowsP, missing = [], [], [], [], {}
            for s in range(900, 920):
                e = episodes[(f, side, s)]; blk, sh = e["blk"], e["sh"]
                assert np.allclose(blk[:2] - sh, cnom[side], atol=1e-6)
                psi = blk[3] - e["yaw_d"]
                ax = lambda yw: np.array([np.cos(yw), np.sin(yw), 0.0]) if k == 0 else np.array([-np.sin(yw), np.cos(yw), 0.0])
                a, u = ax(blk[3]), ax(psi)
                perp = np.array([-a[1], a[0], 0.0])
                c3 = np.array([cnom[side][0], cnom[side][1], blk[2]])
                xA, xB = sh @ a[:2], sh @ u[:2]
                xperp = sh @ perp[:2]
                deep = [st for st in e["st"] if st["bottom_mm"] <= DEEP_MM]
                if not e["st"]:
                    missing[s] = "no stroke (knife edge never went below the food top after being 8 mm above it)"
                elif not deep:
                    missing[s] = "only shallow strokes: bottom_mm " + ", ".join(f"{st['bottom_mm']:.1f}" for st in e["st"])
                for i, st in enumerate(e["st"]):
                    sA = 1e-3 * st["at_mm"] - blk[4 + k] / 2
                    base = dict(seed=s, x=xA, w=xA + sA, yaw=np.degrees(e["yaw_d"]), xperp=xperp, bottom_mm=st["bottom_mm"], order=i)
                    rowsAall.append(dict(base))
                    if st["bottom_mm"] <= DEEP_MM:
                        rowsA.append(dict(base))
                        wB = ((st["origin"] - c3) @ st["normal"]) / (u @ st["normal"])
                        rowsB.append(dict(base, x=xB, w=wB))
                if "final_x_world" in e["z"] and e["cc"] is not None:
                    bnds, ng = piece_bounds(e["z"]["final_x_world"].astype(float), e["z"]["final_piece"], blk[:3], a)
                    for i, bd in enumerate(bnds):
                        rowsP.append(dict(seed=s, x=xA, w=xA + bd, yaw=np.degrees(e["yaw_d"]), xperp=xperp, order=i, ngroups=ng))
            res = {"axis_k": k, "missing": missing}
            for name, rows in (("A_deep", rowsA), ("B_deep_fixed_axis", rowsB), ("A_all_strokes", rowsAall), ("P_piece_bounds", rowsP)):
                if len(rows) < 3:
                    res[name] = {"n": len(rows)}; continue
                if name == "B_deep_fixed_axis":  # same slots as A_deep (same strokes, same order)
                    for r, ra in zip(rows, rowsA):
                        r["slot"] = ra["slot"]
                else:
                    assign_slots(rows)
                coef, sd, n, slots = fit(rows)
                coef2, sd2, _, _ = fit(rows, ("xperp", "yaw"))
                ci, nb = boot(rows, np.random.default_rng(SEED))
                ci2, _ = boot(rows, np.random.default_rng(SEED), ("xperp", "yaw"))
                nsl = len(slots)
                per_slot = {}
                for sl in slots:
                    rr = [r for r in rows if r["slot"] == sl]
                    if len(rr) >= 3:
                        c_, sd_, n_, _ = fit(rr)
                        per_slot[sl] = {"n": n_, "follow": round(float(c_[1]), 3), "resid_sd_mm": round(1e3 * sd_, 2),
                                        "intercept_mm": round(1e3 * float(c_[0]), 2)}
                res[name] = {"n_strokes": n, "n_seeds": len({r["seed"] for r in rows}), "follow": round(float(coef[nsl]), 4),
                             "ci95": [round(v, 4) for v in ci], "n_boot_ok": nb, "resid_sd_mm": round(1e3 * sd, 2),
                             "slot_intercepts_mm": [round(1e3 * float(v), 2) for v in coef[:nsl]], "per_slot": per_slot,
                             "with_perp_and_yaw": {"follow": round(float(coef2[nsl]), 4), "ci95": [round(v, 4) for v in ci2],
                                                   "d_w_d_xperp": round(float(coef2[nsl + 1]), 4), "d_w_d_yaw_mm_per_deg": round(1e3 * float(coef2[nsl + 2]), 3),
                                                   "resid_sd_mm": round(1e3 * sd2, 2)},
                             "x_range_mm": [round(1e3 * min(r["x"] for r in rows), 2), round(1e3 * max(r["x"] for r in rows), 2)]}
                for r in rows:
                    table.append(dict(food=f, side=side, measure=name, seed=r["seed"], order=r["order"], slot=r["slot"],
                                      x_mm=round(1e3 * r["x"], 3), w_mm=round(1e3 * r["w"], 3), yaw_deg=round(r["yaw"], 3),
                                      xperp_mm=round(1e3 * r["xperp"], 3), bottom_mm=None if "bottom_mm" not in r else round(r["bottom_mm"], 3)))
            # how the cut axis lies in the world (sign convention)
            a0 = (np.array([np.cos(psi), np.sin(psi)]) if k == 0 else np.array([-np.sin(psi), np.cos(psi)]))
            res["cut_axis_world_at_yaw0"] = [round(float(v), 4) for v in a0]
            res["psi_deg"] = round(float(np.degrees(psi)), 3)
            res["food_size_mm"] = [round(1e3 * v, 1) for v in blk[4:7]]
            results[f"{f}|{side}"] = res
    out = {"checks": checks, "results": results, "params": {"DEEP_MM": DEEP_MM, "NB": NB, "rng": f"numpy default_rng({SEED})", "ARM_M": ARM_M}}
    (OUT / "c2_results.json").write_text(json.dumps(out, indent=1))
    with open(OUT / "c2_rows.csv", "w") as fh:
        keys = list(table[0].keys())
        fh.write(",".join(keys) + "\n")
        for r in table:
            fh.write(",".join("" if r[k_] is None else str(r[k_]) for k_ in keys) + "\n")
    print(json.dumps(checks, indent=1))
    for key, res in results.items():
        print(f"== {key} axis {res['axis_k']} cut axis world(yaw0) {res['cut_axis_world_at_yaw0']} psi {res['psi_deg']} size {res['food_size_mm']}")
        print("   missing:", res["missing"])
        for name in ("A_deep", "B_deep_fixed_axis", "A_all_strokes", "P_piece_bounds"):
            r = res[name]
            if "follow" not in r:
                print(f"   {name}: n={r}"); continue
            print(f"   {name}: n={r['n_strokes']} seeds={r['n_seeds']} follow={r['follow']} CI{r['ci95']} sd={r['resid_sd_mm']}mm "
                  f"slots={r['slot_intercepts_mm']} per_slot={r['per_slot']} | +perp+yaw: {r['with_perp_and_yaw']} x_range={r['x_range_mm']}")


if __name__ == "__main__":
    main()
