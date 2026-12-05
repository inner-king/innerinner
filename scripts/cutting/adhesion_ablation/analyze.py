"""칼 접착 실험(2026-11-28) 결과 정리 — 표(results.md)·숫자(results.json)·그림(success_vs_level.png 등). 계획 5절.

  python scripts/cutting/adhesion_ablation/analyze.py [--adh Data/adh] [--out Data/adh_results/results]

읽는 것
- Data/adh/eval/<모델>/<수준>/ep_<seed>.json — 닫힌 고리 평가(food_policy_eval.py outcome). 모델 이름 = <판>_<정책>_s<학습 seed>[@스텝]
  (replay·hold 는 도구 확인용 — 표에는 따로).
- Data/adh/merged_ref/<수준>/manifest.json — 같은 시험 seed 의 전문가(대본) 결과(기준 줄).

통계(계획 5-2절)
- 성공률 + Wilson 95 % 구간(판·수준마다, 학습 seed 를 합친 것과 seed 마다).
- 판 차이(예: A1 − A0)의 95 % 구간: 계층 붓스트랩(학습 seed 를 판 안에서 다시 뽑고, 시험 seed 는 두 판에 같은 것을 다시 뽑음 = 짝 유지), 5,000 번.
- p 값: 짝 순열 검정(시험 seed 마다 두 판의 '학습 seed 평균 성공'을 바꿔 치기), 20,000 번. 수준이 여럿이라 여러 번 비교 — 본 결론은 미리 정한
  주 비교(A1 vs A0, 수준 L084)와 수준 평균('견고성 점수')으로 하고, 나머지 수준은 경향으로 읽는다.
"""
import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

LEVEL_WET = {"L0": 0.0, "L060": 0.60, "L084": 0.837, "L120": 1.20, "L200": 2.00}
PAIRS = [("A1", "A0"), ("A1c", "A0"), ("A1", "A1c"), ("A2", "A1"), ("A2", "A0")]


def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def parse_model(name):
    m = re.match(r"(A[0-9][a-z]?)_([a-z0-9]+)_s(\d+)(?:@(\w+))?$", name)
    if not m:
        return None
    return {"arm": m.group(1), "policy": m.group(2), "train_seed": int(m.group(3)), "step": m.group(4) or "last"}


def ep_metrics(o):
    cut = o.get("cut") or {}
    sl = cut.get("slices") or []
    th = [abs(r["thickness_mm"] - r["plan_mm"]) for r in sl if r.get("separated") and r.get("thickness_mm") is not None and r.get("plan_mm")]
    af = o.get("after") or {}
    ho = o.get("handoff") or {}
    return {"success": bool(o.get("success")), "success_cut": bool(o.get("success_cut")), "success_clean": bool(o.get("success_clean")),
            "slices_separated": cut.get("slices_separated", 0) or 0, "thickness_ok": cut.get("thickness_ok", 0) or 0,
            "thick_err_mm": float(np.mean(th)) if th else math.nan, "cuts_begun": cut.get("cuts_begun", 0) or 0,
            "stuck_at_handoff": len(ho.get("glued") or []), "attached_end": af.get("attached_end", 0) or 0, "taps": af.get("taps", 0) or 0,
            "pieces_off_board": af.get("pieces_off_board", 0) or 0, "handoff": bool(ho.get("done")), "handoff_reason": ho.get("reason"),
            "max_force_n": cut.get("max_force_n", math.nan), "stalls": cut.get("stalls", 0) or 0, "t_s": o.get("t_s", math.nan),
            "held": bool(o.get("held")),
            "sim_blown": bool(cut.get("sim_blown")) or cut.get("reason") == "sim_blown"}  # 11-28: MPM 솔버가 터진 판(실패로 셈, 6절에 따로 셈)


def load_eval(root):
    rows = []
    for d in sorted(Path(root).glob("*/*")):
        if not d.is_dir():
            continue
        model, level = d.parent.name, d.name
        meta = parse_model(model.split("@")[0] + (("@" + model.split("@")[1]) if "@" in model else ""))
        for j in sorted(d.glob("ep_*.json")):
            info = json.loads(j.read_text())
            if info.get("mode") != "policy":
                continue
            r = {"model": model, "level": level, "test_seed": int(info["seed"]), **(meta or {"arm": model, "policy": "-", "train_seed": 0, "step": "-"})}
            r.update(ep_metrics(info["outcome"]))
            rows.append(r)
    return rows


def load_ref(root):
    out = {}
    for d in sorted(Path(root).glob("*")):
        f = d / "manifest.json"
        if not f.exists():
            continue
        man = json.loads(f.read_text())
        eps = man["episodes"]
        out[d.name] = {"n": len(eps), "success": sum(bool(e["accepted"]) for e in eps), "success_cut": sum(bool(e["cut_success"]) for e in eps),
                       "success_clean": sum((e["glued"] == 0) or bool(e.get("unstick_success")) for e in eps),
                       "stuck_mean": round(float(np.mean([e["glued"] for e in eps])), 2) if eps else math.nan,
                       "taps_mean": round(float(np.mean([e["taps"] or 0 for e in eps])), 2) if eps else math.nan,
                       "per_seed": {int(e["seed"]): bool(e["accepted"]) for e in eps}}
    return out


def table(rows, key="success"):
    g = defaultdict(list)
    for r in rows:
        g[(r["arm"], r["policy"], r["level"])].append(r)
    res = {}
    for (arm, pol, lv), rs in sorted(g.items()):
        k = sum(r[key] for r in rs)
        n = len(rs)
        by_seed = defaultdict(list)
        for r in rs:
            by_seed[r["train_seed"]].append(r[key])
        res[(arm, pol, lv)] = {"n": n, "k": k, "rate": round(k / n, 3) if n else math.nan, "ci": wilson(k, n),
                               "by_train_seed": {s: round(float(np.mean(v)), 3) for s, v in sorted(by_seed.items())},
                               "rows": rs}
    return res


def matrix(rows, arm, pol, lv, key):
    """시험 seed × 학습 seed 성공 표(없으면 nan)."""
    rs = [r for r in rows if r["arm"] == arm and r["policy"] == pol and r["level"] == lv]
    ts = sorted({r["test_seed"] for r in rs})
    tr = sorted({r["train_seed"] for r in rs})
    M = np.full((len(ts), len(tr)), np.nan)
    for r in rs:
        M[ts.index(r["test_seed"]), tr.index(r["train_seed"])] = float(r[key])
    return ts, M


def paired_stats(rows, a, b, pol, lv, key="success", n_boot=5000, n_perm=20000, rng=None):
    rng = rng or np.random.default_rng(0)
    ta, Ma = matrix(rows, a, pol, lv, key)
    tb, Mb = matrix(rows, b, pol, lv, key)
    common = sorted(set(ta) & set(tb))
    if not common or Ma.size == 0 or Mb.size == 0:
        return None
    ia, ib = [ta.index(t) for t in common], [tb.index(t) for t in common]
    Ma, Mb = Ma[ia], Mb[ib]
    diff = float(np.nanmean(Ma) - np.nanmean(Mb))
    boots = []
    for _ in range(n_boot):
        rt = rng.integers(0, len(common), len(common))
        ca = rng.integers(0, Ma.shape[1], Ma.shape[1])
        cb = rng.integers(0, Mb.shape[1], Mb.shape[1])
        boots.append(np.nanmean(Ma[rt][:, ca]) - np.nanmean(Mb[rt][:, cb]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    da, db = np.nanmean(Ma, axis=1), np.nanmean(Mb, axis=1)  # 시험 seed 마다 학습 seed 평균
    d = da - db
    obs = abs(float(np.nanmean(d)))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perm = np.abs(np.nanmean(signs * d[None, :], axis=1))
    p = float((np.sum(perm >= obs - 1e-12) + 1) / (n_perm + 1))
    return {"a": a, "b": b, "level": lv, "key": key, "n_test": len(common), "train_seeds": [Ma.shape[1], Mb.shape[1]],
            "diff": round(diff, 3), "ci95": [round(float(lo), 3), round(float(hi), 3)], "p_perm": round(p, 4)}


def robustness(rows, arm, pol, levels, key="success", n_boot=5000, rng=None):
    """수준 평균 성공률(견고성 점수)과 붓스트랩 구간(시험 seed·학습 seed 다시 뽑기, 수준끼리 같은 시험 seed)."""
    rng = rng or np.random.default_rng(1)
    mats = [matrix(rows, arm, pol, lv, key) for lv in levels]
    mats = [(ts, M) for ts, M in mats if M.size]
    if not mats:
        return None
    score = float(np.mean([np.nanmean(M) for _, M in mats]))
    boots = []
    for _ in range(n_boot):
        vals = []
        for ts, M in mats:
            rt = rng.integers(0, M.shape[0], M.shape[0])
            ct = rng.integers(0, M.shape[1], M.shape[1])
            vals.append(np.nanmean(M[rt][:, ct]))
        boots.append(np.mean(vals))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"arm": arm, "policy": pol, "levels": [lv for lv in levels], "score": round(score, 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}


def plot(res_keys, ref, out, levels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, key, title in zip(axs, ("success", "success_cut", "success_clean"), ("전체 성공", "썰기 성공", "칼 깨끗(붙은 편 다 떼어 도마에)")):
        res = res_keys[key]
        arms = sorted({(a, p) for a, p, _ in res})
        x = [LEVEL_WET.get(lv, i) for i, lv in enumerate(levels)]
        for a, p in arms:
            ys = [res.get((a, p, lv), {}).get("rate", np.nan) for lv in levels]
            ci = [res.get((a, p, lv), {}).get("ci", (np.nan, np.nan)) for lv in levels]
            yerr = np.array([[y - c[0] if np.isfinite(y) else 0 for y, c in zip(ys, ci)], [c[1] - y if np.isfinite(y) else 0 for y, c in zip(ys, ci)]])
            ax.errorbar(x, ys, yerr=yerr, marker="o", capsize=3, label=f"{a} ({p})")
        if ref:
            ry = [(ref[lv][key] / ref[lv]["n"]) if lv in ref and ref[lv]["n"] else np.nan for lv in levels]
            ax.plot(x, ry, "k--", marker="x", label="전문가(대본)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lv}\nwet {LEVEL_WET.get(lv, '?')}" for lv in levels], fontsize=8)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(title)
        ax.set_xlabel("시험 접착 세기")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("성공률 (95 % 구간)")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "success_vs_level.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adh", default="Data/adh")
    ap.add_argument("--out", default="Data/adh_results/results")
    ap.add_argument("--levels", default="L0 L060 L084 L120 L200")
    ap.add_argument("--main_level", default="L084")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    levels = a.levels.split()
    rows = load_eval(Path(a.adh) / "eval")
    ref = load_ref(Path(a.adh) / "merged_ref")
    tools = [r for r in rows if r["model"] in ("replay", "hold")]
    rows = [r for r in rows if r["model"] not in ("replay", "hold")]
    res_keys = {k: table(rows, k) for k in ("success", "success_cut", "success_clean")}
    lines = ["# 칼 접착 실험 결과 (analyze.py 가 만듦)", "", f"평가 에피소드 {len(rows)}개(도구 확인 {len(tools)}개 따로), 전문가 기준 수준 {sorted(ref)}", ""]
    lines += ["## 1. 성공률 — 판 × 시험 접착 수준 (k/n, 95 % 구간)", "",
              "| 판 | 정책 | " + " | ".join(f"{lv} (wet {LEVEL_WET.get(lv, '?')})" for lv in levels) + " |", "|---|---|" + "---|" * len(levels)]
    pols = sorted({(r["arm"], r["policy"]) for r in rows})
    for arm, pol in pols:
        cells = []
        for lv in levels:
            c = res_keys["success"].get((arm, pol, lv))
            cells.append(f"{c['k']}/{c['n']} ({c['ci'][0]:.2f}–{c['ci'][1]:.2f})" if c else "—")
        lines.append(f"| {arm} | {pol} | " + " | ".join(cells) + " |")
    if ref:
        lines.append("| 전문가(대본) | — | " + " | ".join(f"{ref[lv]['success']}/{ref[lv]['n']}" if lv in ref else "—" for lv in levels) + " |")
    lines += ["", "전체 성공 = 썰기 성공(편 4장 모두 떨어짐·칸별 두께 ±2 mm·칼 쥠) 그리고 칼 깨끗(끝에 칼에 붙은 편 0·붙었던 편 모두 도마 위).", ""]
    for key, title in (("success_cut", "썰기 성공"), ("success_clean", "칼 깨끗")):
        lines += [f"### {title}", "", "| 판 | 정책 | " + " | ".join(levels) + " |", "|---|---|" + "---|" * len(levels)]
        for arm, pol in pols:
            cells = []
            for lv in levels:
                c = res_keys[key].get((arm, pol, lv))
                cells.append(f"{c['k']}/{c['n']}" if c else "—")
            lines.append(f"| {arm} | {pol} | " + " | ".join(cells) + " |")
        if ref:
            lines.append("| 전문가 | — | " + " | ".join(f"{ref[lv][key]}/{ref[lv]['n']}" if lv in ref else "—" for lv in levels) + " |")
        lines.append("")
    lines += ["## 2. 그 밖의 숫자(평균) — 판 × 수준", "", "| 판 | 정책 | 수준 | 떨어진 편 | 두께 오차 mm | 넘길 때 붙은 편 | 끝에 칼에 남은 편 | 도마 치기 | 도마 밖 조각 | 강체로 넘김 | 시간 s |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for (arm, pol, lv), c in sorted(res_keys["success"].items()):
        rs = c["rows"]
        m = {k: float(np.nanmean([r[k] for r in rs])) for k in ("slices_separated", "thick_err_mm", "stuck_at_handoff", "attached_end", "taps",
                                                               "pieces_off_board", "t_s")}
        m["handoff_rate"] = float(np.mean([r["handoff"] for r in rs]))
        summ[f"{arm}|{pol}|{lv}"] = {k: round(v, 3) for k, v in m.items()}
        lines.append(f"| {arm} | {pol} | {lv} | {m['slices_separated']:.2f} | {m['thick_err_mm']:.2f} | {m['stuck_at_handoff']:.2f} | {m['attached_end']:.2f} | "
                     f"{m['taps']:.2f} | {m['pieces_off_board']:.2f} | {m['handoff_rate']:.2f} | {m['t_s']:.1f} |")
    lines += ["", "## 3. 판 차이 (짝 맞춘 시험 seed, 계층 붓스트랩 95 % 구간, 짝 순열 p)", "",
              "| 비교 | 정책 | 수준 | 지표 | 차이 | 95 % 구간 | p | 시험 seed | 학습 seed(앞·뒤) |", "|---|---|---|---|---|---|---|---|---|"]
    pairs_out = []
    rng = np.random.default_rng(0)
    for pol in sorted({p for _, p in pols}):
        for a_, b_ in PAIRS:
            for lv in levels:
                for key in ("success", "success_cut", "success_clean"):
                    st = paired_stats(rows, a_, b_, pol, lv, key, rng=rng)
                    if st:
                        pairs_out.append(dict(st, policy=pol))
                        star = " **(주 비교)**" if (a_, b_) == ("A1", "A0") and lv == a.main_level and key == "success" else ""
                        lines.append(f"| {a_} − {b_}{star} | {pol} | {lv} | {key} | {st['diff']:+.3f} | {st['ci95'][0]:+.3f} ~ {st['ci95'][1]:+.3f} | "
                                     f"{st['p_perm']:.4f} | {st['n_test']} | {st['train_seeds'][0]}·{st['train_seeds'][1]} |")
    rob = [x for x in (robustness(rows, arm, pol, levels) for arm, pol in pols) if x]
    lines += ["", "## 4. 견고성 점수(수준 평균 성공률, 실제 접착 세기를 모를 때의 기대 성능)", "", "| 판 | 정책 | 점수 | 95 % 구간 |", "|---|---|---|---|"]
    lines += [f"| {r['arm']} | {r['policy']} | {r['score']:.3f} | {r['ci95'][0]:.3f} ~ {r['ci95'][1]:.3f} |" for r in rob]
    if tools:
        lines += ["", "## 5. 평가 도구 확인(replay = 전문가 행동 되돌려주기, hold = 가만히)", "", "| 도구 | 수준 | n | 성공 | 썰기 | 깨끗 | 떨어진 편 | 넘길 때 붙은 편 | 끝에 남은 편 |", "|---|---|---|---|---|---|---|---|---|"]
        g = defaultdict(list)
        for r in tools:
            g[(r["model"], r["level"])].append(r)
        for (mdl, lv), rs in sorted(g.items()):
            lines.append(f"| {mdl} | {lv} | {len(rs)} | {sum(r['success'] for r in rs)} | {sum(r['success_cut'] for r in rs)} | {sum(r['success_clean'] for r in rs)} | "
                         f"{np.mean([r['slices_separated'] for r in rs]):.2f} | {np.mean([r['stuck_at_handoff'] for r in rs]):.2f} | {np.mean([r['attached_end'] for r in rs]):.2f} |")
            if mdl == "replay" and lv in ref:
                same = [ref[lv]["per_seed"].get(r["test_seed"]) == r["success"] for r in rs if r["test_seed"] in ref[lv]["per_seed"]]
                lines.append(f"|  ↳ 전문가와 성공 판정이 같은 seed | {lv} | {len(same)} | {sum(same)} | | | | | |")
    blown = defaultdict(int)  # 11-28 reports/87 시험 2: 솔버 터짐(힘 NaN)은 실패로 세지만, 정책 탓인지(거친 동작) 우연인지 따로 볼 수 있게 칸마다 셈
    for r in rows + list(tools):
        if r.get("sim_blown"):
            blown[(r.get("model", r.get("arm", "?")), r["level"])] += 1
    lines += ["", "## 6. 솔버 터짐 판(실패로 셈 — 많으면 결과를 읽기 전에 원인부터)", ""]
    lines += ([f"- {m_} @ {lv}: {n_}판" for (m_, lv), n_ in sorted(blown.items())] or ["- 없음"])
    (out / "results.md").write_text("\n".join(lines) + "\n")
    js = {"n_eval": len(rows), "levels": levels, "ref": {k: {kk: vv for kk, vv in v.items() if kk != "per_seed"} for k, v in ref.items()},
          "rates": {key: {f"{a_}|{p_}|{lv}": {kk: vv for kk, vv in c.items() if kk != "rows"} for (a_, p_, lv), c in res.items()} for key, res in res_keys.items()},
          "means": summ, "pairs": pairs_out, "robustness": rob}
    (out / "results.json").write_text(json.dumps(js, indent=1, ensure_ascii=False, default=float))
    if rows:
        try:
            plot(res_keys, ref, out, levels)
        except Exception as e:  # noqa: BLE001
            print("그림 실패:", e)
    print("\n".join(lines[:40]))
    print(f"\n→ {out / 'results.md'}, results.json" + (", success_vs_level.png" if rows else ""))


if __name__ == "__main__":
    main()
