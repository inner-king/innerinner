# SPDX-License-Identifier: Apache-2.0
"""Verdict of proposal 4, the control C0 (p4/plan_ko.md v2, md5 183a4035ba33c70845f8837920f617f7, written before the run).
1. C0 itself: rules R1-R3 per n, computed as p3/p3_analyze.py does (position.py, evaluation-seed bootstrap).
2. Attribution, n = 10 the reading and n = 5 written only: paired bootstrap over evaluation seeds (one draw of the 50 seeds
   used for P2, C0 and P3 alike, all three training seeds' episodes of each drawn seed), pooled b_s by position.fit_v0,
   10,000 draws, rng 20261104; D_N = b_s(P3) - b_s(C0), D_G = b_s(C0) - b_s(P2); cases G / B1 / B2 / N / U of the plan.
3. Report only (v2): per-training-seed b_s and the signs of D_N,k and D_G,k; point estimates and intervals of both D;
   the shares D/(P3 - P2) as point estimates; b_j deltas.
P2 and P3 cell numbers are read from their verdicts (p2/verdict_p2.json, p3/verdict_p3.json), the episodes from evals_lidar.
P4_DIRS / P4_SUMMARY / P4_OUT override the C0 inputs and the outputs (dry runs only). Figure ../figs/fig12_p4.png.
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "<LOGS>/final_veg/policy_design/position")
import position as P  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

PD = Path("<LOGS>/final_veg/policy_design")
D = PD / "p4"
OUT = Path(os.environ.get("P4_OUT", str(D)))
FIG = OUT / "fig12_p4.png" if os.environ.get("P4_OUT") else PD / "figs/fig12_p4.png"
SUMMARY = Path(os.environ.get("P4_SUMMARY", str(D / "eval_summary_p4.json")))
NS, SEEDS = (10, 5), (0, 1, 2)
DIRS = json.loads(os.environ.get("P4_DIRS", "null")) or {f"{n}/{k}": f"merged_c0n{n}_image_s{k}" for n in NS for k in SEEDS}
P2_DIRS = {f"{n}/{k}": f"merged_p2n{n}_image_s{k}" for n in NS for k in SEEDS}
P3_DIRS = {f"{n}/{k}": f"merged_p3n{n}_image_s{k}" for n in NS for k in SEEDS}
GOAL, EFFECT_LINE, BASIC_MIN, MIN_LINES, FIT_MIN, SD_MAX = (-0.5, 2.0), -2.55, 45, 40, 8, 10.0
N_PAIRED, RNG_SEED = 10000, 20261104
summ = json.loads(SUMMARY.read_text())
p2v = json.loads((PD / "p2/verdict_p2.json").read_text())["per"]
p3v = json.loads((PD / "p3/verdict_p3.json").read_text())["per"]


def srow(method, n, k):  # labels have no "=": eval_summary.py splits each argument at the first "="
    return summ.get(f"(나) 이미지 ACT 시드 {k}, {method} n{n}")


def safe_boot(rows):
    def f(rs):
        try:
            return P.fit_v0(rs)
        except Exception:
            return np.full(4, np.nan)
    if sum(math.isfinite(r["v0_mm"]) for r in rows) < FIT_MIN:
        return (np.full(4, np.nan),) * 3
    return P.boot_by_seed(rows, f)


def cell(dirname, s):
    rows = P.load({dirname: dirname})
    lines = [r for r in rows if math.isfinite(r["v0_mm"])]
    stalls = sum(1 for p in sorted((P.E / dirname).glob("ep_*.json")) if json.loads(p.read_text())["outcome"]["n_cuts"] == 0)
    est, lo, hi = safe_boot(rows)
    return rows, dict(n_episodes=len(rows), basic=int(s["basic"]), stalls=stalls, cut_lines=len(lines),
                      edge_med=s["edge"]["median"], edge_ci=s["edge"]["median_boot95"],
                      b_s=float(est[1]), b_s_ci=[float(lo[1]), float(hi[1])], b_j=float(est[3]),
                      v0_sd=float(np.std([r["v0_mm"] for r in lines])) if lines else math.nan)


def pooled(rows):
    est, lo, hi = safe_boot(rows)
    lines = [r for r in rows if math.isfinite(r["v0_mm"])]
    return dict(b_s=float(est[1]), b_s_ci=[float(lo[1]), float(hi[1])], b_j=float(est[3]),
                v0_sd=float(np.std([r["v0_mm"] for r in lines])) if lines else math.nan, cut_lines=len(lines))


def fit_bs_bj(rows):
    ok = [r for r in rows if math.isfinite(r["v0_mm"])]
    if len(ok) < FIT_MIN:
        return math.nan, math.nan
    c = P.fit_v0(ok)
    return float(c[1]), float(c[3])


# 1. C0 cells, first, in p3_analyze's order (position.py's module-level generator draws the same sequence as there)
per, rows_c0 = {}, {}
for n in NS:
    rn = []
    for k in SEEDS:
        rows, c = cell(DIRS[f"{n}/{k}"], srow("C0", n, k))
        per[f"{n}/{k}"] = c
        rn += rows
    per[f"{n}/pooled"] = pooled(rn)
    rows_c0[n] = rn
verdict = dict(per=per)
for n in NS:
    cs = [per[f"{n}/{k}"] for k in SEEDS]
    pool = per[f"{n}/pooled"]
    r1 = bool(all(c["cut_lines"] >= MIN_LINES for c in cs) and np.isfinite(pool["b_s_ci"][0]) and pool["b_s_ci"][0] > -0.5
              and pool["v0_sd"] <= SD_MAX)
    r2 = bool(all(GOAL[0] <= c["edge_med"] <= GOAL[1] and c["edge_ci"][0] > EFFECT_LINE for c in cs))
    r3 = bool(r1 and r2 and all(c["basic"] >= BASIC_MIN for c in cs))
    verdict[f"n{n}"] = dict(R1_position=r1, R2_depth=r2, R3_candidate=r3)

# 2. attribution: paired bootstrap over evaluation seeds
READ = {"G": "개선의 주된 원인은 생성기 수정이에요. 잡음의 추가 효과를 찾지 못했어요.",
        "B1": "둘 다 기여해요. 생성기 수정만으로 자리 기준을 넘고, 잡음이 자리 추종을 더 올려요.",
        "B2": "둘 다 기여해요. 생성기 수정이 P2보다 낫게 하고, 자리 기준은 잡음이 넘겨요.",
        "N": "DART 잡음이 필요해요. 생성기 수정만으로는 P2보다 나아진 것을 찾지 못했어요.",
        "U": "가르지 못해요. C0가 자리 기준은 못 넘었지만 P3와의 b_s 차이도 가르지 못했어요."}
rng = np.random.default_rng(RNG_SEED)
att = {}
for n in NS:
    rows = {"P2": [r for k in SEEDS for r in P.load({P2_DIRS[f'{n}/{k}']: P2_DIRS[f'{n}/{k}']})],
            "C0": rows_c0[n],
            "P3": [r for k in SEEDS for r in P.load({P3_DIRS[f'{n}/{k}']: P3_DIRS[f'{n}/{k}']})]}
    seeds = sorted({r["seed"] for r in rows["P3"]})
    by = {m: {s: [r for r in rs if r["seed"] == s] for s in seeds} for m, rs in rows.items()}
    point = {m: fit_bs_bj(rs) for m, rs in rows.items()}
    reps = []
    for _ in range(N_PAIRED):
        pick = rng.choice(seeds, len(seeds), replace=True)
        reps.append([v for m in ("P2", "C0", "P3") for v in fit_bs_bj([r for s in pick for r in by[m][s]])])
    reps = np.array(reps)  # columns: P2 b_s, P2 b_j, C0 b_s, C0 b_j, P3 b_s, P3 b_j
    dn, dg = reps[:, 4] - reps[:, 2], reps[:, 2] - reps[:, 0]
    dn_j, dg_j = reps[:, 5] - reps[:, 3], reps[:, 3] - reps[:, 1]
    ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]
    DN, DG = point["P3"][0] - point["C0"][0], point["C0"][0] - point["P2"][0]
    total = point["P3"][0] - point["P2"][0]
    a = dict(b_s=dict(P2=point["P2"][0], C0=point["C0"][0], P3=point["P3"][0]),
             D_N=DN, D_N_ci=ci(dn), D_G=DG, D_G_ci=ci(dg), total=total,
             share_generator=DG / total if total else math.nan, share_noise=DN / total if total else math.nan,
             b_j=dict(P2=point["P2"][1], C0=point["C0"][1], P3=point["P3"][1]),
             D_N_bj=point["P3"][1] - point["C0"][1], D_N_bj_ci=ci(dn_j), D_G_bj=point["C0"][1] - point["P2"][1], D_G_bj_ci=ci(dg_j))
    r1 = verdict[f"n{n}"]["R1_position"]
    if r1:
        case = "G" if a["D_N_ci"][0] <= 0 else "B1"
    else:
        case = "U" if a["D_N_ci"][0] <= 0 else ("B2" if a["D_G_ci"][0] > 0 else "N")
    reading = READ[case]
    if case in ("G", "B1") and a["D_G_ci"][0] <= 0:
        reading += " 생성기 몫 자체는 가르지 못했어요."
    # report only: per-training-seed slopes and the signs of the per-seed deltas (same index k)
    seed_bs = {"P2": [p2v[f"{n}/{k}"]["b_s"] for k in SEEDS], "C0": [per[f"{n}/{k}"]["b_s"] for k in SEEDS],
               "P3": [p3v[f"{n}/{k}"]["b_s"] for k in SEEDS]}
    sn = [int(np.sign(seed_bs["P3"][k] - seed_bs["C0"][k])) for k in SEEDS]
    sg = [int(np.sign(seed_bs["C0"][k] - seed_bs["P2"][k])) for k in SEEDS]
    spread = len(set(sn)) > 1 or len(set(sg)) > 1
    if spread:
        reading += " 학습 시드 간 퍼짐이 커요."
    a.update(case=case, reading=reading, seed_b_s=seed_bs, seed_sign_D_N=sn, seed_sign_D_G=sg, seed_spread=spread)
    att[f"n{n}"] = a
if att["n5"]["case"] != att["n10"]["case"]:
    att["n5_note"] = f"n = 5의 분류({att['n5']['case']})가 n = 10({att['n10']['case']})과 달라요. 읽기는 n = 10을 따라요."
verdict["attribution"] = att
verdict["note_intervals"] = "구간은 평가 시드 표본 오차만 반영해요. 학습 시드 사이의 퍼짐은 들어 있지 않아요."
verdict["note_shares"] = "몫은 전체 효과(P3 - P2)가 클 때만 뜻이 있어요. 점추정만 적어요."
(OUT / "verdict_p4.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1))
print(json.dumps({k: verdict[k] for k in ("n10", "n5")}, ensure_ascii=False))
for n in NS:
    a = att[f"n{n}"]
    print(f"n{n}: case {a['case']} | b_s P2 {a['b_s']['P2']:+.3f} C0 {a['b_s']['C0']:+.3f} P3 {a['b_s']['P3']:+.3f} | "
          f"D_N {a['D_N']:+.3f} {np.round(a['D_N_ci'], 3).tolist()} D_G {a['D_G']:+.3f} {np.round(a['D_G_ci'], 3).tolist()} | "
          f"shares gen {a['share_generator']:.2f} noise {a['share_noise']:.2f} | signs N {a['seed_sign_D_N']} G {a['seed_sign_D_G']}")
    print("   ", a["reading"])
if "n5_note" in att:
    print(att["n5_note"])
for key in [f"{n}/{k}" for n in NS for k in list(SEEDS) + ["pooled"]]:
    c = per[key]
    extra = "" if key.endswith("pooled") else (f"basic {c['basic']}/50 stalls {c['stalls']} edge {c['edge_med']:+.2f} "
                                              f"{np.round(c['edge_ci'], 2).tolist()} ")
    print(f"C0 n{key}: {extra}lines {c['cut_lines']} b_s {c['b_s']:+.2f} {np.round(c['b_s_ci'], 2).tolist()} "
          f"b_j {c['b_j']:+.2f} v0 sd {c['v0_sd']:.1f}")

# figure: P2 grey, C0 blue, P3 green at each column
for name in ("Noto Sans CJK KR", "Noto Sans CJK JP"):
    try:
        plt.rcParams["font.family"] = fm.FontProperties(fname=fm.findfont(name, fallback_to_default=False)).get_name()
        break
    except Exception:
        continue
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
SRC = (("P2", p2v, "#8a8984"), ("C0", per, "#3a6ea5"), ("P3", p3v, "#1baf7a"))
DX = (-0.24, 0.0, 0.24)
cols = [(n, k) for n in NS for k in SEEDS]
x = np.arange(len(cols))
fig, axs = plt.subplots(1, 3, figsize=(15, 4.9), dpi=150, gridspec_kw=dict(wspace=0.3))
fig.patch.set_facecolor(SURF)
box = dict(facecolor=SURF, edgecolor="none", pad=0.5)
for ax in axs:
    ax.set_facecolor(SURF)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"n{n}\n시드 {k}" for n, k in cols])
    ax.set_xlim(-0.6, len(cols) - 0.4)
    ax.axvline(2.5, color=MUTED, lw=0.8)
a = axs[0]
for i, (n, k) in enumerate(cols):
    for dx, (name, src, c) in zip(DX, SRC):
        v = src.get(f"{n}/{k}")
        if v is None:
            continue
        a.bar(i + dx, v["basic"], width=0.22, color=c)
        a.text(i + dx, v["basic"] + 1.0, str(v["basic"]), ha="center", fontsize=6.5, color=INK, bbox=box)
a.axhline(BASIC_MIN, color=INK2, lw=1.0, ls=(0, (4, 3)))
a.set_ylim(0, 58)
a.set_ylabel("기본 성공 (50개 중)", fontsize=9, color=INK)
a.set_title("기본 성공 (회색 P2, 파랑 C0, 초록 P3, 점선 45)", fontsize=10.5, color=INK, loc="left")
a = axs[1]
for i, (n, k) in enumerate(cols):
    for dx, (name, src, c) in zip(DX, SRC):
        v = src.get(f"{n}/{k}")
        if v is None or not np.isfinite(v["b_s"]):
            continue
        a.plot([i + dx] * 2, v["b_s_ci"], color=c, lw=2)
        a.plot([i + dx], [v["b_s"]], "o", ms=6, color=c, markeredgecolor=SURF, markeredgewidth=1.2)
for j, n in enumerate(NS):
    at = att[f"n{n}"]
    a.text(3 * j + 1, 0.47, f"Δ잡음 {at['D_N']:+.2f} [{at['D_N_ci'][0]:+.2f}, {at['D_N_ci'][1]:+.2f}]", fontsize=7.5,
           color=INK, ha="center", va="top", bbox=box)
    a.text(3 * j + 1, 0.34, f"Δ생성기 {at['D_G']:+.2f} [{at['D_G_ci'][0]:+.2f}, {at['D_G_ci'][1]:+.2f}] · {at['case']}",
           fontsize=7.5, color=INK2, ha="center", va="top", bbox=box)
a.axhline(-1, color=INK, lw=1.0)
a.axhline(0, color=INK2, lw=1.0, ls=(0, (4, 3)))
a.axhline(-0.5, color=MUTED, lw=0.8, ls=":")
a.set_ylim(-1.3, 0.5)
a.set_ylabel("자리 기울기 b_s (−1 무시, 0 따라감)", fontsize=9, color=INK)
a.set_title("두부 이동을 따라가나 (점선 −0.5 = R1 선)", fontsize=10.5, color=INK, loc="left")
a = axs[2]
a.axhspan(*GOAL, color="#ecebe7", zorder=0)
for i, (n, k) in enumerate(cols):
    for dx, (name, src, c) in zip(DX, SRC):
        v = src.get(f"{n}/{k}")
        if v is None:
            continue
        if v["edge_med"] > 4.0:
            a.plot([i + dx], [4.05], "^", ms=7, color=c, clip_on=False)
        else:
            a.plot([i + dx] * 2, v["edge_ci"], color=c, lw=2)
            a.plot([i + dx], [v["edge_med"]], "o", ms=6, color=c, markeredgecolor=SURF, markeredgewidth=1.2)
a.axhline(0.94, color=INK, lw=1.0)
a.set_ylim(-1.0, 4.2)
a.set_ylabel("날 최저 높이 중앙값: 두부 바닥 위 mm", fontsize=9, color=INK)
a.set_title("깊이 (회색 띠 = 목표, 선 = 전문가 +0.94)", fontsize=10.5, color=INK, loc="left")
fig.text(0.01, 0.01, "비교 기준: P2(옛 생성기, 잡음 없음), C0(새 생성기 5b05fe3, 잡음 없음), P3(새 생성기, DART 잡음 10 mm). 같은 시드 0~179, 같은 학습·평가, "
         "평가 시드 1000~1049, 두부 3.0 cm. Δ = 합친 b_s 차이, 구간 = 평가 시드 짝 부트스트랩 95 %(학습 시드 퍼짐은 안 들어감). [측정]",
         fontsize=7.3, color=INK2)
fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.2)
fig.savefig(FIG, facecolor=SURF)
print(FIG)
