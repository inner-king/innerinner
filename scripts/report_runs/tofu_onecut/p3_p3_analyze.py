# SPDX-License-Identifier: Apache-2.0
"""Verdict of proposal 3 (p3/plan_ko.md, md5 a8a6ef90ef1367138ff1145d8f1294df, written before the run): the image ACT
retrained on DART-style demonstrations (sideways execution noise in the two recorded approaches, clean labels), training
seeds 0-2, served with n_action_steps 10 and 5. Per training seed and n: basic success, stalls, cut lines, depth
(eval_summary_p3.json) and the cut-position slopes with position/position.py's functions; the three seeds pooled and
resampled by evaluation seed for rule R1. Rules R1-R3 per n (the P2 rules); figure ../figs/fig11_p3.png next to P2.
A copy of p2/p2_analyze.py with the inputs, the comparison (P2 instead of D1) and the reading sentences changed.
P3_DIRS / P3_SUMMARY / P3_OUT override the inputs and outputs (dry runs only).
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

D = Path("<LOGS>/final_veg/policy_design/p3")
OUT = Path(os.environ.get("P3_OUT", str(D)))
FIG = OUT / "fig11_p3.png" if os.environ.get("P3_OUT") else Path("<LOGS>/final_veg/policy_design/figs/fig11_p3.png")
SUMMARY = Path(os.environ.get("P3_SUMMARY", str(D / "eval_summary_p3.json")))
NS, SEEDS = (10, 5), (0, 1, 2)
DIRS = json.loads(os.environ.get("P3_DIRS", "null")) or {f"{n}/{k}": f"merged_p3n{n}_image_s{k}" for n in NS for k in SEEDS}
GOAL, EFFECT_LINE, BASIC_MIN, MIN_LINES, FIT_MIN, SD_MAX = (-0.5, 2.0), -2.55, 45, 40, 8, 10.0
summ = json.loads(SUMMARY.read_text())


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


# P3 first: position.py's module-level generator then draws the P3 resamples in the same order as a P3-only run would
per = {}
for n in NS:
    rows_n = []
    for k in SEEDS:
        rows, c = cell(DIRS[f"{n}/{k}"], srow("P3", n, k))
        per[f"{n}/{k}"] = c
        rows_n += rows
    per[f"{n}/pooled"] = pooled(rows_n)
# the comparison basis as P2 reported it (p2/verdict_p2.json): recomputing it here would draw other bootstrap
# resamples from position.py's module-level generator, and the figure would disagree with the P2 report in the last digit
p2 = json.loads(Path(os.environ.get("P3_P2_VERDICT", str(D.parent / "p2/verdict_p2.json"))).read_text())["per"]

verdict = dict(per=per, p2=p2)
for n in NS:
    cs = [per[f"{n}/{k}"] for k in SEEDS]
    pool = per[f"{n}/pooled"]
    r1 = bool(all(c["cut_lines"] >= MIN_LINES for c in cs) and np.isfinite(pool["b_s_ci"][0]) and pool["b_s_ci"][0] > -0.5
              and pool["v0_sd"] <= SD_MAX)
    r2 = bool(all(GOAL[0] <= c["edge_med"] <= GOAL[1] and c["edge_ci"][0] > EFFECT_LINE for c in cs))
    r3 = bool(r1 and r2 and all(c["basic"] >= BASIC_MIN for c in cs))
    verdict[f"n{n}"] = dict(R1_position=r1, R2_depth=r2, R3_candidate=r3)
a, b = verdict["n10"], verdict["n5"]
verdict["reading"] = ("DART식 데모가 자리 실패를 고침" + (" · n 10 채택 후보" if a["R3_candidate"] else "") if a["R1_position"] else
                      "데모 잡음과 짧은 실행이 함께 필요" + (" · n 5 채택 후보" if b["R3_candidate"] else "") if b["R1_position"] else
                      "DART식 데모로도 자리가 고쳐지지 않음")
if not (a["R2_depth"] and b["R2_depth"]):
    verdict["reading"] = "깊이가 깨짐(R2) · " + verdict["reading"]
verdict["limit"] = "생성기도 P2와 다름(regrasp 고친 뒤, 칼 변환 episode): 원인을 잡음 하나로 확정하지 않음"
(OUT / "verdict_p3.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1))
print(json.dumps({k: verdict[k] for k in ("n10", "n5", "reading", "limit")}, ensure_ascii=False))
for name, src in (("P3", per), ("P2", p2)):
    for key in [f"{n}/{k}" for n in NS for k in list(SEEDS) + ["pooled"]]:
        c = src.get(key)
        if c is None:
            continue
        extra = "" if key.endswith("pooled") else (f"basic {c['basic']}/50 stalls {c['stalls']} edge {c['edge_med']:+.2f} "
                                                  f"{np.round(c['edge_ci'], 2).tolist()} ")
        print(f"{name} n{key}: {extra}lines {c['cut_lines']} b_s {c['b_s']:+.2f} {np.round(c['b_s_ci'], 2).tolist()} "
              f"b_j {c['b_j']:+.2f} v0 sd {c['v0_sd']:.1f}")

for name in ("Noto Sans CJK KR", "Noto Sans CJK JP"):
    try:
        plt.rcParams["font.family"] = fm.FontProperties(fname=fm.findfont(name, fallback_to_default=False)).get_name()
        break
    except Exception:
        continue
INK, INK2, MUTED, GRID, SURF, C_P2, C_P3 = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb", "#8a8984", "#1baf7a"
cols = [(n, k) for n in NS for k in SEEDS]
x = np.arange(len(cols))
fig, axs = plt.subplots(1, 3, figsize=(14, 4.8), dpi=150, gridspec_kw=dict(wspace=0.3))
fig.patch.set_facecolor(SURF)
box = dict(facecolor=SURF, edgecolor="none", pad=0.6)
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


def pair(ax, i, key, field, ci=None):  # P2 (grey, left) and P3 (green, right) at one column
    out = []
    for dx, src, c in ((-0.15, p2, C_P2), (0.15, per, C_P3)):
        v = src.get(key)
        if v is None or not np.isfinite(v[field]):
            continue
        if ci:
            ax.plot([i + dx] * 2, v[ci], color=c, lw=2)
        ax.plot([i + dx], [v[field]], "o", ms=7, color=c, markeredgecolor=SURF, markeredgewidth=1.5)
        out.append(v[field])
    return out


a = axs[0]
for i, (n, k) in enumerate(cols):
    key = f"{n}/{k}"
    for dx, src, c in ((-0.18, p2, C_P2), (0.18, per, C_P3)):
        v = src.get(key)
        if v is None:
            continue
        a.bar(i + dx, v["basic"], width=0.34, color=c)
        a.text(i + dx, v["basic"] + 1.0, str(v["basic"]), ha="center", fontsize=7.5, color=INK, bbox=box)
a.axhline(BASIC_MIN, color=INK2, lw=1.0, ls=(0, (4, 3)))
a.set_ylim(0, 58)
a.set_ylabel("기본 성공 (50개 중)", fontsize=9, color=INK)
a.set_title("기본 성공 (회색 P2, 초록 P3, 점선 45)", fontsize=10.5, color=INK, loc="left")
a = axs[1]
for i, (n, k) in enumerate(cols):
    if not pair(a, i, f"{n}/{k}", "b_s", "b_s_ci") or not np.isfinite(per[f"{n}/{k}"]["b_s"]):
        a.text(i + 0.15, -1.2, f"자른 선\n{per[f'{n}/{k}']['cut_lines']}개", fontsize=7, color=INK2, ha="center")
for j, n in enumerate(NS):  # the pooled slopes that rule R1 reads
    for row, (name, src) in enumerate((("P3", per), ("P2", p2))):
        p = src.get(f"{n}/pooled")
        if p is None:
            continue
        a.text(3 * j + 1, 0.46 - 0.13 * row, f"{name} 합친 b_s {p['b_s']:+.2f} [{p['b_s_ci'][0]:+.2f}, {p['b_s_ci'][1]:+.2f}]",
               fontsize=7.5, color=INK if name == "P3" else INK2, ha="center", va="top", bbox=box)
a.axhline(-1, color=INK, lw=1.0)
a.axhline(0, color=INK2, lw=1.0, ls=(0, (4, 3)))
a.axhline(-0.5, color=MUTED, lw=0.8, ls=":")
a.set_ylim(-1.3, 0.5)
a.set_ylabel("자리 기울기 b_s (−1 무시, 0 따라감)", fontsize=9, color=INK)
a.set_title("두부 이동을 따라가나 (점선 −0.5 = R1 선)", fontsize=10.5, color=INK, loc="left")
a = axs[2]
a.axhspan(*GOAL, color="#ecebe7", zorder=0)
for i, (n, k) in enumerate(cols):
    for dx, src, c in ((-0.15, p2, C_P2), (0.15, per, C_P3)):
        v = src.get(f"{n}/{k}")
        if v is None:
            continue
        if v["edge_med"] > 4.0:  # off the chart: the knife mostly never came down
            a.plot([i + dx], [4.05], "^", ms=8, color=c, clip_on=False)
        else:
            a.plot([i + dx] * 2, v["edge_ci"], color=c, lw=2)
            a.plot([i + dx], [v["edge_med"]], "o", ms=7, color=c, markeredgecolor=SURF, markeredgewidth=1.5)
a.axhline(0.94, color=INK, lw=1.0)
a.set_ylim(-1.0, 4.2)
a.set_ylabel("날 최저 높이 중앙값: 두부 바닥 위 mm", fontsize=9, color=INK)
a.set_title("깊이 (회색 띠 = 목표, 선 = 전문가 +0.94)", fontsize=10.5, color=INK, loc="left")
fig.text(0.01, 0.01, "비교 기준: P2(같은 시드 0~179, 잡음 없는 옛 생성기 데모, 같은 학습·평가), 평가 시드 1000~1049, 같은 배치·장치·러너, 두부 3.0 cm. "
         "P3 데모는 생성기도 다름(regrasp 고친 뒤). 구간 = 평가 시드 부트스트랩 95 %. [측정]", fontsize=7.5, color=INK2)
fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.2)
fig.savefig(FIG, facecolor=SURF)
print(FIG)
