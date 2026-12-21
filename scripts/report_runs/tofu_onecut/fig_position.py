# SPDX-License-Identifier: Apache-2.0
"""Figure of the cut-position analysis (plan_ko.md; numbers from position.py's episodes.json, demo moves recomputed here).
(가) the cut line's offset v0 against the tofu's drawn shift along the split axis (pre-registered); (나) v0 against the
knife's start jitter minus the tofu shift, with C1 (re-predicts every tick) next to the chunked policies (exploratory);
(다) the geometric smaller share against the measured one (the measurement check); (라) the demos' sideways hand move
along the split axis before and after tick 5, the first frame the datasets keep (exploratory).
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

P = Path("<LOGS>/final_veg/policy_design/position")
OUT = Path("<LOGS>/final_veg/policy_design/figs/fig6_cut_position.png")
for name in ("Noto Sans CJK KR", "Noto Sans CJK JP"):
    try:
        plt.rcParams["font.family"] = fm.FontProperties(fname=fm.findfont(name, fallback_to_default=False)).get_name()
        break
    except Exception:
        continue
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
COL = {"기준": "#2a78d6", "D3": "#eb6834", "D1": "#1baf7a", "C1": "#eda100"}

rows = json.loads((P / "episodes.json").read_text())
moves = json.loads((P / "demo_moves.json").read_text())
main = [r for r in rows if r["setting"].split()[0] in ("기준", "D3", "D1") and math.isfinite(r["v0_mm"])]
c1 = [r for r in rows if r["setting"].startswith("C1") and math.isfinite(r["v0_mm"])]

fig, axs = plt.subplots(2, 2, figsize=(12.5, 9.6), dpi=150)
fig.patch.set_facecolor(SURF)
for a in axs.flat:
    a.set_facecolor(SURF)
    a.grid(color=GRID, lw=0.8)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(MUTED)
    a.tick_params(colors=INK2, labelsize=8.5)


def dots(ax, rs, xkey, color, label, size=16):
    ok = [r for r in rs if r["basic"]]
    bad = [r for r in rs if not r["basic"]]
    ax.scatter([xkey(r) for r in ok], [r["v0_mm"] for r in ok], s=size, color=color, edgecolor=SURF, lw=0.6, label=label, zorder=3)
    ax.scatter([xkey(r) for r in bad], [r["v0_mm"] for r in bad], s=size + 18, facecolor=SURF, edgecolor=color, lw=1.6, zorder=4)


ax = axs[0, 0]
for g in ("기준", "D3", "D1"):
    dots(ax, [r for r in main if r["setting"].startswith(g)], lambda r: r["s_y_mm"], COL[g], g)
x = np.array([-25, 25])
ax.plot(x, 0 * x, color=INK2, lw=1.2, ls=(0, (4, 3)))
ax.plot(x, -x, color=INK, lw=1.2)
ax.text(24, 1.5, "기울기 0: 두부를 따라감", fontsize=8.5, color=INK2, ha="right", bbox=dict(facecolor=SURF, edgecolor="none", pad=1.0), zorder=5)
ax.text(-24, -22, "기울기 −1: 두부를 무시함", fontsize=8.5, color=INK, ha="left", bbox=dict(facecolor=SURF, edgecolor="none", pad=1.0), zorder=5)
ax.axhspan(-27.6, 27.6, color="#ecebe7", zorder=0)
ax.set_xlabel("두부 이동의 나눔 방향 성분 s_y (mm)", fontsize=9.5, color=INK)
ax.set_ylabel("자른 선의 비켜남 v0 (mm)", fontsize=9.5, color=INK)
ax.set_title("(가) 자른 자리와 두부 이동 (주 설정 9개, 450개)", fontsize=10.5, color=INK, loc="left")
ax.legend(fontsize=8.5, frameon=False, loc="lower left", labelcolor=INK)

ax = axs[0, 1]
for g in ("기준", "D3", "D1"):
    dots(ax, [r for r in main if r["setting"].startswith(g)], lambda r: r["j_y_mm"] - r["s_y_mm"], COL[g], g, size=10)
dots(ax, c1, lambda r: r["j_y_mm"] - r["s_y_mm"], COL["C1"], "C1(매 틱 다시 예측)", size=22)
x = np.array([-45, 45])
ax.plot(x, x, color=INK, lw=1.2)
ax.plot(x, 0 * x, color=INK2, lw=1.2, ls=(0, (4, 3)))
ax.text(44, 41, "기울기 1: 시작 자리를 지킴", fontsize=8.5, color=INK, ha="right", bbox=dict(facecolor=SURF, edgecolor="none", pad=1.0), zorder=5)
ax.axhspan(-27.6, 27.6, color="#ecebe7", zorder=0)
ax.set_xlabel("칼 시작 흔들림 − 두부 이동, 나눔 방향 (j_y − s_y, mm)", fontsize=9.5, color=INK)
ax.set_ylabel("자른 선의 비켜남 v0 (mm)", fontsize=9.5, color=INK)
ax.set_title("(나) 탐색: 시작 자리를 지키나 (C1과 비교)", fontsize=10.5, color=INK, loc="left")
ax.legend(fontsize=8.5, frameon=False, loc="upper left", labelcolor=INK)

ax = axs[1, 0]
ok = [r for r in main if r["cut"]]
for g in ("기준", "D3", "D1"):
    rs = [r for r in ok if r["setting"].startswith(g)]
    ax.scatter([r["f_geom"] for r in rs], [r["frac"] for r in rs], s=12, color=COL[g], edgecolor=SURF, lw=0.5, label=g, zorder=3)
ax.plot([0, 0.5], [0, 0.5], color=INK, lw=1.0)
ax.axhline(0.2, color=INK2, lw=1.0, ls=(0, (4, 3)))
ax.text(0.01, 0.205, "기본 성공 하한 20 %", fontsize=8.5, color=INK2, va="bottom")
ax.set_xlim(0, 0.52)
ax.set_ylim(0, 0.52)
ax.set_xlabel("기하로 본 작은 조각 비율 f_geom = 0.5 − |v0| / W_y", fontsize=9.5, color=INK)
ax.set_ylabel("실제 작은 조각 비율", fontsize=9.5, color=INK)
ax.set_title("(다) 측정 확인: 자른 자리가 조각 비율을 정함", fontsize=10.5, color=INK, loc="left")
ax.legend(fontsize=8.5, frameon=False, loc="lower right", labelcolor=INK)

ax = axs[1, 1]
bins = np.arange(-90, 91, 6)
ax.hist(moves["pre"], bins=bins, color=COL["기준"], alpha=0.85, label="틱 0→5 (데이터셋에서 빠짐)", zorder=3)
ax.hist(moves["post"], bins=bins, color=COL["D3"], alpha=0.85, label="틱 5→자르는 순간 (데이터셋에 있음)", zorder=3)
ax.set_xlabel("시연에서 손이 나눔 방향으로 움직인 거리 (mm)", fontsize=9.5, color=INK)
ax.set_ylabel("시연 수 (180개)", fontsize=9.5, color=INK)
ax.set_title("(라) 탐색: 시연의 옆 맞춤은 처음 5틱에 끝남", fontsize=10.5, color=INK, loc="left")
ax.legend(fontsize=8.5, frameon=False, loc="upper left", labelcolor=INK)
pre, post = np.array(moves["pre"]), np.array(moves["post"])
ax.text(0.98, 0.95, f"표준편차: 0→5 {pre.std():.1f} mm, 5→자름 {post.std():.1f} mm", transform=ax.transAxes, ha="right",
        va="top", fontsize=8.5, color=INK2)

fig.text(0.01, 0.008, "비교 기준: (나) LiDAR 주방, 평가 시드 1000~1049(설정끼리 같은 무작위 값), 두부 3.0 cm. 속 빈 점 = 기본 성공 실패. 회색 띠 = |v0| < 27.6 mm(작은 조각 20 % 이상). "
         "전문가는 같은 50개 시드를 모두 정확히 반으로 잘랐어요(0.5). [측정]", fontsize=7.5, color=INK2)
fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.08, hspace=0.32, wspace=0.22)
fig.savefig(OUT, facecolor=SURF)
print(OUT)
