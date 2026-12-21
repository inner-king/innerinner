# Figure 6 for the final report: knife force by food (Jiwoo's r65 table,
# teammate/food-cutting 35ca8dd docs/FOOD_CUTTING_PROGRESS_ko.md, section "칼 힘 한계").
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "NotoSansCJK" in f: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 9, "axes.unicode_minus": False})
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
C_RES, C_PRESS, C_SAW = "#257de0", "#f47230", "#00b894"

# name, max force pressing only without limit (N), depth reached with 18.6 N pressing (%), sawing (%)
rows = [("당근", 40.2, 31, 100), ("양파(반쪽)", 38.3, 51, 100), ("감자", 35.9, 23, 100),
        ("애호박", 18.4, 100, 100), ("마늘", 17.9, 100, 100), ("오이", 13.2, 100, 100), ("대파", 6.1, 100, 100)]
n = len(rows)
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.4), dpi=220, gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.42})
ys = list(range(n))
# (a) max resistance
a.axvspan(12.1, 18.6, color="#d9d9d9", alpha=0.6, lw=0, zorder=0)
a.text(19.3, 6.0, "회색 띠: ElRobot이 아래로 낼 수 있는 힘\n(계산값 12.1–18.6 N)", ha="left", va="center", color=TXT2, fontsize=7.5)
for y, (nm, f, *_ ) in zip(ys, rows):
    a.barh(y, f, height=0.56, color=C_RES, zorder=2)
    a.text(f + 0.8, y, f"{f:.1f} N", va="center", color=TXT, fontsize=8)
# tofu literature reference (other measuring conditions)
yt = n + 0.35
a.plot([3, 13], [yt, yt], color=TXT2, lw=2, solid_capstyle="butt", zorder=2)
for x in (3, 13): a.plot([x, x], [yt - 0.18, yt + 0.18], color=TXT2, lw=1.2)
a.text(13.8, yt, "3–13 N (문헌값, 참고)", va="center", color=TXT2, fontsize=7.5)
a.set_yticks(ys + [yt]); a.set_yticklabels([r[0] for r in rows] + ["두부"])
a.set_ylim(n + 0.95, -0.7); a.set_xlim(0, 46)
a.set_xlabel("누르기만 할 때 칼에 걸린 최대 저항 (N)", color=TXT)
a.set_title("(가) 힘 제한 없음, 첫 칼질", loc="left", fontsize=9.5, color=TXT, pad=24)
# (b) depth reached with an 18.6 N limit
h = 0.36
for y, (nm, f, dp, ds) in zip(ys, rows):
    b.barh(y - h/2 - 0.02, dp, height=h, color=C_PRESS, zorder=2)
    b.barh(y + h/2 + 0.02, ds, height=h, color=C_SAW, zorder=2)
    if dp < 100: b.text(dp + 2, y - h/2 - 0.02, f"멈춤 {dp}%", va="center", color=TXT, fontsize=7.5)
b.text(101, ys[0] + h/2 + 0.02, "*", va="center", color=TXT, fontsize=9)
b.set_yticks(ys); b.set_yticklabels([r[0] for r in rows])
b.set_ylim(n + 0.95, -0.7); b.set_xlim(0, 112); b.set_xticks([0, 25, 50, 75, 100])
b.set_xlabel("도마까지 내려간 비율 (%)", color=TXT)
b.set_title("(나) 칼 힘을 18.6 N으로 제한했을 때", loc="left", fontsize=9.5, color=TXT, pad=24)
b.legend(handles=[plt.Rectangle((0,0),1,1,color=C_PRESS), plt.Rectangle((0,0),1,1,color=C_SAW)],
         labels=["누르기만", "밀어 썰기(앞뒤로 1.5 Hz)"], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2,
         frameon=False, fontsize=7.5, handlelength=1.2)
b.text(0, n + 0.45, "* 당근의 밀어 썰기는 칼 힘이 한계를 10 % 넘게 넘은 판입니다.", color=TXT2, fontsize=7)
for ax in (a, b):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(axis="y", length=0, colors=TXT); ax.tick_params(axis="x", colors=TXT2, color="#bdbdbd")
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
fig.savefig("fig6_force_r1.png", bbox_inches="tight", facecolor="white")
