"""시험 환경 넓히기(12-05~06) 발표용 그림 두 장. 시뮬을 다시 돌리지 않고 평가 기록으로 만든다.

1) div_bars.png — 조건 × 정책 성공률 막대(+ 95 % 신뢰 구간, Wilson).
   묶음: 기본 장면(본 실험 L084 중 칼 방향이 안 튄 놓임 16 × 학습 seed 2 = 32판) · 오이 지름 · 앞 카메라 · 자리·방향 넓힘(각 놓임 5 × 학습 seed 2 = 10판) · 새 조건 합침(30판).
   칸: 썰기 성공(계획 없는 썰기 = 12-04 에 미리 정한 주 판정) · 칼 깨끗(끝에 칼에 붙은 편 없음) · 둘 다.
   칸 아래 글 = 짝 비교(같은 조건·놓임·학습 seed 끼리, McNemar 정확 검정). 수치 표는 results_div/summary.txt.
2) div_scenes.png — 조건마다 대표 장면(학습 seed 1): [정책 입력 앞 카메라(첫 틱) | A0 끝 장면 | A1c 끝 장면 | A1 끝 장면].

읽는 것: Data/adh_results/results_div/div_episodes.jsonl(div_summary.py 가 씀) + Data/adh_main/eval 의 판 기록(그림).
  python scripts/cutting/adhesion_ablation/div_eval/plot_div_results.py [--res_dir Data/adh_results/results_div]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from div_common import AFFECTED, ARMS, EVAL, ROOT  # noqa: E402
from div_summary import mcnemar  # noqa: E402

FONT = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"   # 한글 글꼴(없으면 한글이 네모로 나옴 — fonts-nanum 설치)
if Path(FONT).exists():
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
else:
    print(f"[plot_div_results] 글꼴 없음: {FONT} — 한글이 깨질 수 있다", file=sys.stderr)
plt.rcParams["axes.unicode_minus"] = False
COL = {"A0": "#257de0", "A1c": "#f47230", "A1": "#00b894"}   # yaw_jump 그림과 같은 정책 색(dataviz 기본 범주 1~3)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
OK_C, BAD_C = "#1a9850", "#d73027"                            # 끝 장면 테두리(성공·실패) — 글자로도 적음
RES = ROOT / "Data/adh_results/results_div"                  # --res_dir 로 바꿈(div_summary.py 의 --out_dir 과 같은 곳)
CROP = (130, 120, 466, 400)                                   # 영상 도구와 같은 도마 둘레(640×480 넓은 카메라 화면)

GROUPS = [("L084", "기본 장면\n(본 실험)"), ("L084dia", "오이 지름\n24.6~35.4 mm"), ("L084cam", "앞 카메라 자리\n±3 cm"),
          ("L084wide", "오이 자리·방향\n±20 mm·±25°"), ("NEW", "새 조건 3개\n합침")]
PANELS = [("cut_free", "썰기 성공", "끝부터 편 4장, 편마다 3 ± 2 mm"), ("clean", "칼 깨끗", "끝에 칼에 붙은 편 없음"),
          ("free_clean", "둘 다", "썰기 성공 + 칼 깨끗")]
PAIRS = (("A1c", "A0"), ("A1", "A0"), ("A1", "A1c"))


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load_groups():
    rows = [json.loads(ln) for ln in open(RES / "div_episodes.jsonl")]
    g = {gk: {arm: {} for arm in ARMS} for gk, _ in GROUPS}
    for r in rows:
        key = (r["cond"], r["train_seed"], r["test_seed"])
        if r["cond"] == "L084":
            if r["test_seed"] in AFFECTED:
                continue
            g["L084"][r["arm"]][key] = r
        else:
            g[r["cond"]][r["arm"]][key] = r
            g["NEW"][r["arm"]][key] = r
    return g


def pair_cells(g, key):
    """짝 비교 → {(x, y): ('+12%p', 'p 0.12')}, 짝 수."""
    out, n = {}, 0
    for x, y in PAIRS:
        ks = set(g[x]) & set(g[y])
        if not ks:
            continue
        b = sum(g[x][k][key] and not g[y][k][key] for k in ks)
        c = sum(g[y][k][key] and not g[x][k][key] for k in ks)
        pv = mcnemar(b, c)
        pf = "p<0.001" if pv < 0.001 else f"p {pv:.3f}" if pv < 0.01 else f"p {pv:.2f}"
        out[(x, y)] = f"{100 * (b - c) / len(ks):+.0f}%p ({pf})"
        n = len(ks)
    return out, n


def rates_txt(g, gk, key):
    v = []
    for arm in ARMS:
        rs = list(g[gk][arm].values())
        v.append(f"{100 * sum(r[key] for r in rs) / len(rs):.0f}" if rs else "-")
    return " · ".join(v) + " %"


def bars(g, out):
    fig, axs = plt.subplots(1, len(PANELS), figsize=(17.5, 7.2), sharey=True)
    x = np.arange(len(GROUPS))
    w, step = 0.25, 0.27
    for ax, (key, title, sub) in zip(axs, PANELS):
        for j, arm in enumerate(ARMS):
            ks, ns, lo, hi = [], [], [], []
            for gk, _ in GROUPS:
                rs = list(g[gk][arm].values())
                k, n = sum(r[key] for r in rs), len(rs)
                ks.append(k)
                ns.append(n)
                a, b = wilson(k, n)
                lo.append(a)
                hi.append(b)
            v = np.array([k / n if n else np.nan for k, n in zip(ks, ns)])
            xs = x + (j - 1) * step
            ax.bar(xs, 100 * v, w, color=COL[arm], label=arm, zorder=3)
            err = np.array([100 * (v - np.array(lo)), 100 * (np.array(hi) - v)])
            ax.errorbar(xs, 100 * v, yerr=err, fmt="none", ecolor=INK2, elinewidth=1.1, capsize=3, zorder=4)
            if key == "clean":   # 편을 한 장도 못 썰어 붙을 편이 없던 '깨끗' 판(정의상 깨끗) — 막대 아래쪽에 빗금으로 표시(12-06)
                kt = [sum(r["clean"] and len(r["th4"]) == 0 for r in g[gk][arm].values()) for gk, _ in GROUPS]
                vt = np.array([k / n if n else 0.0 for k, n in zip(kt, ns)])
                if vt.any():
                    ax.bar(xs, 100 * vt, w, facecolor="none", edgecolor="white", hatch="////", linewidth=0, zorder=3.5)
            for xi, vi, ni in zip(xs, v, ns):   # 성공 0판인 막대는 안 보이므로 '0' 을 적음(빈 칸·빠진 값과 구분)
                if ni and vi == 0:
                    ax.text(xi, 1.2, "0", ha="center", va="bottom", fontsize=8.5, color=INK2, zorder=5)
            ax.text(xs[0], -2.0, arm, ha="center", va="top", fontsize=9, color=INK, clip_on=False)   # 첫 묶음 막대 밑에만 정책 이름
        labs = []
        for gk, gl in GROUPS:
            ns = sorted({len(g[gk][arm]) for arm in ARMS})
            n_s = "·".join(str(n) for n in ns)
            labs.append(f"{gl}\nn = {n_s}" + (f"\n{rates_txt(g, gk, key)}" if gk in ("L084", "NEW") else ""))
        ax.set_xticks(x)
        ax.set_xticklabels(labs, fontsize=9.5, color=INK)
        ax.tick_params(axis="x", pad=22)
        ax.axvline(len(GROUPS) - 1.5, color=GRID, lw=1.2, zorder=1)
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.tick_params(axis="both", length=0, colors=INK2)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(INK2)
        ax.set_title(title, fontsize=14, color=INK, loc="left", fontweight="bold", pad=22)
        ax.text(0, 1.025, sub, transform=ax.transAxes, fontsize=10, color=INK2)
    axs[0].set_ylabel("성공률 [%]", color=INK)
    h, lab = axs[0].get_legend_handles_labels()
    names = {"A0": "A0 · 접착 없는 시연", "A1c": "A1c · 접착 시연, 썰기만", "A1": "A1 · 접착 시연 + 칼에 붙은 편 떼기"}
    fig.legend(h, [names[a] for a in lab], loc="upper right", ncol=3, frameon=False, fontsize=11, bbox_to_anchor=(0.995, 0.985))
    fig.suptitle("시험 환경을 바꿔도 정책 차이가 그대로인가 — SmolVLA 정책 3종 × 학습 seed 2", x=0.01, ha="left", fontsize=15, color=INK)
    fig.tight_layout(rect=(0, 0.215, 1, 0.945))
    # 짝 비교 글은 배치 계산 뒤에(축 폭을 줄이지 않게) 칸마다 축 밑에 — 비교마다 한 줄, [기본 장면 | 새 조건 합침]
    for ax, (key, _, _) in zip(axs, PANELS):
        bb = ax.get_position()
        cb, nb = pair_cells(g["L084"], key)
        cn, nn = pair_cells(g["NEW"], key)
        lines = [f"짝 비교(McNemar)   기본 장면 n {nb}   |   새 조건 합침 n {nn}"]
        for x, y in PAIRS:
            lines.append(f"{x} - {y}:   {cb.get((x, y), '-')}   |   {cn.get((x, y), '-')}")
        fig.text(bb.x0, 0.192, "\n".join(lines), fontsize=8.8, color=INK2, va="top", ha="left", linespacing=1.45)
    fig.text(0.01, 0.006, "막대 위 세로 선 = 95 % 신뢰 구간(Wilson). 짝 비교 = 같은 조건·놓임·학습 seed 판끼리, 한쪽만 성공한 짝 수로 McNemar 정확 검정. "
             "%p = 앞 정책 - 뒤 정책. 기본 장면 = 본 실험 중 칼 방향이 안 튄 놓임 16 × 학습 seed 2.\n"
             "칼 깨끗의 빗금 = 편을 한 장도 못 썰어 칼에 붙을 편이 없던 판(정의상 깨끗으로 셈 — 넓힘 조건 A0 1판 · A1c 2판). '둘 다' 에는 이런 판이 없다.",
             fontsize=8.6, color=INK2, va="bottom", linespacing=1.5)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(out)


SCENES = [("L084", 1009, "기본 장면(본 실험)", ""), ("L084dia", 1009, "오이 굵게", "지름 35.4 mm"), ("L084dia", 1015, "오이 가늘게", "지름 24.6 mm"),
          ("L084cam", 1008, "앞 카메라 자리 바꿈", "카메라 39 mm · 보는 점 17 mm 옮김"),
          ("L084wide", 1009, "자리·방향 넓힘", "방향 -22.5° · 옮김 19 mm\n(학습 범위 ±15° · ±10 mm 밖)"),
          ("L084wide", 1008, "자리·방향 넓힘", "방향 -14.1° · 옮김 18 mm\n(방향은 학습 범위 안, 옮김은 밖)")]


def front0(folder, seed):
    f = folder / f"ep_{seed:05d}.npz"
    return np.load(f)["images_front"][0] if f.exists() and (folder / f"ep_{seed:05d}.done").exists() else None


def last_overview(folder, seed):
    d = folder / "overview_frames" / f"ep{seed:05d}"
    if not (folder / f"ep_{seed:05d}.done").exists() or not d.exists():
        return None
    fs = sorted(d.iterdir())
    return np.asarray(Image.open(fs[-1]).convert("RGB").crop(CROP)) if fs else None


def scenes(out, ts=1):
    rows = {(r["cond"], r["arm"], r["train_seed"], r["test_seed"]): r for r in map(json.loads, open(RES / "div_episodes.jsonl"))}
    fig, axs = plt.subplots(len(SCENES), 4, figsize=(14.5, 3.05 * len(SCENES)), gridspec_kw=dict(width_ratios=[0.8, 1, 1, 1]))
    for i, (cond, seed, name, val) in enumerate(SCENES):
        im = front0(EVAL / f"A0_smolvla_s{ts}" / cond, seed)
        ax = axs[i, 0]
        if im is not None:
            ax.imshow(im)
        else:
            ax.text(0.5, 0.5, "아직 안 끝남", ha="center", va="center", transform=ax.transAxes, color=INK2)
        ax.set_title(f"{name} · 놓임 {seed}\n{val + chr(10) if val else ''}정책 입력(앞 카메라, 첫 틱)", fontsize=9.5, color=INK)
        for j, arm in enumerate(ARMS):
            ax = axs[i, j + 1]
            im = last_overview(EVAL / f"{arm}_smolvla_s{ts}" / cond, seed)
            r = rows.get((cond, arm, ts, seed))
            if im is not None and r is not None:
                ax.imshow(im)
                ok = "썰기 성공" if r["cut_free"] else "썰기 실패"
                th = "·".join(f"{t:.1f}" for t in r["th4"]) if r["th4"] else "-"
                if r.get("reason") == "timeout_in_food":      # 칼이 오이 속에서 25 초 → 떼기 단계로 안 넘김
                    left = "25초 안에 못 넘김"
                elif not r["th4"]:                             # 편을 한 장도 못 썲 → 칼에 붙을 편 없음
                    left = "썬 편 없음"
                else:
                    left = f"칼에 남은 편 {r['attached_end']}"
                if r.get("reason") == "timeout_above":         # 칼이 오이 위에서 25 초 → 그때 떼기 단계로 넘김
                    left += " · 시간 끝"
                ax.set_title(f"{arm} 끝 장면 — {ok} · {left}\n편 {th} mm", fontsize=9.5, color=INK)
                for s in ax.spines.values():
                    s.set_visible(True)
                    s.set_color(OK_C if r["cut_free"] else BAD_C)
                    s.set_linewidth(2.5)
            else:
                ax.text(0.5, 0.5, "아직 안 끝남", ha="center", va="center", transform=ax.transAxes, color=INK2)
                ax.set_title(f"{arm} 끝 장면", fontsize=9.5, color=INK)
                for s in ax.spines.values():
                    s.set_visible(False)
        for ax in axs[i]:
            ax.set_xticks([])
            ax.set_yticks([])
        for s in axs[i, 0].spines.values():
            s.set_visible(False)
    fig.suptitle(f"조건마다 대표 장면 — 학습 seed {ts} · 테두리 초록 = 썰기 성공, 빨강 = 썰기 실패 · '칼에 남은 편' = 끝에 칼에 붙어 있던 편 수",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(out)


def main():
    global RES
    ap = argparse.ArgumentParser()
    ap.add_argument("--res_dir", default=str(RES), help="div_summary.py 가 쓴 폴더(div_episodes.jsonl), 그림도 여기에 씀")
    RES = Path(ap.parse_args().res_dir)
    bars(load_groups(), RES / "div_bars.png")
    scenes(RES / "div_scenes.png")


if __name__ == "__main__":
    main()
