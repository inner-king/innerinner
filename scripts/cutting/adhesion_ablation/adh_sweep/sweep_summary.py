"""접착 세기 넓히기(12-07) 정리 — 판 기록 → summary.txt · episodes.csv · adh_sweep.png (sweep_chain.sh 가 모델 하나 끝날 때마다 부름).

판 기록: Data/adh_main/eval/<A0|A1c|A1>_smolvla_s<1|2>_vf/<L0|L060|L084|L120|L200>/ep_<놓임>.json (12-07 투명 조각 고친 코드)
판정은 영상 점검(docs/FOOD_CUTTING_PROGRESS_ko.md 9절)과 같은 규칙:
  cut_free = 12-04 에 미리 정한 썰기 주 판정(끝에서부터 떨어진 편 4장이 각 3 ± 2 mm, 이어짐, 칼 쥠, 시뮬 안 터짐)
  strict4  = 엄격 기준: 떨어진 편이 정확히 4장 + 칼질 정확히 4번 + '오이 속에서 시간 끝' 아님 + 위 조건
  clean    = 칼 깨끗: 넘긴 뒤 칼에 붙은 편 0, 모두 도마 위(판 기록 success_clean)
  stall    = 칼질 시작 사이가 4초 넘게 벌어짐, 또는 시간이 끝나 멈춤
짝 = 같은 (학습 seed, 놓임)을 두 정책이 각각 푼 판. p = McNemar 정확 검정(한쪽만 성공한 짝만 비교).
옛 코드 판(본 실험 L084 · L0 A1, 같은 놓임)과도 견준다: 썰기는 넘기기 전 일이라 고침과 상관없음 → '다시 재기 일치율', 칼 깨끗은 고침 효과가 섞임.
"""
import csv
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_ap = __import__("argparse").ArgumentParser()
_ap.add_argument("--out_dir", default=str(HERE.parents[3] / "Data/adh_results/adh_sweep"), help="summary.txt·episodes.csv·adh_sweep.png 를 둘 곳")
OUT = Path(_ap.parse_args().out_dir)
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE.parent / "div_eval"))
from div_common import EVAL, TOL, free_slices, judge_free  # noqa: E402

LEVELS = ["L0", "L060", "L084", "L120", "L200"]
WET = {"L0": 0.0, "L060": 0.60, "L084": 0.837, "L120": 1.20, "L200": 2.00}
STICK = {"L0": "안 붙음", "L060": "3 mm 경계", "L084": "약 4 mm 까지", "L120": "약 5~6 mm 까지", "L200": "6 mm 넘게도"}
SHORT = {"L0": "안 붙음", "L060": "~3 mm", "L084": "~4 mm", "L120": "~5–6 mm", "L200": ">6 mm"}   # 그림 가로 글씨(붙는 편 두께)
ARMS = ["A0", "A1c", "A1"]
TSS = [1, 2]
SEEDS = list(range(1000, 1005))
TAG = "_vf"


def load(folder, seed):
    f = folder / f"ep_{seed:05d}.json"
    if not f.exists() or not (folder / f"ep_{seed:05d}.done").exists():
        return None
    oc = json.loads(f.read_text())["outcome"]
    c, af, ho, lv = oc.get("cut") or {}, oc.get("after") or {}, oc.get("handoff") or {}, oc.get("level") or {}
    ok, _ = judge_free(oc)
    allsl = free_slices(c.get("pieces_free") or [])
    contiguous = all(a["x_mm"] - b["x_mm"] <= 0.5 * (a["thickness_mm"] + b["thickness_mm"]) + 1.5 for a, b in zip(allsl, allsl[1:]))
    sl4 = (len(allsl) == 4 and all(abs(p["thickness_mm"] - 3) <= TOL for p in allsl) and contiguous
           and bool(oc.get("held")) and not c.get("sim_blown") and c.get("reason") != "timeout_in_food")
    cuts = int(c.get("cuts_begun") or 0)
    t0 = [q["t0_s"] for q in (c.get("per_cut") or [])]
    gaps = [round(y - x, 2) for x, y in zip(t0, t0[1:])]
    reason = c.get("reason") or ""
    drift = oc.get("hand_drift_mm_max")
    return dict(cut_free=bool(ok), strict4=bool(sl4 and cuts == 4), cut_rule=bool(oc.get("success_cut")), clean=bool(oc.get("success_clean")),
                cuts=cuts, n_sl=len(allsl), th=[round(p["thickness_mm"], 2) for p in allsl], reason=reason, gaps=gaps,
                stall=bool(any(g > 4.0 for g in gaps) or reason.startswith("timeout")),
                handoff=bool(ho.get("done")), hreason=ho.get("reason"), glued=len(ho.get("glued") or []),
                unbound=len(ho.get("unbound_visible") or []) if "unbound_visible" in ho else None,
                taps=af.get("taps"), attached_end=af.get("attached_end"), drift=drift, drift3=bool(drift is not None and drift > 3.0),
                blown=bool(c.get("sim_blown")), wet=lv.get("wet"), adhesion=lv.get("adhesion"), glue=lv.get("glue"), wall_s=oc.get("wall_s"))


def mcn(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def pct(k, n):
    return f"{k:2d}/{n:<2d}({100 * k / n:3.0f}%)" if n else "  -  "


# ---- 읽기
E = {}   # (lv, arm, ts, seed) → 판
for lv in LEVELS:
    for arm in ARMS:
        for ts in TSS:
            for s in SEEDS:
                r = load(EVAL / f"{arm}_smolvla_s{ts}{TAG}" / lv, s)
                if r is not None:
                    E[(lv, arm, ts, s)] = r
OLD = {}  # 옛 코드(투명 조각 버그 있음) 같은 놓임
for arm in ARMS:
    for ts in TSS:
        for s in SEEDS:
            for lv in ("L084", "L0"):
                r = load(EVAL / f"{arm}_smolvla_s{ts}" / lv, s)
                if r is not None:
                    OLD[(lv, arm, ts, s)] = r

out = []
P = out.append
n_plan = len(LEVELS) * len(ARMS) * len(TSS) * len(SEEDS)
P(f"# 접착 세기 넓히기 정리 (12-07) — 끝난 판 {len(E)}/{n_plan}")
P("판정: 주 = 미리 정한 썰기 판정, 엄격 = 편 정확히 4장 + 칼질 정확히 4번 + 오이 속 시간 끝 아님, 깨끗 = 넘긴 뒤 칼에 붙은 편 0")
P("놓임 1000~1004 × 학습 seed 1·2 = 수준·정책마다 10판. 모든 판 12-07 투명 조각 고친 코드.")
P("")
P("## 수준 × 정책")
P("수준(붙는 두께)            정책  판  썰기 주      썰기 엄격    칼 깨끗      엄격+깨끗    넘길 때 붙은 편(평균·판)  친 횟수  멈춤  칼질>4  밀림>3mm  칸 못 받은 조각 판")
for lv in LEVELS:
    for arm in ARMS:
        rs = [E[k] for k in E if k[0] == lv and k[1] == arm]
        n = len(rs)
        if not n:
            P(f"{lv:5s}({STICK[lv]:10s})       {arm:4s}  0  (아직 없음)")
            continue
        g = [r["glued"] for r in rs if r["handoff"]]
        tp = [r["taps"] for r in rs if r["taps"] is not None]
        ub = [r for r in rs if r["unbound"]]
        P(f"{lv:5s}({STICK[lv]:10s})       {arm:4s} {n:2d}  {pct(sum(r['cut_free'] for r in rs), n)}  {pct(sum(r['strict4'] for r in rs), n)}  "
          f"{pct(sum(r['clean'] for r in rs), n)}  {pct(sum(r['strict4'] and r['clean'] for r in rs), n)}  "
          f"{(np.mean(g) if g else float('nan')):4.2f} · {sum(x > 0 for x in g):2d}/{len(g):<2d}            "
          f"{(np.mean(tp) if tp else float('nan')):4.2f}  {sum(r['stall'] for r in rs):3d}  {sum(r['cuts'] > 4 for r in rs):5d}  "
          f"{sum(r['drift3'] for r in rs):7d}  {len(ub):5d}")
    P("")


def paired(keys, x, y, crit):
    b = sum(E[(lv, x, ts, s)][crit] and not E[(lv, y, ts, s)][crit] for lv, ts, s in keys)
    c = sum(E[(lv, y, ts, s)][crit] and not E[(lv, x, ts, s)][crit] for lv, ts, s in keys)
    return b, c, mcn(b, c)


def keys_full(levels):
    return [(lv, ts, s) for lv in levels for ts in TSS for s in SEEDS if all((lv, a, ts, s) in E for a in ARMS)]


P("## 짝 비교 (세 정책이 모두 끝난 짝만, '앞만 성공:뒤만 성공, p')")
for lv in LEVELS + ["모두"]:
    ks = keys_full(LEVELS if lv == "모두" else [lv])
    if not ks:
        P(f"{lv:5s} 짝 0 (아직 없음)")
        continue
    line = f"{lv:5s} 짝 {len(ks):2d}"
    for crit, nm in (("cut_free", "주"), ("strict4", "엄격"), ("clean", "깨끗")):
        parts = []
        for x, y in (("A1c", "A0"), ("A1", "A0"), ("A1", "A1c")):
            b, c, p = paired(ks, x, y, crit)
            parts.append(f"{x}−{y} {b}:{c} p {p:.3f}")
        line += f" | {nm}: " + ", ".join(parts)
    P(line)
P("")

P("## 학습 seed 별 썰기 엄격 성공 (수준마다 놓임 5개)")
for lv in LEVELS:
    P(f"{lv:5s} " + " · ".join(f"s{ts}: " + " ".join(f"{a} {sum(E[k]['strict4'] for k in E if k[0] == lv and k[1] == a and k[2] == ts)}"
                                                       f"/{sum(1 for k in E if k[0] == lv and k[1] == a and k[2] == ts)}" for a in ARMS) for ts in TSS))
P("")

P("## 옛 코드 판과 견줌 (같은 놓임·정책·seed — 썰기는 같은 시험을 다시 잰 것, 칼 깨끗은 투명 조각 고침 효과가 섞임)")
for lv in ("L084", "L0"):
    for arm in ARMS:
        ks = [(ts, s) for ts in TSS for s in SEEDS if (lv, arm, ts, s) in E and (lv, arm, ts, s) in OLD]
        if not ks:
            continue
        parts = []
        for crit, nm in (("cut_free", "썰기 주"), ("strict4", "썰기 엄격"), ("clean", "칼 깨끗")):
            new = sum(E[(lv, arm, ts, s)][crit] for ts, s in ks)
            old = sum(OLD[(lv, arm, ts, s)][crit] for ts, s in ks)
            same = sum(E[(lv, arm, ts, s)][crit] == OLD[(lv, arm, ts, s)][crit] for ts, s in ks)
            parts.append(f"{nm} 옛 {old}·새 {new}(같은 판정 {same}/{len(ks)})")
        tp_o = np.mean([OLD[(lv, arm, ts, s)]["taps"] or 0 for ts, s in ks])
        tp_n = np.mean([E[(lv, arm, ts, s)]["taps"] or 0 for ts, s in ks])
        P(f"{lv:5s} {arm:4s} 짝 {len(ks):2d}: " + " · ".join(parts) + f" · 친 횟수 평균 옛 {tp_o:.2f}·새 {tp_n:.2f}")
P("")

P("## 판마다 (수준 정책 seed 놓임: 주/엄격/깨끗, 칼질, 편 두께, 끝난 까닭, 넘길 때 붙은 편 → 끝, 친 횟수, 칸 못 받은 조각, 칼질 사이 간격)")
for k in sorted(E, key=lambda k: (LEVELS.index(k[0]), ARMS.index(k[1]), k[2], k[3])):
    r = E[k]
    ox = lambda v: "O" if v else "X"  # noqa: E731
    P(f"{k[0]:5s} {k[1]:4s} s{k[2]} {k[3]}: {ox(r['cut_free'])}/{ox(r['strict4'])}/{ox(r['clean'])} 칼질 {r['cuts']} 편 {r['th']} {r['reason']}"
      f" | 붙은 편 {r['glued']}→{r['attached_end']} 친 {r['taps']} 칸없음 {r['unbound']} 밀림 {r['drift']} | 간격 {r['gaps']}")

(OUT / "summary.txt").write_text("\n".join(out) + "\n")

# ---- 판마다 표(csv)
cols = ["level", "wet", "arm", "ts", "seed", "cut_free", "strict4", "cut_rule", "clean", "cuts", "n_sl", "th", "reason", "stall", "gaps",
        "handoff", "hreason", "glued", "attached_end", "taps", "unbound", "drift", "blown", "wall_s"]
with open(OUT / "episodes.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(cols)
    for k in sorted(E, key=lambda k: (LEVELS.index(k[0]), ARMS.index(k[1]), k[2], k[3])):
        r = E[k]
        w.writerow([k[0], WET[k[0]], k[1], k[2], k[3]] + [r[c] for c in cols[5:]])

# ---- 그림: 수준(가로) × 성공률·붙은 편 수(세로), 정책별 선
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    FONT = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
    if Path(FONT).exists():
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    COL = {"A0": "#257de0", "A1c": "#f47230", "A1": "#00b894"}   # div_eval 그림과 같은 정책 색
    NAME = {"A0": "A0 접착 없이 배움", "A1c": "A1c 접착·썰기만", "A1": "A1 접착+떼기"}
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    panels = [("cut_free", "썰기 성공 — 미리 정한 판정 (%)"), ("strict4", "썰기 성공 — 엄격 기준 (%)"),
              ("clean", "칼 깨끗 (%)"), ("glued", "넘길 때 칼에 붙은 편 (장, 평균)")]
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.4))
    xs = np.arange(len(LEVELS))
    for ax, (crit, title) in zip(axs, panels):
        for i, arm in enumerate(ARMS):
            ys = []
            for lv in LEVELS:
                rs = [E[k] for k in E if k[0] == lv and k[1] == arm]
                if crit == "glued":
                    g = [r["glued"] for r in rs if r["handoff"]]
                    ys.append(np.mean(g) if g else np.nan)
                else:
                    ys.append(100 * np.mean([r[crit] for r in rs]) if rs else np.nan)
            ax.plot(xs + (i - 1) * 0.06, ys, "-o", color=COL[arm], lw=2, ms=6, label=NAME[arm])
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{lv}\n{SHORT[lv]}" for lv in LEVELS], fontsize=8.5, color=INK)
        if crit != "glued":
            ax.set_ylim(-5, 105)
        ax.grid(axis="y", color=GRID)
        ax.axvline(LEVELS.index("L084"), color=INK2, lw=0.8, ls=":")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].legend(fontsize=8.5, frameon=False, loc="lower left")
    n_each = {lv: sum(1 for k in E if k[0] == lv) for lv in LEVELS}
    fig.suptitle(f"접착 세기 넓히기(12-07) — 놓임 5 × 학습 seed 2 = 수준·정책마다 최대 10판, 끝난 판 {len(E)}/{n_plan}  "
                 f"(점선 = 본 실험 세기 L084, 가로 글씨 = 그 세기에서 붙는 편 두께)", fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "adh_sweep.png", dpi=130)
except Exception as e:  # 그림 실패는 정리를 막지 않음
    print(f"[sweep_summary] 그림 실패: {e}", file=sys.stderr)
print("\n".join(out[:40]))
