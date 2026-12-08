"""접착 세기 넓히기(12-07) 정리 — 판 기록 → summary.txt · episodes.csv · adh_sweep.png (sweep_chain.sh 가 모델 하나 끝날 때마다 부름).

판 기록: Data/adh_main/eval/<A0|A1c|A1|A2>_smolvla_s<1|2>_vf/<L0|L060|L084|L120|L200>/ep_<놓임>.json (12-07 투명 조각 고친 코드)
판정은 영상 점검(docs/FOOD_CUTTING_PROGRESS_ko.md 9절)과 같은 규칙:
  cut_free = 12-04 에 미리 정한 썰기 주 판정(끝에서부터 떨어진 편 4장이 각 3 ± 2 mm, 이어짐, 칼 쥠, 시뮬 안 터짐)
  strict4  = 엄격 기준: 떨어진 편이 정확히 4장 + 칼질 정확히 4번 + '오이 속에서 시간 끝' 아님 + 위 조건
  clean    = 칼 깨끗: 넘긴 뒤 칼에 붙은 편 0, 모두 도마 위(판 기록 success_clean)
  stall    = 칼질 시작 사이가 4초 넘게 벌어짐, 또는 시간이 끝나 멈춤
짝 = 같은 (학습 seed, 놓임)을 두 정책이 각각 푼 판. p = McNemar 정확 검정(한쪽만 성공한 짝만 비교).
옛 코드 판(본 실험 L084 · L0 A1, 같은 놓임)과도 견준다: 썰기는 넘기기 전 일이라 고침과 상관없음 → '다시 재기 일치율', 칼 깨끗은 고침 효과가 섞임.
12-07 14:55 결정으로 수준을 L0·L060 만 돌림(Data/adh_main/sweep_overrides.sh 의 SWEEP_LEVELS 를 읽어 계획 판 수·표·그림에 씀).
  빠진 본 실험 세기는 옛 코드 L084 판(같은 놓임·정책·seed)을 '기준선'으로 표·그림에 함께 보인다. 썰기는 그대로 견줄 수 있고,
  칼 깨끗은 옛 판에 투명 조각 버그가 있어(A1 이 붙은 편을 못 봄) 낮게 나왔을 수 있다.
12-07 결정(기존 시연 반반): 새 정책 A2(짝수 seed A0 시연 49 + 홀수 seed A1 시연 50, scripts/cutting/adhesion_ablation/a2_chain.sh, 문서 11절)를 같은 수준·놓임으로 평가한다.
  Data/adh_main/merged/A2/accepted.txt 가 생기면 표·'새 정책 A2' 짝 비교·그림에 A2 가 붙는다(세 정책끼리의 짝 비교는 A2 와 상관없이 그대로).
"""
import csv
import json
import re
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

LEVELS_ALL = ["L0", "L060", "L084", "L120", "L200"]
_ovr = EVAL.parent / "sweep_overrides.sh"   # sweep_chain.sh 와 같은 덮어쓰기(SWEEP_LEVELS="L0 L060")
_m = re.search(r'^\s*SWEEP_LEVELS="([^"]*)"', _ovr.read_text(), re.M) if _ovr.exists() else None
PLAN = [lv for lv in LEVELS_ALL if lv in (_m.group(1).split() if _m else LEVELS_ALL)]
_have = {lv for lv in LEVELS_ALL for arm in ("A0", "A1c", "A1", "A2") for ts in (1, 2)
         if any((EVAL / f"{arm}_smolvla_s{ts}_vf" / lv).glob("ep_*.done"))}
LEVELS = [lv for lv in LEVELS_ALL if lv in PLAN or lv in _have]   # 계획한 수준 + (계획에서 빠졌어도) 끝난 판이 있는 수준
WET ={"L0": 0.0, "L060": 0.60, "L084": 0.837, "L120": 1.20, "L200": 2.00}
STICK = {"L0": "안 붙음", "L060": "3 mm 경계", "L084": "약 4 mm 까지", "L120": "약 5~6 mm 까지", "L200": "6 mm 넘게도"}
SHORT = {"L0": "안 붙음", "L060": "~3 mm", "L084": "~4 mm", "L120": "~5–6 mm", "L200": ">6 mm"}   # 그림 가로 글씨(붙는 편 두께)
ARMS_BASE = ["A0", "A1c", "A1"]   # 접착 세기 넓히기의 세 정책(본 실험 정책)
A2_ON = (EVAL.parent / "merged" / "A2" / "accepted.txt").exists() or any((EVAL / f"A2_smolvla_s{ts}_vf").exists() for ts in (1, 2))
ARMS = ARMS_BASE + (["A2"] if A2_ON else [])   # 12-07 새 정책 A2(반반 섞기) — 데이터가 생기면 붙음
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
for arm in ARMS_BASE:
    for ts in TSS:
        for s in SEEDS:
            for lv in ("L084", "L0"):
                r = load(EVAL / f"{arm}_smolvla_s{ts}" / lv, s)
                if r is not None:
                    OLD[(lv, arm, ts, s)] = r

out = []
P = out.append
n_plan = len(PLAN) * len(ARMS) * len(TSS) * len(SEEDS)
n_base = sum(1 for k in E if k[1] in ARMS_BASE)
P(f"# 접착 세기 넓히기 정리 (12-07) — 끝난 판 {len(E)}/{n_plan} (계획 수준 {' · '.join(PLAN)})"
  + (f" = 세 정책 {n_base}/{len(PLAN) * len(ARMS_BASE) * len(TSS) * len(SEEDS)} + 새 정책 A2 {len(E) - n_base}/{len(PLAN) * len(TSS) * len(SEEDS)}"
     if A2_ON else ""))
P("판정: 주 = 미리 정한 썰기 판정, 엄격 = 편 정확히 4장 + 칼질 정확히 4번 + 오이 속 시간 끝 아님, 깨끗 = 넘긴 뒤 칼에 붙은 편 0")
P("놓임 1000~1004 × 학습 seed 1·2 = 수준·정책마다 10판. 모든 판 12-07 투명 조각 고친 코드.")
if A2_ON:
    P("A2 = 12-07 새 정책: 같은 놓임 99개 중 짝수 seed 49 = A0 시연(안 붙음), 홀수 seed 50 = A1 시연(여러 세기로 붙음 + 떼기). 학습량·설정·평가는 세 정책과 같음.")
if "L084" not in LEVELS:
    P("본 실험 세기 L084 는 12-07 사용자 결정으로 다시 돌리지 않음 → 아래 '기준선' 줄은 본 실험 옛 코드 L084 판(같은 놓임·정책·seed).")
    P("  썰기는 넘기기 전 일이라 그대로 견줄 수 있다. 칼 깨끗은 옛 판에 투명 조각 버그가 있어 낮게 나왔을 수 있다(특히 A1).")
P("")
P("## 수준 × 정책")
P("수준(붙는 두께)            정책  판  썰기 주      썰기 엄격    칼 깨끗      엄격+깨끗    넘길 때 붙은 편(평균·판)  친 횟수  멈춤  칼질>4  밀림>3mm  칸 못 받은 조각 판")
BASE = "L084" not in LEVELS   # 본 실험 세기를 옛 판 기준선으로 보일지
for lv in LEVELS + (["기준선"] if BASE else []):
    for arm in ARMS:
        if lv == "기준선" and arm not in ARMS_BASE:
            continue   # A2 는 옛 코드 판이 없음
        if lv == "기준선":
            rs = [OLD[k] for k in OLD if k[0] == "L084" and k[1] == arm]
            lab = "L084 본 실험(옛 코드)"
        else:
            rs = [E[k] for k in E if k[0] == lv and k[1] == arm]
            lab = f"{lv:5s}({STICK[lv]:10s})"
        lab = f"{lab:20s}"
        n = len(rs)
        if not n:
            P(f"{lab}       {arm:4s}  0  (아직 없음)")
            continue
        g = [r["glued"] for r in rs if r["handoff"]]
        tp = [r["taps"] for r in rs if r["taps"] is not None]
        ub = [r for r in rs if r["unbound"]]
        P(f"{lab}       {arm:4s} {n:2d}  {pct(sum(r['cut_free'] for r in rs), n)}  {pct(sum(r['strict4'] for r in rs), n)}  "
          f"{pct(sum(r['clean'] for r in rs), n)}  {pct(sum(r['strict4'] and r['clean'] for r in rs), n)}  "
          f"{(np.mean(g) if g else float('nan')):4.2f} · {sum(x > 0 for x in g):2d}/{len(g):<2d}            "
          f"{(np.mean(tp) if tp else float('nan')):4.2f}  {sum(r['stall'] for r in rs):3d}  {sum(r['cuts'] > 4 for r in rs):5d}  "
          f"{sum(r['drift3'] for r in rs):7d}  " + (f"{len(ub):5d}" if any(r["unbound"] is not None for r in rs) else "    -  (옛 판은 기록 없음)"))
    P("")


def val(e, crit):
    # 12-08: "both" = 썰기 엄격 + 칼 깨끗 (표의 '엄격+깨끗' 칸과 같은 값)
    return bool(e["strict4"] and e["clean"]) if crit == "both" else bool(e[crit])


def paired(keys, x, y, crit):
    b = sum(val(E[(lv, x, ts, s)], crit) and not val(E[(lv, y, ts, s)], crit) for lv, ts, s in keys)
    c = sum(val(E[(lv, y, ts, s)], crit) and not val(E[(lv, x, ts, s)], crit) for lv, ts, s in keys)
    return b, c, mcn(b, c)


def keys_full(levels):
    return [(lv, ts, s) for lv in levels for ts in TSS for s in SEEDS if all((lv, a, ts, s) in E for a in ARMS_BASE)]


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

if A2_ON:
    P("## 새 정책 A2(반반 섞기) 짝 비교 ('A2만 성공:상대만 성공, p' — 같은 (학습 seed, 놓임)을 둘 다 푼 짝만)")
    for lv in LEVELS + ["모두"]:
        lvs = LEVELS if lv == "모두" else [lv]
        n2 = sum(1 for l2 in lvs for ts in TSS for s in SEEDS if (l2, "A2", ts, s) in E)
        line = f"{lv:5s} A2 판 {n2:2d}"
        for crit, nm in (("cut_free", "주"), ("strict4", "엄격"), ("clean", "깨끗"), ("both", "엄격+깨끗")):
            parts = []
            for y in ARMS_BASE:
                ks = [(l2, ts, s) for l2 in lvs for ts in TSS for s in SEEDS if (l2, "A2", ts, s) in E and (l2, y, ts, s) in E]
                if ks:
                    b, c, p = paired(ks, "A2", y, crit)
                    parts.append(f"A2−{y} {b}:{c} p {p:.3f}")
            line += f" | {nm}: " + (", ".join(parts) if parts else "짝 0")
        P(line)
    P("")

P("## 학습 seed 별 썰기 엄격 성공 (수준마다 놓임 5개)")
for lv in LEVELS:
    P(f"{lv:5s} " + " · ".join(f"s{ts}: " + " ".join(f"{a} {sum(E[k]['strict4'] for k in E if k[0] == lv and k[1] == a and k[2] == ts)}"
                                                       f"/{sum(1 for k in E if k[0] == lv and k[1] == a and k[2] == ts)}" for a in ARMS) for ts in TSS))
P("")
P("## 학습 seed 별 엄격+깨끗 성공 (썰기 엄격과 칼 깨끗을 둘 다, 수준마다 놓임 5개 — 12-08 더함)")
for lv in LEVELS:
    P(f"{lv:5s} " + " · ".join(f"s{ts}: " + " ".join(f"{a} {sum(val(E[k], 'both') for k in E if k[0] == lv and k[1] == a and k[2] == ts)}"
                                                       f"/{sum(1 for k in E if k[0] == lv and k[1] == a and k[2] == ts)}" for a in ARMS) for ts in TSS))
P("")

P("## 옛 코드 판과 견줌 (같은 놓임·정책·seed — 썰기는 같은 시험을 다시 잰 것, 칼 깨끗은 투명 조각 고침 효과가 섞임)")
for lv in ("L084", "L0"):
    for arm in ARMS_BASE:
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
    COL = {"A0": "#257de0", "A1c": "#f47230", "A1": "#00b894", "A2": "#8e44ad"}   # div_eval 그림과 같은 정책 색 + A2 보라
    NAME = {"A0": "A0 접착 없이 배움", "A1c": "A1c 접착·썰기만", "A1": "A1 접착+떼기", "A2": "A2 반반 섞기(새, 12-07)"}
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    panels = [("cut_free", "썰기 성공 — 미리 정한 판정 (%)"), ("strict4", "썰기 성공 — 엄격 기준 (%)"),
              ("clean", "칼 깨끗 (%)"), ("glued", "넘길 때 칼에 붙은 편 (장, 평균)")]
    fig, axs = plt.subplots(1, 4, figsize=(17 if len(LEVELS) > 3 else 13, 4.4))
    xs = np.arange(len(LEVELS))

    def yval(rs, crit):
        if crit == "glued":
            g = [r["glued"] for r in rs if r["handoff"]]
            return np.mean(g) if g else np.nan
        return 100 * np.mean([r[crit] for r in rs]) if rs else np.nan

    for ax, (crit, title) in zip(axs, panels):
        for i, arm in enumerate(ARMS):
            if not any(k[1] == arm for k in E):
                continue   # 아직 판이 없는 정책(A2 학습 중)은 그리지 않음
            dx = (i - (len(ARMS) - 1) / 2) * 0.06
            ys = [yval([E[k] for k in E if k[0] == lv and k[1] == arm], crit) for lv in LEVELS]
            ax.plot(xs + dx, ys, "-o", color=COL[arm], lw=2, ms=6, label=NAME[arm])
            if BASE and arm in ARMS_BASE:   # 본 실험 L084(옛 코드) 기준선: 빈 동그라미, 선으로 잇지 않음(A2 는 옛 판 없음)
                yb = yval([OLD[k] for k in OLD if k[0] == "L084" and k[1] == arm], crit)
                ax.plot([len(LEVELS) + 0.4 + dx], [yb], "o", mfc="white", mec=COL[arm], mew=2, ms=7)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        tick_x = list(xs) + ([len(LEVELS) + 0.4] if BASE else [])
        tick_l = [f"{lv}\n{SHORT[lv]}" for lv in LEVELS] + (["L084 본 실험\n(옛 코드, ~4 mm)"] if BASE else [])
        ax.set_xticks(tick_x)
        ax.set_xticklabels(tick_l, fontsize=8.5, color=INK)
        ax.set_xlim(-0.4, (len(LEVELS) + 0.8) if BASE else (len(LEVELS) - 0.6))
        if crit != "glued":
            ax.set_ylim(-5, 105)
        ax.grid(axis="y", color=GRID)
        if BASE:
            ax.axvline(len(LEVELS) - 0.3, color=INK2, lw=0.8, ls=":")
            if crit == "clean":
                ax.text(len(LEVELS) + 0.4, 102, "옛 판은 투명 조각\n버그로 낮을 수 있음", fontsize=7.5, color=INK2, ha="center", va="top")
        elif "L084" in LEVELS:
            ax.axvline(LEVELS.index("L084"), color=INK2, lw=0.8, ls=":")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].legend(fontsize=8.5, frameon=False, loc="lower left")
    n_each = {lv: sum(1 for k in E if k[0] == lv) for lv in LEVELS}
    note = ("빈 동그라미 = 본 실험 L084 옛 판(같은 놓임), 가로 글씨 = 그 세기에서 붙는 편 두께" if BASE
            else "점선 = 본 실험 세기 L084, 가로 글씨 = 그 세기에서 붙는 편 두께")
    fig.suptitle(f"접착 세기 넓히기(12-07) — 놓임 5 × 학습 seed 2 = 수준·정책마다 최대 10판, 끝난 판 {len(E)}/{n_plan}\n({note})",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "adh_sweep.png", dpi=130)
except Exception as e:  # 그림 실패는 정리를 막지 않음
    print(f"[sweep_summary] 그림 실패: {e}", file=sys.stderr)
print("\n".join(out[:40]))
