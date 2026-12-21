"""L0(접착 없는 시험장) A1 평가 정리 (12-06 ~ 07).

물음: A1(접착 시연 + 칼끝으로 도마를 쳐서 떼기로 배운 정책)이 칼에 붙은 편이 없어도 도마를 치나?
  - 본 실험(L084, 접착 시험장)에서 A1 이 칼을 넘겨받은 판은 모두 편이 붙어 있어 가를 수 없었다(docs/FOOD_CUTTING_PROGRESS_ko.md 9절).
  - L0 = 물막·강체 접착 모두 끔 → 넘길 때 붙은 편 0 → 판 기록 outcome.after.taps 가 '붙은 편 없이 친 횟수'.
  - taps 는 붙은 편 유무와 상관없이 넘긴 뒤 칼날 끝 높이(edge_z_after)에서 센다(food_policy_eval.py count_taps:
    날 끝이 도마 면 + 12 mm 위에 있다가 + 2 mm 아래로 내려오면 1번).
같은 놓임(1000 ~ 1009)·같은 학습 seed 의 L084 A1 판과 짝으로 견준다. 썰기 판정은 시험 환경 넓히기와 같은 규칙(div_common.episode).

  python scripts/cutting/adhesion_ablation/l0_tap/l0_summary.py
결과: Data/adh_results/l0_tap/ 의 l0_episodes.jsonl(판마다) · summary.txt(요약)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # 저장소 뿌리
OUT = ROOT / "Data/adh_results/l0_tap"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE.parent / "div_eval"))
from div_common import EVAL, episode  # noqa: E402

SEEDS = tuple(range(1000, 1010))
TS = (1, 2)
PHYS_PER_TICK = 12      # edge_z 는 물리 스텝마다(틱당 12) 기록


def edge_after(folder, seed):
    """넘긴 뒤 칼날 끝 높이: 칼질 때 가장 낮은 높이(≈ 칼이 도마에 닿은 높이)를 0 으로 잰 최고·최저(mm)."""
    z = folder / f"ep_{seed:05d}.npz"
    if not z.exists():
        return None, None
    d = np.load(z)
    h = int(d["handoff_tick"])
    ez = np.asarray(d["edge_z"], float)
    if h <= 0 or h * PHYS_PER_TICK >= len(ez):
        return None, None
    ref = float(ez[: h * PHYS_PER_TICK].min())
    aft = ez[h * PHYS_PER_TICK:]
    return round(1e3 * (aft.max() - ref), 1), round(1e3 * (aft.min() - ref), 1)


BOARD_TOP = 0.778   # food_policy_eval.py board_top = TABLE_H + BOARD_T(0.76 + 0.018)


def tap_events(folder, seed):
    """넘긴 뒤 도마를 친 순간들: [(넘긴 뒤 틱, 그 직전 틱에 칼에 붙어 있던 편 수)], 칼이 깨끗해진 틱(처음부터 0 이면 0, 끝까지 남으면 None).
    친 횟수 규칙은 food_policy_eval.count_taps 와 같다(도마 위 12 mm 위 → 2 mm 아래)."""
    d = np.load(folder / f"ep_{seed:05d}.npz")
    h = int(d["handoff_tick"])
    ez = np.asarray(d["edge_z"], float)[h * PHYS_PER_TICK:]
    att = np.asarray(d["attached"], int)
    ev, armed = [], False
    for i, z in enumerate(ez):
        if z > BOARD_TOP + 0.012:
            armed = True
        elif armed and z < BOARD_TOP + 0.002:
            t = i // PHYS_PER_TICK
            ev.append((t, int(att[max(0, t - 1)]) if len(att) else 0))
            armed = False
    clean = next((k for k, a in enumerate(att) if a == 0), None) if len(att) else None
    return ev, clean


def mcnemar_exact(b, c):
    """짝 자료 두 값(예/아니오) 비교: 엇갈린 짝 b(앞만 예)·c(뒤만 예)로 양쪽 정확 이항 검정."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    rows = []
    for ts in TS:
        for s in SEEDS:
            for lv in ("L0", "L084"):
                folder = EVAL / f"A1_smolvla_s{ts}" / lv
                r = episode(folder, s)
                if r is None:
                    continue
                oc = json.loads((folder / f"ep_{s:05d}.json").read_text())["outcome"]
                af, ho = oc.get("after") or {}, oc.get("handoff") or {}
                hi, lo = edge_after(folder, s)
                ev, clean = tap_events(folder, s)
                r.update(level=lv, train_seed=ts, test_seed=s, taps=af.get("taps"), glued=af.get("glued"),
                         handoff=ho.get("reason") if ho.get("done") else None, handoff_t=ho.get("t_s"),
                         after_ticks=af.get("ticks"), edge_after_max_mm=hi, edge_after_min_mm=lo,
                         tap_events=ev, clean_tick=clean)
                rows.append(r)
    (OUT / "l0_episodes.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    by = {(r["level"], r["train_seed"], r["test_seed"]): r for r in rows}
    pairs = [(by[("L0", ts, s)], by[("L084", ts, s)]) for ts in TS for s in SEEDS if ("L0", ts, s) in by and ("L084", ts, s) in by]
    L = []
    L.append(f"L0(접착 없음) 대 L084(본 실험 접착) — A1 · 학습 seed {TS} · 놓임 {SEEDS[0]}~{SEEDS[-1]} · 짝 {len(pairs)}개")
    L.append("")
    L.append("seed 놓임 | L0: 붙은편 친횟수 넘김(초) 칼날최고/최저mm 썰기 깨끗 | L084: 붙은편 친횟수 넘김(초) 칼날최고/최저mm 썰기 깨끗")
    for a, b in pairs:
        f = lambda r: (f"{r['glued']} {r['taps']} {r['handoff']}({r['handoff_t']}) {r['edge_after_max_mm']}/{r['edge_after_min_mm']} "
                       f"{'O' if r['cut_free'] else 'X'} {'O' if r['clean'] else 'X'}")
        L.append(f"s{a['train_seed']} {a['test_seed']} | {f(a)} | {f(b)}")
    L.append("")
    for lv in ("L0", "L084"):
        rr = [r for r in rows if r["level"] == lv and any((r is p[0] or r is p[1]) for p in pairs)]
        if not rr:
            continue
        n = len(rr)
        tapped = sum((r["taps"] or 0) > 0 for r in rr)
        mt = np.mean([r["taps"] or 0 for r in rr])
        reasons = {}
        for r in rr:
            reasons[r["handoff"]] = reasons.get(r["handoff"], 0) + 1
        hi = [r["edge_after_max_mm"] for r in rr if r["edge_after_max_mm"] is not None]
        L.append(f"{lv}: {n}판 · 도마를 한 번 이상 친 판 {tapped}/{n} · 친 횟수 평균 {mt:.2f} · 붙은 편 있던 판 {sum((r['glued'] or 0) > 0 for r in rr)}/{n} · "
                 f"썰기 성공 {sum(r['cut_free'] for r in rr)}/{n} · 칼 깨끗 {sum(r['clean'] for r in rr)}/{n} · 넘긴 까닭 {reasons} · "
                 f"넘긴 뒤 칼날 최고 높이 가운데 {np.median(hi) if hi else float('nan'):.1f} mm")
    if pairs:
        b = sum(((a["taps"] or 0) > 0) and not ((c["taps"] or 0) > 0) for a, c in pairs)   # L0 만 침
        c_ = sum(not ((a["taps"] or 0) > 0) and ((c["taps"] or 0) > 0) for a, c in pairs)  # L084 만 침
        L.append("")
        L.append(f"짝 비교(한 번 이상 쳤나): L0 만 친 짝 {b} · L084 만 친 짝 {c_} → 맥니머 정확 검정 p = {mcnemar_exact(b, c_):.4f}")
        d = [(a["taps"] or 0) - (c["taps"] or 0) for a, c in pairs]
        L.append(f"친 횟수 차(L0 − L084) 평균 {np.mean(d):+.2f} · 줄어든 짝 {sum(x < 0 for x in d)} · 같은 짝 {sum(x == 0 for x in d)} · 늘어난 짝 {sum(x > 0 for x in d)}")
        dn, up = sum(x < 0 for x in d), sum(x > 0 for x in d)
        L.append(f"  부호 검정(같은 짝 빼고 줄어든 짝 {dn} 대 늘어난 짝 {up}): p = {mcnemar_exact(dn, up):.6f}")
        b2 = sum(((a["taps"] or 0) >= 2) and not ((c["taps"] or 0) >= 2) for a, c in pairs)
        c2 = sum(not ((a["taps"] or 0) >= 2) and ((c["taps"] or 0) >= 2) for a, c in pairs)
        L.append(f"2번 이상 친 판: L0 {sum((a['taps'] or 0) >= 2 for a, _ in pairs)}/{len(pairs)} · L084 {sum((c['taps'] or 0) >= 2 for _, c in pairs)}/{len(pairs)}"
                 f" → 맥니머 정확 검정(L0 만 {b2} · L084 만 {c2}) p = {mcnemar_exact(b2, c2):.6f}")
        cf = sum(a["cut_free"] for a, _ in pairs), sum(c["cut_free"] for _, c in pairs)
        bc = sum(a["cut_free"] and not c["cut_free"] for a, c in pairs), sum(c["cut_free"] and not a["cut_free"] for a, c in pairs)
        L.append(f"썰기 성공: L0 {cf[0]}/{len(pairs)} · L084 {cf[1]}/{len(pairs)} (같은 놓임) → 맥니머 정확 검정(L0 만 {bc[0]} · L084 만 {bc[1]}) p = {mcnemar_exact(*bc):.4f}")
        early = [a for a, _ in pairs if not a["cut_free"]]
        if early:
            L.append("  L0 썰기 실패 판: " + ", ".join(f"s{a['train_seed']} {a['test_seed']}(칼질 {a.get('cuts_begun')}번 뒤 {a['handoff']} {a['handoff_t']} 초)" for a in early))
        # 칠 때 붙은 편이 있었나(L084), 첫 번째 친 시각
        L.append("")
        allt = [(t, n) for _, c in pairs for (t, n) in c["tap_events"]]
        L.append(f"L084 에서 친 {len(allt)}번 중 붙은 편이 남아 있을 때 {sum(n > 0 for _, n in allt)}번 · 이미 깨끗할 때 {sum(n == 0 for _, n in allt)}번"
                 f"(이런 판 {sum(any(n == 0 for _, n in c['tap_events']) for _, c in pairs)}개)")
        stop = [c for _, c in pairs if (c["attached_end"] or 0) > 0]
        L.append(f"L084 에서 편이 남은 채 끝난 판 {len(stop)}개: " + ", ".join(f"s{c['train_seed']} {c['test_seed']}(친 {c['taps']}번·남은 {c['attached_end']}장)" for c in stop))
        f0 = [a["tap_events"][0][0] for a, _ in pairs if a["tap_events"]]
        f1 = [c["tap_events"][0][0] for _, c in pairs if c["tap_events"]]
        L.append(f"첫 번째 친 시각(넘긴 뒤): L0 가운데 {np.median(f0) / 10:.1f} 초(범위 {min(f0) / 10:.1f}~{max(f0) / 10:.1f}) · "
                 f"L084 가운데 {np.median(f1) / 10:.1f} 초(범위 {min(f1) / 10:.1f}~{max(f1) / 10:.1f})")
        gl = {}
        for _, c in pairs:
            gl.setdefault(c["glued"], []).append(c["taps"] or 0)
        L.append("L084 붙은 편 수별 친 횟수 평균: " + " · ".join(f"{g}장 {np.mean(v):.2f}번({len(v)}판)" for g, v in sorted(gl.items()))
                 + f" · (L0 0장 {np.mean([a['taps'] or 0 for a, _ in pairs]):.2f}번)")
    # 투명 조각(평가 화면에 안 그려진 붙은 편 — docs/FOOD_CUTTING_PROGRESS_ko.md 9절): 정책이 본 편 수는 물리 기록보다 적을 수 있다
    bind = ROOT / "Data/adh_results/video_audit/bind_repro.csv"
    if bind.exists() and pairs:
        import csv
        SCREEN_INVISIBLE = {(1, 1007)}   # 재현이 틀려 화면으로 투명을 확인한 판(점검 문서 2-4절: s1 L084 1007)
        br = {(int(r["ts"]), int(r["seed"])): r for r in csv.DictReader(open(bind)) if r["arm"] == "A1" and r["level"] == "L084"}
        inv0 = [k for k in br if k[1] in SEEDS and int(br[k]["glued_invisible"] or 0) > 0]
        left = [(c["train_seed"], c["test_seed"]) for _, c in pairs if (c["attached_end"] or 0) > 0]
        inv_left = [k for k in left if k in SCREEN_INVISIBLE or int(br[k]["att_invisible"] or 0) > 0]
        L.append(f"투명 조각(bind_repro.csv 근사 + 화면 확인): L084 짝 20판 중 넘길 때 안 보이는 붙은 편이 있던 판 {len(inv0)} · "
                 f"편이 남은 채 끝난 {len(left)}판 중 남은 편이 안 보였던 판 {len(inv_left)}({', '.join(f's{a} {b}' for a, b in sorted(inv_left))}) · "
                 f"보였던 판 {len(left) - len(inv_left)}({', '.join(f's{a} {b}' for a, b in sorted(set(left) - set(inv_left)))})")
    # 떼기를 안 배운 정책(같은 놓임 L084) — 친 횟수 재기가 우연한 움직임을 세지 않는지
    base = {}
    for m in ("A0", "A1c"):
        for ts in TS:
            for s in SEEDS:
                f = EVAL / f"{m}_smolvla_s{ts}" / "L084" / f"ep_{s:05d}.json"
                if f.exists():
                    base.setdefault(m, []).append((json.loads(f.read_text())["outcome"].get("after") or {}).get("taps") or 0)
    L.append("떼기를 안 배운 정책(같은 놓임 L084): " + " · ".join(f"{m} {len(v)}판 친 횟수 합 {sum(v)}" for m, v in base.items()))
    # 시연(A1 학습 데이터) — 떼기 단계가 있던 판·친 횟수
    man = ROOT / "Data/adh_main/merged/A1/manifest.json"
    if man.exists():
        eps = [e for e in json.loads(man.read_text())["episodes"] if e.get("accepted")]
        withu = [e for e in eps if e.get("ticks_unstick", 0) > 0]
        tp = [e["taps"] for e in withu if e.get("taps") is not None]
        L.append(f"A1 시연 {len(eps)}판: 떼기 단계 있음 {len(withu)} · 없음(붙은 편 0) {len(eps) - len(withu)} · "
                 f"친 횟수 평균 {np.mean(tp):.2f}(범위 {min(tp)}~{max(tp)}) · 시연 규칙 = 칼이 깨끗해질 때까지 최대 8번(food_robot_episodes.py tap 고리)")
    txt = "\n".join(L) + "\n"
    (OUT / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
