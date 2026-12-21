"""12-08 영상 점검(verify_all_322.py) 다시 확인 — 설명: docs/FOOD_CUTTING_PROGRESS_ko.md 12절.

세 가지를 저장된 판 데이터로 다시 본다. 결과는 <out_dir>/recheck_1208.txt(verify_all_322.py 를 먼저 돌릴 것).
  1. 넘긴 뒤 도마를 안 쳤는데(taps=0) 칼에 붙은 편이 다 떨어진 판: 떨어진 순간 손이 넘긴 자리에서 얼마나 떨어져 있었고
     얼마나 빨리 움직였는지, 칼날이 도마 면에서 얼마나 높았는지. (verify_all_322 은 처음에 넘긴 뒤 전체 이동량 > 40 mm 면 모두 '허공 털기'로 셌다 → 12-08 에 떨어진 순간 기준으로 고침.)
  2. 시연 끝부분: A0 시연은 마지막 칼질 뒤 몇 틱 쉬고 끝나는지, A1 시연은 그 뒤 무엇이 이어지는지.
  3. 짝 비교: 같은 학습 seed·놓임을 두 정책이 각각 푼 판끼리 McNemar 정확 검정(verify 문서 일부 p 값은 짝을 무시한 피셔 검정).
실행: python scripts/cutting/adhesion_ablation/adh_sweep/video_audit/recheck_1208.py   (numpy 만)
"""
import json
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]   # 저장소 뿌리(scripts/cutting/adhesion_ablation/adh_sweep/video_audit/ 에서 다섯 위)
EVAL = ROOT / "Data/adh_main/eval"
MERGED = ROOT / "Data/adh_main/merged"
HERE = Path(__file__).resolve().parent
_ap = __import__("argparse").ArgumentParser()
_ap.add_argument("--out_dir", default=str(ROOT / "Data/adh_results/video_audit_1208"), help="verify_all_322.json 이 있고 recheck_1208.txt 를 둘 곳")
OUT = Path(_ap.parse_args().out_dir)
TOP = 0.76 + 0.018  # 도마 면 높이(m) = food_policy_eval.py 의 TABLE_H + BOARD_T (verify_all_322 도 12-08 에 0.777 → 0.778 로 고침)
L084_SIGN = {1010, 1014, 1017, 1018}  # 본 실험 L084 에서 칼 방향 튐(사원수 부호) 판 — 정상 32짝에서 뺌
WIDE_OOD = {1004, 1009}  # L084wide 학습 범위 밖 방향


def mcn(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def fisher(a, b, c, d):
    """2x2 [[a,b],[c,d]] 양쪽 피셔 정확 검정(초기하 확률이 관측값 이하인 표를 모두 더함)."""
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d
    p = lambda x: comb(r1, x) * comb(r2, c1 - x) / comb(n, c1)  # noqa: E731
    p0 = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, c1 - r2), min(r1, c1) + 1) if p(x) <= p0 * (1 + 1e-9)))


out = []
P = out.append

# 1. taps=0 인데 붙은 편이 다 떨어진 판
P("## 1. 도마를 안 쳤는데(taps=0) 붙은 편이 다 떨어진 판 — 떨어진 순간")
P("   (손 = 상태 벡터 9~11칸 손 위치, 넘긴 자리 기준. 날 높이 = 도마 면 0.778 m 위. 속도 = 앞뒤 0.5초 평균)")
for jp in sorted(EVAL.glob("**/ep_*.json")):
    o = json.loads(jp.read_text())["outcome"]
    glued = len((o.get("handoff") or {}).get("glued") or [])
    af = o.get("after") or {}
    if not (glued > 0 and af.get("attached_end") == 0 and (af.get("taps") or 0) == 0):
        continue
    z = np.load(jp.with_suffix(".npz"))
    h, st, ez, att = int(z["handoff_tick"]), z["state"], z["edge_z"], z["attached"]
    spt = max(1, int(round(len(ez) / len(st))))
    hand = st[h:, 9:12] * 1000.0
    disp_all = float(np.max(np.linalg.norm(hand - hand[0], axis=1)))
    ev = []
    if att[0] < glued:
        ev.append(f"넘기는 순간 {glued - int(att[0])}장(손 0 mm)")
    for k in range(1, len(att)):
        if att[k] < att[k - 1]:
            d = float(np.linalg.norm(hand[k] - hand[0]))
            a, b = max(0, k - 5), min(len(hand) - 1, k + 5)
            v = float(np.linalg.norm(hand[b] - hand[a]) / ((b - a) * 0.1))
            g = h + k
            zt = (float(ez[g * spt:(g + 1) * spt].mean()) - TOP) * 1000
            ev.append(f"{k / 10:.1f}초 손 {d:.0f} mm·{v:.0f} mm/s·날 {zt:.0f} mm")
    moving = any("mm/s" in e and float(e.split("·")[1].split()[0]) >= 9 and float(e.split("손 ")[1].split()[0]) > 40 for e in ev)
    kind = "팔 움직이는 중" if moving else "가만히(넘길 때·직후)"
    P(f"  {jp.parent.parent.name:22s} {jp.parent.name:8s} #{jp.stem[3:]}: {glued}장 → 0 | {kind:12s} | 넘긴 뒤 최대 이동 {disp_all:.0f} mm | " + " ; ".join(ev))

# 2. 시연 끝부분
P("")
P("## 2. 시연 끝부분(합친 시연 Data/adh_main/merged, 틱 = 0.1초)")
for arm in ("A0", "A1"):
    lens, tails, extra = [], Counter(), []
    for p in sorted((MERGED / arm).glob("ep_*.npz")):
        ph = [str(x) for x in np.load(p)["tick_phase"]]
        lens.append(len(ph))
        runs = []
        for x in ph:
            if runs and runs[-1][0] == x:
                runs[-1][1] += 1
            else:
                runs.append([x, 1])
        names = [r[0] for r in runs]
        last_cut = max(i for i, nm in enumerate(names) if nm.startswith(("cut", "dwell", "withdraw", "top")))
        tails[" → ".join(f"{nm}" for nm in names[last_cut:last_cut + 4])] += 1
        extra.append(sum(r[1] for r in runs[last_cut + 1:]))
    P(f"  {arm}: 시연 {len(lens)}판, 길이 {min(lens)}~{max(lens)}틱(중앙 {int(np.median(lens))}), 마지막 칼질 단계 뒤 틱 수 {min(extra)}~{max(extra)}(중앙 {int(np.median(extra))})")
    for k, v in tails.most_common(3):
        P(f"     {v:3d}판: {k} …")
z0 = np.load(sorted((MERGED / "A0").glob("ep_*.npz"))[0])
P(f"  A0 첫 시연 마지막 단계: {[str(x) for x in z0['tick_phase'][-7:]]}")

# 3. 짝 비교
P("")
P("## 3. 짝 비교 (같은 학습 seed·놓임, 'A만 성공 : B만 성공', McNemar 정확) — 숫자 출처 verify_all_322.json")
R = json.loads((OUT / "verify_all_322.json").read_text())
idx = {(r["suite"], r["arm"], r["ts"], r["seed"]): r for r in R}


def in_id(r):
    return not ((r["suite"] == "L084" and r["seed"] in L084_SIGN) or (r["suite"] == "L084wide" and r["seed"] in WIDE_OOD))


def paired(suites, x, y, f, filt=lambda r: True):
    n = b = c = 0
    for (s, a, ts, sd), r in idx.items():
        o = idx.get((s, y, ts, sd))
        if s in suites and a == x and o is not None and filt(r):
            n += 1
            b += f(r) and not f(o)
            c += f(o) and not f(r)
    return f"{n}짝 {b} : {c}, p {mcn(b, c):.2g}"


S = lambda r: r["strict4"]  # noqa: E731
STALL = lambda r: r["stall"]  # noqa: E731
FT = lambda r: r["after_mode"] == "clean_false_tap"  # noqa: E731
FAM = {"L084", "L084cam", "L084dia", "L084wide"}
P(f"  L0·L060 새 코드 썰기(엄격) A2 대 A1: {paired({'L0_vf', 'L060_vf'}, 'A2', 'A1', S)}  (짝 무시 피셔 20/20 대 14/20 = p {fisher(20, 0, 14, 6):.3f})")
P(f"  L084 계열 학습 범위 안 썰기(엄격) A1c 대 A0: {paired(FAM, 'A1c', 'A0', S, in_id)}")
P(f"  L084 계열 학습 범위 안 썰기(엄격) A1 대 A0: {paired(FAM, 'A1', 'A0', S, in_id)}")
P(f"  L084 계열 학습 범위 안 4초 넘게 멈춤 A0 대 A1c: {paired(FAM, 'A0', 'A1c', STALL, in_id)}")
P(f"  L084 계열 학습 범위 안 4초 넘게 멈춤 A0 대 A1: {paired(FAM, 'A0', 'A1', STALL, in_id)}")
P(f"  L0 새 코드 빈 칼 헛치기 A1 대 A2(같은 놓임): {paired({'L0_vf'}, 'A1', 'A2', FT)}")
P(f"  (verify 문서의 'A1 L0 30판 19 대 A2 10판 2, p 0.028' = 12-07 옛 판 20판을 섞은 짝 없는 피셔: p {fisher(19, 11, 2, 8):.3f})")
P(f"  L060 붙은 판 떼기 A1 9/9 대 A2 5/7(짝 없음, 피셔): p {fisher(9, 0, 5, 2):.3f}")
P("")
P("## 4. A2 빈 칼 판(넘길 때 붙은 편 0) — 넘긴 뒤 손 이동·칼날 최저 높이(도마 면 0.778 m 위)")
for r in sorted((r for r in R if r["arm"] == "A2" and r["glued"] == 0), key=lambda r: (r["suite"], r["ts"], r["seed"])):
    P(f"  {r['suite']:8s} s{r['ts']} #{r['seed']}: 이동 {r['disp']:.0f} mm, 날 최저 {r['ez_above_mm']:.1f} mm, 친 횟수 {r['taps']}, 칼 밀림 {r['drift']:.2f} mm")
for r in R:
    if r["suite"] == "smoke_L200":
        P(f"  (L200 시험 판 {r['arm']} s{r['ts']} #{r['seed']}: 친 횟수 {r['taps']}, 붙은 편 {r['glued']} → {r['att_end']}, 칼 밀림 {r['drift']:.2f} mm)")

(OUT / "recheck_1208.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
