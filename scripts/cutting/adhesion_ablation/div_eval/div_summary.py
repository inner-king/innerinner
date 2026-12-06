"""시험 환경 넓히기(12-05) 결과 집계 — 12-05 밤 축소판(사용자 결정: 기준 다시 돌리기 없이, 조건 3개, 정오~오후까지 끝나게).

- 기본 장면(기준) = 본 실험 L084(놓임 1000~1019 × 학습 seed 1·2) 중 칼 방향이 튀지 않은 판.
  칼이 튄 15판은 모두 놓임 1010·1014·1017·1018 에 있다. 정책끼리 짝으로 견줄 때는 이 4 놓임을 모든 정책에서 빼서 16 × 2 = 32짝으로 맞춘다.
- 조건 3개(L084dia 오이 지름 · L084cam 앞 카메라 자리 · L084wide 오이 자리·방향 넓힘) × 놓임 5개(DIV_SEEDS) × 정책 6개 = 90판.
  모두 사원수 부호를 고친 정책 서버로 돈다(칼 방향 튐 없음). 지름 조건은 '다시 칼질 받는 문턱'을 고친 판(--rearm_ref_D 0.030).
- 판정: 썰기(계획 없는, 주 판정) · 썰기(원래 칸) · 칼 깨끗 · 썰기+깨끗(계획 없는 썰기 + 칼 깨끗) · 전체 성공(원래 = 원래 칸 썰기 + 칼 깨끗).
- 짝 검정: McNemar 정확 검정(양쪽) — 짝 = (놓임, 학습 seed[, 조건]). 결과가 엇갈린 짝만 센다.

  python scripts/cutting/adhesion_ablation/div_eval/div_summary.py --out_dir Data/adh_results/results_div
"""
import argparse
import json
from math import comb
from pathlib import Path

from div_common import AFFECTED, ARMS, DIV_SEEDS, EVAL, MAIN_SEEDS, episode

CONDS = [("L084dia", "오이 지름(24.6~35.4 mm)"), ("L084cam", "앞 카메라 자리(±3 cm·보는 점 ±2 cm)"),
         ("L084wide", "오이 자리·방향 넓힘(±20 mm·±25°)")]
KEYS = (("cut_free", "계획 없는 썰기"), ("cut_rule", "원래 칸 썰기"), ("clean", "칼 깨끗"),
        ("free_clean", "썰기+깨끗(계획 없는)"), ("success", "전체 성공(원래)"))
PAIRS = (("A1c", "A0"), ("A1", "A0"), ("A1", "A1c"))
CLEAN_MAIN = tuple(s for s in MAIN_SEEDS if s not in AFFECTED)   # 칼 안 튄 놓임 16개


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def cmp_cell(gx, gy, key):
    """두 정책의 짝 비교: '+12 %p (4/0, p 0.12, n 32)'."""
    ks = set(gx) & set(gy)
    if not ks:
        return "-"
    b = sum(gx[k][key] and not gy[k][key] for k in ks)
    c = sum(gy[k][key] and not gx[k][key] for k in ks)
    pv = mcnemar(b, c)
    pf = "< 0.001" if pv < 0.001 else f"{pv:.3f}" if pv < 0.01 else f"{pv:.2f}"
    return f"{100 * (b - c) / len(ks):+.0f} %p ({b}/{c}, p {pf}, n {len(ks)})"


def rate(g, key):
    if not g:
        return "-"
    n = len(g)
    v = sum(r[key] for r in g.values())
    return f"{v}/{n} ({100 * v / n:.0f} %)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 판 읽기: 본 실험 L084(놓임 20 × 학습 seed 2) · 조건 3개(놓임 5 × 학습 seed 2)
    main_all = {arm: {} for arm in ARMS}     # (학습 seed, 놓임) → 판
    cond = {c: {arm: {} for arm in ARMS} for c, _ in CONDS}
    rows = []
    for arm in ARMS:
        for ts in (1, 2):
            for s in MAIN_SEEDS:
                r = episode(EVAL / f"{arm}_smolvla_s{ts}" / "L084", s)
                if r is not None:
                    main_all[arm][(ts, s)] = r
                    rows.append(dict(r, cond="L084", arm=arm, train_seed=ts, test_seed=s))
            for c, _ in CONDS:
                for s in DIV_SEEDS:
                    r = episode(EVAL / f"{arm}_smolvla_s{ts}" / c, s)
                    if r is not None:
                        cond[c][arm][(ts, s)] = r
                        rows.append(dict(r, cond=c, arm=arm, train_seed=ts, test_seed=s))
    with open(out / "div_episodes.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    main_pair = {arm: {k: v for k, v in main_all[arm].items() if k[1] in CLEAN_MAIN} for arm in ARMS}   # 튄 놓임 4개 뺌(32짝)
    main_nojump = {arm: {k: v for k, v in main_all[arm].items() if not v.get("yaw_jumps")} for arm in ARMS}  # 튄 판만 뺌
    main_same5 = {arm: {k: v for k, v in main_all[arm].items() if k[1] in DIV_SEEDS} for arm in ARMS}   # 조건과 같은 놓임 5개

    L = []
    p = L.append
    n_cond = sum(len(g) for c in cond.values() for g in c.values())
    p("# 시험 환경 넓히기 결과 (12-05 밤 축소판) — 정책 6개(A0·A1c·A1 × 학습 seed 1·2)")
    p(f"조건 3개 × 놓임 {list(DIV_SEEDS)} × 정책 6 = 90판 중 끝난 판 {n_cond}. "
      "기본 장면 = 본 실험 L084 중 칼 방향이 안 튄 판(튄 15판은 모두 놓임 1010·1014·1017·1018).")
    p("A0 = 붙지 않는 시연으로 학습, A1c = 붙는 시연으로 썰기만, A1 = 붙는 시연으로 썰기 + 칼에 붙은 편 떼기.")
    p("짝 비교 칸: '앞 − 뒤 %p (앞만 성공 짝/뒤만 성공 짝, McNemar p, 짝 수)'.\n")

    # ---- 1. 기본 장면
    p("## 1. 기본 장면(본 실험) — 칼 방향이 튄 판 뺌")
    p("### 1-1. 튄 놓임 4개를 모든 정책에서 뺌(놓임 16 × 학습 seed 2 = 정책마다 32판, 같은 판끼리 짝)")
    p("| 판정 | A0 | A1c | A1 | A1c − A0 | A1 − A0 | A1 − A1c |")
    p("|---|---|---|---|---|---|---|")
    for key, kname in KEYS:
        p(f"| {kname} | " + " | ".join(rate(main_pair[arm], key) for arm in ARMS) + " | "
          + " | ".join(cmp_cell(main_pair[x], main_pair[y], key) for x, y in PAIRS) + " |")
    p("\n### 1-2. 튄 판만 뺌(정책마다 판 수가 다름 — A1 은 튄 놓임에서도 대부분 안 튐)")
    p("| 판정 | A0 | A1c | A1 |")
    p("|---|---|---|---|")
    for key, kname in KEYS:
        p(f"| {kname} | " + " | ".join(rate(main_nojump[arm], key) for arm in ARMS) + " |")

    # ---- 2. 조건마다
    for key, kname in KEYS:
        p(f"\n## {kname} — 조건 × 정책 (성공/판)")
        p("| 조건 | A0 | A1c | A1 | A1c − A0 | A1 − A0 | A1 − A1c |")
        p("|---|---|---|---|---|---|---|")
        lines = [("기본 장면(같은 놓임 5개, 본 실험)", main_same5)] + [(cn, cond[c]) for c, cn in CONDS]
        for name, g in lines:
            if not any(g.values()):
                continue
            p(f"| {name} | " + " | ".join(rate(g[arm], key) for arm in ARMS) + " | "
              + " | ".join(cmp_cell(g[x], g[y], key) for x, y in PAIRS) + " |")

    # ---- 3. 모두 합침
    def merged(parts):
        g = {arm: {} for arm in ARMS}
        for tag, part in parts:
            for arm in ARMS:
                for k, v in part[arm].items():
                    g[arm][(tag,) + k] = v
        return g
    new3 = merged([(c, cond[c]) for c, _ in CONDS])
    allg = merged([("L084", main_pair)] + [(c, cond[c]) for c, _ in CONDS])
    p("\n## 3. 모두 합침 — 정책끼리 차이가 있나")
    p("짝 = (조건, 놓임, 학습 seed). '새 조건 3개' = 이번에 돌린 판만, '기본 장면 + 새 조건' = 1-1 의 32짝 + 새 조건 판.")
    p("| 판정 | 묶음 | A0 | A1c | A1 | A1c − A0 | A1 − A0 | A1 − A1c |")
    p("|---|---|---|---|---|---|---|---|")
    for key, kname in KEYS:
        for name, g in (("새 조건 3개", new3), ("기본 장면 + 새 조건", allg)):
            if not any(g.values()):
                continue
            p(f"| {kname} | {name} | " + " | ".join(rate(g[arm], key) for arm in ARMS) + " | "
              + " | ".join(cmp_cell(g[x], g[y], key) for x, y in PAIRS) + " |")

    # ---- 4. 조건 − 기본 장면(같은 정책·놓임·학습 seed)
    p("\n## 4. 조건 − 기본 장면 (같은 정책·놓임·학습 seed 짝, 정책마다 놓임 5 × 학습 seed 2 = 10짝)")
    p("기본 장면 판은 본 실험(12-02~04)이다. 시뮬이 판마다 조금씩 달라(계획 3-3절) 같은 판을 다시 해도 판정이 뒤집힐 수 있다 — 작은 차이는 그 흔들림일 수 있음.")
    for key, kname in KEYS[:3]:
        p(f"\n### {kname}")
        p("| 조건 | A0 | A1c | A1 |")
        p("|---|---|---|---|")
        for c, cn in CONDS:
            p(f"| {cn} | " + " | ".join(cmp_cell(cond[c][arm], main_same5[arm], key) for arm in ARMS) + " |")

    # ---- 5. 실패한 판
    p("\n## 5. 계획 없는 썰기에 실패한 조건 판 — 조건 값과 함께")
    p("| 조건 | 정책 | 학습 seed | 놓임 | 칼질 시작 | 끝 까닭 | 끝부터 편 두께(mm) | 그 판 조건 값 |")
    p("|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["cond"] == "L084" or r["cut_free"]:
            continue
        cv = {"L084cam": f"카메라 {r['cam_dpos_mm']} / 보는 점 {r['cam_dlook_mm']} mm",
              "L084wide": f"방향 {r['place_yaw']}° 옮김 {r['shift_mm']} mm",
              "L084dia": f"지름 {r['D_mm']} mm · 다시 칼질 문턱 윗면 + {r.get('rearm_mm')} mm"}.get(r["cond"], "")
        p(f"| {r['cond']} | {r['arm']} | {r['train_seed']} | {r['test_seed']} | {r['cuts_begun']} | {r['reason']} | {r['th4']} | {cv} |")

    # ---- 5-2. 25 초 시간이 끝난 판(12-06 더함, 같은 날 고침).
    #      timeout_in_food = 칼이 오이 속 → 떼기 단계로 안 넘김 → '칼 깨끗'은 정의상 실패.
    #      timeout_above   = 칼이 오이 위 → 25 초에 떼기 단계로 넘겨 평소처럼 150 틱 더 봄(food_policy_eval.py 430행).
    def cond_txt(r):
        if r["cond"] == "L084" and r["test_seed"] in AFFECTED:
            return "칼 방향이 튄 놓임 — 1-1 표·조건 비교에서 뺌"
        return {"L084cam": f"카메라 {r['cam_dpos_mm']} mm", "L084wide": f"방향 {r['place_yaw']}°",
                "L084dia": f"지름 {r['D_mm']} mm"}.get(r["cond"], "")
    to = [r for r in rows if str(r.get("reason")).startswith("timeout")]
    if to:
        p("\n## 5-2. 25 초 시간이 끝난 판")
        p("칼이 오이 속이면(`timeout_in_food`) 떼기 단계로 안 넘겨 '칼 깨끗'은 정의상 실패다. "
          "칼이 오이 위면(`timeout_above`) 25 초에 떼기 단계로 넘겨 평소처럼 판정한다.")
        p("| 조건 | 정책 | 학습 seed | 놓임 | 끝 까닭 | 칼질 시작 | 끝부터 편 | 계획 없는 썰기 | 칼 깨끗 | 그 판 조건 값 |")
        p("|---|---|---|---|---|---|---|---|---|---|")
        for r in to:
            p(f"| {r['cond']} | {r['arm']} | {r['train_seed']} | {r['test_seed']} | {r['reason']} | {r['cuts_begun']} | {len(r['th4'])}장 | "
              f"{'O' if r['cut_free'] else 'X'} | {'O' if r['clean'] else 'X'} | {cond_txt(r)} |")

    # ---- 5-3. 편을 한 장도 못 썰었는데 '칼 깨끗'으로 센 판(12-06 더함) — 붙을 편이 없어 정의상 깨끗. '썰기+깨끗' 에는 영향 없음
    tc = [r for r in rows if r["clean"] and len(r["th4"]) == 0]
    if tc:
        p("\n## 5-3. 편을 한 장도 못 썰었는데 '칼 깨끗'으로 센 판 — 칼에 붙을 편이 없었을 뿐('썰기+깨끗' 에는 영향 없음)")
        p("| 조건 | 정책 | 학습 seed | 놓임 | 끝 까닭 | 칼질 시작 | 그 판 조건 값 |")
        p("|---|---|---|---|---|---|---|")
        for r in tc:
            p(f"| {r['cond']} | {r['arm']} | {r['train_seed']} | {r['test_seed']} | {r['reason']} | {r['cuts_begun']} | {cond_txt(r)} |")

    # ---- 6. 곁가지: 튄 놓임을 고친 서버로 다시 돈 판(12-05 기준 단계를 멈추기 전에 끝난 것)
    side = []
    for arm in ARMS:
        for ts in (1, 2):
            for s in AFFECTED:
                r = episode(EVAL / f"{arm}_smolvla_s{ts}" / "L084q", s)
                if r is not None:
                    o = main_all[arm].get((ts, s), {})
                    side.append(f"- {arm} s{ts} 놓임 {s}: 본 실험(튐 {o.get('yaw_jumps')}) 썰기 {'O' if o.get('cut_free') else 'X'} {o.get('th4')} "
                                f"→ 고친 서버 썰기 {'O' if r['cut_free'] else 'X'} {r['th4']} (튐 {r.get('yaw_jumps')})")
    if side:
        p("\n## 6. 곁가지 — 칼이 튄 놓임을 부호 고친 서버로 다시 돈 판(기준 단계를 멈추기 전에 끝난 것만, 결과 표에는 안 넣음)")
        L.extend(side)

    # ---- 7. 판당 시간
    p("\n## 7. 판당 시간(조건 판, 분)")
    for c, cn in CONDS:
        ws = [r["wall_s"] for arm in ARMS for r in cond[c][arm].values() if r.get("wall_s")]
        if ws:
            p(f"- {cn}: {len(ws)}판, 평균 {sum(ws) / len(ws) / 60:.1f} · 최대 {max(ws) / 60:.1f}")
    txt = "\n".join(L)
    (out / "summary.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
