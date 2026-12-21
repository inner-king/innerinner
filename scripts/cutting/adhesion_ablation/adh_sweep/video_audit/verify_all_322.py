"""Data/adh_main/eval 전체 322판 정량 교차검증 스크립트 (2026-12-08, 설명: docs/FOOD_CUTTING_PROGRESS_ko.md 12절).

모든 실험군(L0_vf, L060_vf, L0_old_A1, L084, L084cam, L084dia, L084wide, L084q, smoke 7판, old_handoff 1판)에 대해
썰기(strict4/cut_free/cuts/n_sl/stall/reason), 넘기기 이후 행동(disp/path/ez_min/after_mode),
투명조각(unbound_visible), 칼밀림(drift) 등을 일괄 산출해 txt/json으로 저장한다.

12-08 고침(처음 판에서 찾은 잘못 두 가지):
  - 도마 면 높이 BOARD_Z 0.777 → 0.778 m(= food_policy_eval.py 의 TABLE_H 0.76 + BOARD_T 0.018). 처음 값은 ez_above_mm 를 1 mm 높게 냈다.
  - 도마를 안 쳤는데(taps=0) 붙은 편이 다 떨어진 판의 분류: 넘긴 뒤 전체 이동량이 아니라 "편이 떨어진 순간 손이 넘긴 자리에서 40 mm 넘게 떨어져 있었나"로
    가른다(stuck_airshake_success = 팔이 움직이는 동안 떨어짐, stuck_passive_drop = 넘길 때·직후 가만히 있을 때 떨어짐). 처음 규칙은
    넘긴 지 0.1초 만에 떨어진 판(A1 L084cam s1 #1004)도 뒤에 팔이 움직였다는 까닭으로 허공 털기로 셌다.
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R87 = HERE.parent.parent   # scripts/cutting/adhesion_ablation
sys.path.insert(0, str(R87 / "div_eval"))
_ap = __import__("argparse").ArgumentParser()
_ap.add_argument("--out_dir", default=str(HERE.parents[4] / "Data/adh_results/video_audit_1208"), help="verify_all_322.txt·json 을 둘 곳")
OUT = Path(_ap.parse_args().out_dir)
OUT.mkdir(parents=True, exist_ok=True)
from div_common import EVAL, TOL, free_slices, judge_free  # noqa: E402

BOARD_Z = 0.778  # 도마 면(m) = TABLE_H 0.76 + BOARD_T 0.018 (12-08 고침, 처음 0.777)
YAW_JUMP_SEEDS = {1010, 1014, 1017, 1018}


def classify_after(glued, att_end, taps, disp, moved_at_detach=None):
    t = taps or 0
    if glued == 0:
        if t > 0:
            return "clean_false_tap"
        if np.isfinite(disp) and disp > 40.0:
            return "clean_empty_move"
        return "clean_stay_still"
    else:
        if att_end == 0:
            if t > 0:
                return "stuck_tap_success"
            moved = moved_at_detach if moved_at_detach is not None else (np.isfinite(disp) and disp > 40.0)
            if moved:  # 12-08: 떨어진 순간 손이 넘긴 자리에서 40 mm 넘게 떨어져 있었나
                return "stuck_airshake_success"
            return "stuck_passive_drop"
        else:
            if t > 0:
                return "stuck_tap_fail"
            if np.isfinite(disp) and disp > 40.0:
                return "stuck_airshake_fail"
            return "stuck_no_attempt"


def parse_suite(rel_dir: str):
    parts = rel_dir.split("/")
    model = parts[0]
    sub = "/".join(parts[1:])
    arm = model.split("_smolvla")[0]
    ts = 1 if "_s1" in model else (2 if "_s2" in model else 0)
    is_vf = "_vf" in model
    is_smoke = "_smoke" in model
    if is_smoke:
        suite = f"smoke_{sub}"
    elif sub == "L084dia/old_handoff_rule":
        suite = "extra_L084dia_oldhandoff"
    elif is_vf:
        suite = f"{sub}_vf"
    elif sub == "L0":
        suite = "L0_old_l0tap"
    else:
        suite = sub
    return suite, arm, ts, is_vf, is_smoke


def inspect_ep(jpath: Path):
    rel_dir = str(jpath.parent.relative_to(EVAL))
    seed = int(jpath.stem.split("_")[1])
    suite, arm, ts, is_vf, is_smoke = parse_suite(rel_dir)
    info = json.loads(jpath.read_text())
    oc = info["outcome"]
    c = oc.get("cut") or {}
    ho = oc.get("handoff") or {}
    af = oc.get("after") or {}
    ok, _ = judge_free(oc)
    sl = free_slices(c.get("pieces_free") or [])
    contiguous = all(
        a["x_mm"] - b["x_mm"] <= 0.5 * (a["thickness_mm"] + b["thickness_mm"]) + 1.5
        for a, b in zip(sl, sl[1:])
    )
    sl4 = (
        len(sl) == 4
        and all(abs(p["thickness_mm"] - 3.0) <= TOL for p in sl)
        and contiguous
        and bool(oc.get("held"))
        and not c.get("sim_blown")
        and c.get("reason") != "timeout_in_food"
    )
    cuts = int(c.get("cuts_begun") or 0)
    strict4 = bool(sl4 and cuts == 4)
    clean = bool(oc.get("success_clean"))
    reason = c.get("reason") or "?"
    t0 = [q["t0_s"] for q in (c.get("per_cut") or [])]
    gaps = [round(b - a, 2) for a, b in zip(t0, t0[1:])]
    stall = any(g > 4.0 for g in gaps) or reason in ("timeout_above", "timeout_in_food")
    glued_list = ho.get("glued") or []
    glued = len(glued_list)
    glued_n = glued
    att_end = af.get("attached_end")
    taps = af.get("taps")
    drift = float(oc.get("hand_drift_mm_max") or 0.0)
    unbound_list = ho.get("unbound_visible") if "unbound_visible" in ho else None

    # npz metrics
    npz_p = jpath.with_suffix(".npz")
    disp = path = ez_min = ez_above = float("nan")
    detach_times = []
    detach_disp = []   # 편이 떨어진 순간 손이 넘긴 자리에서 떨어진 거리(mm), 넘기는 순간 떨어진 편은 0
    p = None
    sc = 1.0
    if npz_p.exists():
        z = np.load(npz_p)
        h = int(z["handoff_tick"])
        st = z["state"]
        ez = z["edge_z"]
        att = z["attached"]
        n = len(st)
        if 0 <= h < n:
            p = st[h:n, 9:12]
            sc = 1000.0 if np.max(np.abs(p)) < 10.0 else 1.0
            disp = float(np.max(np.linalg.norm(p - p[0], axis=1)) * sc)
            path = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)) * sc) if len(p) > 1 else 0.0
            spt = max(1, int(round(len(ez) / max(n, 1))))
            ez_a = ez[h * spt:]
            if len(ez_a):
                ez_min = float(np.min(ez_a))
                ez_above = (ez_min - BOARD_Z) * 1000.0
        if p is not None and len(att) and int(att[0]) < glued_n:
            detach_disp.append(0.0)
        for k in range(1, len(att)):
            if int(att[k]) < int(att[k - 1]):
                detach_times.append(round(k / 10.0, 1))
                if p is not None:
                    detach_disp.append(round(float(np.linalg.norm(p[min(k, len(p) - 1)] - p[0]) * sc), 1))

    moved_at_detach = any(d > 40.0 for d in detach_disp) if detach_disp else None
    after_mode = classify_after(glued, att_end if att_end is not None else 0, taps, disp, moved_at_detach)
    return dict(
        suite=suite, rel_dir=rel_dir, arm=arm, ts=ts, seed=seed, is_vf=is_vf, is_smoke=is_smoke,
        yaw_jump_seed=(suite == "L084" and seed in YAW_JUMP_SEEDS),
        cut_free=bool(ok), strict4=strict4, clean=clean, both=bool(strict4 and clean),
        cuts=cuts, n_sl=len(sl), th=[round(p["thickness_mm"], 2) for p in sl],
        reason=reason, gaps=gaps, stall=stall,
        glued=glued, att_end=att_end, taps=taps, drift=round(drift, 2),
        disp=round(disp, 1) if np.isfinite(disp) else None,
        path=round(path, 1) if np.isfinite(path) else None,
        ez_above_mm=round(ez_above, 1) if np.isfinite(ez_above) else None,
        after_mode=after_mode, detach_times=detach_times, detach_disp=detach_disp,
        unbound_n=len(unbound_list) if unbound_list is not None else None,
    )


def main():
    js = sorted(Path(p) for p in glob.glob(str(EVAL / "**" / "ep_*.json"), recursive=True))
    recs = [inspect_ep(p) for p in js]
    (OUT / "verify_all_322.json").write_text(json.dumps(recs, ensure_ascii=False, indent=2))

    lines = []
    P = lines.append
    P(f"# Data/adh_main/eval 전체 {len(recs)}판 정량 교차검증")
    P("")
    P("## 1. 실험군 × 정책별 종합 집계")
    P(f"{'실험군':22s} {'정책':4s} {'판수':>4s} | {'주썰기':>6s} {'엄격4':>6s} {'깨끗':>6s} {'둘다':>6s} | {'멈춤':>4s} {'>4칼':>4s} {'<4칼':>4s} | {'정지':>3s} {'빈허공':>4s} {'헛치기':>4s} {'자발':>3s} {'허공성':>4s} {'타격성':>4s} {'미시도':>4s} {'타격실':>4s} | {'이동중':>6s} {'밀림중':>6s}")

    order = [
        "L0_vf", "L0_old_l0tap", "L060_vf",
        "L084", "L084_clean32", "L084cam", "L084dia", "L084wide", "L084wide_id", "L084wide_ood", "L084q",
        "smoke_L200", "smoke_L084cam", "smoke_L084dia", "smoke_L084wide", "smoke_L084q", "extra_L084dia_oldhandoff",
    ]
    by_suite = defaultdict(list)
    for r in recs:
        by_suite[r["suite"]].append(r)
        if r["suite"] == "L084" and not r["yaw_jump_seed"]:
            by_suite["L084_clean32"].append(r)
        if r["suite"] == "L084wide":
            if r["seed"] in (1004, 1009):
                by_suite["L084wide_ood"].append(r)
            else:
                by_suite["L084wide_id"].append(r)

    for s in order:
        if s not in by_suite:
            continue
        for arm in ("A0", "A1c", "A1", "A2"):
            sub = [r for r in by_suite[s] if r["arm"] == arm]
            if not sub:
                continue
            n = len(sub)
            cf = sum(r["cut_free"] for r in sub)
            st4 = sum(r["strict4"] for r in sub)
            cl = sum(r["clean"] for r in sub)
            bo = sum(r["both"] for r in sub)
            stl = sum(r["stall"] for r in sub)
            gt4 = sum(r["cuts"] > 4 for r in sub)
            lt4 = sum(r["cuts"] < 4 for r in sub)
            mc = lambda m: sum(r["after_mode"] == m for r in sub)  # noqa: E731
            disps = [r["disp"] for r in sub if r["disp"] is not None]
            drifts = [r["drift"] for r in sub]
            d_med = f"{np.median(disps):5.1f}" if disps else "   - "
            dr_med = f"{np.median(drifts):5.2f}" if drifts else "   - "
            P(f"{s:22s} {arm:4s} {n:4d} | {cf:2d}/{n:<3d} {st4:2d}/{n:<3d} {cl:2d}/{n:<3d} {bo:2d}/{n:<3d} | {stl:4d} {gt4:4d} {lt4:4d} | {mc('clean_stay_still'):3d} {mc('clean_empty_move'):4d} {mc('clean_false_tap'):4d} {mc('stuck_passive_drop'):3d} {mc('stuck_airshake_success'):4d} {mc('stuck_tap_success'):4d} {mc('stuck_no_attempt'):4d} {mc('stuck_tap_fail'):4d} | {d_med:>6s} {dr_med:>6s}")
        P("")

    P("## 2. 전체 322판 중 'taps=0 인데 glued>0 → att_end=0' 전부 (자발탈락 vs 허공털기)")
    for r in recs:
        if r["glued"] > 0 and r["att_end"] == 0 and (r["taps"] or 0) == 0:
            P(f"  {r['suite']:16s} {r['arm']:3s} s{r['ts']} #{r['seed']}: mode={r['after_mode']:22s} glued={r['glued']}->0 disp={r['disp']}mm path={r['path']}mm ez_above={r['ez_above_mm']}mm detach={r['detach_times']} 손@떨어짐={r['detach_disp']}mm")

    P("")
    P("## 3. A1 L0 전체 30판 비교 (12-07 옛코드 20판 vs 12-07 새코드 10판) vs A2 L0 10판")
    for label, flt in [
        ("A1 L0_old (12-07, 20판)", lambda r: r["suite"] == "L0_old_l0tap" and r["arm"] == "A1"),
        ("A1 L0_vf  (12-07, 10판)", lambda r: r["suite"] == "L0_vf" and r["arm"] == "A1"),
        ("A1 L0 합계(30판)", lambda r: r["suite"] in ("L0_old_l0tap", "L0_vf") and r["arm"] == "A1"),
        ("A2 L0_vf  (12-08, 10판)", lambda r: r["suite"] == "L0_vf" and r["arm"] == "A2"),
    ]:
        sub = [r for r in recs if flt(r)]
        n = len(sub)
        P(f"  {label:24s}: strict4={sum(r['strict4'] for r in sub):2d}/{n}, early(<4)={sum(r['cuts']<4 for r in sub):2d}/{n}, false_tap={sum(r['after_mode']=='clean_false_tap' for r in sub):2d}/{n}, empty_move={sum(r['after_mode']=='clean_empty_move' for r in sub):2d}/{n}, stay_still={sum(r['after_mode']=='clean_stay_still' for r in sub):2d}/{n}, disp_med={np.median([r['disp'] for r in sub]):.1f}mm, drift_med={np.median([r['drift'] for r in sub]):.2f}mm")

    out_txt = OUT / "verify_all_322.txt"
    out_txt.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
