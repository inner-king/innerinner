# SPDX-License-Identifier: Apache-2.0
"""Summary of dicing policy evaluation runs (dice_eval.sh: tofu_policy_episodes.py --mode policy --dice-eval).

ElRobot dice episodes need --board-gap-mm X (no default): each one's dice_board_gap_mm must be X (policy/draw_gate.py).
ElRobot episodes need --knife KEY (no default): each one's knife (an old record: v4_handmade) must be KEY.
Usage: dice_eval_summary.py [--trial] [--board-gap-mm X] <label>=<run dir> [<label>=<run dir> ...]   (a run dir holds ep_<seed>.json files)
ElRobot episodes read together (all the labels of one call) carry one draw_range record, from the base file unless --trial
(policy/draw_gate.py).

The planned cut count and the expected piece count come from each episode's outcome.dice record (planned_cuts,
expected_pieces). A run whose episodes disagree on them, or lack them, is refused rather than mixed or defaulted.
Prints one table per label (one row per episode) and an aggregate line with Wilson 95 % intervals for the success
rates. An ElRobot episode counts in none of them without a safety record that saw no contact (safety_posthoc.py); the
episodes with a contact and without a verdict are counted on a line of their own. basic / strict are the evaluator's own verdicts (dice_success in tofu_policy_episodes.py): basic = every planned
cut through and >= 90 % of the expected pieces (expected_pieces, 25 for a 4+4 run); strict adds the mass band 0.5-1.5 x ideal, crumbs <= 2 %, board <= 2 mm,
other objects <= 10 mm and a held knife. The evaluator's basic counts an extra stroke that does not cut through against
the policy (n_cuts 9 of 8 planned makes all_cuts_complete false), and that draft judgement was proposed on 2026-10-28
and not agreed, so a second reading is printed beside it: phys = the first planned cuts all through and >= 90 % of the
pieces exist (the physical outcome), phys_band = phys and every piece 0.5-1.5 x the ideal mass.
"""
import glob
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "policy"))
import draw_gate as DG  # noqa: E402
import safety_verdict as SV  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def row(path):
    j = json.loads(Path(path).read_text())
    o = j["outcome"]
    dz = o.get("dice") or {}
    for key in ("planned_cuts", "expected_pieces"):
        if dz.get(key) is None:
            raise SystemExit(f"{path}: outcome.dice has no {key}; the summary does not assume a count")
    moved = o.get("other_objects_moved_mm") or {}
    cc = dz.get("cut_complete", [])
    planned = dz["planned_cuts"]
    expected = dz["expected_pieces"]
    first_ok = len(cc) >= planned and all(cc[:planned])
    phys = bool(first_ok and (dz.get("pieces_over_tenth") or 0) >= 0.9 * expected)
    band = bool(phys and dz.get("ratio_min") is not None and dz["ratio_min"] >= 0.5 and dz["ratio_max"] <= 1.5)
    safety, _ = SV.verdict(path, j)
    ok = SV.counts_as_pass(safety)
    phys, band = phys and ok, band and ok
    return {"seed": j.get("seed"), "planned": planned, "expected": expected, "cuts": f"{sum(cc[:planned])}/{planned}",
            "strokes": dz.get("n_cuts"), "phys": phys, "phys_band": band,
            "cuts_done": sum(cc[:planned]), "pieces": dz.get("pieces_over_tenth"),
            "cv": dz.get("mass_cv"), "ratio_min": dz.get("ratio_min"), "ratio_max": dz.get("ratio_max"),
            "board": o.get("board_moved_mm"), "others": max(moved.values()) if moved else None,
            "force": o.get("max_force_n"), "wall": o.get("wall_s"), "basic": bool(o.get("dice_basic")) and ok,
            "strict": bool(o.get("dice_strict")) and ok, "held": o.get("held"), "blown": bool(o.get("sim_blown")),
            "safety": safety}


def fmt(v, nd=2):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def episodes_of(d):
    return [p for p in sorted(glob.glob(f"{d}/ep_*.json")) if not p.endswith("_track.json")]


def main():
    specs, trial = DG.take_trial_flag(sys.argv[1:])
    specs, board_gap = DG.take_option(specs, "--board-gap-mm")
    specs, knife = DG.take_str_option(specs, "--knife")
    # every episode of every label is one bundle, checked before a table is printed
    DG.require([p for spec in specs for p in episodes_of(spec.split("=", 1)[1])], trial, board_gap, knife)
    for spec in specs:
        label, d = spec.split("=", 1)
        rows = [row(p) for p in episodes_of(d)]
        plans = {(r["planned"], r["expected"]) for r in rows}
        if len(plans) > 1:
            raise SystemExit(f"{label}: the episodes disagree on (planned cuts, expected pieces) {sorted(plans)}; "
                             "the runs are not mixed")
        planned, expected = plans.pop() if plans else (None, None)
        print(f"\n### {label} ({len(rows)} episodes)\n")
        print(f"| seed | planned cuts through | strokes | pieces (of {expected}) | mass CV | ratio min/max | board mm | others mm | max force N | wall s | basic | strict | phys | phys_band | sim_blown |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['seed']} | {r['cuts']} | {r['strokes']} | {fmt(r['pieces'])} | {fmt(r['cv'])} | {fmt(r['ratio_min'])}/{fmt(r['ratio_max'])} | "
                  f"{fmt(r['board'])} | {fmt(r['others'])} | {fmt(r['force'])} | {fmt(r['wall'], 0)} | {r['basic']} | {r['strict']} | {r['phys']} | {r['phys_band']} | {r['blown']} |")
        n = len(rows)
        if not n:
            continue
        kb, ks = sum(r["basic"] for r in rows), sum(r["strict"] for r in rows)
        kp, kq = sum(r["phys"] for r in rows), sum(r["phys_band"] for r in rows)
        lb, ub = wilson(kb, n)
        ls, us = wilson(ks, n)
        lp, up = wilson(kp, n)
        lq, uq = wilson(kq, n)
        pc = [r["pieces"] for r in rows if r["pieces"] is not None]
        cd = [r["cuts_done"] for r in rows]
        bd = [r["board"] for r in rows if r["board"] is not None]
        ot = [r["others"] for r in rows if r["others"] is not None]
        fo = [r["force"] for r in rows if r["force"] is not None]
        print(f"\n**{label}**: basic {kb}/{n} (95 % CI {100 * lb:.0f}-{100 * ub:.0f} %), strict {ks}/{n} (95 % CI {100 * ls:.0f}-{100 * us:.0f} %); "
              f"cuts through median {st.median(cd):.0f} of {planned} (min {min(cd)}, max {max(cd)}); pieces median {st.median(pc):.0f} (min {min(pc)}, max {max(pc)}); "
              f"board moved median {st.median(bd):.2f} / max {max(bd):.2f} mm; other objects max {max(ot):.2f} mm; max force median {st.median(fo):.2f} N; "
              f"phys {kp}/{n} (95 % CI {100 * lp:.0f}-{100 * up:.0f} %), phys_band {kq}/{n} (95 % CI {100 * lq:.0f}-{100 * uq:.0f} %); simulator blown up in {sum(r['blown'] for r in rows)} episode(s)")
        if any(r["safety"] != SV.NOT_APPLICABLE for r in rows):  # the ElRobot's: counted apart, in no success rate
            print(f"**{label}** safety: contact {sum(r['safety'] == SV.CONTACT for r in rows)}, "
                  f"no verdict {sum(r['safety'] == SV.NO_VERDICT for r in rows)}, no contact {sum(r['safety'] == SV.CLEAN for r in rows)}")


if __name__ == "__main__":
    main()
