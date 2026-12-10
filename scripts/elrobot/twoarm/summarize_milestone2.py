# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The milestone 2 table: one row per episode, read from the episodes' json records (coder 2, 2026-11-13). Reads only.

Columns: seed, N/mm, cut position (mm), threshold (N), the decision window's minimum, mean and maximum force (N; the rule cuts
only when every step of the window is at or above the threshold, so the minimum is the value to compare), result, the two
pieces' masses (kg), and the L4 gate. The coordinator's expectation (80 mm cut at <= 0.57 N/mm, 110 mm at <= 0.48 N/mm) is
checked per row; 95 mm has no expectation.

  python summarize_milestone2.py DIR   # DIR holds s<seed>/episode.json
"""

import json
import sys
from pathlib import Path


def expectation(cut, nmm):
    if cut == 80:
        return nmm <= 0.57
    if cut == 110:
        return nmm <= 0.48
    return None


def row(ep):
    cut_log = [r for r in ep.get("cut_log", []) if "refused" not in r]
    decisions = ep.get("rule_last_decisions", {})
    threshold = next((v.get("threshold_n") for v in decisions.values() if v.get("threshold_n") is not None), None)
    if cut_log:
        c = cut_log[0]
        window = c["sustain_forces_n"]  # the decision window: every step of it is at or above the threshold
        force = {"min": min(window), "mean": sum(window) / len(window), "max": max(window)}
        threshold = c["threshold_n"]
        masses = c.get("masses", [])
    else:
        force = None
        masses = []
    gate = ep.get("grasp_check") or {}
    result = ep.get("failure") or ("cut" if ep.get("cut_occurred") else "no_cut")
    if ep.get("failure") is None and ep.get("cut_occurred") and len(ep.get("pieces_in_scene_at_end", [])) != 2:
        result = "cut_pieces_not_2"
    return {"seed": ep["seed"], "nmm": ep["force_per_mm_n"], "cut": ep["cut_from_grip_mm"], "threshold": threshold,
            "force": force, "result": result, "masses": masses, "gate": gate.get("passed"), "success": ep.get("success")}


def main():
    root = Path(sys.argv[1])
    rows = [row(json.load(open(p))) for p in sorted(root.glob("s*/episode.json"), key=lambda p: int(p.parent.name[1:]))]
    print("| 시드 | N/mm | 자리 mm | 문턱 N | 창 최소 N | 창 평균 N | 창 최대 N | 결과 | 두 조각 질량 kg | L4 게이트 | 예상 일치 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    agree = total = 0
    for r in rows:
        exp = expectation(r["cut"], r["nmm"])
        pred = None if exp is None else ("cut" if exp else "no cut")
        actual = "cut" if r["result"] == "cut" else "no cut"
        ok = "" if pred is None else ("예" if pred == actual else "아니요")
        if pred is not None:
            total += 1
            agree += int(pred == actual)
        masses = " + ".join(f"{m:.3f}" for m in r["masses"]) if r["masses"] else "-"
        fmt = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
        f = r["force"] or {}
        print(f"| {r['seed']} | {r['nmm']:.3f} | {r['cut']} | {fmt(r['threshold'])} | {fmt(f.get('min'))} | "
              f"{fmt(f.get('mean'))} | {fmt(f.get('max'))} | {r['result']} | {masses} | "
              f"{'통과' if r['gate'] else ('실패' if r['gate'] is False else '-')} | {ok} |")
    print(f"\n예상과 맞은 줄: {agree}/{total} (80 mm ≤0.57, 110 mm ≤0.48 N/mm; 95 mm 예상 없음)")


if __name__ == "__main__":
    main()
