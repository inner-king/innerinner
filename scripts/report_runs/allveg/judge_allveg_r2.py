#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Verdicts of the all-vegetable policies (allveg/PLAN_policy_r1_ko.md §6-§7, 2cdfe3fe; teammate). CPU only.

Input: a cells json {"n": 20 | 10 (from EVAL_N_DECISION_r1.txt), "order": [vegetable keys in the plan's order],
                     "posthoc": {"zucchini": "<why>"}, "cells": {"diffusion": {"cucumber": "<recount json>" | null, ...}, "smolvla": {...}}}
Each recount json is recount_eval_r3.py --mode veg output (independent of the repository) for that cell's run folders. A null or missing cell
is "안 끝남" (§8) and gets no verdict.
Per cell: the episodes of seeds 900 .. 900+n-1 only (n from the decision; with n = 10 the seeds 910-919 are not part of the evaluation);
a seed in that range without an episode record is a failure (recount reason missing/crash/refused, kept in the denominator, §5).
k/n, Wilson 95 %, the bar 5/n (§6: Fisher two-sided p < 0.05 against 0/n), failure reasons, and the pre-registered sentence.
Per policy: the sentence over the vegetables finished by that policy (§6).
DP vs SmolVLA (§7): exact McNemar (two-sided binomial on the discordant pairs) per vegetable and pooled over the vegetables finished by BOTH
policies, paired by seed. p >= 0.05 -> "이 판 수로는 두 정책의 차이를 가르지 못했다".
r2 (12-18 22:4x, teammate review of r1 b7970c09): a cell whose recount lists duplicates, record disagreements or out-of-range seeds gets
"warnings" (kept in the cell and listed at the top level and on stdout) instead of passing silently; the counts themselves are unchanged.
usage: judge_allveg_r2.py cells.json OUT_JSON   (OUT_JSON must not exist)"""
import json
import math
import sys
from pathlib import Path

from scipy.stats import binomtest, fisher_exact

SCOPE = "A 메시 한 곳 · 학습 시드 하나 · 시뮬 · 모든 야채를 합쳐 학습한 정책 하나"
NAME = {"diffusion": "Diffusion Policy", "smolvla": "SmolVLA"}


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def bar(n):  # the smallest k with Fisher two-sided p < 0.05 against 0/n (§6): 5 for n = 20 and for n = 10
    return next(k for k in range(n + 1) if fisher_exact([[k, n - k], [0, n]])[1] < 0.05)


def cell(path, n):
    r = json.loads(Path(path).read_text())
    if r.get("mode") != "veg":
        sys.exit(f"{path}: not a veg recount")
    bgs = r["backgrounds"]
    if list(bgs) != ["kitchen_mesh"]:
        sys.exit(f"{path}: backgrounds {list(bgs)}, expected only kitchen_mesh")
    eps = {e["seed"]: e for e in bgs["kitchen_mesh"]["episodes"]}
    seeds = list(range(900, 900 + n))
    succ, reasons = {}, {}
    for s in seeds:
        e = eps.get(s)
        ok = bool(e and e.get("success"))
        succ[s] = ok
        if not ok:
            why = (e or {}).get("reason") or "missing"
            reasons[why] = reasons.get(why, 0) + 1
    k = sum(succ.values())
    return {"recount": str(path), "n": n, "k": k, "wilson95": wilson(k, n), "bar": bar(n), "passes_bar": k >= bar(n),
            "reasons": reasons, "success_by_seed": {str(s): v for s, v in succ.items()},
            "duplicates": r.get("duplicates"), "out_of_range_seeds": bgs["kitchen_mesh"].get("out_of_range_seeds"),
            "record_disagreements": bgs["kitchen_mesh"].get("record_disagreements"),
            "warnings": [f"{key}: {val}" for key, val in (("duplicates", r.get("duplicates")),
                                                           ("record_disagreements", bgs["kitchen_mesh"].get("record_disagreements")),
                                                           ("out_of_range_seeds", bgs["kitchen_mesh"].get("out_of_range_seeds"))) if val]}


def sentence(veg, pol, c, posthoc):
    n, k, b = c["n"], c["k"], c["bar"]
    tag = f" [사후: {posthoc[veg]}]" if veg in posthoc else ""
    if k >= b:
        s = f"{veg}에서 {NAME[pol]}가 {n}판 중 {k}판을 썰었다(사전 기준 {b}/{n} 통과)"
    elif k >= 1:
        s = f"{veg}에서 {NAME[pol]}가 {n}판 중 {k}판을 썰었지만 사전 기준 {b}/{n}에는 못 미쳤다"
    else:
        s = f"{veg}에서 {NAME[pol]}가 {n}판 모두 실패했다. 원인은 실패 사유 분포"
    return f"{s} ({SCOPE}){tag}"


def mcnemar(a, b):
    """a, b: dicts seed -> success over the same seeds. Exact two-sided McNemar = binomial test on the discordant pairs."""
    n10 = sum(1 for s in a if a[s] and not b[s])
    n01 = sum(1 for s in a if b[s] and not a[s])
    p = 1.0 if n10 + n01 == 0 else binomtest(n10, n10 + n01, 0.5).pvalue
    return {"dp_only": n10, "smolvla_only": n01, "p": round(p, 4),
            "reading": "이 판 수로는 두 정책의 차이를 가르지 못했다" if p >= 0.05 else
            ("Diffusion Policy가 더 많이 썰었다" if n10 > n01 else "SmolVLA가 더 많이 썰었다")}


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    if out.exists():
        sys.exit(f"{out} exists (a verdict is written once)")
    n = int(spec["n"])
    if n not in (10, 20):
        sys.exit("n must be 20 or 10 (§8)")
    order, posthoc = spec["order"], spec.get("posthoc", {})
    res = {"n": n, "bar": bar(n), "order": order, "posthoc": posthoc, "cells": {}, "policy": {}, "compare": {}}
    for pol in ("diffusion", "smolvla"):
        res["cells"][pol] = {}
        for veg in order:
            p = spec["cells"].get(pol, {}).get(veg)
            if not p:
                res["cells"][pol][veg] = {"status": "안 끝남"}
                continue
            c = cell(p, n)
            c["status"] = "끝남"
            c["sentence"] = sentence(veg, pol, c, posthoc)
            res["cells"][pol][veg] = c
        done = [v for v in order if res["cells"][pol][v]["status"] == "끝남"]
        passed = [v for v in done if res["cells"][pol][v]["passes_bar"]]
        if not done:
            s = f"{NAME[pol]}: 끝난 칸이 없다"
        elif len(passed) == len(order):
            s = f"{NAME[pol]} 하나가 이번에 평가한 {len(order)}가지 야채 모두에서 사전 기준을 넘었다(학습 배경)"
        elif passed:
            s = f"{NAME[pol]}: {len(done)}가지 중 {len(passed)}가지({', '.join(passed)})에서 기준을 넘었다"
        else:
            s = f"모든 야채를 합친 {NAME[pol]}는 어느 야채에서도 사전 기준을 넘지 못했다"
        if done and len(done) < len(order):
            s += f" (끝난 야채 {len(done)}/{len(order)}, 나머지는 안 끝남)"
        tot = sum(res["cells"][pol][v]["k"] for v in done)
        res["policy"][pol] = {"done": done, "passed": passed, "general_policy_wording_allowed": len(passed) == len(order),
                              "total": [tot, n * len(done)], "total_wilson95": wilson(tot, n * len(done)), "sentence": f"{s} ({SCOPE})"}
    both = [v for v in order if all(res["cells"][p][v]["status"] == "끝남" for p in ("diffusion", "smolvla"))]
    for v in both:
        res["compare"][v] = mcnemar(res["cells"]["diffusion"][v]["success_by_seed"], res["cells"]["smolvla"][v]["success_by_seed"])
    if both:
        a = {f"{v}:{s}": x for v in both for s, x in res["cells"]["diffusion"][v]["success_by_seed"].items()}
        b = {f"{v}:{s}": x for v in both for s, x in res["cells"]["smolvla"][v]["success_by_seed"].items()}
        res["compare"]["_pooled"] = dict(mcnemar(a, b), vegetables=both)
    res["compare"]["_note"] = "한 정책만 끝난 야채는 비교에서 뺐다(§8)"
    res["warnings"] = [f"{pol} {v}: {w}" for pol in ("diffusion", "smolvla") for v in order for w in res["cells"][pol][v].get("warnings", [])]
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    for pol in ("diffusion", "smolvla"):
        for v in order:
            c = res["cells"][pol][v]
            print(pol, v, c["status"], f"{c['k']}/{c['n']}" if c["status"] == "끝남" else "", c.get("wilson95", ""))
        print(res["policy"][pol]["sentence"])
    print(json.dumps({k: v for k, v in res["compare"].items() if k != "_note"}, ensure_ascii=False))
    for w in res["warnings"]:
        print("WARNING", w)


if __name__ == "__main__":
    main()
