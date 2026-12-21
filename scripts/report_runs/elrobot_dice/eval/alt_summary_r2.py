#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""POLICY_ALT_DP_SMOLVLA_r1 summary (teammate, 12-11): the worktree's own elrobot_eval_summary.py (unedited, imported) over the runs, plus two things it
does not do:

1. --missing-as-failure SEED ...: seeds that a run never recorded (the DP P1 chunk 1910 timeout, seed 1919; teammate 12-11 06:0x decision 1). Only
   those seeds may be absent, each background is collected on its own with the module's seed check run for the seeds present, and the module's
   collect / summarize run unchanged on the recorded episodes. The main count adds the missing seeds as failures (n = 20 per background, the
   pre-registered design); the count over the recorded episodes only is written beside it as a [post hoc] reference.
2. Fisher's exact test, two-sided, of the training-background count against a reference count (ACT seed 0: 22/40), for both counts.

r2 (12-11 06:2x, teammate review of r1 cbb59524): a declared missing seed must be one of a collected background's last seeds (used), any other is refused
(r1 counted 1819 as background 0's missing and let 899 through); the alt_summary block says which n each Wilson in the file is over.

usage: alt_summary_r2.py <worktree> --knife K --e-file e.json --ref-k 22 --ref-n 40 [--missing-as-failure 1919 ...] --out OUT <label>=<run dir> ...
"""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path


def fisher_two_sided(a, n1, c, n2):
    """Fisher's exact test, two-sided (sum of the tables no more likely than the observed one), successes a of n1 vs c of n2."""
    k = a + c
    n = n1 + n2
    lo, hi = max(0, k - n2), min(k, n1)
    den = math.comb(n, k)
    p = {x: math.comb(n1, x) * math.comb(n2, k - x) / den for x in range(lo, hi + 1)}
    obs = p[a]
    return min(1.0, sum(v for v in p.values() if v <= obs * (1 + 1e-9)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("worktree", type=Path)
    ap.add_argument("--knife", required=True)
    ap.add_argument("--e-file", required=True, type=Path)
    ap.add_argument("--ref-k", type=int, required=True)
    ap.add_argument("--ref-n", type=int, required=True)
    ap.add_argument("--ref-label", default="ACT seed 0 (summary_tofu_seed0_20261210_232015.json, md5 770356e7)")
    ap.add_argument("--missing-as-failure", type=int, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args(argv)
    if a.out.exists():
        sys.exit(f"refused: {a.out} exists")
    pol = a.worktree / "scripts/cutting/policy"
    sys.path[:0] = [str(pol), str(a.worktree / "scripts/cutting"), str(a.worktree)]
    spec = importlib.util.spec_from_file_location("elrobot_eval_summary", pol / "elrobot_eval_summary.py")
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    missing = sorted(set(a.missing_as_failure))
    # each background on its own, so that a short one can be checked against exactly its declared missing seeds
    by_bg = {}
    for s in a.runs:
        d = Path(s.partition("=")[2])
        b = json.loads((d / "eval_run.json").read_text())["background_index"]
        by_bg.setdefault(b, []).append(s)
    out, head, used = {}, None, []
    n_eval, off = M.N_EVAL, M.EVAL_SEED_OFFSET
    for b, specs in sorted(by_bg.items()):
        want = set(range(1000 * b + off, 1000 * b + off + n_eval))
        miss_b = [m for m in missing if m in want]
        if miss_b:
            # the module checks seeds == range(start, start + N_EVAL); the missing seeds must be the last ones so that a shorter N is that check
            if miss_b != sorted(want)[len(want) - len(miss_b):]:
                sys.exit(f"refused: background {b}: missing seeds {miss_b} are not the range's last ones")
            M.N_EVAL = n_eval - len(miss_b)
            used += miss_b
        try:
            o, h = M.collect(specs, a.knife, a.e_file)
        except M.SummaryError as err:
            sys.exit(f"refused: {err}")
        finally:
            M.N_EVAL = n_eval
        if head is not None and h["checkpoint_md5"] != head["checkpoint_md5"]:
            sys.exit("refused: the runs' checkpoint md5 differ")
        head = h
        out.update(o)
    stray = sorted(set(missing) - set(used))
    if stray:
        sys.exit(f"refused: declared missing seeds {stray} are in no collected background's seed range (1000 b + {off} .. + {n_eval - 1})")
    bg_of = {m: (m - off) // 1000 for m in used}
    doc = M.summarize(out, head)
    t = doc["training_backgrounds"]
    miss_train = [m for m in used if bg_of[m] in M.TRAINING_BACKGROUNDS]
    main_n = t["n"] + len(miss_train)
    k = t["success"]
    doc["alt_summary"] = {
        "tool": "alt_summary_r2.py", "module": str(pol / "elrobot_eval_summary.py"),
        "missing_as_failure": missing,
        "n_note": ("the module's backgrounds[*].n / training_backgrounds.n and their Wilson count the RECORDED episodes only "
                   f"(training backgrounds {t['n']}); alt_summary.main counts the missing seeds as failures (n {t['n'] + len(miss_train)}); "
                   "n_per_background is the module's design value (20)"),
        "missing_note": "seed(s) not recorded (chunk timeout, run_eval_r12 exit 9); counted as failures in the main count (teammate 12-11 06:0x, decision 1)" if missing else None,
        "main": {"n": main_n, "success": k, "wilson95": M.wilson(k, main_n),
                 "fisher_two_sided_vs_ref": fisher_two_sided(k, main_n, a.ref_k, a.ref_n)},
        "post_hoc_recorded_only": None if not miss_train else {"n": t["n"], "success": k, "wilson95": M.wilson(k, t["n"]),
                                                             "fisher_two_sided_vs_ref": fisher_two_sided(k, t["n"], a.ref_k, a.ref_n)},
        "ref": {"label": a.ref_label, "success": a.ref_k, "n": a.ref_n},
        "per_background": {b: {"n_recorded": v["n"], "success": v["success"],
                               "missing": [m for m in used if bg_of[m] == int(b)]} for b, v in doc["backgrounds"].items()},
    }
    a.out.write_text(json.dumps(doc, indent=1, default=str))
    s = doc["alt_summary"]
    for b, v in s["per_background"].items():
        print(f"background {b} [{doc['backgrounds'][b]['role']}]: {v['success']}/{v['n_recorded'] + len(v['missing'])}"
              + (f" (recorded {v['n_recorded']}; missing {v['missing']} counted as failures)" if v["missing"] else "")
              + f"; safety contact {doc['backgrounds'][b]['safety_contact']}, no verdict {doc['backgrounds'][b]['safety_no_verdict']}"
              + f"; reasons {doc['backgrounds'][b]['reasons']}")
    m = s["main"]
    print(f"training backgrounds main: {m['success']}/{m['n']} Wilson {max(0.0, m['wilson95'][0]):.2f}-{m['wilson95'][1]:.2f}; Fisher two-sided vs {a.ref_k}/{a.ref_n}: p = {m['fisher_two_sided_vs_ref']:.4g}")
    if s["post_hoc_recorded_only"]:
        r = s["post_hoc_recorded_only"]
        print(f"[post hoc] recorded only: {r['success']}/{r['n']} Wilson {max(0.0, r['wilson95'][0]):.2f}-{r['wilson95'][1]:.2f}; Fisher p = {r['fisher_two_sided_vs_ref']:.4g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
