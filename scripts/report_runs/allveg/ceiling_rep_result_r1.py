# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Write the repeat result file of one vegetable's ceiling (teammate, 12-19; teammate's rule (i), RULE_zucchini_ceiling_rep_r1_ko.md).

Reads the repeat verdicts that ceiling_allveg_rep_r2.sh wrote into allveg_r1/ceilings_rep/ and writes, once,
ceilings_rep/ceiling_allveg_<key>_<commit7>_<bg>_rep_result.json with the rule file's md5, every repeat's first word and the counts.
It decides nothing: run_eval_allveg_r4.sh re-reads the verdict files and applies the rule (5 repeats, PASS >= 3).

usage: ceiling_rep_result_r1.py <key> <commit7> <bg> <rule file>
"""
import glob
import hashlib
import json
import os
import re
import sys
import time

FV = os.path.dirname(os.path.abspath(__file__))


def main():
    key, c7, bg, rule = sys.argv[1:5]
    rule = os.path.abspath(rule)
    orig = sorted(glob.glob(f"{FV}/ceilings/ceiling_allveg_{key}_{c7}_{bg}_seed*.verdict.txt"))
    if len(orig) != 1:
        sys.exit(f"{len(orig)} original verdicts for {key}: expected 1")
    seed = int(re.search(r"_seed(\d+)\.verdict\.txt$", orig[0]).group(1))
    reps = sorted(glob.glob(f"{FV}/ceilings_rep/ceiling_allveg_{key}_{c7}_{bg}_seed*_rep*.verdict.txt"))
    rows = []
    for f in reps:
        m = re.search(rf"_seed{seed}_rep([0-9])\.verdict\.txt$", f)
        if not m:
            sys.exit(f"{f}: not a repeat of seed {seed}")
        first = open(f).readline().split()
        rows.append({"rep": int(m.group(1)), "file": f, "first_word": first[0] if first else ""})
    rows.sort(key=lambda r: r["rep"])
    out = f"{FV}/ceilings_rep/ceiling_allveg_{key}_{c7}_{bg}_rep_result.json"
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    doc = {
        "schema": "ceiling_rep_result/v1", "key": key, "commit7": c7, "bg": bg, "seed": seed,
        "rule_file": rule, "rule_md5": hashlib.md5(open(rule, "rb").read()).hexdigest(),
        "original_verdict": orig[0], "original_first_word": (open(orig[0]).readline().split() or [""])[0],
        "repeats": rows, "counted": len(rows), "n_pass": sum(r["first_word"] == "PASS" for r in rows),
        "complete": len(rows) == 5, "written": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out, "x") as fh:
        json.dump(doc, fh, indent=1)
    print(f"REP-RESULT {key}: {doc['n_pass']}/{doc['counted']} PASS, complete {doc['complete']}, rule md5 {doc['rule_md5']}, wrote {out}")


if __name__ == "__main__":
    main()
