#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The all-vegetable rows r2: r1's six rows unchanged, plus one "<veg>_gap2" row per vegetable whose pilot fails (PLAN_demo_r1_ko.md 2d7b891e §4).

usage: allveg_rows_r2.py <veg> [<veg> ...]        (CPU only, no simulator)

The fix of PLAN §4 is a single change: --dice-board-gap-mm -1.0 -> -2.0 in the row's argument file, nothing else. For each named vegetable:
- args/foodmatrix_args_<veg>_allveg_gap2_r2.txt is made from the r1 row's file (or, when it exists, checked to be exactly that file with that one value
  changed: same token count, one differing token, the one after --dice-board-gap-mm, -1.0 in the old file and -2.0 in the new);
- the new row copies the r1 row (base, yaw, tree, commit and their md5s) with only args / args_md5 / name changed, plus "fix_of" and "fix".
r1's rows are copied unchanged and checked against r1 again (md5 of allveg_rows_r1.json recorded). Writes allveg_rows_r2.json next to this file, never over one.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = "--dice-board-gap-mm"


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def toks(p):
    return Path(p).read_text().split("\n")


def main():
    vegs = sys.argv[1:]
    if not vegs:
        sys.exit("name at least one vegetable")
    out = HERE / "allveg_rows_r2.json"
    if out.exists():
        sys.exit(f"{out} exists")
    src = HERE / "allveg_rows_r1.json"
    r1 = json.loads(src.read_text())
    doc = {"note": "all-vegetable rows r2: r1's rows unchanged + '<veg>_gap2' rows (PLAN_demo_r1 §4 fix: --dice-board-gap-mm -1.0 -> -2.0, nothing else)",
           "allveg_rows_r1_md5": md5(src), "rows": copy.deepcopy(r1["rows"]), "fixes": {}}
    for key, r in r1["rows"].items():
        for f in ("args", "base", "yaw"):
            if md5(r[f]) != r[f + "_md5"]:
                sys.exit(f"r1 row {key}: {f} md5 changed")
    for veg in vegs:
        if veg not in r1["rows"]:
            sys.exit(f"no r1 row {veg}")
        old = r1["rows"][veg]["args"]
        new = HERE / "args" / f"foodmatrix_args_{veg}_allveg_gap2_r2.txt"
        t = toks(old)
        if t.count(FIX) != 1 or t[t.index(FIX) + 1] != "-1.0":
            sys.exit(f"{old}: not exactly one {FIX} -1.0")
        want = list(t); want[t.index(FIX) + 1] = "-2.0"
        if new.exists():
            got = toks(new)
            diff = [i for i, (a, b) in enumerate(zip(t, got)) if a != b]
            if len(got) != len(t) or diff != [t.index(FIX) + 1] or got != want:
                sys.exit(f"{new} is not {old} with only {FIX} -1.0 -> -2.0 (differs at {diff})")
        else:
            new.write_text("\n".join(want)); new.chmod(0o444)
        row = copy.deepcopy(r1["rows"][veg])
        row.update(args=str(new), args_md5=md5(new), name=row.get("name", veg) + "_gap2", fix_of=veg, fix=f"{FIX} -1.0 -> -2.0 (PLAN_demo_r1 §4)")
        doc["rows"][f"{veg}_gap2"] = row
        doc["fixes"][veg] = {"row": f"{veg}_gap2", "old_args": old, "old_args_md5": md5(old), "new_args": str(new), "new_args_md5": md5(new)}
        print(f"{veg}_gap2: {new.name} {md5(new)[:8]} (from {Path(old).name} {md5(old)[:8]})")
    out.write_text(json.dumps(doc, indent=1))
    out.chmod(0o444)
    print(f"wrote {out} {md5(out)[:8]}")


if __name__ == "__main__":
    main()
