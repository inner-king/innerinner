# SPDX-License-Identifier: Apache-2.0
"""Numbers next to the proposal-3 verdict that the plan did not ask for (a copy of p2/p2_extra.py with P2 as the
reference): failure kinds per cell, same-seed pairs against P2, how far each pooled slope interval's lower end moves
with the bootstrap's random stream alone, the seeds that failed in every earlier setting (1028, 1044), and |v0|.
Reference only; it does not change R1-R3. Writes extra_p3.json."""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "<LOGS>/final_veg/policy_design/position")
import position as P  # noqa: E402

D = Path("<LOGS>/final_veg/policy_design/p3")
cells = {f"P3 n{n} s{k}": f"merged_p3n{n}_image_s{k}" for n in (10, 5) for k in range(3)}
cells.update({f"P2 n{n} s{k}": f"merged_p2n{n}_image_s{k}" for n in (10, 5) for k in range(3)})
out, ok = {}, {}
for name, d in cells.items():
    rows = {r["seed"]: r for r in P.load({name: d})}
    oc = {json.loads(p.read_text())["seed"]: json.loads(p.read_text())["outcome"] for p in sorted((P.E / d).glob("ep_*.json"))}
    kinds = {"stall": [], "position": [], "partial": []}
    for s, r in sorted(rows.items()):
        if r["basic"]:
            continue
        o = oc[s]
        kinds["stall" if o["n_cuts"] == 0 else "position" if o["cut_complete"] else "partial"].append(s)
    ok[name] = {s: bool(r["basic"]) for s, r in rows.items()}
    v0 = [r["v0_mm"] for r in rows.values() if math.isfinite(r["v0_mm"])]
    out[name] = dict(fails={k: v for k, v in kinds.items()}, v0_mean_mm=round(float(np.mean(v0)), 2),
                     abs_v0_median_mm=round(float(np.median(np.abs(v0))), 2),
                     abs_v0_max_mm=round(float(np.max(np.abs(v0))), 2),
                     seed_1028=ok[name].get(1028), seed_1044=ok[name].get(1044))
pairs = {}
for n in (10, 5):
    for k in range(3):
        a, b = ok[f"P3 n{n} s{k}"], ok[f"P2 n{n} s{k}"]
        pairs[f"n{n} s{k}"] = dict(both=sum(a[s] and b[s] for s in a), only_p3=sum(a[s] and not b[s] for s in a),
                                   only_p2=sum(b[s] and not a[s] for s in a))
out["pairs_p3_vs_p2"] = pairs
for n in (10, 5):
    pooled = P.load({f"s{k}": f"merged_p3n{n}_image_s{k}" for k in range(3)})
    lo = []
    for i in range(20):
        P.rng = np.random.default_rng(2000 + i)
        _, l, _ = P.boot_by_seed(pooled, P.fit_v0)
        lo.append(float(l[1]))
    out[f"n{n}_pooled_b_s_lower_over_20_streams"] = dict(min=min(lo), max=max(lo), above_minus_0_5=sum(x > -0.5 for x in lo))
(D / "extra_p3.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
for k, v in out.items():
    print(k, v)
