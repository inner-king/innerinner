# SPDX-License-Identifier: Apache-2.0
"""Density probe (BG_PLACEMENT_RULE v1.3 §6): do the verdicts change when the grid is made twice as fine?

For each control background, every candidate board centre of the usable rectangle (on the 5 cm grid, plus the rectangle
centre) gets the rule's conditions S, V, C1, C2, C3 at the scoring grid's spacing (1 mm) and at half of it (0.5 mm). The
probe is board-only (no support yet: the base JSON is still to be chosen), and it chooses no place: it only counts the
candidates whose verdict differs between the two spacings. It is a sensitivity check of the method, not a scene score.

Usage: python density_probe.py --out <json>   (needs pxr: the simfoundry-editor environment)
"""

import argparse
import json
from pathlib import Path

import numpy as np

import control
import placement as P

METHODS = (("exact", None), ("grid", 0.001), ("grid", 0.0005))  # the scoring method, then the two grids to compare with


def _verdicts(cfg, sampler, spacing, boxes):
    bg = P.Background.measure(cfg["usd"], control.CAMERA, pose=cfg["pose"], zband=cfg["zband"],
                              close_cells=cfg["close"], ref_xy=P.KITCHEN_BOARD, yaw_deg=cfg["yaw"], board=cfg["board"], sampler=sampler,
                              spacing=spacing or P.SCORING_SPACING)
    out = {}
    for c in P.candidates(bg.rect, bg.ref_centre):
        out[(round(c[0], 6), round(c[1], 6))] = P.conditions(bg, c, cfg["yaw"], None, boxes)
    return out


def _compare(a, b, keys):
    flips = [k for k in keys if a[k]["pass"] != b[k]["pass"]]
    changed = {n: int(sum(1 for k in keys if a[k][n] != b[k][n])) for n in ("S_bad_cells", "V_bad_cells", "C2_arm_rays", "C3_blocked_rays")}
    return flips, changed


def probe(robotbox=control.ROBOTBOX):
    clusters = [c for c in json.loads(Path(robotbox).read_text())["clusters"] if c["keep"]]
    boxes_e = P.arm_boxes_from_clusters(clusters)
    result = []
    for cfg in control.CONFIGS:
        boxes = boxes_e if cfg.get("arm") else ()
        ex = _verdicts(cfg, "exact", None, boxes)
        ex2 = _verdicts(cfg, "exact", None, boxes)
        deterministic = all(ex[k] == ex2[k] for k in ex)
        g1 = _verdicts(cfg, "grid", 0.001, boxes)
        g05 = _verdicts(cfg, "grid", 0.0005, boxes)
        keys = sorted(set(ex) & set(g1) & set(g05))
        f1, c1 = _compare(ex, g1, keys)
        f05, c05 = _compare(ex, g05, keys)
        result.append({"background": cfg["name"], "candidates": len(keys), "exact_deterministic": deterministic,
                       "pass_exact": int(sum(ex[k]["pass"] for k in keys)),
                       "pass_grid_1mm": int(sum(g1[k]["pass"] for k in keys)),
                       "pass_grid_0p5mm": int(sum(g05[k]["pass"] for k in keys)),
                       "verdict_flips_exact_vs_1mm": len(f1), "flip_centres_exact_vs_1mm": [list(k) for k in f1],
                       "verdict_flips_exact_vs_0p5mm": len(f05), "flip_centres_exact_vs_0p5mm": [list(k) for k in f05],
                       "candidates_whose_count_differs_from_1mm": c1, "candidates_whose_count_differs_from_0p5mm": c05})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = probe()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for r in res:
        print(f"{r['background']:<42} candidates {r['candidates']}: exact deterministic {r['exact_deterministic']}; pass exact {r['pass_exact']}, "
              f"grid 1 mm {r['pass_grid_1mm']}, grid 0.5 mm {r['pass_grid_0p5mm']}; flips exact vs 1 mm {r['verdict_flips_exact_vs_1mm']}, "
              f"exact vs 0.5 mm {r['verdict_flips_exact_vs_0p5mm']}")


if __name__ == "__main__":
    main()
