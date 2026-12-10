# SPDX-License-Identifier: Apache-2.0
"""Sampling study for the flat map: how many holes the 1 cm flat map has, and what the control's classes become, at
several area-sample densities (samples per 1 cm cell). The inventory used 16; the rule's sampling noise is the question.

A hole is a cell inside the largest flat piece's outline (filled) that the piece does not cover (main), which is the
sampling noise the closing was meant to hide. The usable rectangle's cells that are not flat are counted too.

Usage: python sampling_study.py --out <json>   (needs pxr: the simfoundry-editor environment)
"""

import argparse
import json
from pathlib import Path

import numpy as np

import control
import placement as P

DENSITIES = (16, 32, 64, 128)


def study(camera=control.CAMERA):
    rows = []
    for cfg in control.CONFIGS:
        for n in DENSITIES:
            bg = P.Background.measure(cfg["usd"], camera, pose=cfg["pose"], zband=cfg["zband"], close_cells=cfg["close"],
                                      ref_xy=P.KITCHEN_BOARD, yaw_deg=cfg["yaw"], board=cfg["board"], sampler="v2", samples_per_cell=n)
            s = bg.surf
            holes = int(np.sum(s.filled & ~s.main))
            x0, x1, y0, y1 = s.rect
            ii, jj = np.meshgrid(np.arange(s.nx), np.arange(s.ny), indexing="ij")
            cx = s.x0 + (ii + 0.5) * P.CELL
            cy = s.y0 + (jj + 0.5) * P.CELL
            in_rect = (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
            rect_not_flat = int(np.sum(in_rect & ~s.main))
            centre = bg.ref_centre
            ours = P.five_classes(bg.classes(centre))
            ours_t = [ours["counter"], ours["off_1to5cm"], ours["wall_over5cm"], ours["low_over5cm"], ours["no_mesh"]]
            diff = [o - e for o, e in zip(ours_t, cfg["expected"])]
            rows.append({"background": cfg["name"], "samples_per_cell": n, "holes_in_largest_piece": holes,
                         "non_flat_cells_in_usable_rectangle": rect_not_flat, "surface_h_m": round(s.h, 6),
                         "classes": [round(v, 3) for v in ours_t], "largest_diff_pp": round(max(abs(d) for d in diff), 3)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = study()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    for r in rows:
        print(f"{r['background']:<42} samples {r['samples_per_cell']:>4}: holes {r['holes_in_largest_piece']:>4}, "
              f"non-flat in usable rect {r['non_flat_cells_in_usable_rectangle']:>5}, classes {r['classes']}, "
              f"largest diff {r['largest_diff_pp']} pp")


if __name__ == "__main__":
    main()


REACH = 0.20  # m: about the board footprint's half diagonal, the distance a candidate's footprint can reach beyond the rectangle


def reach_and_seeds(camera=control.CAMERA, seeds=(0, 1, 2, 3)):
    """Non-flat cells within REACH of the usable rectangle, and the classes' spread over the random seed, at two densities."""
    out = {"reach_m": REACH, "near_rect": [], "seed_spread": []}
    for cfg in control.CONFIGS[:1] + control.CONFIGS[3:4]:  # mailbox 0 and droid_v2 90
        for n in (16, 128):
            bg = P.Background.measure(cfg["usd"], camera, pose=cfg["pose"], zband=cfg["zband"], close_cells=cfg["close"],
                                      ref_xy=P.KITCHEN_BOARD, yaw_deg=cfg["yaw"], board=cfg["board"], sampler="v2", samples_per_cell=n)
            s = bg.surf
            x0, x1, y0, y1 = s.rect
            ii, jj = np.meshgrid(np.arange(s.nx), np.arange(s.ny), indexing="ij")
            cx = s.x0 + (ii + 0.5) * P.CELL
            cy = s.y0 + (jj + 0.5) * P.CELL
            near = (cx >= x0 - REACH) & (cx <= x1 + REACH) & (cy >= y0 - REACH) & (cy <= y1 + REACH)
            out["near_rect"].append({"background": cfg["name"], "samples_per_cell": n,
                                     "non_flat_cells_within_reach": int(np.sum(near & ~s.main))})
            for seed in seeds:
                b2 = P.Background.measure(cfg["usd"], camera, pose=cfg["pose"], zband=cfg["zband"],
                                          close_cells=cfg["close"], yaw_deg=cfg["yaw"], board=cfg["board"],
                                          sampler="v2", samples_per_cell=n, seed=seed)
                f = P.five_classes(b2.classes(b2.ref_centre))
                out["seed_spread"].append({"background": cfg["name"], "samples_per_cell": n, "seed": seed,
                                           "classes": [round(f[k], 3) for k in ("counter", "off_1to5cm", "wall_over5cm",
                                                                                 "low_over5cm", "no_mesh")]})
    return out


def _main_extra(path):
    res = reach_and_seeds()
    Path(path).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for r in res["near_rect"]:
        print(f"{r['background']:<34} samples {r['samples_per_cell']:>4}: non-flat cells within {REACH} m of the rectangle "
              f"{r['non_flat_cells_within_reach']}")
    for r in res["seed_spread"]:
        print(f"{r['background']:<34} samples {r['samples_per_cell']:>4} seed {r['seed']}: classes {r['classes']}")
