"""[ours] Post-hoc fix for sub-pixel shimmer of a trained 3DGS: Gaussians smaller than the screen pixel alias (appear /
vanish) when the view moves. Either clamp every axis to ≥ m (same rule as gs_train.py --min-scale, applied once after
training) or delete the tiny opaque ones.

Input : <in.ply> (gs_train.py save_ply layout; any extra vertex fields kept)  <out.ply>
        --min m (m, default 0.001)  --mode clamp | drop   (drop: max axis < m and opacity > --op, default 0.5)
Output: <out.ply>, and a copy of <in>.json sidecar next to it if present (console placement M_base_file)
"""
import argparse, shutil
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--min", type=float, default=0.001); ap.add_argument("--mode", default="clamp", choices=["clamp", "drop"])
ap.add_argument("--op", type=float, default=0.5)
a = ap.parse_args()
v = PlyData.read(a.inp)["vertex"].data.copy()
ls = np.stack([v[f"scale_{i}"] for i in range(3)], 1)          # log scales
op = 1 / (1 + np.exp(-v["opacity"]))
tiny = (np.exp(ls).max(1) < a.min) & (op > a.op)
if a.mode == "clamp":
    lm = np.log(a.min); n = int((ls < lm).any(1).sum())
    for i in range(3):
        v[f"scale_{i}"] = np.maximum(v[f"scale_{i}"], lm)
    print(f"clamped {n} of {len(v)} Gaussians to ≥ {a.min * 1000:.1f} mm on every axis (tiny opaque: {int(tiny.sum())})")
else:
    v = v[~tiny]; print(f"dropped {int(tiny.sum())} tiny opaque Gaussians, {len(v)} left")
PlyData([PlyElement.describe(v, "vertex")]).write(a.out)
sc = Path(a.inp).with_suffix(".json")
if sc.exists():
    shutil.copy(sc, Path(a.out).with_suffix(".json"))
