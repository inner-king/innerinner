"""[ours] Same Gaussian filter as gs_to_splat.py (opacity < --min-opacity or any axis > --max-scale dropped), but the output
stays a 3DGS .ply with every SH coefficient, so a viewer that reads SH (gaussian-splats-3d sphericalHarmonicsDegree ≥ 1)
can be compared with the .splat (colour only) on the same Gaussians.

Input : <ply>  (gs_train.py save_ply layout, any frame)
Output: <out.ply> (same layout, kept rows only); prints count
"""
import argparse

import numpy as np
from plyfile import PlyData, PlyElement

ap = argparse.ArgumentParser()
ap.add_argument("ply"); ap.add_argument("out")
ap.add_argument("--min-opacity", type=float, default=0.1)
ap.add_argument("--max-scale", type=float, default=0.03)
a = ap.parse_args()
v = PlyData.read(a.ply)["vertex"]
op = 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float64)))
sc = np.exp(np.stack([np.asarray(v[f"scale_{i}"]) for i in range(3)], 1))
keep = (op >= a.min_opacity) & (sc.max(1) <= a.max_scale)
PlyData([PlyElement.describe(v.data[keep], "vertex")]).write(a.out)
print(f"{keep.sum()} / {len(keep)} Gaussians → {a.out}")
