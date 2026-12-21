"""[ours] Export a gs_train.py --sharp model for the console (Spark 2.4).

Kernel [ours; same family as GES (Hamdi et al. CVPR 2024) / Deformable Beta Splatting (Liu et al. SIGGRAPH 2025)]:
per Gaussian, Spark's own extended-opacity kernel a in (0, 5): a <= 1 -> a·exp(-sigma) (3DGS); a > 1 ->
1 - (1 - exp(-sigma))^K, K = exp((a^2 - 1)/e) (flat top, sharper rim). Spark reads it from lodOpacity bytes:
byte = round(o/2·255), o = a (a <= 1) or (a + 3)/4.

Input:  <model.ply> from gs_train.py --sharp (standard 3DGS columns + "spark_a" float, N rows)
Output: <out.ply>            same Gaussians without "spark_a" (plain 3DGS; "opacity" = logit(min(a, 1)))
        <out>.spark_a.u8     N bytes, the lodOpacity byte per Gaussian, in PLY order
        <out>.json           sidecar: copied from --sidecar (if given) + "spark_a": "<out>.spark_a.u8"; the console
                             (static/index.html GSL.load) writes the bytes into Spark's packed splats and sets lodOpacity
"""
import argparse, json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

ap = argparse.ArgumentParser()
ap.add_argument("ply"); ap.add_argument("out")
ap.add_argument("--sidecar", default=None, help="existing <name>.json to extend (M_base_file, top_cam, source ...)")
ap.add_argument("--note", default="", help="text appended to the sidecar 'source'")
a = ap.parse_args()

v = PlyData.read(a.ply)["vertex"].data
sa = np.asarray(v["spark_a"], np.float32)
o = np.where(sa <= 1, sa, (sa + 3) / 4)
b = np.clip(np.round(o / 2 * 255), 0, 255).astype(np.uint8)
keep = [n for n in v.dtype.names if n != "spark_a"]
out = Path(a.out)
PlyData([PlyElement.describe(np.ascontiguousarray(v[keep]), "vertex")]).write(out)
bn = out.with_suffix(".spark_a.u8"); b.tofile(bn)
side = json.load(open(a.sidecar)) if a.sidecar else {}
side["spark_a"] = bn.name
if a.note:
    side["source"] = (side.get("source", "") + " | " + a.note).strip(" |")
json.dump(side, open(out.with_suffix(".json"), "w"), indent=1)
print(f"{len(v)} Gaussians; flat-top (a > 1): {(sa > 1).mean() * 100:.1f} %, a > 2: {(sa > 2).mean() * 100:.1f} %; "
      f"a p50/p90/p99 {np.percentile(sa, [50, 90, 99]).round(2)} -> {out}, {bn.name}")
