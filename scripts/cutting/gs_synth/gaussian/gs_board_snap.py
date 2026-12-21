"""[ours] Flatten a cutting board in a trained 3DGS by moving Gaussians, not replacing them: inside the board rectangle,
every Gaussian floating above the board top (the fog / dome a texture-less board is learnt as) is moved down onto the
top plane and turned flat (thinnest axis = plane normal, its two larger axes kept in the plane, colour / opacity kept).
Away from the rim (--rim) every Gaussian above the counter is moved onto the top; in the rim band (groove, rounded
edge) only the floating ones. Colours were fit at the old positions: fine-tune afterwards with positions frozen
(gs_train.py --resume <out.ply> --no-densify --means-lr 0).

Geometry (robot base frame, z up; base = T_ark_base⁻¹ · ARKit, z += zshift):
  rectangle   --rect cx cy L W angle_deg (default: vworld/world.py board 300 × 210 mm at the LiDAR centre, LiDAR angle)
  top plane   parallel to the counter plane z = a x + b y + c (--counter a b c, SfM ring points); its height = the
              opacity-weighted mode of the Gaussians' heights inside the inner 80 % of the rectangle (0–2.5 cm above
              the counter), or --top-offset
Input : <in.ply> (ARKit frame, gs_train.py layout) <out.ply> --tlevel T_level.json --zshift 0.143
        --above 0.003 (m above the top from which a Gaussian counts as floating) --upto 0.30 (m, highest one moved)
        --thick 0.0005 (m, normal-axis scale of a moved Gaussian, at most its own smallest)
Output: <out.ply> (+ <in>.json sidecar copied)
"""
import argparse, json, shutil
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--tlevel", required=True); ap.add_argument("--zshift", type=float, default=0.143)
ap.add_argument("--rect", type=float, nargs=5, default=[0.0899, 0.2011, 0.300, 0.210, 1.59])
ap.add_argument("--counter", type=float, nargs=3, default=[0.0119, -0.0016, 0.0014])
ap.add_argument("--top-offset", type=float, default=None)
ap.add_argument("--above", type=float, default=0.003); ap.add_argument("--upto", type=float, default=0.30)
ap.add_argument("--thick", type=float, default=0.0005)
ap.add_argument("--rim", type=float, default=0.015, help="m; inside the rectangle shrunk by this, every Gaussian above the counter "
                "(h > --floor) is moved onto the top, not only the floating ones; the rim band keeps its shape (groove, rounded edge)")
ap.add_argument("--floor", type=float, default=-0.005)
a = ap.parse_args()


def quat_to_R(q):                                         # (w, x, y, z) → 3 × 3
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def R_to_quat(R):                                         # Shepperd
    t = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    k = np.stack([t, R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]], 1).argmax(1); q = np.zeros((len(R), 4))
    for j in range(4):
        r = R[k == j]
        if not len(r):
            continue
        if j == 0:
            w = np.sqrt(1 + r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2]) / 2
            q[k == j] = np.stack([w, (r[:, 2, 1] - r[:, 1, 2]) / (4 * w), (r[:, 0, 2] - r[:, 2, 0]) / (4 * w), (r[:, 1, 0] - r[:, 0, 1]) / (4 * w)], 1)
        else:
            i_, j_, k_ = [(0, 1, 2), (1, 2, 0), (2, 0, 1)][j - 1]
            e = np.sqrt(1 + r[:, i_, i_] - r[:, j_, j_] - r[:, k_, k_]) / 2
            qq = np.zeros((len(r), 4)); qq[:, 0] = (r[:, k_, j_] - r[:, j_, k_]) / (4 * e); qq[:, 1 + i_] = e
            qq[:, 1 + j_] = (r[:, j_, i_] + r[:, i_, j_]) / (4 * e); qq[:, 1 + k_] = (r[:, k_, i_] + r[:, i_, k_]) / (4 * e)
            q[k == j] = qq
    return q


T = np.array(json.load(open(a.tlevel))["T_ark_base"]); Ti = np.linalg.inv(T)
ca, cb, cc = a.counter; cx, cy, L, Wd, ang = a.rect; th = np.radians(ang)
ex = np.array([np.cos(th), np.sin(th)]); ey = np.array([-np.sin(th), np.cos(th)])
n_b = np.array([-ca, -cb, 1.0]); n_b /= np.linalg.norm(n_b)

v = PlyData.read(a.inp)["vertex"].data.copy()
xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
b = xyz @ Ti[:3, :3].T + Ti[:3, 3]; b[:, 2] += a.zshift
h = b[:, 2] - (ca * b[:, 0] + cb * b[:, 1] + cc)
d = b[:, :2] - [cx, cy]; u, w = d @ ex, d @ ey
inr = (np.abs(u) < L / 2) & (np.abs(w) < Wd / 2)
op = 1 / (1 + np.exp(-v["opacity"]))
if a.top_offset is None:                                   # height of the real top: opacity-weighted mode, inner 80 %
    core = (np.abs(u) < 0.4 * L) & (np.abs(w) < 0.4 * Wd) & (h > 0) & (h < 0.025)
    hist, edges = np.histogram(h[core], bins=100, range=(0, 0.025), weights=op[core])
    top = float(edges[hist.argmax()] + 0.000125)
else:
    top = a.top_offset
core_ = (np.abs(u) < L / 2 - a.rim) & (np.abs(w) < Wd / 2 - a.rim)
mv = inr & (h < a.upto) & ((h > top + a.above) | (core_ & (h > a.floor)))
print(f"top = counter + {top * 1000:.1f} mm; moving {int(mv.sum())} of {int(inr.sum())} Gaussians in the rectangle "
      f"(height above top: median {np.median(h[mv] - top) * 1000:.0f} mm, p90 {np.percentile(h[mv] - top, 90) * 1000:.0f} mm)", flush=True)

# new centre: straight down (along the board normal) onto the top plane
bn = b[mv].copy()
bn[:, 2] = ca * bn[:, 0] + cb * bn[:, 1] + cc + top
an = (bn - [0, 0, a.zshift] - Ti[:3, 3]) @ np.linalg.inv(Ti[:3, :3]).T     # back to ARKit
for i, k in enumerate("xyz"):
    v[k][mv] = an[:, i]

# new shape: thinnest axis → normal, larger two axes kept in the plane (direction of the largest one projected)
R = quat_to_R(np.stack([v[f"rot_{i}"][mv] for i in range(4)], 1).astype(np.float64))
S = np.exp(np.stack([v[f"scale_{i}"][mv] for i in range(3)], 1).astype(np.float64))
o = np.argsort(-S, 1); s_sorted = np.take_along_axis(S, o, 1)
n_a = T[:3, :3] @ n_b                                       # normal in ARKit
big = R[np.arange(len(R)), :, o[:, 0]]                      # largest axis (ARKit)
e1 = big - (big @ n_a)[:, None] * n_a
bad = np.linalg.norm(e1, axis=1) < 1e-6
e1[bad] = np.cross(n_a, [1.0, 0, 0]); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
e2 = np.cross(n_a, e1)
Rn = np.stack([e1, e2, np.tile(n_a, (len(e1), 1))], 2)
qn = R_to_quat(Rn)
for i in range(4):
    v[f"rot_{i}"][mv] = qn[:, i]
v["scale_0"][mv] = np.log(s_sorted[:, 0]); v["scale_1"][mv] = np.log(s_sorted[:, 1])
v["scale_2"][mv] = np.log(np.minimum(s_sorted[:, 2], a.thick))
PlyData([PlyElement.describe(v, "vertex")]).write(a.out)
sc = Path(a.inp).with_suffix(".json")
if sc.exists():
    shutil.copy(sc, Path(a.out).with_suffix(".json"))
print("wrote", a.out, flush=True)
