"""[ours] Replace the cutting board of a trained 3DGS by a flat board built from measurements: the trained board is a
fog-covered dome (thin, texture-less, white → the optimiser explains it with large semi-transparent Gaussians), so every
Gaussian in the board's prism is deleted and the board is rebuilt as a rectangle of flat Gaussians whose colours come
from the training photos.

Geometry (robot base frame, z up; base = T_ark_base⁻¹ · ARKit, z += zshift):
  rectangle   centre, size, angle from LiDAR (synth: cells 6–16 mm above the counter plane, largest blob, minAreaRect)
  top         counter plane (z = a x + b y + c, from SfM ring points) + offset (median LiDAR height of the board cells),
              i.e. parallel to the counter; sides vertical from the counter to the top
Colour per surface sample: median over training captures that see it (inside the image, facing the camera ≥ 20°,
  LiDAR depth not more than 1.5 cm in front of it), photos undistorted like gs_train.py
Input : <in.ply> (ARKit frame, gs_train.py layout) <scan dir> <board.json> {rect_centre, rect_size, rect_angle_deg,
        counter_plane [a,b,c], top_offset}  --tlevel T_level.json --zshift 0.143
        --clear-above 0.25 (m above the top that is cleared), --margin 0.004 (m, prism grows by this)
        --step 0.002 (m, sample spacing)
Output: <out.ply> (+ <in>.json sidecar copied), <out>_board.png (top colour map)
"""
import argparse, json, shutil
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("scan"); ap.add_argument("board"); ap.add_argument("out")
ap.add_argument("--tlevel", required=True); ap.add_argument("--zshift", type=float, default=0.143)
ap.add_argument("--clear-above", type=float, default=0.25); ap.add_argument("--margin", type=float, default=0.004)
ap.add_argument("--step", type=float, default=0.002); ap.add_argument("--every", type=int, default=2)
a = ap.parse_args()

B = json.load(open(a.board)); T = np.array(json.load(open(a.tlevel))["T_ark_base"]); Ti = np.linalg.inv(T)
ca, cb, cc = B["counter_plane"]; off = B["top_offset"]
cx, cy = B["rect_centre"]; L, Wd = B["rect_size"]; th = np.radians(B["rect_angle_deg"])
ex = np.array([np.cos(th), np.sin(th)]); ey = np.array([-np.sin(th), np.cos(th)])
counter = lambda x, y: ca * x + cb * y + cc
n_b = np.array([-ca, -cb, 1.0]); n_b /= np.linalg.norm(n_b)                       # board normal (base)
to_base = lambda p: p @ Ti[:3, :3].T + Ti[:3, 3] + [0, 0, a.zshift]
to_ark = lambda b: (b - [0, 0, a.zshift]) @ T[:3, :3].T + T[:3, 3]

# ---- delete the board prism (and the fog above it)
v = PlyData.read(a.inp)["vertex"].data
xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64); b = to_base(xyz)
d = b[:, :2] - [cx, cy]; u_, w_ = d @ ex, d @ ey
h = b[:, 2] - counter(b[:, 0], b[:, 1])
inside = (np.abs(u_) < L / 2 + a.margin) & (np.abs(w_) < Wd / 2 + a.margin) & (h > -0.03) & (h < off + a.clear_above)
print(f"deleted {int(inside.sum())} of {len(v)} Gaussians in the board prism", flush=True)
keep = v[~inside]

# ---- surface samples: top grid + four sides
s = a.step
us = np.arange(-L / 2 + s / 2, L / 2, s); ws = np.arange(-Wd / 2 + s / 2, Wd / 2, s)
U, Wg = np.meshgrid(us, ws); xy = np.array([cx, cy]) + U[..., None] * ex + Wg[..., None] * ey
top = np.dstack([xy, counter(xy[..., 0], xy[..., 1]) + off]).reshape(-1, 3); top_n = np.tile(n_b, (len(top), 1))
side, side_n = [], []
for sgn, ax, other, half_a, half_o in ((1, ex, ey, L / 2, Wd / 2), (-1, ex, ey, L / 2, Wd / 2), (1, ey, ex, Wd / 2, L / 2), (-1, ey, ex, Wd / 2, L / 2)):
    for t in np.arange(-half_o + s / 2, half_o, s):
        p2 = np.array([cx, cy]) + sgn * half_a * ax + t * other
        for z in np.arange(s / 2, off, s):
            side.append([p2[0], p2[1], counter(*p2) + z]); side_n.append([*(sgn * ax), 0.0])
P = np.concatenate([top, np.array(side)]); N = np.concatenate([top_n, np.array(side_n)])
print(f"{len(top)} top + {len(side)} side samples", flush=True)

# ---- colours from the photos
scan = Path(a.scan); C = json.load(open(scan / "cams.json"))["wrist"]; X = np.array(C["T_link_cam"])
K0, D0 = np.array(C["K"]), np.array(C["dist"])
Pa = to_ark(P); Na = N @ T[:3, :3].T
cols = [[] for _ in range(len(P))]; acc = np.zeros((len(P), 3)); wsum = np.zeros(len(P)); samples = []
S = [json.loads(l) for l in open(scan / "samples.jsonl")][::a.every]
for smp in S:
    c2w = np.array(smp["T_base_link"]) @ X; w2c = np.linalg.inv(c2w); K = np.array(smp.get("K", K0))
    pc = Pa @ w2c[:3, :3].T + w2c[:3, 3]; z = pc[:, 2]
    u = K[0, 0] * pc[:, 0] / z + K[0, 2]; vv = K[1, 1] * pc[:, 1] / z + K[1, 2]
    ray = Pa - c2w[:3, 3]; ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    cosang = -(ray * Na).sum(1)
    ok = (z > 0.05) & (u >= 1) & (u < C["w"] - 1) & (vv >= 1) & (vv < C["h"] - 1) & (cosang > np.sin(np.radians(20)))
    if not ok.any():
        continue
    ld = scan / "lidar" / (Path(smp["files"]["wrist"]).stem + ".npy")
    if ld.exists():                                                   # occlusion: LiDAR surface well in front
        dm = np.load(ld).astype(np.float32); hh, ww = dm.shape
        lu = np.clip((u * ww / C["w"]).astype(int), 0, ww - 1); lv = np.clip((vv * hh / C["h"]).astype(int), 0, hh - 1)
        dz = dm[lv, lu]; ok &= ~((dz > 0) & (dz < z - 0.015))
    im = cv2.undistort(cv2.imread(str(scan / smp["files"]["wrist"])), K0, D0).astype(np.float32) / 255
    idx = np.nonzero(ok)[0]
    rgb = cv2.remap(im, u[idx].astype(np.float32)[None], vv[idx].astype(np.float32)[None], cv2.INTER_LINEAR)[0][:, ::-1]
    samples.append((idx, rgb))
nv = np.zeros(len(P), int)
for idx, _ in samples:
    nv[idx] += 1
print(f"views per sample: median {int(np.median(nv))}, none {int((nv == 0).sum())}", flush=True)
allc = np.full((len(P), 3), np.nan, np.float32)
# median per sample point (memory: stack per point index via sorting)
idx_all = np.concatenate([i for i, _ in samples]); rgb_all = np.concatenate([r for _, r in samples])
order = np.argsort(idx_all, kind="stable"); idx_all, rgb_all = idx_all[order], rgb_all[order]
starts = np.searchsorted(idx_all, np.arange(len(P))); ends = np.searchsorted(idx_all, np.arange(len(P)), side="right")
for k in range(len(P)):
    if ends[k] > starts[k]:
        allc[k] = np.median(rgb_all[starts[k]:ends[k]], 0)
miss = np.isnan(allc[:, 0])
if miss.any():
    allc[miss] = np.nanmedian(allc[:len(top)], 0)
ny_, nx_ = U.shape
cv2.imwrite(str(Path(a.out).with_name(Path(a.out).stem + "_board.png")),
            (np.clip(allc[:len(top)].reshape(ny_, nx_, 3)[::-1, :, ::-1], 0, 1) * 255).astype(np.uint8))

# ---- new Gaussians: flat disks, thinnest axis = surface normal
def quat_from_R(R):                                     # (w, x, y, z); Shepperd: largest of the four first, no 1/0 near 180°
    t = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    c = np.stack([t, R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]], 1); k = c.argmax(1); q = np.zeros((len(R), 4))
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
n_ = Na / np.linalg.norm(Na, axis=1, keepdims=True)
ref = np.where(np.abs(n_[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
e1 = np.cross(n_, ref); e1 /= np.linalg.norm(e1, axis=1, keepdims=True); e2 = np.cross(n_, e1)
R = np.stack([e1, e2, n_], 2)                                           # columns: local x, y, z(normal)
new = np.zeros(len(P), dtype=keep.dtype)
for i, k in enumerate("xyz"):
    new[k] = Pa[:, i]
for i in range(3):
    new[f"f_dc_{i}"] = (allc[:, i] - 0.5) / 0.28209479177387814
new["opacity"] = np.log(0.98 / 0.02)
new["scale_0"] = new["scale_1"] = np.log(s * 0.6); new["scale_2"] = np.log(0.0002)
q = quat_from_R(R); q /= np.linalg.norm(q, axis=1, keepdims=True)
for i in range(4):
    new[f"rot_{i}"] = q[:, i]
out = np.concatenate([keep, new])
PlyData([PlyElement.describe(out, "vertex")]).write(a.out)
sc = Path(a.inp).with_suffix(".json")
if sc.exists():
    shutil.copy(sc, Path(a.out).with_suffix(".json"))
print(f"wrote {a.out}: {len(out)} Gaussians ({len(new)} board)", flush=True)
