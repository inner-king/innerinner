"""[ours] Sharpen the flat parts of a trained 3DGS (counter top, its front face, walls, cooktop, board) by moving
Gaussians onto planes found in the model itself. Texture-poor flat surfaces are learnt as a few-cm-thick haze, so their
edges (the counter's front edge) come out soft; snapping each haze Gaussian onto its plane, flat, makes two planes meet
in a sharp edge. Colours were fit at the old positions → fine-tune afterwards with positions frozen
(gs_train.py --resume <out.ply> --no-densify --means-lr 0).

1. planes: sequential RANSAC (only near-horizontal / near-vertical ones, --manhattan) on opaque centres (opacity > 0.5) inside --roi (base frame), inlier band --tight (4 mm),
   at most --planes, each with ≥ --min-inliers; normal turned toward the training cameras (the visible side)
2. footprint per plane: 1 cm grid in the plane of its tight inliers, closed + opened, components ≥ --min-area m²,
   dilated by one cell
3. move: a Gaussian within (−--band-in, +--band-out) of a plane (signed, + = visible side) and inside its footprint goes
   to the plane (nearest plane if several); shape: thinnest axis = normal, ≤ --thick, larger two axes kept in the plane
Input : <in.ply> (ARKit frame, gs_train.py layout) <scan dir> (samples.jsonl + cams.json: camera centres) <out.ply>
        --tlevel T_level.json --zshift 0.143
Output: <out.ply> (+ <in>.json sidecar copied if present), <out>_planes.json (planes in base frame, counts)
"""
import argparse, json, shutil
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("scan"); ap.add_argument("out")
ap.add_argument("--tlevel", required=True); ap.add_argument("--zshift", type=float, default=0.143)
ap.add_argument("--roi", type=float, nargs=6, default=[-0.70, 0.90, -0.40, 0.70, -0.70, 0.50], help="base x0 x1 y0 y1 z0 z1")
ap.add_argument("--planes", type=int, default=8); ap.add_argument("--tight", type=float, default=0.004)
ap.add_argument("--min-inliers", type=int, default=4000); ap.add_argument("--min-area", type=float, default=0.01)
ap.add_argument("--band-in", type=float, default=0.004); ap.add_argument("--band-out", type=float, default=0.025)
ap.add_argument("--thick", type=float, default=0.0005); ap.add_argument("--cell", type=float, default=0.01)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--manhattan", type=float, default=3.0, help="deg; keep only planes within this of horizontal or vertical (base z up); 0 = any")
ap.add_argument("--paint", default=None, help="also write a copy with moved Gaussians coloured by plane (check)")
a = ap.parse_args(); rng = np.random.default_rng(a.seed)


def quat_to_R(q):
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def R_to_quat(R):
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
v = PlyData.read(a.inp)["vertex"].data.copy()
xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
b = xyz @ Ti[:3, :3].T + Ti[:3, 3]; b[:, 2] += a.zshift
op = 1 / (1 + np.exp(-v["opacity"]))
x0, x1, y0, y1, z0, z1 = a.roi
roi = (b[:, 0] > x0) & (b[:, 0] < x1) & (b[:, 1] > y0) & (b[:, 1] < y1) & (b[:, 2] > z0) & (b[:, 2] < z1)
scan = Path(a.scan); C = json.load(open(scan / "cams.json"))["wrist"]; X = np.array(C["T_link_cam"])
cams = np.array([(np.array(json.loads(l)["T_base_link"]) @ X)[:3, 3] for l in open(scan / "samples.jsonl")])
cams = cams @ Ti[:3, :3].T + Ti[:3, 3]; cams[:, 2] += a.zshift

cand = np.nonzero(roi & (op > 0.5))[0]
pool = cand[rng.permutation(len(cand))[:300000]]
free = np.ones(len(pool), bool); planes = []
for _ in range(a.planes):
    P = b[pool[free]]
    if len(P) < a.min_inliers:
        break
    best = (0, None)
    for _ in range(600):
        s3 = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s3[1] - s3[0], s3[2] - s3[0]); nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn; dd = -n @ s3[0]
        if a.manhattan > 0:
            tilt = np.degrees(np.arccos(min(abs(n[2]), 1.0)))
            if not (tilt < a.manhattan or tilt > 90 - a.manhattan):
                continue
        cnt = int((np.abs(P @ n + dd) < a.tight).sum())
        if cnt > best[0]:
            best = (cnt, (n, dd))
    if best[0] < a.min_inliers:
        break
    n, dd = best[1]
    inl = np.abs(P @ n + dd) < a.tight                     # refine by least squares on the inliers
    c0 = P[inl].mean(0); _, _, Vt = np.linalg.svd(P[inl] - c0); n = Vt[2]; dd = -n @ c0
    if np.median(cams @ n + dd) < 0:
        n, dd = -n, -dd
    inl = np.abs(P @ n + dd) < a.tight
    idx_free = np.nonzero(free)[0]; free[idx_free[inl]] = False
    planes.append({"n": n, "d": float(dd), "pts": P[inl]})
    print(f"plane {len(planes)}: n {np.round(n, 3)}, d {dd:+.3f}, {int(inl.sum())} inliers", flush=True)

best_d = np.full(len(v), np.inf); owner = np.full(len(v), -1)
for k, pl in enumerate(planes):
    n, dd = pl["n"], pl["d"]
    e1 = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    uv = np.stack([pl["pts"] @ e1, pl["pts"] @ e2], 1); lo = uv.min(0) - 2 * a.cell
    gs = np.ceil((uv.max(0) + 2 * a.cell - lo) / a.cell).astype(int) + 1
    occ = np.zeros((gs[1], gs[0]), np.uint8); ij = ((uv - lo) / a.cell).astype(int); occ[ij[:, 1], ij[:, 0]] = 1
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nc, lab, st, _ = cv2.connectedComponentsWithStats(occ)
    keepc = [i for i in range(1, nc) if st[i, 4] * a.cell ** 2 >= a.min_area]
    occ = np.isin(lab, keepc).astype(np.uint8); occ = cv2.dilate(occ, np.ones((3, 3), np.uint8))
    sd = b @ n + dd
    near = roi & (sd > -a.band_in) & (sd < a.band_out)
    q2 = np.stack([b[near] @ e1, b[near] @ e2], 1); ij = ((q2 - lo) / a.cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < gs[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < gs[1])
    hit = np.zeros(near.sum(), bool); hit[ok] = occ[ij[ok, 1], ij[ok, 0]] > 0
    idx = np.nonzero(near)[0][hit]; better = np.abs(sd[idx]) < best_d[idx]
    best_d[idx[better]] = np.abs(sd[idx[better]]); owner[idx[better]] = k
    pl["area_m2"] = float(occ.sum() * a.cell ** 2); pl["e1"], pl["e2"] = e1, e2

mv = owner >= 0
print(f"moving {int(mv.sum())} Gaussians onto {len(planes)} planes "
      f"(distance median {np.median(best_d[mv]) * 1000:.1f} mm, p90 {np.percentile(best_d[mv], 90) * 1000:.1f} mm)", flush=True)
idx = np.nonzero(mv)[0]; N_ = np.array([planes[k]["n"] for k in owner[idx]]); D_ = np.array([planes[k]["d"] for k in owner[idx]])
bn = b[idx] - (np.sum(b[idx] * N_, 1) + D_)[:, None] * N_
an = (bn - [0, 0, a.zshift] - Ti[:3, 3]) @ np.linalg.inv(Ti[:3, :3]).T
for i, k in enumerate("xyz"):
    v[k][idx] = an[:, i]
R = quat_to_R(np.stack([v[f"rot_{i}"][idx] for i in range(4)], 1).astype(np.float64))
S = np.exp(np.stack([v[f"scale_{i}"][idx] for i in range(3)], 1).astype(np.float64))
o = np.argsort(-S, 1); ss = np.take_along_axis(S, o, 1)
n_a = N_ @ T[:3, :3].T
big = R[np.arange(len(R)), :, o[:, 0]]
e1 = big - np.sum(big * n_a, 1, keepdims=True) * n_a
bad = np.linalg.norm(e1, axis=1) < 1e-6
e1[bad] = np.cross(n_a[bad], [1.0, 0, 0]); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
e2 = np.cross(n_a, e1)
qn = R_to_quat(np.stack([e1, e2, n_a], 2))
for i in range(4):
    v[f"rot_{i}"][idx] = qn[:, i]
v["scale_0"][idx] = np.log(ss[:, 0]); v["scale_1"][idx] = np.log(ss[:, 1]); v["scale_2"][idx] = np.log(np.minimum(ss[:, 2], a.thick))
PlyData([PlyElement.describe(v, "vertex")]).write(a.out)
if a.paint:
    pal = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, .5, 0], [.5, 0, 1]], float)
    vp = v.copy()
    for i in range(3):
        vp[f"f_dc_{i}"][idx] = (pal[owner[idx] % len(pal), i] - 0.5) / 0.28209479177387814
    for f in [f for f in vp.dtype.names if f.startswith("f_rest_")]:
        vp[f][idx] = 0
    PlyData([PlyElement.describe(vp, "vertex")]).write(a.paint)
sc = Path(a.inp).with_suffix(".json")
if sc.exists():
    shutil.copy(sc, Path(a.out).with_suffix(".json"))
json.dump([{"n": [float(x) for x in p["n"]], "d": p["d"], "inliers": len(p["pts"]), "area_m2": p["area_m2"],
            "moved": int((owner == k).sum())} for k, p in enumerate(planes)],
          open(Path(a.out).with_name(Path(a.out).stem + "_planes.json"), "w"), indent=1)
print("wrote", a.out, flush=True)
