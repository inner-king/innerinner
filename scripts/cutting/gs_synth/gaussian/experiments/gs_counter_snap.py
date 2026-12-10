"""[ours] Square up the kitchen counter of a trained 3DGS: one horizontal plane (the top) and one vertical plane (the front
face) fitted to the model, and the haze Gaussians around them moved onto them, flat, so the two meet in a sharp convex
edge. The board rectangle (gs_board_snap.py) is left out. Colours were fit at the old positions → fine-tune afterwards
with positions frozen (gs_train.py --resume <out.ply> --no-densify --means-lr 0).

Fit (robot base frame, z up; LiDAR points of the scan (--lidar-every; the Gaussians' own surface floats ~1.5 cm above
the LiDAR one in k1207), or opaque centres; RANSAC, inlier band --tight, then least squares):
  top    normal within 3° of +z, centres in --top-roi, outside the board rectangle (+ --board-margin)
  front  normal within 10° of −y (toward the robot), centres in --front-roi, below the top
Move (footprint = 1 cm grid of the plane's tight LiDAR inliers, closed / opened, dilated one cell):
  top    −band_in < s_top < band_out, behind the front face (s_front < +band_in), outside the board, in the footprint
  front  −band_in < s_front < band_out, below the top (s_top < +band_in), in the footprint
  both   → nearest plane.  s = signed distance, + = the side the cameras are on
Shape of a moved Gaussian: thinnest axis = plane normal, ≤ --thick; larger two axes kept, in the plane.
Input : <in.ply> (ARKit frame) <scan dir> <out.ply> --tlevel T_level.json --zshift 0.143
        --board cx cy L W angle_deg (default the k1207 board, gs_board_snap.py)
Carve: over LiDAR-free columns of the counter / board footprint (no LiDAR point from band_out to --carve-up above the
  surface, 2-cell margin), Gaussians higher than band_out (board: board_top + band_out) are deleted (floating haze)
Output: <out.ply> (+ sidecar json copied), --paint <ply> (moved: top red, front blue; carved: green, kept in the paint copy)
"""
import argparse, json, shutil
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("scan"); ap.add_argument("out")
ap.add_argument("--tlevel", required=True); ap.add_argument("--zshift", type=float, default=0.143)
ap.add_argument("--board", type=float, nargs=5, default=[0.0899, 0.2011, 0.300, 0.210, 1.59]); ap.add_argument("--board-margin", type=float, default=0.02)
ap.add_argument("--top-roi", type=float, nargs=6, default=[-0.6, 0.9, -0.15, 0.6, -0.04, 0.04])
ap.add_argument("--front-roi", type=float, nargs=6, default=[-0.6, 0.9, -0.25, 0.15, -0.25, 0.03])
ap.add_argument("--tight", type=float, default=0.003); ap.add_argument("--band-in", type=float, default=0.004)
ap.add_argument("--band-out", type=float, default=0.025); ap.add_argument("--thick", type=float, default=0.0005)
ap.add_argument("--carve-up", type=float, default=0.30, help="m; delete floating Gaussians up to this height above the top in LiDAR-free columns (0 = off)")
ap.add_argument("--board-top", type=float, default=0.012, help="m above the counter top; carve starts at board_top + band_out on the board")
ap.add_argument("--lidar-every", type=int, default=3, help="fit planes and footprints to the LiDAR points of every n-th capture (0 = to the Gaussians)")
ap.add_argument("--cell", type=float, default=0.01); ap.add_argument("--paint", default=None); ap.add_argument("--seed", type=int, default=0)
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


def in_box(p, r):
    return (p[:, 0] > r[0]) & (p[:, 0] < r[1]) & (p[:, 1] > r[2]) & (p[:, 1] < r[3]) & (p[:, 2] > r[4]) & (p[:, 2] < r[5])


def ransac(P, axis, max_deg, iters=3000):
    best = (0, None); ca = np.cos(np.radians(max_deg))
    for _ in range(iters):
        s3 = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s3[1] - s3[0], s3[2] - s3[0]); nn = np.linalg.norm(n)
        if nn < 1e-9 or abs(n @ axis) / nn < ca:
            continue
        n /= nn; d = -n @ s3[0]; c = int((np.abs(P @ n + d) < a.tight).sum())
        if c > best[0]:
            best = (c, (n, d))
    n, d = best[1]; inl = np.abs(P @ n + d) < a.tight
    c0 = P[inl].mean(0); n = np.linalg.svd(P[inl] - c0)[2][2]; d = -n @ c0
    return n, d


def footprint(n, pts, cell):
    e1 = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    uv = np.stack([pts @ e1, pts @ e2], 1); lo = uv.min(0) - 2 * cell; gs = np.ceil((uv.max(0) + 2 * cell - lo) / cell).astype(int) + 1
    occ = np.zeros((gs[1], gs[0]), np.uint8); ij = ((uv - lo) / cell).astype(int); occ[ij[:, 1], ij[:, 0]] = 1
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    occ = cv2.dilate(occ, np.ones((3, 3), np.uint8))

    def test(q):
        ij = ((np.stack([q @ e1, q @ e2], 1) - lo) / cell).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < gs[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < gs[1])
        r = np.zeros(len(q), bool); r[ok] = occ[ij[ok, 1], ij[ok, 0]] > 0
        return r
    return test, float(occ.sum() * cell ** 2)


T = np.array(json.load(open(a.tlevel))["T_ark_base"]); Ti = np.linalg.inv(T)
v = PlyData.read(a.inp)["vertex"].data.copy()
b = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64) @ Ti[:3, :3].T + Ti[:3, 3]; b[:, 2] += a.zshift
op = 1 / (1 + np.exp(-v["opacity"]))
scan = Path(a.scan); C = json.load(open(scan / "cams.json"))["wrist"]; X = np.array(C["T_link_cam"])
cams = np.array([(np.array(json.loads(l)["T_base_link"]) @ X)[:3, 3] for l in open(scan / "samples.jsonl")]) @ Ti[:3, :3].T + Ti[:3, 3]
cams[:, 2] += a.zshift
cx, cy, L, Wd, ang = a.board; th = np.radians(ang)
dxy = b[:, :2] - [cx, cy]
on_board = (np.abs(dxy @ [np.cos(th), np.sin(th)]) < L / 2 + a.board_margin) & (np.abs(dxy @ [-np.sin(th), np.cos(th)]) < Wd / 2 + a.board_margin)

if a.lidar_every > 0:                                     # LiDAR points (iphone_lidar_maps.py metric depth, base frame)
    S_ = [json.loads(l) for l in open(scan / "samples.jsonl")][::a.lidar_every]; Q = []
    for smp in S_:
        f_ = scan / "lidar" / (Path(smp["files"]["wrist"]).stem + ".npy")
        if not f_.exists():
            continue
        dm = np.load(f_).astype(np.float32); hh, ww = dm.shape; K_ = np.array(smp.get("K", C["K"])) * np.array([[ww / C["w"]], [hh / C["h"]], [1]])
        vv, uu = np.nonzero(dm > 0); z_ = dm[vv, uu]
        pc = np.stack([(uu + 0.5 - K_[0, 2]) / K_[0, 0] * z_, (vv + 0.5 - K_[1, 2]) / K_[1, 1] * z_, z_, np.ones_like(z_)])
        pa = (np.array(smp["T_base_link"]) @ X @ pc)[:3].T; Q.append(pa @ Ti[:3, :3].T + Ti[:3, 3] + [0, 0, a.zshift])
    Q = np.concatenate(Q); dq = Q[:, :2] - [cx, cy]
    Q_board = (np.abs(dq @ [np.cos(th), np.sin(th)]) < L / 2 + a.board_margin) & (np.abs(dq @ [-np.sin(th), np.cos(th)]) < Wd / 2 + a.board_margin)
    print(f"{len(Q)} LiDAR points from {len(S_)} captures", flush=True)
else:
    Q = b[op > 0.5]; Q_board = on_board[op > 0.5]
sel = np.nonzero(in_box(Q, a.top_roi) & ~Q_board)[0]
nt, dt = ransac(Q[sel[rng.permutation(len(sel))[:200000]]], np.array([0, 0, 1.0]), 3)
if np.median(cams @ nt + dt) < 0:
    nt, dt = -nt, -dt
st = b @ nt + dt; sq = Q @ nt + dt
sel = np.nonzero(in_box(Q, a.front_roi) & (sq < -a.band_in))[0]
nf, df = ransac(Q[sel[rng.permutation(len(sel))[:200000]]], np.array([0, -1.0, 0]), 10)
if np.median(cams @ nf + df) < 0:
    nf, df = -nf, -df
sf = b @ nf + df; sfq = Q @ nf + df
print(f"top:   n {np.round(nt, 4)}, z at origin {-dt / nt[2]:+.4f} m;  front: n {np.round(nf, 4)}, "
      f"y at origin {-df / nf[1]:+.4f} m, angle to top {np.degrees(np.arccos(abs(nt @ nf))):.1f}°", flush=True)
ft, at_ = footprint(nt, Q[(np.abs(sq) < a.tight) & in_box(Q, a.top_roi) & ~Q_board & (sfq < 0)], a.cell)
ff, af_ = footprint(nf, Q[(np.abs(sfq) < a.tight) & in_box(Q, a.front_roi) & (sq < 0)], a.cell)

roi_any = in_box(b, a.top_roi) | in_box(b, a.front_roi)
cand_t = roi_any & ~on_board & (st > -a.band_in) & (st < a.band_out) & (sf < a.band_in)
cand_f = roi_any & (sf > -a.band_in) & (sf < a.band_out) & (st < a.band_in)
cand_t[cand_t] = ft(b[cand_t]); cand_f[cand_f] = ff(b[cand_f])
both = cand_t & cand_f; cand_t[both] = np.abs(st[both]) <= np.abs(sf[both]); cand_f[both] = ~cand_t[both]
print(f"moving {int(cand_t.sum())} onto the top (footprint {at_:.2f} m²), {int(cand_f.sum())} onto the front ({af_:.2f} m²)", flush=True)

carve = np.zeros(len(v), bool)
if a.carve_up > 0 and a.lidar_every > 0:                  # haze above empty counter / board: LiDAR column free up to carve_up
    e1c = np.array([1.0, 0, 0]) - nt[0] * nt; e1c /= np.linalg.norm(e1c); e2c = np.cross(nt, e1c)
    uvq = np.stack([Q @ e1c, Q @ e2c], 1); lo = np.array([a.top_roi[0], a.top_roi[2]]) - 0.5; gsz = int(2.5 / a.cell)
    surf_ok = (np.abs(sq) < a.tight) | ((sq > 0) & (sq < a.board_top + a.tight) & Q_board)
    def grid(m_):
        g_ = np.zeros((gsz, gsz), np.uint8); ij = ((uvq[m_] - lo) / a.cell).astype(int)
        ok = (ij >= 0).all(1) & (ij < gsz).all(1); g_[ij[ok, 1], ij[ok, 0]] = 1; return g_
    surf = grid(surf_ok & in_box(Q, a.top_roi) & (sfq < 0))
    hi_b = np.where(Q_board, a.board_top, 0.0) + a.band_out
    occ = cv2.dilate(grid((sq > hi_b) & (sq < a.carve_up + 0.05) & (sfq < 0.05)), np.ones((5, 5), np.uint8))
    free = cv2.erode(surf, np.ones((3, 3), np.uint8)) & (1 - occ)
    uvb = np.stack([b @ e1c, b @ e2c], 1); ij = ((uvb - lo) / a.cell).astype(int); ok = (ij >= 0).all(1) & (ij < gsz).all(1)
    fr = np.zeros(len(v), bool); fr[ok] = free[ij[ok, 1], ij[ok, 0]] > 0
    carve = fr & (st > np.where(on_board, a.board_top, 0.0) + a.band_out) & (st < a.carve_up) & (sf < 0)
    cand_t &= ~carve; cand_f &= ~carve
    print(f"carving {int(carve.sum())} floating Gaussians over {int(free.sum()) * a.cell ** 2:.2f} m² of LiDAR-free counter / board", flush=True)
for msk, n, d in ((cand_t, nt, dt), (cand_f, nf, df)):
    idx = np.nonzero(msk)[0]
    bn = b[idx] - (b[idx] @ n + d)[:, None] * n
    an = (bn - [0, 0, a.zshift] - Ti[:3, 3]) @ np.linalg.inv(Ti[:3, :3]).T
    for i, k in enumerate("xyz"):
        v[k][idx] = an[:, i]
    R = quat_to_R(np.stack([v[f"rot_{i}"][idx] for i in range(4)], 1).astype(np.float64))
    S = np.exp(np.stack([v[f"scale_{i}"][idx] for i in range(3)], 1).astype(np.float64))
    o = np.argsort(-S, 1); ss = np.take_along_axis(S, o, 1)
    na = T[:3, :3] @ n; big = R[np.arange(len(R)), :, o[:, 0]]
    e1 = big - (big @ na)[:, None] * na; bad = np.linalg.norm(e1, axis=1) < 1e-6
    e1[bad] = np.cross(na, [1.0, 0, 0]); e1 /= np.linalg.norm(e1, axis=1, keepdims=True); e2 = np.cross(na, e1)
    qn = R_to_quat(np.stack([e1, e2, np.tile(na, (len(e1), 1))], 2))
    for i in range(4):
        v[f"rot_{i}"][idx] = qn[:, i]
    v["scale_0"][idx] = np.log(ss[:, 0]); v["scale_1"][idx] = np.log(ss[:, 1]); v["scale_2"][idx] = np.log(np.minimum(ss[:, 2], a.thick))
PlyData([PlyElement.describe(v[~carve], "vertex")]).write(a.out)
if a.paint:
    vp = v.copy()
    for msk, rgb in ((cand_t, (1, 0, 0)), (cand_f, (0, 0, 1))):
        for i in range(3):
            vp[f"f_dc_{i}"][msk] = (rgb[i] - 0.5) / 0.28209479177387814
        for f in [f for f in vp.dtype.names if f.startswith("f_rest_")]:
            vp[f][msk] = 0
    for i, c_ in enumerate((0, 1, 0)):
        vp[f"f_dc_{i}"][carve] = (c_ - 0.5) / 0.28209479177387814
    PlyData([PlyElement.describe(vp, "vertex")]).write(a.paint)
sc = Path(a.inp).with_suffix(".json")
if sc.exists():
    shutil.copy(sc, Path(a.out).with_suffix(".json"))
print("wrote", a.out, flush=True)
