"""[ours] SfM 초기 점(init.npy)에 SfM 점이 없는 곳만 LiDAR 점을 더한다 (gs_train.py --init 용).

텍스처가 없는 면(흰 도마 등)은 SfM 점이 비어, 학습이 그 자리를 떠 있는 가우시안으로 채운다. 그 빈 곳만 LiDAR 점으로 메운다.

Input : <scan>  samples.jsonl, cams.json, init.npy (N×6, ARKit 프레임 xyz + rgb 0–1), lidar/*.npy (256×192 m, 0 = 없음),
                사진 *_wrist.jpg
        학습 뷰만 쓴다 (i % 5 == 2 held-out 제외). 뷰 간격 --stride (기본 3).
Output: <out>.npy  N'×6 = init.npy 전부 + 추가 LiDAR 점
처리  : 뷰마다 SfM 점을 투영해 (SfM 카메라 z / LiDAR 깊이)의 중앙값 r을 구하고 LiDAR 깊이에 r을 곱한다
        (렌더 깊이가 LiDAR보다 약 5 % 가깝다는 측정에 맞춤). 역투영 → 5 mm 복셀 대표점 →
        SfM 점이 있는 1 cm 복셀과 그 26 이웃에 들어가는 점은 버린다. 색은 같은 픽셀의 사진 색.
        --clean: 먼저 SfM 점마다 학습 뷰들에서 LiDAR보다 앞(빈 공간)에 있는 횟수와 LiDAR 면 위에 있는 횟수를 세어,
        앞 횟수 ≥ 2 이고 면 위 횟수보다 많으면 뺀다 (텍스처 없는 도마 위에 뜬 잘못된 매칭 점). 빠진 자리는 LiDAR 점이 채운다.
        2026-12-10 측정: hold167 도마 영역 SfM 점의 26 %가 LiDAR보다 2 cm 이상 앞 (조리대 16 %).
"""
import argparse, json
from pathlib import Path
import cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("scan"); ap.add_argument("out")
ap.add_argument("--stride", type=int, default=3)
ap.add_argument("--vox", type=float, default=0.005)
ap.add_argument("--clean", action="store_true")
ap.add_argument("--free", type=float, default=0.01, help="SfM 점 점유 복셀 크기 (m)")
a = ap.parse_args()
scan = Path(a.scan)
S = [json.loads(l) for l in open(scan / "samples.jsonl")]
C = json.load(open(scan / "cams.json"))
I = np.load(scan / "init.npy").astype(np.float64)
P_sfm = I[:, :3]

pts, cols, ratios = [], [], []
n_front = np.zeros(len(I), np.int32); n_on = np.zeros(len(I), np.int32)
for n, s in enumerate(S):
    if n % 5 == 2 or n % a.stride: continue
    lp = scan / "lidar" / (Path(s["files"]["wrist"]).stem + ".npy")
    if not lp.exists(): continue
    L = np.load(lp).astype(np.float32)
    c = C[s.get("cam", "wrist")]
    K0, D, X = np.array(c["K"]), np.array(c["dist"]), np.array(c["T_link_cam"])
    im = cv2.undistort(cv2.imread(str(scan / s["files"]["wrist"])), K0, D)
    K = np.array(s["K"], dtype=np.float64) if "K" in s else K0
    H, W = im.shape[:2]; h, w = L.shape
    Kl = K.copy(); Kl[0] *= w / W; Kl[1] *= h / H
    c2w = np.array(s["T_base_link"]) @ X; w2c = np.linalg.inv(c2w)
    # 이 뷰의 SfM/LiDAR 깊이 비
    pc = P_sfm @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]; ok = z > 0.05
    u = Kl[0, 0] * pc[ok, 0] / z[ok] + Kl[0, 2]; v = Kl[1, 1] * pc[ok, 1] / z[ok] + Kl[1, 2]
    iu, iv = np.round(u).astype(int), np.round(v).astype(int)
    inb = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
    ld = L[iv[inb], iu[inb]]; zz = z[ok][inb]; g = ld > 0
    if g.sum() < 200: continue
    r = float(np.median(zz[g] / ld[g])); ratios.append(r)
    if a.clean:                                      # SfM 점이 이 뷰의 LiDAR 면보다 앞인지 / 면 위인지
        idx = np.nonzero(ok)[0][inb][g]; dl = ld[g] * r; tol = np.maximum(0.01, 0.03 * dl)
        n_front[idx[zz[g] < dl - tol]] += 1; n_on[idx[np.abs(zz[g] - dl) < tol]] += 1
    # 역투영
    vv, uu = np.nonzero(L > 0); d = L[vv, uu] * r
    x = (uu - Kl[0, 2]) / Kl[0, 0] * d; y = (vv - Kl[1, 2]) / Kl[1, 1] * d
    pw = np.stack([x, y, d], 1) @ c2w[:3, :3].T + c2w[:3, 3]
    px = np.clip(((uu + 0.5) * W / w).astype(int), 0, W - 1); py = np.clip(((vv + 0.5) * H / h).astype(int), 0, H - 1)
    pts.append(pw); cols.append(im[py, px, ::-1].astype(np.float64) / 255)

P = np.concatenate(pts); Cc = np.concatenate(cols)
if a.clean:
    drop = (n_front >= 2) & (n_front > n_on)
    print(f"clean: drop {drop.sum()} / {len(I)} SfM points in LiDAR free space")
    I = I[~drop]; P_sfm = I[:, :3]
print(f"views {len(ratios)}, depth ratio median {np.median(ratios):.4f} (p10 {np.percentile(ratios, 10):.4f}, p90 {np.percentile(ratios, 90):.4f}), raw LiDAR pts {len(P)}")
# 5 mm 복셀 대표점
key = np.floor(P / a.vox).astype(np.int64)
_, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
inv = inv.ravel(); cnt = np.bincount(inv)
Pm = np.zeros((len(first), 3)); np.add.at(Pm, inv, P); Pm /= cnt[:, None]
Cm = np.zeros((len(first), 3)); np.add.at(Cm, inv, Cc); Cm /= cnt[:, None]
keep = cnt >= 2                                     # 한 뷰 한 픽셀만 본 점은 노이즈로 본다
Pm, Cm = Pm[keep], Cm[keep]
# SfM 점 점유 (1 cm 복셀 + 26 이웃)
occ = set(map(tuple, np.floor(P_sfm / a.free).astype(np.int64)))
kq = np.floor(Pm / a.free).astype(np.int64)
off = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
near = np.zeros(len(kq), bool)
for o in off:
    near |= np.fromiter((tuple(t) in occ for t in kq + o), bool, len(kq))
add = np.concatenate([Pm[~near], Cm[~near]], 1)
print(f"LiDAR voxels {len(Pm)}, near SfM {near.sum()}, added {len(add)} (SfM {len(I)})")
np.save(a.out, np.concatenate([I, add]).astype(np.float32))
np.save(str(a.out).replace(".npy", "_added.npy"), add.astype(np.float32))
