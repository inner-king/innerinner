"""[ours] Top camera pose in a Gaussian scene: photo ↔ render matching (SIFT) + PnP on the rendered depth, iterated.

The top camera's lens (K, dist) comes from camcal (top_register2.py, same USB camera); its pose there belongs to the setup it
was registered in. Here the pose is solved against the kitchen reconstruction: render the Gaussians (gsplat, RGB + expected
depth) from the current pose with K, match the undistorted photo to the render, lift the render keypoints with the depth,
solvePnPRansac(photo keypoints ↔ 3D), repeat from the new pose.

Input : <ply> (ARKit frame, gs_train layout), --photos top jpgs (1280×720, the arm masked by RANSAC), --camcal camcal.json
        (top.K, top.dist), --tlevel T_level.json (T_ark_base), --zshift 0.143, --init x,y,z (base frame, m; looking straight
        down, image x = base +x, image y = base −y)
Output: <out.json> {w, h, K, dist, T_base_cam (c2w, OpenCV axes, robot base frame), inliers, rms_px, per-iteration log}
        <out>.jpg  photo | final render (undistorted)
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization
from plyfile import PlyData

ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("out")
ap.add_argument("--photos", nargs="+", required=True); ap.add_argument("--camcal", required=True)
ap.add_argument("--tlevel", required=True); ap.add_argument("--zshift", type=float, default=0.143)
ap.add_argument("--init", default="0.13,0.29,0.71"); ap.add_argument("--scale", type=float, default=0.25); ap.add_argument("--start", default=""); ap.add_argument("--iters", type=int, default=6)
a = ap.parse_args(); dev = "cuda"
cc = json.load(open(a.camcal))["top"]; K = np.array(cc["K"], float); dist = np.array(cc["dist"], float); W, H = cc["w"], cc["h"]
T_ab = np.array(json.load(open(a.tlevel))["T_ark_base"]); Z = np.eye(4); Z[2, 3] = -a.zshift   # base → ARKit: T_ab · Z

v = PlyData.read(a.ply)["vertex"].data
t = lambda *c: torch.tensor(np.stack([v[k] for k in c], 1).astype(np.float32), device=dev)
means = t("x", "y", "z"); quats = t("rot_0", "rot_1", "rot_2", "rot_3"); scales = torch.exp(t("scale_0", "scale_1", "scale_2"))
opac = torch.sigmoid(torch.tensor(v["opacity"].astype(np.float32), device=dev))
nrest = len([k for k in v.dtype.names if k.startswith("f_rest_")])
sh = torch.cat([t("f_dc_0", "f_dc_1", "f_dc_2")[:, None], t(*[f"f_rest_{i}" for i in range(nrest)]).reshape(-1, 3, nrest // 3).transpose(1, 2)], 1)
deg = int(round(np.sqrt(sh.shape[1]))) - 1
Kt = torch.tensor(K, dtype=torch.float32, device=dev)[None]


def render(T_base_cam, s=1):
    c2w = T_ab @ Z @ T_base_cam
    vm = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=dev)[None]
    Ks = Kt.clone(); Ks[:, :2] *= s
    with torch.no_grad():
        out, alpha, _ = rasterization(means, quats, scales, opac, sh, vm, Ks, int(W * s), int(H * s), sh_degree=deg, render_mode="RGB+ED")
    rgb = out[0, ..., :3] + (1 - alpha[0])                    # white background
    rgb = (rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1].copy()
    return rgb, out[0, ..., 3].cpu().numpy(), alpha[0, ..., 0].cpu().numpy()


raw = np.median(np.stack([cv2.imread(p) for p in a.photos]), 0).astype(np.uint8)   # camera fixed: median drops the moving arm
gray = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
def edges(im):
    g = cv2.GaussianBlur(gray(im).astype(np.float32), (0, 0), 1.5); m = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return (m - m.mean()) / (m.std() + 1e-6)
S4 = a.scale; w4, h4 = int(W * S4), int(H * S4); ep = edges(cv2.resize(raw, (w4, h4), interpolation=cv2.INTER_AREA))
uu, vv = np.meshgrid((np.arange(w4) + 0.5) / S4, (np.arange(h4) + 0.5) / S4); RAWPX = np.stack([uu, vv], -1).reshape(-1, 1, 2).astype(np.float64)
MARGIN = 1.8                                          # pinhole render this much wider than the image: the barrel-distorted border


def distorted_view(T_, f, k1, k2, s=S4, px=None):
    """render pinhole (wide), then resample at the raw camera's pixels through (f·K, k1, k2): what the real camera sees"""
    Kc = K.copy(); Kc[0, 0] *= f; Kc[1, 1] *= f
    pts = (RAWPX if px is None else px)
    und = cv2.undistortPoints(pts, Kc, np.array([k1, k2, 0, 0, 0.0]))[:, 0]     # normalized rays
    Wp, Hp = int(W * s * MARGIN), int(H * s * MARGIN); fp = K[0, 0] * s * 0.9
    Kp = np.array([[fp, 0, Wp / 2], [0, fp, Hp / 2], [0, 0, 1]])
    c2w = T_ab @ Z @ T_
    vm = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=dev)[None]
    with torch.no_grad():
        out, alpha, _ = rasterization(means, quats, scales, opac, sh, vm, torch.tensor(Kp, dtype=torch.float32, device=dev)[None], Wp, Hp, sh_degree=deg)
    img = ((out[0] + (1 - alpha[0])).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1]
    mx = (und[:, 0] * fp + Wp / 2).astype(np.float32); my = (und[:, 1] * fp + Hp / 2).astype(np.float32)
    hh, ww = (h4, w4) if px is None else (H, W)
    return cv2.remap(img, mx.reshape(hh, ww), my.reshape(hh, ww), cv2.INTER_LINEAR, borderValue=(255, 255, 255))


def pose(p):
    x_, y_, z_, yaw, pitch, roll = p[:6]
    Rd = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]).T          # looking straight down, image x = base +x
    R = cv2.Rodrigues(np.radians([0, 0, yaw]))[0] @ cv2.Rodrigues(np.radians([pitch, roll, 0]))[0] @ Rd
    T_ = np.eye(4); T_[:3, :3] = R; T_[:3, 3] = (x_, y_, z_); return T_


def score(p): return float((edges(distorted_view(pose(p), p[6], p[7], p[8])) * ep).mean())


x, y, z = map(float, a.init.split(","))
p = np.array([x, y, z, 0, 0, 0, 1.0, dist[0], dist[1]]) if not a.start else np.array(list(map(float, a.start.split(","))))
best = score(p); log = []
for k1 in (-0.40, -0.35, -0.30, -0.27, -0.24, -0.20):
    q = p.copy(); q[7] = k1; print("k1 scan", k1, round(score(q), 4))
for f_ in (0.9, 0.95, 1.0, 1.05, 1.1):
    q = p.copy(); q[6] = f_; q[2] = p[2] * f_; print("f scan (z scaled)", f_, round(score(q), 4))
steps0 = np.array([0.02, 0.02, 0.02, 2, 2, 2, 0.03, 0.05, 0.05])
for sc in (2.0, 1.0, 0.5, 0.25, 0.12):
    for _ in range(4):
        moved = False
        for i in range(len(p)):
            for d in (-1, 1):
                q = p.copy(); q[i] += d * steps0[i] * sc; v_ = score(q)
                if v_ > best: best, p, moved = v_, q, True
        if not moved: break
    log.append({"step": sc, "ncc": round(best, 4), "p": np.round(p, 4).tolist()}); print(log[-1])
from scipy.optimize import minimize
r = minimize(lambda q: -score(q * steps0), p / steps0, method="Powell", options={"xtol": 0.02, "ftol": 1e-5, "maxfev": 1500})
if -r.fun > best: best, p = -r.fun, r.x * steps0
log.append({"powell": True, "ncc": round(best, 4), "p": np.round(p, 4).tolist(), "nfev": int(r.nfev)}); print(log[-1])
T = pose(p); Kf = K.copy(); Kf[0, 0] *= p[6]; Kf[1, 1] *= p[6]; distf = np.array([p[7], p[8], 0, 0, 0.0])
full = distorted_view(T, p[6], p[7], p[8], s=1.0, px=np.stack(np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5), -1).reshape(-1, 1, 2).astype(np.float64))
ov = cv2.addWeighted(raw, 0.5, full, 0.5, 0)
cv2.imwrite(str(Path(a.out).with_suffix(".jpg")), np.vstack([np.hstack([raw, full]), np.hstack([ov, cv2.resize(cv2.imread(a.photos[0]), (W, H))])]))
json.dump({"w": W, "h": H, "K": Kf.tolist(), "dist": distf.tolist(), "T_base_cam": T.tolist(), "ncc": best, "ply": a.ply, "photos": a.photos,
           "method": "photo ↔ Gaussian render (distorted through the solved lens) gradient NCC, coordinate descent on pose + f + k1 k2",
           "log": log}, open(a.out, "w"), indent=1)
print("lens before: f", K[0, 0], "k1 k2", dist[:2], " after: f", Kf[0, 0], "k1 k2", distf[:2])
