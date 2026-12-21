"""[ours] Evaluate trained Gaussians on the held-out captures of a scan (the same split as gs_train.py: i % 5 == 2):
colour PSNR with the model's SH and with colour only (SH dropped, as the .splat viewer draws), and geometry against the
iPhone LiDAR: how much of the rendered surface sits in front of the measured one (floaters) or behind it.

Input : <ply> (gs_train.py save_ply layout, scan frame), <scan> (samples.jsonl with per-row K, cams.json, images,
        lidar/<stem>.npy = metric depth 256×192, 0 = none, from iphone_lidar_maps.py)
        --renders <dir>: also write held-out capture | render (SH) jpgs for the ids in --ids
Output: <ply dir>/eval.json (or --out): psnr_hold_mean, psnr_hold_dc_mean, depth_med_cm (median |rendered − LiDAR|),
        front_5cm / behind_5cm (share of LiDAR pixels with the render ≥ 5 cm in front / behind), depth_ratio_med (median
        rendered/LiDAR depth; ~0.95 here, a global offset), front_rel10 (share ≥ 10 % nearer than that view's median
        ratio = floaters, the offset taken out), per-view lists
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization
from plyfile import PlyData

ap = argparse.ArgumentParser()
ap.add_argument("ply"); ap.add_argument("scan")
ap.add_argument("--out", default=None)
ap.add_argument("--aa", action="store_true", help="render with the 2D mip filter (models trained with gs_train.py --aa)")
ap.add_argument("--renders", default=None)
ap.add_argument("--ids", default="", help="comma-separated capture ids for --renders (default: every 20th held-out)")
a = ap.parse_args()
dev = "cuda"; scan = Path(a.scan)

v = PlyData.read(a.ply)["vertex"]
col = lambda *k: torch.tensor(np.stack([np.asarray(v[c]) for c in k], 1).astype(np.float32), device=dev)
rest = sorted([q.name for q in v.properties if q.name.startswith("f_rest_")], key=lambda z: int(z[7:]))
N = len(v.data)
means, scales = col("x", "y", "z"), torch.exp(col("scale_0", "scale_1", "scale_2"))
quats = torch.nn.functional.normalize(col("rot_0", "rot_1", "rot_2", "rot_3"), dim=1)
opac = torch.sigmoid(col("opacity")[:, 0]) if "spark_a" not in v.data.dtype.names else torch.tensor(np.asarray(v["spark_a"], np.float32), device=dev)  # gs_train --sharp: Spark kernel opacity (patched gsplat)
sh0 = col("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :]
shN = col(*rest).reshape(N, 3, len(rest) // 3).transpose(1, 2) if rest else torch.zeros(N, 0, 3, device=dev)
deg = int(round((shN.shape[1] + 1) ** 0.5)) - 1
colors = torch.cat([sh0, shN], 1)

S = [json.loads(l) for l in open(scan / "samples.jsonl")]
C = json.load(open(scan / "cams.json"))["wrist"]
K0, D = np.array(C["K"]), np.array(C["dist"])
hold = [i for i in range(len(S)) if i % 5 == 2]
want = set(int(x) for x in a.ids.split(",") if x) or {S[i]["i"] for i in hold[::20]}
if a.renders:
    Path(a.renders).mkdir(parents=True, exist_ok=True)
P, P0, DM, FR, BH, RS, FL = [], [], [], [], [], [], []
with torch.no_grad():
    for i in hold:
        s = S[i]
        im = cv2.undistort(cv2.imread(str(scan / s["files"]["wrist"])), K0, D)
        H, W = im.shape[:2]
        K = torch.tensor(np.array(s.get("K", K0)), dtype=torch.float32, device=dev)[None]
        V = torch.tensor(np.linalg.inv(np.array(s["T_base_link"])), dtype=torch.float32, device=dev)[None]
        gt = torch.tensor(im[:, :, ::-1].copy(), device=dev).float() / 255
        vm = cv2.erode((cv2.undistort(np.full((H, W), 255, np.uint8), K0, D) > 128).astype(np.uint8), np.ones((5, 5), np.uint8))
        Mv = torch.tensor(vm, device=dev).float()[:, :, None]        # undistorted valid area, as gs_train.py cam_mask
        out = {}
        for d in (deg, 0):
            r, al, _ = rasterization(means, quats, scales, opac, colors, V, K, W, H, sh_degree=d, packed=False,
                                     render_mode="RGB+ED", rasterize_mode="antialiased" if a.aa else "classic")
            out[d] = r[0]
        img = out[deg][..., :3].clamp(0, 1)
        P.append(float(-10 * torch.log10((((img - gt) ** 2) * Mv).sum() / (Mv.sum() * 3))))
        P0.append(float(-10 * torch.log10((((out[0][..., :3].clamp(0, 1) - gt) ** 2) * Mv).sum() / (Mv.sum() * 3))))
        lp = scan / "lidar" / (Path(s["files"]["wrist"]).stem + ".npy")
        if lp.exists():
            L = torch.tensor(np.load(lp).astype(np.float32), device=dev)
            rd = torch.nn.functional.interpolate(out[deg][None, :, :, 3:4].permute(0, 3, 1, 2), size=L.shape, mode="bilinear",
                                                 align_corners=False)[0, 0]
            m = L > 0
            e = rd[m] - L[m]
            DM.append(float(e.abs().median()) * 100); FR.append(float((e < -0.05).float().mean())); BH.append(float((e > 0.05).float().mean()))
            rt = rd[m] / L[m]; k_ = rt.median()                 # the render sits ~3–8 % nearer than the LiDAR everywhere (2026-12-10):
            RS.append(float(k_)); FL.append(float((rt < 0.9 * k_).float().mean()))   # floaters = ≥ 10 % nearer than that view's own ratio
        if a.renders and s["i"] in want:
            r8 = (img.cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1]
            cv2.imwrite(str(Path(a.renders) / f"hold_{s['i']:03d}.jpg"), np.hstack([im, r8]), [cv2.IMWRITE_JPEG_QUALITY, 90])
res = {"ply": a.ply, "gaussians": N, "sh_degree": deg, "views": len(hold),
       "psnr_hold_mean": round(float(np.mean(P)), 2), "psnr_hold_dc_mean": round(float(np.mean(P0)), 2),
       "depth_med_cm": round(float(np.mean(DM)), 2) if DM else None,
       "front_5cm": round(float(np.mean(FR)), 4) if FR else None, "behind_5cm": round(float(np.mean(BH)), 4) if BH else None,
       "depth_ratio_med": round(float(np.median(RS)), 4) if RS else None, "front_rel10": round(float(np.mean(FL)), 4) if FL else None,
       "psnr_hold": [round(x, 2) for x in P], "front_5cm_per_view": [round(x, 4) for x in FR]}
json.dump(res, open(a.out or Path(a.ply).parent / "eval.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ("gaussians", "psnr_hold_mean", "psnr_hold_dc_mean", "depth_med_cm", "depth_ratio_med", "front_rel10", "front_5cm")}))
