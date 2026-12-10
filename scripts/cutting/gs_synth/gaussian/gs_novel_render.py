"""[ours] Render trained Gaussians with gsplat (the training renderer) from the same set of viewpoints for several
models: a few held-out captures (in the capture distribution) and viewpoints moved off it (raised, lowered to a
grazing angle, pulled back, orbited sideways, close up), so artefacts that held-out PSNR does not see (floaters,
holes, smears) can be compared by eye.

Input : <scan> (samples.jsonl camera→world in the scan (ARKit, OpenCV axes) frame with per-row K, init.npy SfM points)
        --ply label=path ... (gs_train.py save_ply layout, scan frame), --hold ids (capture ids, default 3 spread out)
        --sh 0|1 (render degree; default the model's), --aa label,... (render those with the 2D mip filter)
Output: <out>/<view>__<label>.jpg (960×720) and <out>/views.json (view name → c2w, K)
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization
from plyfile import PlyData

dev = "cuda"
ap = argparse.ArgumentParser()
ap.add_argument("scan"); ap.add_argument("out")
ap.add_argument("--ply", nargs="+", required=True)
ap.add_argument("--hold", default="")
ap.add_argument("--sh", type=int, default=-1)
ap.add_argument("--aa", default="")
a = ap.parse_args()
scan, out = Path(a.scan), Path(a.out); out.mkdir(parents=True, exist_ok=True)

S = [json.loads(l) for l in open(scan / "samples.jsonl")]
K = np.array(S[0]["K"], np.float64); W, H = 960, 720
C2W = np.array([s["T_base_link"] for s in S])
P = np.load(scan / "init.npy")[:, :3]
ctr = np.median(P, 0)                                   # the scene the cameras look at
cam = C2W[:, :3, 3]
up = np.array([0, 1.0, 0])                              # ARKit world: +y up


def look_at(eye, tgt):
    z = tgt - eye; z /= np.linalg.norm(z)
    x = np.cross(-up, z); x /= np.linalg.norm(x)          # OpenCV: x right, y down, z forward (x = y × z)
    y = np.cross(z, x)
    T = np.eye(4); T[:3, :3] = np.stack([x, y, z], 1); T[:3, 3] = eye
    return T


views = {}
hold = [i for i in range(len(S)) if i % 5 == 2]
ids = [int(x) for x in a.hold.split(",") if x]
pick = [i for i in hold if S[i]["i"] in ids] if ids else [hold[len(hold) // 6], hold[len(hold) // 2], hold[5 * len(hold) // 6]]
for i in pick:
    views[f"hold{S[i]['i']:03d}"] = (C2W[i], np.array(S[i]["K"]))
d = cam - ctr; r = np.median(np.linalg.norm(d, axis=1)); hgt = np.median(d[:, 1])
mean_dir = d.mean(0); mean_dir[1] = 0; mean_dir /= np.linalg.norm(mean_dir)


def orbit(ang, rad, h):
    c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    dv = np.array([c * mean_dir[0] + s * mean_dir[2], 0, -s * mean_dir[0] + c * mean_dir[2]])
    return look_at(ctr + dv * rad + up * h, ctr)


views["front"] = (orbit(0, r, hgt), K)                 # the typical capture viewpoint (reference)
views["raised"] = (orbit(0, r, hgt + 0.35), K)
views["grazing"] = (orbit(0, r * 1.2, 0.06), K)
views["back"] = (orbit(0, r + 0.5, hgt + 0.15), K)
views["left60"] = (orbit(60, r, hgt), K)
views["right60"] = (orbit(-60, r, hgt), K)
views["close"] = (orbit(15, 0.25, 0.12), K)
json.dump({k: {"c2w": v[0].tolist(), "K": v[1].tolist()} for k, v in views.items()}, open(out / "views.json", "w"), indent=1)
print(f"centre {np.round(ctr, 3)}, capture radius {r:.2f} m, height {hgt:.2f} m; {len(views)} views")

aa = set(x for x in a.aa.split(",") if x)
for spec in a.ply:
    lab, path = spec.split("=", 1)
    v = PlyData.read(path)["vertex"]
    col = lambda *k: torch.tensor(np.stack([np.asarray(v[c]) for c in k], 1).astype(np.float32), device=dev)
    rest = sorted([q.name for q in v.properties if q.name.startswith("f_rest_")], key=lambda z: int(z[7:]))
    n = len(v.data)
    means, scales = col("x", "y", "z"), torch.exp(col("scale_0", "scale_1", "scale_2"))
    quats = torch.nn.functional.normalize(col("rot_0", "rot_1", "rot_2", "rot_3"), dim=1)
    opac = torch.sigmoid(col("opacity")[:, 0])
    shN = col(*rest).reshape(n, 3, len(rest) // 3).transpose(1, 2) if rest else torch.zeros(n, 0, 3, device=dev)
    colors = torch.cat([col("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :], shN], 1)
    deg = int(round(colors.shape[1] ** 0.5)) - 1 if a.sh < 0 else min(a.sh, int(round(colors.shape[1] ** 0.5)) - 1)
    with torch.no_grad():
        for name, (c2w, Kv) in views.items():
            Vm = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=dev)[None]
            Kt = torch.tensor(Kv, dtype=torch.float32, device=dev)[None]
            img, _, _ = rasterization(means, quats, scales, opac, colors, Vm, Kt, W, H, sh_degree=deg, packed=False,
                                      rasterize_mode="antialiased" if lab in aa else "classic")
            im = (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1]
            cv2.imwrite(str(out / f"{name}__{lab}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{lab}: {n} Gaussians, SH {deg}")
