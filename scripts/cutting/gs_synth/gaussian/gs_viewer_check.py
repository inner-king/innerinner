"""[ours] Same-viewpoint check of the console Gaussian viewer: render, with gsplat (the training renderer), the camera the
console (three.js, @mkkellogg/gaussian-splats-3d) was showing, from (a) the trained ply with view-dependent colour,
(b) the same ply with DC colour only, (c) the .splat file the console loads. Runs on super (gsplat, CUDA).

Input : <views.json>  {name: {fov (vertical deg), w, h (canvas px), M (16, three.js column-major camera→splat-frame,
                       camera looks along −z, y up)}}  — from window.__viewer in the console
        --ply label=path ...    3DGS ply (gs_train.py save_ply layout) in the ARKit frame of the scan
        --splat label=path ...  console .splat (32 B/Gaussian) in the robot base frame
        --tlevel T_level.json (T_ark_base), --zshift 0.143 (export_base3.sh: base frame z += 0.143 after T_level⁻¹)
        --scale s (render size = canvas × s)
Output: <out>/<view>_<label>.jpg, one per view and source
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization
from plyfile import PlyData

dev = "cuda"


def load_ply(path, sh=True):
    v = PlyData.read(path)["vertex"]; g = lambda ks: np.stack([np.asarray(v[k]) for k in ks], 1).astype(np.float32)
    names = v.data.dtype.names; nrest = len([n for n in names if n.startswith("f_rest_")])
    m = g(["x", "y", "z"]); s = np.exp(g([f"scale_{i}" for i in range(3)])); q = g([f"rot_{i}" for i in range(4)])
    o = 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float32))) if "spark_a" not in names else np.asarray(v["spark_a"], np.float32)  # gs_train --sharp (patched gsplat)
    dc = g([f"f_dc_{i}" for i in range(3)])[:, None, :]
    if sh and nrest:
        rest = g([f"f_rest_{i}" for i in range(nrest)]).reshape(len(m), 3, nrest // 3).transpose(0, 2, 1)
        c = np.concatenate([dc, rest], 1); deg = int(round(np.sqrt(c.shape[1]))) - 1
    else:
        c, deg = dc, 0
    return m, q, s, o, c, deg


def load_splat(path):
    b = np.fromfile(path, np.uint8).reshape(-1, 32)
    f = b[:, :24].copy().view(np.float32).reshape(-1, 6); m, s = f[:, :3], f[:, 3:]
    rgba = b[:, 24:28].astype(np.float32) / 255; q = (b[:, 28:32].astype(np.float32) - 128) / 128
    return m, q, s, rgba[:, 3], rgba[:, :3], None


def render(G, c2w, K, W, H):
    m, q, s, o, c, deg = [torch.tensor(x, device=dev) if isinstance(x, np.ndarray) else x for x in G]
    vm = torch.tensor(np.linalg.inv(c2w), device=dev, dtype=torch.float32)[None]
    Kt = torch.tensor(K, device=dev, dtype=torch.float32)[None]
    kw = dict(sh_degree=deg) if deg is not None else {}
    img, _, _ = rasterization(m, q / q.norm(dim=1, keepdim=True), s, o, c, vm, Kt, W, H, packed=False,
                              backgrounds=torch.ones(1, 3, device=dev), **kw)
    return (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("views"); ap.add_argument("out")
    ap.add_argument("--ply", nargs="*", default=[]); ap.add_argument("--splat", nargs="*", default=[])
    ap.add_argument("--tlevel", required=True); ap.add_argument("--zshift", type=float, default=0.143)
    ap.add_argument("--scale", type=float, default=0.5)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    T_ab = np.array(json.load(open(a.tlevel))["T_ark_base"]); Z = np.eye(4); Z[2, 3] = -a.zshift
    flip = np.diag([1.0, -1, -1, 1])                                        # three.js camera axes → OpenCV
    srcs = [(l, p, "ply", True) for l, p in (x.split("=", 1) for x in a.ply)]
    srcs += [(l + "_dc", p, "ply", False) for l, p in (x.split("=", 1) for x in a.ply)]
    srcs += [(l, p, "splat", None) for l, p in (x.split("=", 1) for x in a.splat)]
    V = json.load(open(a.views))
    for lab, path, kind, sh in srcs:
        G = load_ply(path, sh) if kind == "ply" else load_splat(path)
        print(lab, len(G[0]), "Gaussians", flush=True)
        for name, v in V.items():
            Cb = np.array(v["M"], dtype=np.float64).reshape(4, 4).T @ flip      # camera→base, OpenCV axes
            c2w = Cb if kind == "splat" else T_ab @ Z @ Cb                      # ply lives in the ARKit frame
            W, H = int(v["w"] * a.scale), int(v["h"] * a.scale)
            f = (H / 2) / np.tan(np.radians(v["fov"]) / 2); K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
            cv2.imwrite(str(out / f"{name}_{lab}.jpg"), render(G, c2w, K, W, H), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
