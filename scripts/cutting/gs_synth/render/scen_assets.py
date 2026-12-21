"""[ours] 시나리오 렌더(synth/scen_render_blender.py)용 부엌 재료를 콘솔 가우시안에서 구움. super(gsplat)에서 돌림.

입력 : <ply> <side json(M_base_file)> <out dir> [--views views.json]
출력 : <out>/bg_<view>.png   카메라마다 가우시안 RGB(sRGB, 1280×720, 핀홀 vfov) — 영상의 배경
       <out>/env.hdr         도마 위 10 cm 에서 본 360° (정육면체 6면 768² → 등장방형 2048×1024, sRGB → 선형) — Cycles 월드 빛
       <out>/surf.npz        높이 지도(3 mm, gs_surface_proxy --mode height 와 같은 방식) + 같은 칸의 RGB(수직 아래 렌더 평균)
                             H(m) · keep(채운 칸) · rgb(0..1 sRGB) · lo(m) · c(m)
       <out>/views.json      쓴 카메라(베이스 좌표 eye · target · vfov · w · h)
좌표: 로봇 베이스(z 위, m). Blender 월드 = 이 좌표.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization
from plyfile import PlyData

VIEWS = {   # 콘솔 FSD 에서 고른 시점(12-11): 도마 비스듬히 · 위에서
    "oblique": {"eye": [0.30, -0.05, 0.30], "target": [0.08, 0.20, 0.02], "vfov": 45.0, "w": 1280, "h": 720},
    "top": {"eye": [0.10, 0.19, 0.62], "target": [0.10, 0.20, 0.0], "vfov": 40.0, "w": 1280, "h": 720},
}


def look_at(eye, tgt, up=(0, 0, 1.0)):
    eye, tgt = np.asarray(eye, float), np.asarray(tgt, float)
    f = tgt - eye; f /= np.linalg.norm(f)
    u = np.asarray(up, float)
    if abs(f @ u) > 0.99: u = np.array([0, 1.0, 0])
    r = np.cross(f, u); r /= np.linalg.norm(r); d = np.cross(f, r)
    V = np.eye(4); V[:3, :3] = np.stack([r, d, f]); V[:3, 3] = -V[:3, :3] @ eye
    return V                                                                # 베이스 → 카메라(OpenCV: x 오른쪽, y 아래, z 앞)


class Splat:
    def __init__(self, ply, side, dev="cuda"):
        self.M = np.array(json.load(open(side))["M_base_file"], float); self.dev = dev
        v = PlyData.read(ply)["vertex"]
        g = lambda *k: torch.tensor(np.stack([np.asarray(v[q]) for q in k], 1).astype(np.float32), device=dev)  # noqa: E731
        rest = sorted([p.name for p in v.properties if p.name.startswith("f_rest_")], key=lambda s: int(s[7:])); Kr = len(rest) // 3
        self.means, self.scales, self.quats = g("x", "y", "z"), torch.exp(g("scale_0", "scale_1", "scale_2")), g("rot_0", "rot_1", "rot_2", "rot_3")
        self.opac = torch.sigmoid(g("opacity")[:, 0])
        dc = g("f_dc_0", "f_dc_1", "f_dc_2")[:, None]
        self.sh = torch.cat([dc, g(*rest).reshape(-1, 3, Kr).transpose(1, 2)], 1) if Kr else dc
        self.deg = int(round(math.sqrt(Kr + 1))) - 1

    def render(self, V_base_cam, K, w, h):
        V = torch.tensor(V_base_cam @ self.M, device=self.dev, dtype=torch.float32)[None]
        Kt = torch.tensor(K, device=self.dev, dtype=torch.float32)[None]
        with torch.no_grad():
            im, al, _ = rasterization(self.means, self.quats, self.scales, self.opac, self.sh, V, Kt, w, h, sh_degree=self.deg, render_mode="RGB+ED")
        a = al[0, :, :, 0]; rgb = (im[0, :, :, :3] + (1 - a[..., None])).clamp(0, 1)          # 빈 곳 = 흰색
        return rgb.cpu().numpy(), im[0, :, :, 3].cpu().numpy(), a.cpu().numpy()


def env_map(S, centre, face=768, W=2048):
    # 정육면체 6면(90°) → 등장방형. 방향 d(베이스) 마다 가장 큰 축의 면에서 샘플
    faces = {}
    f = face / 2.0; K = np.array([[f, 0, face / 2], [0, f, face / 2], [0, 0, 1]])
    axes = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0], "-y": [0, -1, 0], "+z": [0, 0, 1], "-z": [0, 0, -1]}
    for k, a in axes.items():
        up = (0, 1.0, 0) if "z" in k else (0, 0, 1.0)
        V = look_at(centre, np.asarray(centre) + np.asarray(a, float), up)
        faces[k] = (S.render(V, K, face, face)[0], V)
    H = W // 2
    th = (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi                       # 방위(베이스 x 에서 반시계)
    ph = np.pi / 2 - (np.arange(H) + 0.5) / H * np.pi                       # 고도(+위)
    T, P = np.meshgrid(th, ph)
    d = np.stack([np.cos(P) * np.cos(T), np.cos(P) * np.sin(T), np.sin(P)], -1)
    out = np.zeros((H, W, 3), np.float32); best = np.full((H, W), -1.0)
    for k, (img, V) in faces.items():
        c = d @ V[:3, :3].T                                                 # 카메라 좌표 방향
        ok = c[..., 2] > 1e-6
        u = f * c[..., 0] / np.where(ok, c[..., 2], 1) + face / 2; v = f * c[..., 1] / np.where(ok, c[..., 2], 1) + face / 2
        ok &= (u >= 0) & (u < face) & (v >= 0) & (v < face) & (c[..., 2] > best)
        out[ok] = img[v[ok].astype(int), u[ok].astype(int)]; best[ok] = c[..., 2][ok]
    return out


def surf_grid(S, cell=0.003, step=0.08, zc=0.6, alpha=0.5):
    from scipy import ndimage
    W = H = 192; f = 500.0; K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    lo = np.array([-0.45, -0.35]); hi = np.array([0.65, 0.65]); n = np.ceil((hi - lo) / cell).astype(int)
    Sz = np.zeros(n); Sc = np.zeros((*n, 3)); N = np.zeros(n)
    uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    for cx in np.arange(lo[0] + step / 2, hi[0], step):
        for cy in np.arange(lo[1] + step / 2, hi[1], step):
            V = np.eye(4); V[:3, :3] = np.diag([1.0, -1.0, -1.0]); V[:3, 3] = -V[:3, :3] @ np.array([cx, cy, zc])
            rgb, d, al = S.render(V, K, W, H)
            ok = (al > alpha) & (d > 0.05) & (d < 1.2)
            x = cx + (uu - W / 2) / f * d; y = cy - (vv - H / 2) / f * d; z = zc - d
            ok &= (np.abs(x - cx) <= step / 2 + cell) & (np.abs(y - cy) <= step / 2 + cell)
            i = ((x[ok] - lo[0]) / cell).astype(int); j = ((y[ok] - lo[1]) / cell).astype(int); k = (i >= 0) & (i < n[0]) & (j >= 0) & (j < n[1])
            np.add.at(Sz, (i[k], j[k]), z[ok][k]); np.add.at(N, (i[k], j[k]), 1); np.add.at(Sc, (i[k], j[k]), rgb[ok][k])
    seen = N > 0
    dist, (ii, jj) = ndimage.distance_transform_edt(~seen, return_indices=True)
    Hm = np.where(seen, Sz / np.maximum(N, 1), 0)[ii, jj]; C = (Sc / np.maximum(N, 1)[..., None])[ii, jj]
    Hm = ndimage.median_filter(Hm, size=3)
    return dict(H=Hm.astype(np.float32), keep=dist * cell <= 0.02, rgb=C.astype(np.float32), lo=lo, c=cell, seen=seen.mean())


def render_poses(S, poses, out):
    # scen_render_blender.py --mode poses 가 쓴 {f, w, h, V[프레임][4×4 베이스 → OpenCV 카메라]} → bg_0001.jpg … (스캔 밖 = 어두운 회색, 콘솔 LENS_BG)
    d = json.load(open(poses)); f, w, h = d["f"], d["w"], d["h"]; K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    dark = np.array([0x1b, 0x1d, 0x20]) / 255.0
    for i, V in enumerate(d["V"]):
        rgb, _, al = S.render(np.array(V, float), K, w, h)
        rgb = (rgb - (1 - al[..., None])) + (1 - al[..., None]) * dark        # 흰 빈 곳 → 어두운 회색
        cv2.imwrite(str(out / f"bg_{i + 1:04d}.jpg"), cv2.cvtColor((rgb.clip(0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"배경 {len(d['V'])} 장 {w}×{h}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("side"); ap.add_argument("out")
    ap.add_argument("--poses", default=None, help="이 카메라들의 배경만 렌더")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S = Splat(a.ply, a.side)
    if a.poses:
        return render_poses(S, a.poses, out)
    for name, v in VIEWS.items():
        fy = v["h"] / 2 / math.tan(math.radians(v["vfov"]) / 2)
        K = np.array([[fy, 0, v["w"] / 2], [0, fy, v["h"] / 2], [0, 0, 1]])
        rgb = S.render(look_at(v["eye"], v["target"]), K, v["w"], v["h"])[0]
        cv2.imwrite(str(out / f"bg_{name}.png"), cv2.cvtColor((rgb * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
    json.dump(VIEWS, open(out / "views.json", "w"), indent=1)
    e = env_map(S, [0.098, 0.20, 0.10])
    lin = np.where(e <= 0.04045, e / 12.92, ((e + 0.055) / 1.055) ** 2.4).astype(np.float32)
    cv2.imwrite(str(out / "env.hdr"), cv2.cvtColor(lin, cv2.COLOR_RGB2BGR))
    g = surf_grid(S); np.savez_compressed(out / "surf.npz", **{k: v for k, v in g.items() if k != "seen"})
    print(f"배경 {list(VIEWS)} · env 2048×1024 · 높이 지도 {g['H'].shape} 본 칸 {g['seen'] * 100:.1f} %")


if __name__ == "__main__":
    main()
