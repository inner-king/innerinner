"""[ours] 콘솔 가우시안 장면 → 표면 메쉬(그림자 받이 · 가림 깊이용). super(gsplat, open3d)에서 돌림.

12-11 사용자: 래스터 물체 그림자가 가우시안에 안 붙음(조리대 높이 평면 하나라 싱크 위에서 떠 보임) → 가우시안의 경계(표면)가 필요.
원래 촬영 카메라 없이 이 .ply 하나로: 작업 공간을 내려다보는 가상 카메라(목표점 3×3 × 고도 45·65·85° × 방위 8 = 216 대,
거리 0.55 m, 640×480, f 500 px)에서 가우시안 깊이(gsplat RGB+ED, 불투명도 > 0.5, 1.2 m 안, 축 ≤ 4 mm)를 렌더 → TSDF(4 mm, 잘림 16 mm,
3 대 미만이 본 칸은 비움, 가우시안 가장 얇은 축 ≤ 0.5 mm) → 마칭 큐브 → 2000 삼각형 아래 조각 버림 → 줄임. 로봇 베이스 좌표(<ply 이름>.json M_base_file)로 저장.
  python gs_surface_proxy.py k1207_sfm.ply k1207_sfm.json out.ply [--mode height|tsdf] [--cell 0.003] [--tris 150000]
--mode height(기본, 12-11): 작업면(조리대 · 도마 · 싱크)은 위에서 보면 높이 지도 한 장 → 바로 위에서 내려다본 깊이만 씀.
  가상 카메라를 0.08 m 간격 격자, 높이 0.6 m, 수직 아래로(192×192, f 500); 각 카메라는 중심 ±0.044 m(광선 기울기 ≤ 4.2°)만
  씀 → 3 mm 칸마다 평균 높이(가우시안 원래 크기, 불투명도 > 0.5) → 빈 칸은 가까운 값(2 cm 넘게 빈 곳은 삼각형 안 만듦) →
  3×3 중앙값 → 격자 삼각형 → 줄임. 수직 아래 깊이는 정확(도마 가운데 0.0116 m, 가우시안 0.011 m); 비스듬한 시점은 기울어진
  큰 원판 끝이 먼저 걸려 +1.5~2.3 cm(그래서 tsdf 는 축 ≤ 4 mm 로 잘라야 했고, 그러면 구멍 · 들쭉날쭉 → 그림자가 조각남).
  벽 · 냄비 옆면은 계단으로만 나옴(위에서 오는 빛의 그림자 받이로는 충분).
--mode tsdf: 아래 설명(비스듬한 시점 216 대 + TSDF).
"""
import argparse
import json
import math

import numpy as np
import open3d as o3d
import torch
from gsplat import rasterization
from plyfile import PlyData
from skimage.measure import marching_cubes


def look_at(eye, tgt):
    f = tgt - eye; f /= np.linalg.norm(f)
    up = np.array([0, 0, 1.0]) if abs(f[2]) < 0.99 else np.array([0, 1.0, 0])
    r = np.cross(f, up); r /= np.linalg.norm(r); d = np.cross(f, r)          # 카메라 x = r, y = d(아래), z = f
    V = np.eye(4); V[:3, :3] = np.stack([r, d, f]); V[:3, 3] = -V[:3, :3] @ eye
    return V                                                               # 베이스 → 카메라


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("side"); ap.add_argument("out")
    ap.add_argument("--voxel", type=float, default=0.004); ap.add_argument("--tris", type=int, default=150000)
    ap.add_argument("--minw", type=int, default=3)
    ap.add_argument("--maxscale", type=float, default=0.004, help="깊이 렌더용 가우시안 축 최대(m)")
    ap.add_argument("--alpha", type=float, default=0.5, help="이 불투명도 넘는 화소만 깊이로 씀")
    ap.add_argument("--flat", type=float, default=0.0005, help="가우시안 가장 얇은 축 최대(m)")
    ap.add_argument("--mode", default="height", choices=["height", "tsdf"]); ap.add_argument("--cell", type=float, default=0.003)
    a = ap.parse_args(); dev = "cuda"
    M = np.array(json.load(open(a.side))["M_base_file"], float)            # ply → 베이스
    v = PlyData.read(a.ply)["vertex"]
    g = lambda *k: torch.tensor(np.stack([np.asarray(v[q]) for q in k], 1).astype(np.float32), device=dev)  # noqa: E731
    means, scales, quats = g("x", "y", "z"), torch.exp(g("scale_0", "scale_1", "scale_2")), g("rot_0", "rot_1", "rot_2", "rot_3")
    opac = torch.sigmoid(g("opacity")[:, 0]); cols = torch.zeros(len(means), 3, device=dev)
    if a.mode == "height":
        return height_mesh(a, M, means, quats, scales, opac, cols)
    # 가장 얇은 축을 --flat 으로 눌러 원판처럼(2DGS 식): 두꺼운 큰 가우시안은 위에서 보면 깊이가 앞으로 쏠림
    # (12-11 k1207_sfm: 그대로면 도마 +1~2.4 cm, 조리대 +0.7 cm; 도마 가우시안 높이 중앙값 0.011 m)
    i_min = scales.argmin(1); scales[torch.arange(len(scales)), i_min] = scales[torch.arange(len(scales)), i_min].clamp(max=a.flat)
    # 큰 원판은 기울어 있으면 비스듬한 시점에서 끝이 먼저 걸림(12-11 k1207_sfm 도마: 지름 1~5 cm 원판 기울기 중앙 16°,
    # 비스듬히 45°에서 표면 +2.3 cm) → 깊이 렌더용으로만 모든 축을 --maxscale 로 자름(중심 근처만 남김)
    scales = scales.clamp(max=a.maxscale)
    W, H, f = 640, 480, 500.0
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], device=dev, dtype=torch.float32)[None]
    lo = np.array([-0.45, -0.35, -0.25]); hi = np.array([0.65, 0.75, 0.45]); vx = a.voxel; tr = 4 * vx
    n = np.ceil((hi - lo) / vx).astype(int)
    loT = torch.tensor(lo, device=dev, dtype=torch.float32)
    gi = torch.stack(torch.meshgrid(*[torch.arange(int(k), device=dev) for k in n], indexing="ij"), -1).reshape(-1, 3)
    X = loT + (gi.float() + 0.5) * vx; del gi
    tsdf = torch.ones(len(X), device=dev); wt = torch.zeros(len(X), device=dev)
    cams = []
    for tx in (-0.2, 0.1, 0.4):
        for ty in (-0.1, 0.2, 0.5):
            for el in (45, 65, 85):
                for az in range(0, 360, 45):
                    e, z_ = math.radians(el), math.radians(az)
                    t = np.array([tx, ty, 0.0])
                    cams.append(look_at(t + 0.55 * np.array([math.cos(e) * math.cos(z_), math.cos(e) * math.sin(z_), math.sin(e)]), t))
    nd = 0
    for Vb in cams:
        Vp = torch.tensor(Vb @ M, device=dev, dtype=torch.float32)          # ply → 카메라
        Vt = torch.tensor(Vb, device=dev, dtype=torch.float32)
        with torch.no_grad():
            im, al, _ = rasterization(means, quats, scales, opac, cols, Vp[None], K, W, H, render_mode="RGB+ED")
            d = im[0, :, :, 3]; d = torch.where((al[0, :, :, 0] > a.alpha) & (d < 1.2), d, torch.zeros_like(d))
            nd += int((d > 0).sum())
            for c0 in range(0, len(X), 8_000_000):
                p = X[c0:c0 + 8_000_000] @ Vt[:3, :3].T + Vt[:3, 3]; z = p[:, 2]
                u = (f * p[:, 0] / z.clamp_min(1e-4) + W / 2).round().long(); w_ = (f * p[:, 1] / z.clamp_min(1e-4) + H / 2).round().long()
                ok = (z > 0.05) & (u >= 0) & (u < W) & (w_ >= 0) & (w_ < H)
                dd = torch.zeros_like(z); dd[ok] = d[w_[ok], u[ok]]
                sdf = dd - z; ok &= (dd > 0) & (sdf > -tr)
                fv = (sdf / tr).clamp(max=1.0)
                sl = slice(c0, c0 + len(p)); t_, w0 = tsdf[sl], wt[sl]
                t_[ok] = (t_[ok] * w0[ok] + fv[ok]) / (w0[ok] + 1); w0[ok] += 1
    print(f"가상 카메라 {len(cams)} · 유효 깊이 화소 {nd}", flush=True)
    vol = tsdf.reshape(*n).cpu().numpy(); W3 = wt.reshape(*n).cpu().numpy()
    vol[W3 < a.minw] = 1.0
    vs, fs, _, _ = marching_cubes(vol, 0.0)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(lo + (vs + 0.5) * vx), o3d.utility.Vector3iVector(fs[:, ::-1].copy()))
    n0 = len(m.triangles)
    cl, n_cl, _ = m.cluster_connected_triangles(); cl, n_cl = np.asarray(cl), np.asarray(n_cl)
    m.remove_triangles_by_mask(n_cl[cl] < 2000); m.remove_unreferenced_vertices()
    if len(m.triangles) > a.tris:
        m = m.simplify_quadric_decimation(a.tris)
    m.compute_vertex_normals()
    o3d.io.write_triangle_mesh(a.out, m, write_ascii=False, compressed=False, write_vertex_colors=False)
    P = np.asarray(m.vertices)
    print(f"메쉬 {n0} → {len(m.triangles)} 삼각형 · 범위 {P.min(0).round(3)} ~ {P.max(0).round(3)}")


def height_mesh(a, M, means, quats, scales, opac, cols):
    from scipy import ndimage
    dev = means.device; c = a.cell; step = 0.08; zc = 0.6; W = H = 192; f = 500.0
    lo = np.array([-0.45, -0.35]); hi = np.array([0.65, 0.65]); n = np.ceil((hi - lo) / c).astype(int)
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], device=dev, dtype=torch.float32)[None]
    S = np.zeros(n); N = np.zeros(n)
    uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    for cx in np.arange(lo[0] + step / 2, hi[0], step):
        for cy in np.arange(lo[1] + step / 2, hi[1], step):
            V = np.eye(4); V[:3, :3] = np.diag([1.0, -1.0, -1.0]); V[:3, 3] = -V[:3, :3] @ np.array([cx, cy, zc])  # x 그대로, y 뒤집, 아래 보기
            with torch.no_grad():
                im, al, _ = rasterization(means, quats, scales, opac, cols, torch.tensor(V @ M, device=dev, dtype=torch.float32)[None], K, W, H, render_mode="RGB+ED")
            d = im[0, :, :, 3].cpu().numpy(); ok = (al[0, :, :, 0].cpu().numpy() > a.alpha) & (d > 0.05) & (d < 1.2)
            x = cx + (uu - W / 2) / f * d; y = cy - (vv - H / 2) / f * d; z = zc - d
            ok &= (np.abs(x - cx) <= step / 2 + c) & (np.abs(y - cy) <= step / 2 + c)
            i = ((x[ok] - lo[0]) / c).astype(int); j = ((y[ok] - lo[1]) / c).astype(int); k = (i >= 0) & (i < n[0]) & (j >= 0) & (j < n[1])
            np.add.at(S, (i[k], j[k]), z[ok][k]); np.add.at(N, (i[k], j[k]), 1)
    seen = N > 0; Hm = np.where(seen, S / np.maximum(N, 1), 0)
    dist, (ii, jj) = ndimage.distance_transform_edt(~seen, return_indices=True)
    Hm = ndimage.median_filter(Hm[ii, jj], size=3); keep = dist * c <= 0.02
    print(f"높이 지도 {n[0]}×{n[1]} 칸({c * 1000:.0f} mm) · 본 칸 {seen.mean() * 100:.1f} % · 2 cm 안 채움 포함 {keep.mean() * 100:.1f} %", flush=True)
    X, Y = np.meshgrid(lo[0] + (np.arange(n[0]) + 0.5) * c, lo[1] + (np.arange(n[1]) + 0.5) * c, indexing="ij")
    P = np.stack([X, Y, Hm], -1).reshape(-1, 3); idx = np.arange(n[0] * n[1]).reshape(n)
    a0, b0, c0, d0 = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    kq = keep[:-1, :-1] & keep[1:, :-1] & keep[1:, 1:] & keep[:-1, 1:]
    T = np.concatenate([np.stack([a0[kq], b0[kq], c0[kq]], 1), np.stack([a0[kq], c0[kq], d0[kq]], 1)])
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(P), o3d.utility.Vector3iVector(T)); m.remove_unreferenced_vertices()
    n0 = len(m.triangles)
    if n0 > a.tris:
        m = m.simplify_quadric_decimation(a.tris)
    m.compute_vertex_normals()
    o3d.io.write_triangle_mesh(a.out, m, write_ascii=False, compressed=False, write_vertex_colors=False)
    print(f"메쉬 {n0} → {len(m.triangles)} 삼각형")


if __name__ == "__main__":
    main()
