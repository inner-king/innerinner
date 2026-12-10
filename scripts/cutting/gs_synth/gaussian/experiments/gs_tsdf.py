"""[ours] Surface of the splat model + floater removal. Runs on super (gsplat, open3d).

Input : <ply>, <scan> (training views: samples.jsonl, cams.json, gripper_mask.png), <out dir>, --voxel (m), --keep (m)
Steps : 1. render colour + expected depth at every training camera (half size; that is where the splat is right:
           hold PSNR ≈ 31 dB); pixels with alpha < 0.8 or depth > 1.0 m dropped
        2. TSDF fusion of those depths on the GPU (box x −0.45…0.65, y −0.35…0.85, z −0.20…0.55 m, voxel --voxel,
           truncation 4 voxels, colour = weighted mean) → marching cubes (scikit-image) → mesh;
           connected pieces under 2000 triangles dropped (open3d)
        3. Gaussians whose centre is farther than --keep from the mesh are dropped (the shards hanging in the air)
Output: <out>/mesh.ply (vertex colours), <out>/point_cloud.ply (the kept Gaussians, same layout as the input),
        printed counts
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from skimage.measure import marching_cubes
import torch
from plyfile import PlyData, PlyElement
from gsplat import rasterization


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("scan"); ap.add_argument("out")
    ap.add_argument("--voxel", type=float, default=0.004); ap.add_argument("--keep", type=float, default=0.01)
    ap.add_argument("--minw", type=int, default=3, help="voxels seen by fewer views count as empty")
    a = ap.parse_args(); scan, out = Path(a.scan), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pd = PlyData.read(a.ply); v = pd["vertex"]; dev = "cuda"
    g = lambda *k: torch.tensor(np.stack([np.asarray(v[q]) for q in k], 1).astype(np.float32), device=dev)
    rest = sorted([p.name for p in v.properties if p.name.startswith("f_rest_")], key=lambda s: int(s[7:])); Kr = len(rest) // 3
    means, scales, quats = g("x", "y", "z"), torch.exp(g("scale_0", "scale_1", "scale_2")), g("rot_0", "rot_1", "rot_2", "rot_3")
    opac = torch.sigmoid(g("opacity")[:, 0]); sh = torch.cat([g("f_dc_0", "f_dc_1", "f_dc_2")[:, None], g(*rest).reshape(-1, 3, Kr).transpose(1, 2)], 1)
    S = [json.loads(l) for l in open(scan / "samples.jsonl")]; c = json.load(open(scan / "cams.json"))["wrist"]
    K = np.array(c["K"]); W, H = c["w"] // 2, c["h"] // 2; Kh = K.copy(); Kh[:2] /= 2
    Kt = torch.tensor(Kh, device=dev, dtype=torch.float32)[None]
    lo = torch.tensor([-0.45, -0.35, -0.20], device=dev); vx = a.voxel; tr = 4 * vx
    n = ((torch.tensor([0.65, 0.85, 0.55], device=dev) - lo) / vx).long()
    gi = torch.stack(torch.meshgrid(*[torch.arange(int(k), device=dev) for k in n], indexing="ij"), -1).reshape(-1, 3)
    X = lo + (gi.float() + 0.5) * vx; del gi
    tsdf = torch.ones(len(X), device=dev); wt = torch.zeros(len(X), device=dev); col = torch.zeros(len(X), 3, device=dev)
    nd = 0
    for s in S:
        if s.get("cam", "wrist") != "wrist": continue
        T = np.array(s["T_base_link"]); Ti = torch.tensor(np.linalg.inv(T), device=dev, dtype=torch.float32)
        with torch.no_grad():
            im, al, _ = rasterization(means, quats, scales, opac, sh, Ti[None], Kt, W, H, sh_degree=int(round(np.sqrt(Kr + 1))) - 1, render_mode="RGB+ED")
            rgb = im[0, :, :, :3].clamp(0, 1); d = im[0, :, :, 3]; d = torch.where((al[0, :, :, 0] > 0.8) & (d < 1.0), d, torch.zeros_like(d))
            nd += int((d > 0).sum())
            for c0 in range(0, len(X), 8_000_000):
                p = X[c0:c0 + 8_000_000] @ Ti[:3, :3].T + Ti[:3, 3]; z = p[:, 2]
                u = (Kt[0, 0, 0] * p[:, 0] / z.clamp_min(1e-4) + Kt[0, 0, 2]).round().long(); w_ = (Kt[0, 1, 1] * p[:, 1] / z.clamp_min(1e-4) + Kt[0, 1, 2]).round().long()
                ok = (z > 0.03) & (u >= 0) & (u < W) & (w_ >= 0) & (w_ < H)
                dd = torch.zeros_like(z); dd[ok] = d[w_[ok], u[ok]]
                sdf = dd - z; ok &= (dd > 0) & (sdf > -tr)
                f = (sdf / tr).clamp(max=1.0)
                sl = slice(c0, c0 + len(p)); t_, w0 = tsdf[sl], wt[sl]
                t_[ok] = (t_[ok] * w0[ok] + f[ok]) / (w0[ok] + 1)
                cc = col[sl]; cc[ok] = (cc[ok] * w0[ok, None] + rgb[w_[ok], u[ok]]) / (w0[ok, None] + 1)
                w0[ok] += 1
    print(f"valid depth pixels {nd}", flush=True)
    vol = tsdf.reshape(*[int(k) for k in n]).cpu().numpy(); W3 = wt.reshape(*[int(k) for k in n]).cpu().numpy()
    vol[W3 < a.minw] = 1.0                                # seen by fewer than --minw views: treated as empty
    vs, fs, _, _ = marching_cubes(vol, 0.0)
    C = col.reshape(*[int(k) for k in n], 3).cpu().numpy()
    vi = np.clip(np.round(vs - 0.5).astype(int), 0, np.array(vol.shape) - 1)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(lo.cpu().numpy() + (vs + 0.5) * vx), o3d.utility.Vector3iVector(fs[:, ::-1].copy()))
    m.vertex_colors = o3d.utility.Vector3dVector(C[vi[:, 0], vi[:, 1], vi[:, 2]])
    print(f"fused mesh {len(m.triangles)} triangles", flush=True)
    cl, n_cl, _ = m.cluster_connected_triangles(); cl, n_cl = np.asarray(cl), np.asarray(n_cl)
    m.remove_triangles_by_mask(n_cl[cl] < 2000); m.remove_unreferenced_vertices(); m.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out / "mesh.ply"), m)
    P = np.asarray(m.sample_points_uniformly(4_000_000).points)
    from scipy.spatial import cKDTree
    dist, _ = cKDTree(P).query(np.stack([v["x"], v["y"], v["z"]], 1), distance_upper_bound=a.keep * 3)
    keep = dist < a.keep
    PlyData([PlyElement.describe(pd["vertex"].data[keep], "vertex")]).write(str(out / "point_cloud.ply"))
    print(f"mesh {len(m.triangles)} triangles; Gaussians kept within {a.keep * 1000:.0f} mm of it: {keep.sum()} / {len(keep)}")


if __name__ == "__main__":
    main()
