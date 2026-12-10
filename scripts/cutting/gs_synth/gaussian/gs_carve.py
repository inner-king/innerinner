"""[ours] 떠 있는 가우시안(floater)과 바닥을 지운다: iPhone LiDAR 깊이로 "빈 공간"이 확인된 곳의 가우시안 제거.

Input : <ply> (ARKit 좌표), <scan> (samples.jsonl 카메라→ARKit, cams.json K 960×720, lidar/*.npy 미터 256×192),
        --margin m (LiDAR 면보다 이만큼 앞이면 빈 공간), --min-front n (그런 사진 수), --front-ratio r (LiDAR 가 있는 사진 중
        그런 사진 비율의 하한), --floor y (ARKit y 이보다 아래 제거)
Output: <out.ply> (gs_train save_ply 형식, SH 유지), 출력에 제거 수
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from plyfile import PlyData, PlyElement

ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("scan"); ap.add_argument("out")
ap.add_argument("--margin", type=float, default=0.03); ap.add_argument("--min-front", type=int, default=3); ap.add_argument("--floor", type=float, default=None)
ap.add_argument("--min-seen", type=int, default=0, help="also drop Gaussians inside fewer than this many camera frusta")
ap.add_argument("--depth-scale", type=float, default=1.0, help="multiply the LiDAR depth by this before the test: the trained surface sits "
                "~5 %% nearer than the LiDAR here (gs_eval depth_ratio_med 0.95), so 1.0 carves real surface")
ap.add_argument("--snap", action="store_true", help="free-space Gaussians are moved, not dropped: along the mean viewing ray onto the "
                "LiDAR surface (x' = c + (x − c)·mean(d/z) over the views that put it in front, scales × the same factor), so a surface trained "
                "too near the cameras (textureless board) keeps its look from the training views")
ap.add_argument("--front-ratio", type=float, default=0.0, help="free space only where ≥ this share of the views with LiDAR at that pixel "
                "see the Gaussian in front of the surface (and ≥ --min-front of them): one bad LiDAR pixel or pose can't carve")
a = ap.parse_args(); dev = "cuda"; scan = Path(a.scan)
pd = PlyData.read(a.ply); v = pd["vertex"]
x = torch.tensor(np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32), device=dev)
S = [json.loads(l) for l in open(scan / "samples.jsonl")]; K = np.array(json.load(open(scan / "cams.json"))["wrist"]["K"])
front = torch.zeros(len(x), dtype=torch.int32, device=dev); seen = torch.zeros_like(front); fr = torch.zeros_like(front)
rsum = torch.zeros(len(x), device=dev); csum = torch.zeros(len(x), 3, device=dev)
for s in S:
    L = np.load(scan / "lidar" / (Path(s["files"]["wrist"]).stem + ".npy")).astype(np.float32); h, w = L.shape; sc = w / 960
    Lt = torch.tensor(L, device=dev); Ti = torch.tensor(np.linalg.inv(np.array(s["T_base_link"])), device=dev, dtype=torch.float32)
    p = x @ Ti[:3, :3].T + Ti[:3, 3]; z = p[:, 2]
    u = ((K[0, 0] * p[:, 0] / z.clamp_min(1e-3) + K[0, 2]) * sc).long(); vv = ((K[1, 1] * p[:, 1] / z.clamp_min(1e-3) + K[1, 2]) * sc).long()
    ok = (z > 0.1) & (u >= 0) & (u < w) & (vv >= 0) & (vv < h); fr += ok.int()
    d = torch.zeros_like(z); d[ok] = Lt[vv[ok], u[ok]] * a.depth_scale; ok &= d > 0
    f = ok & (z < d - a.margin); seen += ok.int(); front += f.int()
    if a.snap:
        rsum[f] += d[f] / z[f]; csum[f] += torch.tensor(np.array(s["T_base_link"])[:3, 3], device=dev, dtype=torch.float32)
free = (front >= a.min_front) & (front.float() >= a.front_ratio * seen.float())
drop = free.clone()
if a.snap:                                          # move instead of drop
    r = (rsum[free] / front[free].float()).clamp(1.0, 3.0); c = csum[free] / front[free].float()[:, None]
    xn = (c + (x[free] - c) * r[:, None]).cpu().numpy(); idx = free.nonzero()[:, 0].cpu().numpy(); ls = np.log(r.cpu().numpy())
    for i, k in enumerate("xyz"): v.data[k][idx] = xn[:, i]
    for i in range(3): v.data[f"scale_{i}"][idx] += ls
    print(f"snap {len(idx)}: depth factor median {float(r.median()):.3f}, moved median {float(((x[free] - c) * (r - 1)[:, None]).norm(dim=1).median()) * 100:.1f} cm")
    drop[:] = False
if a.floor is not None: drop |= x[:, 1] < a.floor
if a.min_seen: drop |= fr < a.min_seen
keep = (~drop).cpu().numpy()
PlyData([PlyElement.describe(v.data[keep], "vertex")]).write(a.out)
print(f"{len(x)} → {keep.sum()} (빈 공간 {int(free.sum())}, 바닥 {int((x[:, 1] < a.floor).sum()) if a.floor is not None else 0})")
