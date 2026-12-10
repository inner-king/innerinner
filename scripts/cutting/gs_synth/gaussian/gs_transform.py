"""[ours] 3DGS ply를 강체 변환해 다른 좌표계로 (위치·회전 변환, 크기 그대로; 시점 의존 색 SH는 버림 = DC만).

Input : <ply>, <json> 안의 4×4 (--key, 예 T_ark_base), --invert (그 역변환을 적용), --crop r (원점에서 r m 밖 버림)
Output: <out.ply> (gs_train.py save_ply 형식)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from plyfile import PlyData
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, str(Path(__file__).resolve().parent)); from gs_train import save_ply

ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("tjson"); ap.add_argument("out")
ap.add_argument("--key", default="T_ark_base"); ap.add_argument("--invert", action="store_true"); ap.add_argument("--crop", type=float, default=0)
a = ap.parse_args()
d = json.load(open(a.tjson)); T = np.array(d[a.key] if a.key in d else d["results"][0][a.key]); T = np.linalg.inv(T) if a.invert else T
v = PlyData.read(a.ply)["vertex"]; g = lambda *k: np.stack([np.asarray(v[q]) for q in k], 1).astype(np.float32)
m = g("x", "y", "z") @ T[:3, :3].T + T[:3, 3]
q = g("rot_0", "rot_1", "rot_2", "rot_3"); q /= np.linalg.norm(q, axis=1, keepdims=True)
q2 = (R.from_matrix(T[:3, :3]) * R.from_quat(q[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
keep = np.linalg.norm(m, axis=1) < a.crop if a.crop > 0 else np.ones(len(m), bool)
sh0 = g("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :]
save_ply(Path(a.out), m[keep], g("scale_0", "scale_1", "scale_2")[keep], q2[keep].astype(np.float32), g("opacity")[keep, 0],
         sh0[keep], np.zeros((keep.sum(), 3, 3), np.float32))
print(f"{keep.sum()} / {len(m)} Gaussians → {a.out}")
