"""[ours] Mesh → flat Gaussians (one per triangle), so the fused surface shows in the same splat viewer.

Input : <mesh.ply> (gs_tsdf.py: vertex colours), <out point_cloud.ply>, --thin (m)
Per triangle: centre = centroid; axes = (edge 1, normal × edge 1, normal); scale along the two in-plane axes = the
        triangle's half-extent along them (× 1.3 for overlap), normal axis --thin; colour = mean vertex colour; opacity 0.98
Output: point_cloud.ply in the 3DGS layout (SH degree 1, higher bands 0)
"""
import sys
import numpy as np
from plyfile import PlyData
from scipy.spatial.transform import Rotation

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from gs_train import save_ply  # noqa: E402


def main():
    v = PlyData.read(sys.argv[1]); thin = float(sys.argv[sys.argv.index("--thin") + 1]) if "--thin" in sys.argv else 0.0004
    V = np.stack([v["vertex"][k] for k in "xyz"], 1).astype(np.float64)
    C = np.stack([v["vertex"][k] for k in ("red", "green", "blue")], 1) / 255.0
    F = np.stack(v["face"]["vertex_indices"]).astype(int)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    m = (a + b + c) / 3
    n = np.cross(b - a, c - a); ar = np.linalg.norm(n, axis=1); ok = ar > 1e-12; n = n[ok] / ar[ok, None]
    a, b, c, m, F = a[ok], b[ok], c[ok], m[ok], F[ok]
    e1 = (b - a) / np.linalg.norm(b - a, axis=1, keepdims=True); e2 = np.cross(n, e1)
    P = np.stack([a, b, c], 1) - m[:, None]
    s1 = np.abs(np.einsum("tkd,td->tk", P, e1)).max(1) * 0.9; s2 = np.abs(np.einsum("tkd,td->tk", P, e2)).max(1) * 0.9
    R = np.stack([e1, e2, n], 2)
    q = Rotation.from_matrix(R).as_quat()[:, [3, 0, 1, 2]]                     # wxyz
    col = C[F].mean(1)
    scales = np.log(np.stack([np.maximum(s1, 2e-4), np.maximum(s2, 2e-4), np.full(len(m), thin)], 1))
    save_ply(sys.argv[2], m, scales, q, np.full(len(m), np.log(0.98 / 0.02)), (col - 0.5) / 0.28209479, np.zeros((len(m), 3, 3)))
    print(f"{len(m)} triangles → Gaussians → {sys.argv[2]}")


if __name__ == "__main__":
    main()
