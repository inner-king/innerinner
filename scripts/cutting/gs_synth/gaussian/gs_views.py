"""[ours] Fixed four-view renders of a trained splat model, to compare training stages side by side.

Input : <ply> (gs_train.py output, robot base frame), <out dir>, optional --scan <training scan dir>, --sh <degree>
Filter: opacity ≥ 0.1 and largest scale ≤ 3 cm (as gs_to_splat.py for the console); with --scan also: centre seen
        outside the gripper mask by ≥ --min-views training cameras and > 6 cm from all of them (Gaussians that never
        got a photo constraint keep their random initial colour)
Views : fixed cameras in the base frame (pinhole, 960×540, f = 560 px)
          top      0.75 m above the bench, looking down
          behind   behind and above the robot base, looking at the cutting board (the J2-tilted-back viewpoint, higher)
          left     from the induction side, looking toward the sink and dish rack
          right    from the sink side, looking toward the induction
Output: <out dir>/<view>.png (RGB render on grey), printed Gaussian count
"""
import sys
from pathlib import Path
import numpy as np
from plyfile import PlyData

VIEWS = {"top": ((0.02, 0.30, 0.80), (0.02, 0.33, 0.0)),
         "behind": ((-0.02, -0.18, 0.50), (0.10, 0.35, 0.0)),
         "left": ((0.55, 0.05, 0.40), (-0.15, 0.35, 0.02)),
         "right": ((-0.50, 0.02, 0.40), (0.20, 0.35, 0.02))}
W, H, F = 960, 540, 560.0


def c2w(cam, tgt):
    cam, tgt = np.array(cam), np.array(tgt); z = tgt - cam; z /= np.linalg.norm(z)
    up = np.array([0, 0, 1.0]) if abs(z[2]) < 0.95 else np.array([0, 1.0, 0])
    x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, cam
    return T


def main():
    import argparse, json, cv2
    import torch
    from gsplat import rasterization
    ap = argparse.ArgumentParser(); ap.add_argument("ply"); ap.add_argument("out"); ap.add_argument("--scan")
    ap.add_argument("--sh", type=int); ap.add_argument("--paint", help=".npy int per Gaussian: > 0 → drawn red")
    ap.add_argument("--drop", help=".npy int per Gaussian: > 0 → left out"); ap.add_argument("--min-views", type=int, default=3); a = ap.parse_args()
    v = PlyData.read(a.ply)["vertex"]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    g = lambda *k: np.stack([np.asarray(v[c]) for c in k], 1).astype(np.float32)
    n = len(v.data); rest = sorted([p.name for p in v.properties if p.name.startswith("f_rest_")], key=lambda s: int(s[7:]))
    K_ = len(rest) // 3
    dev = "cuda"
    t = lambda a: torch.tensor(a, device=dev)
    means = t(g("x", "y", "z")); scales = torch.exp(t(g("scale_0", "scale_1", "scale_2"))); quats = t(g("rot_0", "rot_1", "rot_2", "rot_3"))
    opac = torch.sigmoid(t(g("opacity"))[:, 0])
    sh = torch.cat([t(g("f_dc_0", "f_dc_1", "f_dc_2"))[:, None], t(g(*rest).reshape(n, 3, K_).transpose(0, 2, 1))], 1)
    keep = (opac >= 0.1) & (scales.max(1).values <= 0.03)
    if a.paint:
        red = torch.tensor(np.load(a.paint) > 0, device=dev)
        sh[red] = 0; sh[red, 0, 0] = (1 - 0.5) / 0.28209479; sh[red, 0, 1:] = (0 - 0.5) / 0.28209479
    if a.drop:
        keep &= ~torch.tensor(np.load(a.drop) > 0, device=dev)
    if a.scan:
        c_ = json.load(open(Path(a.scan) / "cams.json"))["wrist"]; K = np.array(c_["K"])
        gm = cv2.undistort(cv2.imread(str(Path(a.scan) / "gripper_mask.png"), cv2.IMREAD_GRAYSCALE), K, np.array(c_["dist"])) > 0
        gm = torch.tensor(gm, device=dev); cnt = torch.zeros(n, device=dev, dtype=torch.int32); near = torch.full((n,), 9.0, device=dev)
        for l in open(Path(a.scan) / "samples.jsonl"):
            T = torch.tensor(np.linalg.inv(json.loads(l)["T_base_link"]), device=dev, dtype=torch.float32)
            p = means @ T[:3, :3].T + T[:3, 3]; z = p[:, 2].clamp(min=1e-6)
            u = K[0, 0] * p[:, 0] / z + K[0, 2]; w = K[1, 1] * p[:, 1] / z + K[1, 2]
            ins = (p[:, 2] > 0.03) & (u >= 0) & (u < c_["w"]) & (w >= 0) & (w < c_["h"])
            ins &= ~gm[w.clamp(0, c_["h"] - 1).long(), u.clamp(0, c_["w"] - 1).long()]
            cnt += ins.int(); near = torch.minimum(near, torch.where(ins, p[:, 2], torch.full_like(near, 9.0)))
        keep &= (cnt >= a.min_views) & (near > 0.06)
    means, scales, quats, opac, sh = means[keep], scales[keep], quats[keep], opac[keep], sh[keep]
    deg = int(round(np.sqrt(K_ + 1))) - 1
    if a.sh is not None: deg = a.sh                      # optional: lower SH degree (0 = view-independent colour)
    Kt = torch.tensor([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]], device=dev, dtype=torch.float32)[None]
    for name, (cam, tgt) in VIEWS.items():
        V = torch.tensor(np.linalg.inv(c2w(cam, tgt)), device=dev, dtype=torch.float32)[None]
        img, _, _ = rasterization(means, quats, scales, opac, sh, V, Kt, W, H, sh_degree=deg, packed=False,
                                  backgrounds=torch.full((1, 3), 0.35, device=dev))
        cv2.imwrite(str(out / f"{name}.png"), (img[0].clamp(0, 1).cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8))
    print(int(keep.sum()), "/", n, "Gaussians →", out)


if __name__ == "__main__":
    main()
