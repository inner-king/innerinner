"""[ours] 두부 절단 합성 데이터 2단계: 1단계(tofu_cut_gs.py)의 MPM 두부·칼 가우시안을 실제 주방 장면에 넣는다.

Runs on super (torch 2.4 cu124, gsplat 1.5.3, taichi 1.7.4). One episode per call; vary --seed for a dataset.

Input
  --scene  splat of the kitchen (gs_train.py layout; all2b = wrist photos only, frame = robot base of the "δ free" fit)
  --scan   that splat's scan (cams.json: wrist K, dist; sfm_vs_fk.json "δ free" X = camera in the gripper link;
           gripper_mask.png; images for the real gripper)
  --top    top_register2.py output dir (top.jpg = arm-free median frame, top_cam.json: K, dist, T_base_cam in the same frame)
  tofu: size, centre on the board (random per seed if not given), board top z; material E, ν, yield; cuts
Per frame
  wrist  = scene + tofu + knife rasterised together (occlusion and depth are joint), real gripper pixels pasted
           inside the gripper mask (taken from one real wrist photo), pinhole K (undistorted)
  top    = tofu + knife + contact shadow composited on the real arm-free top frame (undistorted with its lens)
Output (<out>/, 30 fps)
  wrist/rgb/%04d.jpg, wrist/depth/%04d.png (uint16 mm, scene included), wrist/label/%04d.png
  top/rgb/%04d.jpg, top/depth/%04d.png (objects only, 0 = background), top/label/%04d.png
  labels: 0 scene / background, 1 tofu, 2 tofu cut face (cracked particle), 3 knife, 4 gripper (wrist only)
  frames.jsonl (t, phase, knife T_base, wrist T_base_cam, particles alive / cracked), meta.json, preview.mp4
Not modelled: the robot arm in the top view (the knife floats there), shadows in the wrist view, view-dependent tofu shading.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "dataset"))
from tofu_cut_gs import FRAME_S, OUT_EVERY, LIGHT, TOFU_RGB, knife_track, knife_gaussians, flat_covars, density_normals  # noqa: E402


def load_scene(path, dev):
    from plyfile import PlyData
    v = PlyData.read(path)["vertex"]
    g = lambda *k: torch.tensor(np.stack([np.asarray(v[q]) for q in k], 1).astype(np.float32), device=dev)
    rest = sorted([p.name for p in v.properties if p.name.startswith("f_rest_")], key=lambda s: int(s[7:]))
    means, sc, q = g("x", "y", "z"), torch.exp(g("scale_0", "scale_1", "scale_2")), g("rot_0", "rot_1", "rot_2", "rot_3")
    op = torch.sigmoid(g("opacity")[:, 0])
    keep = (op > 0.03) & (sc.max(1).values < 0.05)
    sh = torch.cat([g("f_dc_0", "f_dc_1", "f_dc_2")[:, None], g(*rest).reshape(-1, 3, len(rest) // 3).transpose(1, 2)], 1)[keep][:, :4]
    q = torch.nn.functional.normalize(q[keep], dim=1); w, x, y, z = q.unbind(1)
    R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    cov = R @ torch.diag_embed(sc[keep] ** 2) @ R.transpose(1, 2)
    return means[keep], cov, op[keep], sh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True); ap.add_argument("--scan", required=True); ap.add_argument("--top", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--centre", type=float, nargs=2, default=None, help="tofu centre x y [m]; default random on the board")
    ap.add_argument("--board", type=float, nargs=4, default=(-0.01, 0.17, 0.12, 0.25), help="x0 y0 x1 y1 [m] tofu centre range (inside the board in the top frame)")
    ap.add_argument("--floor", type=float, default=0.012, help="board top z [m] (SfM points of the board: 0.010–0.014)")
    ap.add_argument("--tofu", type=float, nargs=3, default=None, help="size x y z [m]; default random")
    ap.add_argument("--E", type=float, default=None); ap.add_argument("--nu", type=float, default=0.3)
    ap.add_argument("--yield_pa", type=float, default=None); ap.add_argument("--cuts", type=int, default=None)
    ap.add_argument("--grip-photo", default=None, help="real wrist photo for the gripper pixels (default: one of the scan)")
    ap.add_argument("--max_frames", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    tofu = tuple(a.tofu) if a.tofu else (float(rng.uniform(0.055, 0.085)), float(rng.uniform(0.04, 0.06)), float(rng.uniform(0.025, 0.045)))
    cx, cy = a.centre if a.centre else (float(rng.uniform(a.board[0], a.board[2])), float(rng.uniform(a.board[1], a.board[3])))
    E = a.E or float(rng.uniform(5e3, 2e4)); yld = a.yield_pa or float(rng.uniform(1.5e3, 4e3)); ncut = a.cuts or int(rng.integers(1, 4))

    import taichi as ti
    ti.init(arch=ti.cuda, log_level=ti.WARN, offline_cache=True)
    import vworld.mpm_tofu as mt
    mt._INIT = True
    from vworld.world import KNIFE, KNIFE_ORIGIN, _GRASP_R
    from gsplat import rasterization, spherical_harmonics
    dev = "cuda"; out = Path(a.out)
    for d in ("top/rgb", "top/depth", "top/label", "wrist/rgb", "wrist/depth", "wrist/label"):
        (out / d).mkdir(parents=True, exist_ok=True)

    scan, topd = Path(a.scan), Path(a.top)
    cw = json.load(open(scan / "cams.json"))["wrist"]; Kw, Dw = np.array(cw["K"]), np.array(cw["dist"]); W, H = cw["w"], cw["h"]
    X = np.array(json.load(open(scan / "sfm_vs_fk.json"))["δ free"]["X"])
    tc = json.load(open(topd / "top_cam.json")); Kt, Dt, T_top = np.array(tc["K"]), np.array(tc["dist"]), np.array(tc["T_base_cam"])
    bg = cv2.undistort(cv2.imread(str(topd / "top.jpg")), Kt, Dt)
    bg_t = torch.tensor(bg[:, :, ::-1].copy(), device=dev, dtype=torch.float32) / 255
    gm = cv2.undistort(cv2.imread(str(scan / "gripper_mask.png"), cv2.IMREAD_GRAYSCALE), Kw, Dw) > 127
    rows = [json.loads(l) for l in open(scan / "samples.jsonl")]
    gp = a.grip_photo or str(scan / rows[len(rows) // 2]["files"]["wrist"])
    grip = cv2.undistort(cv2.imread(gp), Kw, Dw)
    grip_t = torch.tensor(grip[:, :, ::-1].copy(), device=dev, dtype=torch.float32) / 255
    gm_t = torch.tensor(cv2.GaussianBlur(gm.astype(np.float32), (5, 5), 0), device=dev)[..., None]

    s_means, s_cov, s_op, s_sh = load_scene(a.scene, dev)
    print(f"scene {len(s_means)} Gaussians; tofu {np.round(tofu, 3).tolist()} at ({cx:.3f}, {cy:.3f}); E {E:.0f} yield {yld:.0f}; cuts {ncut}", flush=True)

    sim = mt.TofuMPM(centre=(cx, cy), floor_z=a.floor, tofu=tofu, E=E, nu=a.nu, yield_pa=yld,
                     blade_len=KNIFE["blade"]["len"], blade_h=KNIFE["blade"]["h"], blade_t=KNIFE["blade"]["t"])
    sp = sim._spacing; half = tofu[0] / 2
    cuts = sorted(rng.uniform(-half * 0.6, half * 0.6, ncut) + cx)
    poses, phase, traj = knife_track(cx, cy, a.floor + tofu[2], a.floor, cuts, rng)
    if a.max_frames:
        poses, phase = poses[: a.max_frames * OUT_EVERY], phase[: a.max_frames * OUT_EVERY]
    Ry = np.diag([-1.0, 1.0, -1.0])                       # "flip" grasp of tofu_cut_gs.py: blade under the wrist camera
    G, G_origin = Ry @ np.asarray(_GRASP_R, float), Ry @ np.asarray(KNIFE_ORIGIN, float)
    kp, kn, kc, k_in, k_out = knife_gaussians(KNIFE)
    kp_t = torch.tensor(kp, device=dev); kcov_local = torch.tensor(flat_covars(kn, k_in, k_out), device=dev, dtype=torch.float32)
    kn_t, kc_t = torch.tensor(kn, device=dev), torch.tensor(kc, device=dev)
    L = torch.tensor(LIGHT, device=dev, dtype=torch.float32)
    tofu_var = torch.tensor(1 + (rng.random((sim.np, 1)) - 0.5) * 0.05, device=dev, dtype=torch.float32)
    tofu_rgb = torch.tensor(TOFU_RGB, device=dev, dtype=torch.float32) * float(rng.uniform(0.92, 1.0))
    origin = torch.tensor(sim.origin, device=dev); grid_n = int(round(sim.size / 0.002))

    def rast(means, covs, colors, opac, T, K):
        V = torch.tensor(np.linalg.inv(T), device=dev, dtype=torch.float32)[None]
        img, alpha, _ = rasterization(means, torch.zeros(len(means), 4, device=dev), torch.zeros(len(means), 3, device=dev), opac,
                                      colors, V, torch.tensor(K, device=dev, dtype=torch.float32)[None], W, H, covars=covs,
                                      render_mode="RGB+ED", near_plane=0.02, packed=False)
        return img[0], alpha[0, :, :, 0]

    log = open(out / "frames.jsonl", "w")
    preview = cv2.VideoWriter(str(out / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 360))
    sim.step_frame(FRAME_S); fi = 0; t_start = time.time()
    for si, (R, p) in enumerate(poses):
        sim.set_knife(R, p, FRAME_S); sim.step_frame(FRAME_S)
        if si % OUT_EVERY:
            continue
        ti.sync()
        alive = sim.alive.to_torch(device=dev).bool()
        x = sim.x.to_torch(device=dev)[alive] + origin; F = sim.F.to_torch(device=dev)[alive]; cr = sim.crack.to_torch(device=dev)[alive].float()
        cov_t = (F @ F.transpose(1, 2)) * (0.7 * sp) ** 2 + torch.eye(3, device=dev) * (0.2 * sp) ** 2
        nrm, _ = density_normals(x, origin, 0.002, grid_n)
        col_t = (tofu_rgb * (0.62 + 0.38 * (nrm @ L).clamp_min(0)[:, None]) * tofu_var[alive]).clamp(0, 1)
        Rt = torch.tensor(R, device=dev, dtype=torch.float32); pt = torch.tensor(p, device=dev, dtype=torch.float32)
        xk = kp_t @ Rt.T + pt; cov_k = Rt @ kcov_local @ Rt.T; nk = kn_t @ Rt.T
        spec = ((nk @ L).abs() ** 8)[:, None]
        col_k = (kc_t * (0.55 + 0.45 * (nk @ L).abs()[:, None]) + 0.35 * spec * (kc_t.sum(1, keepdim=True) > 1)).clamp(0, 1)
        nt, nkk = len(x), len(xk)
        o_means, o_cov = torch.cat([x, xk]), torch.cat([cov_t, cov_k])
        o_lab = torch.zeros(nt + nkk, 4, device=dev); o_lab[:nt, 1] = 1 - cr; o_lab[:nt, 2] = cr; o_lab[nt:, 3] = 1
        o_col = torch.cat([col_t, col_k]); o_op = torch.cat([torch.full((nt,), 0.95, device=dev), torch.ones(nkk, device=dev)])
        T_link = np.eye(4); T_link[:3, :3] = R @ G.T; T_link[:3, 3] = p - T_link[:3, :3] @ G_origin
        T_wrist = T_link @ X
        # ---- wrist: scene + objects together
        cam = torch.tensor(T_wrist[:3, 3], device=dev, dtype=torch.float32)
        s_col = (spherical_harmonics(1, torch.nn.functional.normalize(s_means - cam, dim=1), s_sh) + 0.5).clamp_min(0)
        s_lab = torch.zeros(len(s_means), 4, device=dev); s_lab[:, 0] = 1
        img, alpha = rast(torch.cat([s_means, o_means]), torch.cat([s_cov, o_cov]),
                          torch.cat([torch.cat([s_col, s_lab], 1), torch.cat([o_col, o_lab], 1)]), torch.cat([s_op, o_op]), T_wrist, Kw)
        rgb = img[..., :3] + (1 - alpha[..., None]) * 0.0
        rgb = rgb * (1 - gm_t) + grip_t * gm_t
        lbl = torch.where(alpha > 0.5, img[..., 3:7].argmax(-1), torch.zeros_like(alpha, dtype=torch.long))
        lbl = torch.where(gm_t[..., 0] > 0.5, torch.full_like(lbl, 4), lbl)
        d_mm = torch.where(alpha > 0.5, img[..., 7] * 1000, torch.zeros_like(alpha))
        w_img = (rgb.clamp(0, 1) * 255).byte().cpu().numpy()[:, :, ::-1]
        cv2.imwrite(str(out / f"wrist/rgb/{fi:04d}.jpg"), w_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(out / f"wrist/depth/{fi:04d}.png"), d_mm.clamp(0, 65535).cpu().numpy().astype(np.uint16))
        cv2.imwrite(str(out / f"wrist/label/{fi:04d}.png"), lbl.byte().cpu().numpy())
        # ---- top: objects + contact shadow on the real arm-free frame
        img, alpha = rast(o_means, o_cov, torch.cat([o_col, o_lab], 1), o_op, T_top, Kt)
        s_ = (o_means[:, 2:3] - a.floor) / L[2]; sh_means = o_means - s_ * L; sh_means[:, 2] = a.floor + 1e-4
        sh_cov = torch.diag_embed(torch.tensor([1.0, 1.0, 0.01], device=dev).expand(len(o_means), 3)) * (1.5 * sp) ** 2
        shimg, shal = rast(sh_means, sh_cov, torch.zeros(len(o_means), 1, device=dev), (0.12 * torch.exp(-s_[:, 0] / 0.03)).clamp(0, 0.12), T_top, Kt)
        comp = img[..., :3] + (1 - alpha[..., None]) * bg_t * (1 - 0.55 * shal[..., None])
        t_img = (comp.clamp(0, 1) * 255).byte().cpu().numpy()[:, :, ::-1]
        lbl = torch.where(alpha > 0.5, img[..., 3:7].argmax(-1), torch.zeros_like(alpha, dtype=torch.long))
        cv2.imwrite(str(out / f"top/rgb/{fi:04d}.jpg"), t_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(out / f"top/depth/{fi:04d}.png"), torch.where(alpha > 0.5, img[..., 7] * 1000, torch.zeros_like(alpha)).clamp(0, 65535).cpu().numpy().astype(np.uint16))
        cv2.imwrite(str(out / f"top/label/{fi:04d}.png"), lbl.byte().cpu().numpy())
        preview.write(np.hstack([cv2.resize(t_img, (640, 360)), cv2.resize(w_img, (640, 360))]))
        Tk = np.eye(4); Tk[:3, :3] = R; Tk[:3, 3] = p
        log.write(json.dumps({"i": fi, "t": round(si * FRAME_S, 4), "phase": phase[si], "knife_T_base": Tk.round(6).tolist(),
                              "wrist_T_base_cam": T_wrist.round(6).tolist(), "alive": int(nt), "cracked": int(cr.sum().item())}) + "\n")
        fi += 1
    preview.release(); log.close()
    meta = {"frames": fi, "fps": 1 / (FRAME_S * OUT_EVERY), "seed": a.seed, "tofu_centre": [cx, cy], "floor_z": a.floor, "tofu_size": tofu,
            "material": {"E": E, "nu": a.nu, "yield_pa": yld}, "particles": sim.np, "cuts_x": [float(c) for c in cuts], "trajectory": traj,
            "scene": a.scene, "grip_photo": gp, "frame": "robot base of the 'δ free' SfM fit (scene splat frame)",
            "cams": {"wrist": {"K": Kw.tolist(), "w": W, "h": H, "T_link_cam": X.tolist(), "undistorted": True},
                     "top": {"K": Kt.tolist(), "T_base_cam": T_top.tolist(), "undistorted": True}},
            "labels": {"0": "scene / background", "1": "tofu", "2": "tofu cut face (cracked)", "3": "knife", "4": "gripper (wrist)"},
            "seconds": round(time.time() - t_start, 1)}
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print(json.dumps({"frames": fi, "seconds": meta["seconds"]}))


if __name__ == "__main__":
    main()
