"""[ours] 두부 절단 합성 데이터 1단계: MPM 두부(vworld/mpm_tofu.py) 입자 = 가우시안, gsplat(CUDA)로 렌더.

Runs on the CUDA machine (super: ~/tofu_gs, venv with torch 2.4 cu124, gsplat 1.5.3, taichi 1.7.4).

Input
  --cams   calibrations/cameras.json (11/29): top K, dist, T_base_cam; wrist K, dist, T_link_cam (Gripper_Base_v1_1)
  --bg     one 1280×720 frame of the real top camera (distorted, as captured); undistorted here with K, dist
  knife trajectory: scripted (two slicing cuts), knife pose in the robot base frame (vworld/world.py knife frame:
           origin heel-on-edge, x = blade normal, y = heel → tip, z = edge → spine)
  material: E, ν, yield (Pa), tofu size (m), seed
Output (<out>/, 30 fps; images are undistorted pinhole with the calibrated K)
  top/rgb/%04d.jpg     tofu + knife + contact shadow composited on the real top frame
  top/depth/%04d.png   uint16 mm, rendered objects only (0 = background)
  top/label/%04d.png   uint8: 0 background, 1 tofu, 2 tofu cut face (cracked particle), 3 knife
  wrist/rgba/%04d.png  wrist camera (pose = knife pose → gripper link → T_link_cam), no background (alpha)
  wrist/depth, wrist/label  as above
  frames.jsonl         per frame: t [s], knife T_base (4×4), wrist T_base_cam (4×4), particles alive / cracked
  meta.json            cameras, material, trajectory, timings;  preview.mp4  top | wrist side by side

Not in the picture yet: the robot arm (the knife floats), the real objects' occlusion of the tofu, view-dependent
light. Particle colours are a constant tofu colour shaded by a density-gradient normal.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

APP = Path(__file__).resolve().parent.parent      # scripts/cutting/gs_synth (vworld/ · calibrations/)
sys.path.insert(0, str(APP))

FRAME_S = 1 / 60          # sim frame (vworld/world.py)
OUT_EVERY = 2             # → 30 fps output
LIGHT = np.array([0.35, -0.45, 1.0]) / np.linalg.norm([0.35, -0.45, 1.0])
TOFU_RGB = np.array([0.93, 0.91, 0.84])
STEEL_RGB = np.array([0.74, 0.76, 0.79])
HANDLE_RGB = np.array([0.10, 0.09, 0.09])


# ---------------------------------------------------------------- trajectory
def knife_track(cx, cy, top_z, floor_z, cuts, rng, heel_back=0.085):
    """knife poses (R, p) per 60 Hz sim frame: settle, then per cut x: lower while slicing along the blade, lift,
    move over to the next cut. R = identity: blade plane ⟂ base x, blade along +y, spine up."""
    R = np.eye(3)
    hover = top_z + 0.02
    edge_low = floor_z + 0.002                     # never into the board (rigid contact is not modelled)
    v_down = rng.uniform(0.015, 0.03)              # m/s
    amp, freq = rng.uniform(0.008, 0.02), rng.uniform(0.6, 1.2)
    heel_y = cy - heel_back
    poses, phase = [], []

    def add(x, y, z, ph):
        poses.append((R, np.array([x, y, z])))
        phase.append(ph)

    x0 = cuts[0]
    for _ in range(int(0.3 / FRAME_S)):
        add(x0, heel_y, hover, "settle")
    for i, x in enumerate(cuts):
        if i:                                        # move over, above the tofu
            xa = cuts[i - 1]
            n = max(1, int(abs(x - xa) / 0.08 / FRAME_S))
            for k in range(1, n + 1):
                add(xa + (x - xa) * k / n, heel_y, hover, "move")
        t, z = 0.0, hover
        while z > edge_low:
            z = max(edge_low, hover - v_down * t)
            add(x, heel_y + amp * math.sin(2 * math.pi * freq * t), z, f"cut{i}")
            t += FRAME_S
        for _ in range(int(0.15 / FRAME_S)):
            add(x, poses[-1][1][1], edge_low, f"cut{i}")
        y_end = poses[-1][1][1]
        z = edge_low
        while z < hover:
            z = min(hover, z + 0.05 * FRAME_S)
            add(x, y_end, z, f"lift{i}")
    for _ in range(int(0.5 / FRAME_S)):
        add(cuts[-1], poses[-1][1][1], hover, "rest")
    return poses, phase, dict(v_down=v_down, amp=amp, freq=freq, hover=hover, edge_low=edge_low, heel_y=heel_y)


# ---------------------------------------------------------------- knife as gaussians (knife frame)
def knife_gaussians(K):
    b, h = K["blade"], K["handle"]
    L, H, t = b["len"], b["h"], b["t"]
    s = 0.0012
    pts, nrm, col, rad = [], [], [], []
    ys = np.arange(0, L, s)
    for y in ys:
        top = H if y < 0.7 * L else H - (H - 0.006) * ((y - 0.7 * L) / (0.3 * L)) ** 1.5   # spine drops to the tip
        for z in np.arange(0, top, s):
            for sx in (-1, 1):
                pts.append((sx * t / 2, y, z)); nrm.append((sx, 0, 0)); col.append(STEEL_RGB); rad.append(0.6 * s)
    # handle box: from the heel back along −y, top level with the spine
    hs = 0.0015
    y0, y1 = -h["len"], -0.004
    z0, z1 = H - h["h"], H
    w = h["t"] / 2
    for y in np.arange(y0, y1, hs):
        for z in np.arange(z0, z1, hs):
            for sx in (-1, 1):
                pts.append((sx * w, y, z)); nrm.append((sx, 0, 0)); col.append(HANDLE_RGB); rad.append(0.75 * hs)
        for x in np.arange(-w, w, hs):
            pts.append((x, y, z1)); nrm.append((0, 0, 1)); col.append(HANDLE_RGB); rad.append(0.75 * hs)
            pts.append((x, y, z0)); nrm.append((0, 0, -1)); col.append(HANDLE_RGB); rad.append(0.75 * hs)
    pts, nrm, col, rad = map(lambda a: np.asarray(a, np.float32), (pts, nrm, col, rad))
    # flat discs: thin along the normal
    return pts, nrm, col, rad[:, None, None], 0.00015


def flat_covars(n, r_in, r_out):
    """covariances of discs with normal n (N×3): r_out² along n, r_in² in plane"""
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    I = np.eye(3)[None]
    nn = n[:, :, None] * n[:, None, :]
    return (r_in ** 2) * (I - nn) + (r_out ** 2) * nn


# ---------------------------------------------------------------- shading of the tofu
def density_normals(x, lo, cell, n):
    """particle normals from the gradient of a blurred occupancy grid (outward = −∇ρ); |∇ρ| small inside"""
    g = torch.zeros((n, n, n), device=x.device)
    idx = ((x - lo) / cell).long().clamp(0, n - 1)
    g.index_put_((idx[:, 0], idx[:, 1], idx[:, 2]), torch.ones(len(x), device=x.device), accumulate=True)
    k = torch.tensor([1.0, 2.0, 1.0], device=x.device)
    k3 = (k[:, None, None] * k[None, :, None] * k[None, None, :])
    k3 = (k3 / k3.sum())[None, None]
    g = torch.nn.functional.conv3d(g[None, None], k3, padding=1)
    g = torch.nn.functional.conv3d(g, k3, padding=1)[0, 0]
    gx, gy, gz = torch.gradient(g)
    grad = torch.stack([gx, gy, gz], -1)
    # trilinear sample at the particles (grid_sample wants z, y, x order in a 5-D tensor and coords in [−1, 1])
    u = ((x - lo) / cell - 0.5) / (n - 1) * 2 - 1
    gs = torch.nn.functional.grid_sample(grad.permute(3, 0, 1, 2)[None], u[None, None, None, :, [2, 1, 0]],
                                         align_corners=True)[0, :, 0, 0].T
    mag = gs.norm(dim=1, keepdim=True)
    return -gs / mag.clamp_min(1e-6), mag


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", default=str(APP / "calibrations/cameras.json"))
    ap.add_argument("--bg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--centre", type=float, nargs=2, default=(0.06, 0.14), help="tofu centre x y [m], base frame")
    ap.add_argument("--floor", type=float, default=0.012, help="board top z [m] (real board, not measured)")
    ap.add_argument("--tofu", type=float, nargs=3, default=(0.07, 0.05, 0.04))
    ap.add_argument("--E", type=float, default=1.0e4)
    ap.add_argument("--nu", type=float, default=0.3)
    ap.add_argument("--yield_pa", type=float, default=2.5e3)
    ap.add_argument("--cuts", type=int, default=2)
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--grasp", choices=("flip", "fist"), default="flip",
                    help="fist = vworld/world.py grasp (blade on the wrist camera's side: the camera sees only the "
                         "handle); flip = the same grasp turned 180° about the jaw axis (link y): blade under the camera")
    a = ap.parse_args()

    import taichi as ti
    ti.init(arch=ti.cuda, log_level=ti.WARN, offline_cache=True)
    import vworld.mpm_tofu as mt
    mt._INIT = True
    from vworld.world import KNIFE, KNIFE_ORIGIN, _GRASP_R

    rng = np.random.default_rng(a.seed)
    dev = "cuda"
    out = Path(a.out)
    for d in ("top/rgb", "top/depth", "top/label", "wrist/rgba", "wrist/depth", "wrist/label"):
        (out / d).mkdir(parents=True, exist_ok=True)

    cams = json.load(open(a.cams))
    top, wr = cams["top"], cams["wrist"]
    W, H = top["w"], top["h"]
    Kt, Kw = np.array(top["K"]), np.array(wr["K"])
    T_top = np.array(top["T_base_cam"])
    T_link_cam = np.array(wr["T_link_cam"])
    bg = cv2.undistort(cv2.imread(a.bg), Kt, np.array(top["dist"]))
    bg_t = torch.tensor(bg[:, :, ::-1].copy(), device=dev, dtype=torch.float32) / 255

    cx, cy = a.centre
    tofu = tuple(a.tofu)
    sim = mt.TofuMPM(centre=(cx, cy), floor_z=a.floor, tofu=tofu, E=a.E, nu=a.nu, yield_pa=a.yield_pa,
                     blade_len=KNIFE["blade"]["len"], blade_h=KNIFE["blade"]["h"], blade_t=KNIFE["blade"]["t"])
    sp = sim._spacing
    half = tofu[0] / 2
    cuts = sorted(rng.uniform(-half * 0.6, half * 0.6, a.cuts) + cx)
    poses, phase, traj = knife_track(cx, cy, a.floor + tofu[2], a.floor, cuts, rng)
    if a.max_frames:
        poses, phase = poses[: a.max_frames * OUT_EVERY], phase[: a.max_frames * OUT_EVERY]

    # knife-in-link grasp: G = knife axes in the link frame (columns), G_origin = heel-on-edge in the link frame
    if a.grasp == "fist":
        G, G_origin = np.asarray(_GRASP_R, float), np.asarray(KNIFE_ORIGIN, float)
    else:
        Ry = np.diag([-1.0, 1.0, -1.0])
        G, G_origin = Ry @ np.asarray(_GRASP_R, float), Ry @ np.asarray(KNIFE_ORIGIN, float)
    kp, kn, kc, k_in, k_out = knife_gaussians(KNIFE)
    kp_t = torch.tensor(kp, device=dev)
    kcov_local = torch.tensor(flat_covars(kn, k_in, k_out), device=dev, dtype=torch.float32)   # k_in per point
    kn_t, kc_t = torch.tensor(kn, device=dev), torch.tensor(kc, device=dev)
    L = torch.tensor(LIGHT, device=dev, dtype=torch.float32)
    tofu_var = torch.tensor(1 + (rng.random((sim.np, 1)) - 0.5) * 0.05, device=dev, dtype=torch.float32)
    tofu_rgb = torch.tensor(TOFU_RGB, device=dev, dtype=torch.float32)
    origin = torch.tensor(sim.origin, device=dev)
    grid_cell = 0.002
    grid_n = int(round(sim.size / grid_cell))

    from gsplat import rasterization

    def render(means, covars, colors, opac, T_base_cam, K):
        V = torch.tensor(np.linalg.inv(T_base_cam), device=dev, dtype=torch.float32)[None]
        Kc = torch.tensor(K, device=dev, dtype=torch.float32)[None]
        img, alpha, _ = rasterization(means, torch.zeros(len(means), 4, device=dev), torch.zeros(len(means), 3, device=dev),
                                      opac, colors, V, Kc, W, H, covars=covars, render_mode="RGB+ED",
                                      near_plane=0.02, packed=False)
        return img[0], alpha[0, :, :, 0]

    log = open(out / "frames.jsonl", "w")
    preview = cv2.VideoWriter(str(out / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 360))
    tm = {"sim": [], "gauss": [], "render": [], "io": []}
    sim.step_frame(FRAME_S)                       # compile
    fi = 0
    t0 = time.time()
    for si, (R, p) in enumerate(poses):
        sim.set_knife(R, p, FRAME_S)
        sim.step_frame(FRAME_S)
        if si % OUT_EVERY:
            continue
        ti.sync()
        t1 = time.time()
        # ---- tofu gaussians
        alive = sim.alive.to_torch(device=dev).bool()
        x = sim.x.to_torch(device=dev)[alive] + origin
        F = sim.F.to_torch(device=dev)[alive]
        cr = sim.crack.to_torch(device=dev)[alive].float()
        sig = 0.7 * sp
        cov_t = (F @ F.transpose(1, 2)) * sig ** 2
        cov_t = cov_t + torch.eye(3, device=dev) * (0.2 * sp) ** 2       # crumbs with a collapsed F stay visible
        nrm, mag = density_normals(x, origin, grid_cell, grid_n)
        lam = (nrm @ L).clamp_min(0)[:, None]
        col_t = (tofu_rgb * (0.62 + 0.38 * lam) * tofu_var[alive]).clamp(0, 1)
        # ---- knife gaussians (world)
        Rt = torch.tensor(R, device=dev, dtype=torch.float32)
        pt = torch.tensor(p, device=dev, dtype=torch.float32)
        xk = kp_t @ Rt.T + pt
        cov_k = Rt @ kcov_local @ Rt.T
        nk = kn_t @ Rt.T
        spec = ((nk @ L).abs() ** 8)[:, None]
        col_k = (kc_t * (0.55 + 0.45 * (nk @ L).abs()[:, None]) + 0.35 * spec * (kc_t.sum(1, keepdim=True) > 1)).clamp(0, 1)
        nt, nkk = len(x), len(xk)
        means = torch.cat([x, xk])
        covs = torch.cat([cov_t, cov_k])
        lab = torch.zeros(nt + nkk, 3, device=dev)
        lab[:nt, 0] = 1 - cr
        lab[:nt, 1] = cr
        lab[nt:, 2] = 1
        colors = torch.cat([torch.cat([col_t, col_k]), lab], 1)
        opac = torch.cat([torch.full((nt,), 0.95, device=dev), torch.ones(nkk, device=dev)])
        # contact shadow: everything flattened onto the board along the light
        s_ = (means[:, 2:3] - a.floor) / L[2]
        sh_means = means - s_ * L
        sh_means[:, 2] = a.floor + 1e-4
        sh_cov = torch.diag_embed(torch.tensor([1.0, 1.0, 0.01], device=dev).expand(len(means), 3)) * (1.5 * sp) ** 2
        sh_op = (0.12 * torch.exp(-s_[:, 0] / 0.03)).clamp(0, 0.12)
        torch.cuda.synchronize()
        t2 = time.time()
        # ---- render: top (composited on the real frame) and wrist
        T_link = np.eye(4)
        T_link[:3, :3] = R @ G.T
        T_link[:3, 3] = p - T_link[:3, :3] @ G_origin
        T_wrist = T_link @ T_link_cam
        res = {}
        for name, T, K in (("top", T_top, Kt), ("wrist", T_wrist, Kw)):
            img, alpha = render(means, covs, colors, opac, T, K)
            res[name] = (img, alpha)
        shimg, shal = render(sh_means, sh_cov, torch.zeros(len(means), 1, device=dev), sh_op, T_top, Kt)
        torch.cuda.synchronize()
        t3 = time.time()
        for name, (img, alpha) in res.items():
            rgb, labc, depth = img[..., :3], img[..., 3:6], img[..., 6]
            a_ = alpha[..., None]
            lbl = torch.where(alpha > 0.5, labc.argmax(-1) + 1, torch.zeros_like(alpha, dtype=torch.long))
            d_mm = torch.where(alpha > 0.5, depth * 1000, torch.zeros_like(depth))     # ED = expected depth (already / alpha)
            if name == "top":
                base = bg_t * (1 - 0.55 * shal[..., None])
                comp = rgb + (1 - a_) * base
                out_img = (comp.clamp(0, 1) * 255).byte().cpu().numpy()[:, :, ::-1]
                cv2.imwrite(str(out / f"top/rgb/{fi:04d}.jpg"), out_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                top_prev = out_img
            else:
                straight = (rgb / a_.clamp_min(1e-6)).clamp(0, 1)
                rgba = torch.cat([straight, alpha[..., None]], -1)
                o = (rgba * 255).byte().cpu().numpy()
                cv2.imwrite(str(out / f"wrist/rgba/{fi:04d}.png"), cv2.cvtColor(o, cv2.COLOR_RGBA2BGRA))
                grey = (rgb + (1 - a_) * 0.35).clamp(0, 1)
                wr_prev = (grey * 255).byte().cpu().numpy()[:, :, ::-1]
            cv2.imwrite(str(out / f"{name}/depth/{fi:04d}.png"), d_mm.clamp(0, 65535).cpu().numpy().astype(np.uint16))
            cv2.imwrite(str(out / f"{name}/label/{fi:04d}.png"), lbl.byte().cpu().numpy())
        preview.write(np.hstack([cv2.resize(top_prev, (640, 360)), cv2.resize(wr_prev, (640, 360))]))
        Tk = np.eye(4); Tk[:3, :3] = R; Tk[:3, 3] = p
        log.write(json.dumps({"i": fi, "t": round(si * FRAME_S, 4), "phase": phase[si], "knife_T_base": Tk.round(6).tolist(),
                              "wrist_T_base_cam": T_wrist.round(6).tolist(), "alive": int(nt),
                              "cracked": int(cr.sum().item())}) + "\n")
        t4 = time.time()
        tm["sim"].append(t1 - t0); tm["gauss"].append(t2 - t1); tm["render"].append(t3 - t2); tm["io"].append(t4 - t3)
        fi += 1
        t0 = time.time()
    preview.release()
    log.close()
    med = {k: round(float(np.median(v)) * 1000, 2) for k, v in tm.items()}
    meta = {"frames": fi, "fps": 1 / (FRAME_S * OUT_EVERY), "seed": a.seed, "tofu_centre": a.centre, "floor_z": a.floor,
            "tofu_size": tofu, "material": {"E": a.E, "nu": a.nu, "yield_pa": a.yield_pa}, "particles": sim.np,
            "particle_spacing_m": sp, "grasp": a.grasp, "cuts_x": [float(c) for c in cuts], "trajectory": traj,
            "cams": {"top": {"K": top["K"], "T_base_cam": top["T_base_cam"], "w": W, "h": H},
                     "wrist": {"K": wr["K"], "T_link_cam": wr["T_link_cam"], "link": wr["link"]}},
            "labels": {"0": "background", "1": "tofu", "2": "tofu cut face (cracked)", "3": "knife"},
            "ms_per_output_frame_median": med, "note": "sim column = OUT_EVERY sim frames (2 × 1/60 s of motion)"}
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print(json.dumps({"frames": fi, "particles": sim.np, "ms_median": med}))


if __name__ == "__main__":
    main()
