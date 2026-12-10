"""[ours] 3D Gaussian splatting of the workbench from the robot's wrist-camera scan (gsplat, CUDA; runs on super).

Input
  <scan>/samples.jsonl     per capture: T_base_link (FK of the joint angles, 4×4), files.wrist (1280×720 JPEG)
  --cams <json>            wrist K, dist (k1, k2), T_link_cam (= X, camera in the Gripper_Base_v1_1 frame, OpenCV axes)
  Camera pose of capture i in the robot base frame: c2w_i = T_base_link_i · X   (no structure-from-motion)
Processing
  images undistorted with (K, dist) and halved (640×360); pixels that stay the same in every capture (the gripper
  jaws ride with the camera) are masked out of the loss; every 5th capture (i % 5 == 2) is held out for PSNR.
  Gaussians start random inside the bench box (70 % within 2 cm of the bench plane z = 0), SH degree 1,
  gsplat DefaultStrategy densification, loss = 0.8·L1 + 0.2·(1 − SSIM) on unmasked pixels.
  --pose-opt: a learned 6-DoF correction per training capture (not for the held-out ones).
  --mask <png>: gripper mask of the raw image (255 = gripper), used instead of the static-pixel mask
  --init <npy>: N×6 points (x y z in the base frame, r g b 0–1), e.g. the SfM points, instead of the random box
  --init-only: with --init, all start points from it (default keeps 10 % random)
  --resume <ply>: start from a trained model (all parameters) instead
  --absgrad [AbsGS] / --mcmc <cap> [3DGS-MCMC] / --aa [Mip-Splatting 2D filter] / --rand-bg / --sh-deg / --lidar-si / --lidar-flat / --normal-w [2DGS] (2026-12-10); --sharp [ours] Spark flat-top kernel fine-tune (2026-12-11);
  metrics.json also gets psnr_hold_dc_mean = held-out PSNR with colour only (SH dropped, as the .splat viewer draws)
  Cameras in cams.json may carry "mask" (png in the scan dir, 255 = ignore; none = every pixel used) and "weight"
  (loss factor; e.g. 0.3 for diffusion-made views); non-wrist views (top, pseudo) get --extra-p of the iterations
Output (<out>/)
  point_cloud.ply          standard 3DGS layout (x y z, f_dc, f_rest, opacity, scale, rot), robot base frame, metres
  metrics.json             held-out PSNR (masked), train PSNR, Gaussians, minutes, settings
  renders/hold_<i>.jpg     held-out capture | render
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

dev = "cuda"


def load(scan, cams, half=True):
    """images undistorted with their own camera (samples row "cam", default wrist; all cameras the same size),
    per-image K (halved with the image) and camera name"""
    S = [json.loads(l) for l in open(scan / "samples.jsonl")]
    C = json.load(open(cams))
    imgs, c2w, Ks, which, pm, dps, lds = [], [], [], [], [], [], []
    for s in S:
        cn = s.get("cam", "wrist"); c = C[cn]
        K, D, X = np.array(c["K"]), np.array(c["dist"]), np.array(c["T_link_cam"])
        im = cv2.undistort(cv2.imread(str(scan / s["files"]["wrist"])), K, D)
        if "K" in s:                                     # per-capture intrinsics (e.g. ARKit K of that frame, image size)
            K = np.array(s["K"], dtype=np.float64)
        if half:
            im = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)
        imgs.append(im[:, :, ::-1].copy())
        c2w.append(np.array(s["T_base_link"]) @ X)
        Kh = K.copy()
        if half:
            Kh[:2] /= 2
        Ks.append(Kh); which.append(cn)
        m = None
        if s.get("mask"):                                # per-view mask (255 = ignore), e.g. empty space in a pseudo view
            m = cv2.imread(str(scan / s["mask"]), cv2.IMREAD_GRAYSCALE)
            m = (cv2.resize(m, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) < 128).astype(np.float32)
        pm.append(m)
        dp = scan / "depth" / (Path(s["files"]["wrist"]).stem + ".npy")    # mono_depth.py: relative inverse depth, half size
        dps.append(np.load(dp).astype(np.float32) if dp.exists() else None)
        ld = scan / "lidar" / (Path(s["files"]["wrist"]).stem + ".npy")    # iphone_lidar_maps.py: metric depth, 0 = none
        lds.append(np.load(ld).astype(np.float32) if ld.exists() else None)
    return np.stack(imgs), np.stack(c2w), np.stack(Ks), [s["i"] for s in S], which, pm, dps, lds


def static_mask(imgs, thr=6.0):
    """1 = use the pixel; 0 = it hardly changes across captures (the gripper)"""
    g = imgs.astype(np.float32).mean(-1)
    sd = g.std(0)
    m = (sd > thr).astype(np.uint8)
    m = cv2.erode(m, np.ones((9, 9), np.uint8))          # grow the masked (static) region a little
    return m.astype(np.float32)


def ssim(a, b):
    """a, b: 1×3×H×W in [0,1]"""
    w = torch.tensor(cv2.getGaussianKernel(11, 1.5) @ cv2.getGaussianKernel(11, 1.5).T, dtype=torch.float32, device=dev)
    w = w.expand(3, 1, 11, 11)
    mu_a, mu_b = Fn.conv2d(a, w, padding=5, groups=3), Fn.conv2d(b, w, padding=5, groups=3)
    sa = Fn.conv2d(a * a, w, padding=5, groups=3) - mu_a ** 2
    sb = Fn.conv2d(b * b, w, padding=5, groups=3) - mu_b ** 2
    sab = Fn.conv2d(a * b, w, padding=5, groups=3) - mu_a * mu_b
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (sa + sb + C2))


def se3_exp(xi):
    """xi: N×6 (rotation vector, translation) → N×4×4"""
    w, v = xi[:, :3], xi[:, 3:]
    th = w.norm(dim=1, keepdim=True).clamp_min(1e-9)
    k = w / th
    Kx = torch.zeros(len(xi), 3, 3, device=xi.device)
    Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    Kx[:, 1, 2], Kx[:, 2, 0], Kx[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    I = torch.eye(3, device=xi.device).expand(len(xi), 3, 3)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    R = I + s * Kx + (1 - c) * (Kx @ Kx)
    T = torch.eye(4, device=xi.device).repeat(len(xi), 1, 1)
    T[:, :3, :3], T[:, :3, 3] = R, v
    return T


SHARP_C = 2.0                                            # o = SHARP_C·sigmoid(t); a_max = 4 SHARP_C − 3 (--sharp-max)


def spark_a(t):
    """--sharp opacity parameter t -> Spark 2.4 kernel opacity a in (0, 5): o = 2 sigmoid(t); a = o (o <= 1, 3DGS Gaussian)
    or 4 o - 3 (o > 1: flat-top kernel 1 - (1 - exp(-sigma))^exp((a^2 - 1)/e)). Same encoding as Spark's lodOpacity bytes."""
    o = SHARP_C * torch.sigmoid(t)
    return torch.where(o <= 1, o, 4 * o - 3)


def save_ply(path, means, scales, quats, opac, sh0, shN, sharp=None):
    n = len(means)
    f_dc = sh0.reshape(n, 3)
    f_rest = shN.transpose(0, 2, 1).reshape(n, -1)         # 3DGS order: channel-major
    cols = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(f_rest.shape[1])]
            + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    if sharp is not None:                                # extra column: Spark kernel opacity; "opacity" stays a plain 3DGS logit
        cols.append("spark_a"); opac = np.log(np.clip(np.minimum(sharp, 1), 1e-6, 1 - 1e-6) / (1 - np.clip(np.minimum(sharp, 1), 1e-6, 1 - 1e-6)))
    data = np.concatenate([means, np.zeros((n, 3)), f_dc, f_rest, opac[:, None], scales, quats] + ([sharp[:, None]] if sharp is not None else []), 1).astype(np.float32)
    hdr = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n + "".join(f"property float {c}\n" for c in cols) + "end_header\n"
    with open(path, "wb") as f:
        f.write(hdr.encode())
        f.write(data.tobytes())


def main():
    global SHARP_C
    ap = argparse.ArgumentParser()
    ap.add_argument("scan")
    ap.add_argument("--cams", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=7000)
    ap.add_argument("--n-init", type=int, default=150_000)
    ap.add_argument("--pose-opt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask", default=None)
    ap.add_argument("--full", action="store_true", help="full resolution (default: halved)")
    ap.add_argument("--aniso", type=float, default=0.0, help="weight of the needle penalty: mean relu(max/min scale − 4)")
    ap.add_argument("--init", default=None)
    ap.add_argument("--flat", type=float, default=0.0, help="weight of the surfel penalty: mean smallest scale (mm)")
    ap.add_argument("--no-densify", action="store_true", help="keep the Gaussians of --resume (no split/clone/prune)")
    ap.add_argument("--max-scale", type=float, default=0.0, help="clamp every axis ≤ this (m) and ≤ --max-ratio × middle axis")
    ap.add_argument("--max-ratio", type=float, default=3.0)
    ap.add_argument("--min-scale", type=float, default=0.0, help="clamp every axis ≥ this (m): edge-on surfels stay visible")
    ap.add_argument("--means-lr", type=float, default=1.0, help="factor on the position learning rate")
    ap.add_argument("--lidar-w", type=float, default=0.0, help="weight of |rendered depth − LiDAR depth| (m), <scan>/lidar/*.npy from iphone_lidar_maps.py")
    ap.add_argument("--exposure", action="store_true", help="per-view colour gain + offset (learned; held-out views use none)")
    ap.add_argument("--depth-w", type=float, default=0.0, help="weight of 1 − Pearson(rendered inverse depth, mono_depth.py map)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--anchor", nargs="+", default=None, help="mesh.ply (iphone_tsdf.py) and/or N×3 .npy points (e.g. thin parts the LiDAR "
                    "mesh misses): every 100 iterations, drop Gaussians farther than --anchor-dist from all of them")
    ap.add_argument("--anchor-dist", type=float, default=0.02)
    ap.add_argument("--extra-p", type=float, default=0.03, help="share of iterations on the non-wrist (top) views")
    ap.add_argument("--init-only", action="store_true", help="with --init: no random points (they keep their random colour wherever no photo constrains them)")
    # options added 2026-12-10 (viewer artefact study); defaults keep the behaviour above unchanged
    ap.add_argument("--absgrad", action="store_true", help="[AbsGS, Ye et al. 2024] densify on the absolute 2D gradient (gsplat absgrad; grow_grad2d → --grow-grad)")
    ap.add_argument("--grow-grad", type=float, default=0.0, help="densification threshold (0 = 0.0002, or 0.0008 with --absgrad)")
    ap.add_argument("--mcmc", type=int, default=0, help="[3DGS-MCMC, Kheradmand et al. 2024] gsplat MCMCStrategy with this cap of Gaussians (0 = DefaultStrategy)")
    ap.add_argument("--mcmc-reg", type=float, default=0.01, help="with --mcmc: weight of the opacity and scale regularisers (paper / gsplat default 0.01)")
    ap.add_argument("--aa", action="store_true", help="[Mip-Splatting, Yu et al. CVPR 2024] 2D mip filter (gsplat rasterize_mode antialiased); the viewer must use it too")
    ap.add_argument("--rand-bg", action="store_true", help="random background colour per training step (gsplat simple_trainer random_bkgd): see-through Gaussians cost loss")
    ap.add_argument("--sh-deg", type=int, default=1, help="SH degree (0 = colour only, what the .splat viewer shows)")
    ap.add_argument("--lidar-si", type=float, default=0.0, help="weight of a scale-invariant log-depth loss against <scan>/lidar [Eigen et al. 2014]: "
                    "per view the median log ratio is removed (render vs LiDAR differ ~5 %% globally, gs_eval.py)")
    ap.add_argument("--normal-w", type=float, default=0.0, help="[2DGS, Huang et al. SIGGRAPH 2024 / PGSR] weight of the depth-normal consistency: "
                    "normal of each Gaussian (shortest axis, rendered) vs normal from the rendered depth; flat surfaces come out flat")
    ap.add_argument("--sharp", action="store_true", help="[ours; kernel family as in GES / Beta splatting] Spark 2.4 flat-top kernel per Gaussian "
                    "(opacity > 1 = sharper rim, see spark_a); needs the patched gsplat (PYTHONPATH=~/tofu_gs/gsplat_sharp) and --no-densify")
    ap.add_argument("--sharp-max", type=float, default=2.0, help="with --sharp: cap of a (Spark allows 5; 5 diverged on k1207: the flat interior is "
                    "clamped at alpha 0.999, so an over-grown disc gets no gradient back)")
    ap.add_argument("--sharp-lr", type=float, default=0.1, help="with --sharp: factor on the opacity learning rate")
    ap.add_argument("--normal-from", type=int, default=7000, help="iteration the depth-normal loss starts (2DGS: 7000)")
    ap.add_argument("--lidar-flat", type=float, default=0.0, help="with --lidar-si/--lidar-w: use LiDAR only where the photo has no texture "
                    "(Sobel magnitude < this, textured pixels dilated 5x5; 0.2 tried 2026-12-10). Thin textured objects (the faucet hose) "
                    "are left to the photometric loss, since ARKit depth smears them into a sheet")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    (out / "renders").mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    imgs, c2w, Ks, ids, which, pm, dps, lds = load(Path(a.scan), a.cams, half=not a.full)
    K = Ks[0]
    H, W = imgs.shape[1:3]
    CJ = json.load(open(a.cams))

    def cam_mask(c, path):                               # undistort and halve like the images; 1 = use
        g = cv2.imread(path, cv2.IMREAD_GRAYSCALE) if path else np.zeros((c["h"], c["w"]), np.uint8)
        valid = cv2.undistort(np.full_like(g, 255), np.array(c["K"]), np.array(c["dist"]))
        g = cv2.undistort(g, np.array(c["K"]), np.array(c["dist"]))
        use = cv2.erode(((g < 128) & (valid > 128)).astype(np.uint8), np.ones((5, 5), np.uint8))
        return cv2.resize(use, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    if a.mask:                                           # gripper mask (wrist); the top camera has its own (robot)
        masks = {"wrist": cam_mask(CJ["wrist"], a.mask)}
        for cn in set(which) - {"wrist"}:
            masks[cn] = cam_mask(CJ[cn], str(Path(a.scan) / CJ[cn]["mask"]) if CJ[cn].get("mask") else None)
        mask = masks["wrist"]
    else:
        mask = static_mask(imgs); masks = {"wrist": mask}
    cv2.imwrite(str(out / "mask.png"), (mask * 255).astype(np.uint8))
    n = len(imgs)
    hold = [i for i in range(n) if i % 5 == 2 and which[i] == "wrist"]
    train = [i for i in range(n) if i not in hold]
    extra = [i for i in train if which[i] != "wrist"]     # the few non-wrist views (top) are drawn more often
    print(f"{n} views ({len(extra)} non-wrist: {[which[i] for i in extra]})", flush=True)
    class _GT:                                           # photos stay on the CPU (uint8); one at a time to the GPU
        def __getitem__(self, sl): return torch.from_numpy(imgs[sl]).to(dev, non_blocking=True).float() / 255
    gt = _GT()
    Mall = {k: torch.tensor(v, device=dev)[None, :, :, None] for k, v in masks.items()}
    M = Mall["wrist"]
    Kall = torch.tensor(Ks, device=dev, dtype=torch.float32)
    DP = {i: torch.tensor(d, device=dev) for i, d in enumerate(dps) if d is not None}
    LD = {i: torch.tensor(d, device=dev) for i, d in enumerate(lds) if d is not None}
    if a.lidar_flat > 0:                                 # LiDAR only on texture-less photo pixels (board, walls)
        for i in list(LD):
            h_, w_ = lds[i].shape
            g_ = cv2.cvtColor(cv2.resize(imgs[i], (w_ * 2, h_ * 2), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
            gm_ = np.hypot(cv2.Sobel(g_, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_, cv2.CV_32F, 0, 1, ksize=3))
            gm_ = cv2.resize(cv2.dilate(gm_, np.ones((3, 3), np.uint8)), (w_, h_), interpolation=cv2.INTER_AREA)
            tex_ = cv2.dilate((gm_ > a.lidar_flat).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            LD[i] = LD[i] * torch.tensor(~tex_, device=dev, dtype=LD[i].dtype)
        print(f"lidar-flat {a.lidar_flat}: LiDAR pixels kept {np.mean([(LD[i] > 0).float().mean().item() for i in LD]):.1%}", flush=True)
    ED = a.depth_w > 0 or a.lidar_w > 0 or a.lidar_si > 0   # render expected depth too
    print(f"lidar maps {len(LD)} / {len(lds)}", flush=True)
    PM = {i: Mall[which[i]] * torch.tensor(m, device=dev)[None, :, :, None] for i, m in enumerate(pm) if m is not None}
    viewmats0 = torch.tensor(np.linalg.inv(c2w), device=dev, dtype=torch.float32)
    Kt = torch.tensor(K, device=dev, dtype=torch.float32)

    # ---- init: random in the bench box (base frame), most of it on the bench plane
    lo, hi = np.array([-0.30, -0.10, 0.0]), np.array([0.55, 0.65, 0.30])
    N = a.n_init
    P = lo + np.random.rand(N, 3) * (hi - lo)
    flat = np.random.rand(N) < 0.7
    P[flat, 2] = np.random.rand(flat.sum()) * 0.02
    rgb0 = np.random.rand(N, 3) * 0.5 + 0.25
    if a.init:                                           # SfM points, copied with 3 mm jitter; 10 % stays random
        I = np.load(a.init)
        k = int(N * (1.0 if a.init_only else 0.9))
        pick = np.random.randint(0, len(I), k)
        P[:k] = I[pick, :3] + np.random.randn(k, 3) * 0.003
        rgb0[:k] = I[pick, 3:6]
    scene_scale = float(np.linalg.norm(c2w[:, :3, 3] - c2w[:, :3, 3].mean(0), axis=1).max() * 1.5) if (a.init or a.resume) else 0.5
    if a.resume:                                         # every parameter from a saved model (save_ply layout)
        from plyfile import PlyData
        v = PlyData.read(a.resume)["vertex"]; N = len(v.data)
        col = lambda *k: np.stack([np.asarray(v[c]) for c in k], 1).astype(np.float32)
        rest = sorted([q.name for q in v.properties if q.name.startswith("f_rest_")], key=lambda z: int(z[7:]))
        t_ = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)
        params = torch.nn.ParameterDict({
            "means": torch.nn.Parameter(t_(col("x", "y", "z"))), "scales": torch.nn.Parameter(t_(col("scale_0", "scale_1", "scale_2"))),
            "quats": torch.nn.Parameter(t_(col("rot_0", "rot_1", "rot_2", "rot_3"))), "opacities": torch.nn.Parameter(t_(col("opacity")[:, 0])),
            "sh0": torch.nn.Parameter(t_(col("f_dc_0", "f_dc_1", "f_dc_2"))[:, None, :]),
            "shN": torch.nn.Parameter(t_(col(*rest).reshape(N, 3, len(rest) // 3).transpose(0, 2, 1).copy())),
        })
        if a.sharp:                                      # opacity parameter t with 2 sigmoid(t) = Spark byte value
            aa_ = np.asarray(v["spark_a"], np.float32) if "spark_a" in v.data.dtype.names else 1 / (1 + np.exp(-col("opacity")[:, 0]))
            SHARP_C = (a.sharp_max + 3) / 4
            o_ = np.clip(np.minimum(np.where(aa_ <= 1, aa_, (aa_ + 3) / 4), SHARP_C * 0.999) / SHARP_C, 1e-6, 1 - 1e-6)
            params["opacities"].data = t_(np.log(o_ / (1 - o_)))
        print(f"resumed {N} Gaussians from {a.resume}", flush=True)
    else:
      params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(P, dtype=torch.float32, device=dev)),
        "scales": torch.nn.Parameter(torch.full((N, 3), math.log(0.004), device=dev)),
        "quats": torch.nn.Parameter(torch.tensor(np.tile([1.0, 0, 0, 0], (N, 1)), dtype=torch.float32, device=dev)),
        "opacities": torch.nn.Parameter(torch.full((N,), -2.0, device=dev)),
        "sh0": torch.nn.Parameter(torch.tensor((rgb0 - 0.5) / 0.28209479, dtype=torch.float32, device=dev)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(N, max((a.sh_deg + 1) ** 2 - 1, 3), 3, device=dev)),
      })
    assert not a.sharp or (a.resume and a.no_densify and not a.mcmc), "--sharp: fine-tune only (--resume --no-densify)"
    opac_fn = spark_a if a.sharp else torch.sigmoid
    if a.sharp:
        SHARP_C = (a.sharp_max + 3) / 4
    lrs = {"means": 1.6e-4 * scene_scale * a.means_lr, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2 * (a.sharp_lr if a.sharp else 1), "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opts = {k: torch.optim.Adam([params[k]], lr=lrs[k], eps=1e-15) for k in params}
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / a.iters))
    if a.mcmc:                                           # relocation + noise instead of split/clone/prune (gsplat MCMCStrategy)
        from gsplat.strategy import MCMCStrategy
        strategy = MCMCStrategy(cap_max=a.mcmc, refine_start_iter=500, refine_stop_iter=int(a.iters * 0.83), refine_every=100)
        strategy.check_sanity(params, opts)
        sstate = strategy.initialize_state()
    else:
        strategy = DefaultStrategy(refine_start_iter=500, refine_stop_iter=0 if a.no_densify else int(a.iters * 0.7), refine_every=100,
                                   reset_every=3000, grow_grad2d=a.grow_grad or (0.0008 if a.absgrad else 0.0002), absgrad=a.absgrad, verbose=False)
        strategy.check_sanity(params, opts)
        sstate = strategy.initialize_state(scene_scale=scene_scale)
    if a.anchor:                                        # occupancy grid of the mesh vertices, dilated by --anchor-dist (1 cm cells)
        from plyfile import PlyData as _P
        MV = []
        for f_ in a.anchor:
            if f_.endswith(".npy"): MV.append(np.load(f_)[:, :3])
            else: mv = _P.read(f_)["vertex"]; MV.append(np.stack([mv["x"], mv["y"], mv["z"]], 1))
        MV = np.concatenate(MV).astype(np.float64)
        av = 0.01; alo = MV.min(0) - a.anchor_dist - av; adim = np.ceil((MV.max(0) + a.anchor_dist + av - alo) / av).astype(int) + 1
        occ = np.zeros(adim, bool); ii = np.floor((MV - alo) / av).astype(int); occ[ii[:, 0], ii[:, 1], ii[:, 2]] = True
        from scipy.ndimage import binary_dilation
        rr = int(np.ceil(a.anchor_dist / av)); bx = np.mgrid[-rr:rr + 1, -rr:rr + 1, -rr:rr + 1]
        occ = binary_dilation(occ, (bx ** 2).sum(0) <= rr * rr + 1)
        OCC = torch.tensor(occ, device=dev); ALO = torch.tensor(alo, dtype=torch.float32, device=dev); ADIM = torch.tensor(adim, device=dev)
        from gsplat.strategy.ops import remove as _remove
        print(f"anchor: {len(MV)} mesh vertices, {occ.sum()} cells of 1 cm kept (± {a.anchor_dist} m)", flush=True)

        def off_surface():
            ix = torch.floor((params["means"].detach() - ALO) / av).long()
            inb = ((ix >= 0) & (ix < ADIM)).all(1)
            ix = torch.minimum(ix.clamp_min(0), ADIM - 1)
            return ~(inb & OCC[ix[:, 0], ix[:, 1], ix[:, 2]])
    expo = torch.nn.Parameter(torch.zeros(n, 6, device=dev))          # per view: log gain (3), offset (3)
    expo_opt = torch.optim.Adam([expo], lr=1e-3) if a.exposure else None
    pose_delta = torch.nn.Parameter(torch.zeros(n, 6, device=dev))
    pose_opt = torch.optim.Adam([pose_delta], lr=1e-4) if a.pose_opt else None

    def render(idx, sh_deg):
        V = viewmats0[idx]
        if a.pose_opt:
            V = torch.linalg.inv(torch.linalg.inv(V) @ se3_exp(pose_delta[idx]))
        img, alpha, info = rasterization(params["means"], params["quats"], torch.exp(params["scales"]),
                                         opac_fn(params["opacities"]), torch.cat([params["sh0"], params["shN"]], 1),
                                         V, Kall[idx], W, H, sh_degree=sh_deg, packed=False,
                                         render_mode="RGB+ED" if ED else "RGB",
                                         backgrounds=None if ED else torch.zeros(len(idx), 3, device=dev),   # None = black; gsplat pads RGB+ED channels
                                         absgrad=a.absgrad, rasterize_mode="antialiased" if a.aa else "classic")
        info["alpha"] = alpha
        info["V"] = V
        if ED:
            info["depth"] = img[..., 3]; img = img[..., :3]
        return img.clamp(0, 1), info

    for it in range(a.iters):
        i = extra[np.random.randint(len(extra))] if extra and np.random.rand() < a.extra_p else train[np.random.randint(len(train))]
        idx = torch.tensor([i], device=dev)
        M = Mall[which[i]] if pm[i] is None else PM[i]
        img, info = render(idx, min(a.sh_deg, it // 1000))
        strategy.step_pre_backward(params, opts, sstate, it, info)
        if a.rand_bg:                                    # black background → a random colour behind whatever is see-through
            img = img + torch.rand(1, 1, 1, 3, device=dev) * (1 - info["alpha"])
        if a.exposure:
            img = img * torch.exp(expo[i, :3]) + expo[i, 3:]
        g = gt[i:i + 1]
        l1 = ((img - g).abs() * M).sum() / (M.sum() * 3)
        ss = (ssim(img.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)) * M.permute(0, 3, 1, 2)).sum() / (M.sum() * 3)
        loss = (0.8 * l1 + 0.2 * (1 - ss)) * CJ.get(which[i], {}).get("weight", 1.0)
        if a.aniso > 0:                                  # long thin Gaussians (needles along the view rays) are penalised
            sc_ = torch.exp(params["scales"])
            loss = loss + a.aniso * torch.relu(sc_.max(1).values / sc_.min(1).values - 4.0).mean()
        if a.mcmc:                                       # MCMC regularisers (paper eq. / gsplat simple_trainer defaults)
            loss = loss + a.mcmc_reg * torch.sigmoid(params["opacities"]).mean() + a.mcmc_reg * torch.exp(params["scales"]).mean()
        if a.flat > 0:                                   # surfels: the thinnest axis → 0 (2DGS-like, keeps them on the surface)
            loss = loss + a.flat * torch.exp(params["scales"]).min(1).values.mean() * 1000
        if a.depth_w > 0 and dps[i] is not None:          # monocular depth prior (FSGS / DNGaussian style): shape, not scale
            dm = M[0, :, :, 0] > 0
            r_ = 1.0 / info["depth"][0].clamp_min(0.02); r_ = r_[dm]; m_ = DP[i][dm]
            r_, m_ = r_ - r_.mean(), m_ - m_.mean()
            loss = loss + a.depth_w * (1 - (r_ * m_).sum() / (r_.norm() * m_.norm() + 1e-8))
        if a.lidar_w > 0 and i in LD:                    # metric LiDAR depth (iPhone): pulls the surface onto the measured one
            L_ = LD[i]; rd = torch.nn.functional.interpolate(info["depth"][None, :, :, 0] if info["depth"].dim() == 4 else info["depth"][None],
                                                            size=L_.shape, mode="bilinear", align_corners=False)[0, 0]
            vm = L_ > 0
            loss = loss + a.lidar_w * (rd[vm] - L_[vm]).abs().mean()
        if a.lidar_si > 0 and i in LD:                   # shape of the LiDAR surface, not its scale
            L_ = LD[i]; rd = torch.nn.functional.interpolate(info["depth"][None, :, :, 0] if info["depth"].dim() == 4 else info["depth"][None],
                                                            size=L_.shape, mode="bilinear", align_corners=False)[0, 0]
            vm = (L_ > 0) & (rd > 0.02)
            if vm.sum() > 100:
                d_ = torch.log(rd[vm]) - torch.log(L_[vm])
                loss = loss + a.lidar_si * (d_ - d_.detach().median()).abs().mean()
        if a.normal_w > 0 and it >= a.normal_from:      # depth-normal consistency (2DGS eq. 14), one extra render of the normals
            V_ = info["V"][0]; q_ = Fn.normalize(params["quats"], dim=1); w_, x_, y_, z_ = q_.unbind(1)
            Rm = torch.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - w_ * z_), 2 * (x_ * z_ + w_ * y_),
                              2 * (x_ * y_ + w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - w_ * x_),
                              2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)], 1).view(-1, 3, 3)
            kmin = params["scales"].argmin(1)
            nw = Rm[torch.arange(len(kmin), device=dev), :, kmin]                 # world normal = shortest axis
            cc = -V_[:3, :3].T @ V_[:3, 3]                                           # camera centre
            nw = nw * torch.sign(((cc - params["means"]) * nw).sum(1, keepdim=True)).detach()
            nimg, _, _ = rasterization(params["means"], params["quats"], torch.exp(params["scales"]), opac_fn(params["opacities"]),
                                       nw @ V_[:3, :3].T, V_[None], Kall[idx], W, H, sh_degree=None, packed=False,
                                       backgrounds=torch.zeros(1, 3, device=dev), rasterize_mode="antialiased" if a.aa else "classic")
            D_ = info["depth"][0] if info["depth"].dim() == 3 else info["depth"][0, :, :, 0]
            K_ = Kall[i]; vv_, uu_ = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
            P_ = torch.stack([(uu_ - K_[0, 2]) / K_[0, 0] * D_, (vv_ - K_[1, 2]) / K_[1, 1] * D_, D_], -1)
            nd = -torch.cross(P_[1:-1, 2:] - P_[1:-1, :-2], P_[2:, 1:-1] - P_[:-2, 1:-1], dim=-1)
            nd = Fn.normalize(nd, dim=-1); nr = Fn.normalize(nimg[0, 1:-1, 1:-1], dim=-1)
            wn = (info["alpha"][0, 1:-1, 1:-1, 0] * M[0, 1:-1, 1:-1, 0]).detach() * (D_[1:-1, 1:-1] > 0.02)
            loss = loss + a.normal_w * (wn * (1 - (nr * nd).sum(-1))).sum() / wn.sum().clamp_min(1)
        loss.backward()
        if expo_opt:
            expo_opt.step(); expo_opt.zero_grad(set_to_none=True)
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        if a.max_scale > 0 or a.min_scale > 0:
            with torch.no_grad():
                sv = torch.exp(params["scales"])
                if a.max_scale > 0:
                    cap = torch.clamp(sv.sort(1).values[:, 1:2] * a.max_ratio, max=a.max_scale)
                    sv = torch.minimum(sv, cap)
                if a.min_scale > 0: sv = sv.clamp_min(a.min_scale)
                params["scales"].data.copy_(torch.log(sv))
        if pose_opt:
            pose_opt.step(); pose_opt.zero_grad(set_to_none=True)
        sched.step()
        if a.mcmc:
            strategy.step_post_backward(params, opts, sstate, it, info, lr=sched.get_last_lr()[0])
        else:
            strategy.step_post_backward(params, opts, sstate, it, info, packed=False)
        if a.anchor and it % 100 == 99:
            bad = off_surface()
            if bad.any():
                _remove(params=params, optimizers=opts, state=sstate, mask=bad)
        if it % 1000 == 0:
            print(f"it {it} loss {loss.item():.4f} gaussians {len(params['means'])}", flush=True)

    M = Mall["wrist"]

    def psnr(idxs, deg=None):
        vals = []
        with torch.no_grad():
            for i in idxs:
                img, _ = render(torch.tensor([i], device=dev), min(a.sh_deg, 1) if deg is None else deg)
                Mi = Mall[which[i]]
                mse = (((img - gt[i:i + 1]) ** 2) * Mi).sum() / (Mi.sum() * 3)
                vals.append(float(-10 * torch.log10(mse)))
        return vals
    if a.pose_opt:                                   # held-out views have no learned correction: evaluate as is
        pass
    ph, pt = psnr(hold), psnr(train)
    ph0 = psnr(hold, 0)                                  # colour only: what the .splat viewer draws (SH dropped)
    with torch.no_grad():
        for i in hold:
            img, _ = render(torch.tensor([i], device=dev), min(a.sh_deg, 1))
            r = (img[0].cpu().numpy() * 255).astype(np.uint8)
            cv2.imwrite(str(out / "renders" / f"hold_{ids[i]:03d}.jpg"), np.hstack([imgs[i], r])[:, :, ::-1])
    save_ply(out / "point_cloud.ply", params["means"].detach().cpu().numpy(), params["scales"].detach().cpu().numpy(),
             Fn.normalize(params["quats"].detach(), dim=1).cpu().numpy(), params["opacities"].detach().cpu().numpy(),
             params["sh0"].detach().cpu().numpy(), params["shN"].detach().cpu().numpy(),
             sharp=spark_a(params["opacities"].detach()).cpu().numpy() if a.sharp else None)
    m = {"psnr_hold": [round(x, 2) for x in ph], "psnr_hold_mean": round(float(np.mean(ph)), 2),
         "psnr_hold_dc": [round(x, 2) for x in ph0], "psnr_hold_dc_mean": round(float(np.mean(ph0)), 2),
         "options": {k: getattr(a, k) for k in ("absgrad", "grow_grad", "mcmc", "mcmc_reg", "aa", "rand_bg", "sh_deg", "lidar_si", "lidar_flat", "normal_w", "normal_from", "flat", "sharp", "sharp_max", "sharp_lr")},
         "psnr_train_mean": round(float(np.mean(pt)), 2), "gaussians": len(params["means"]), "views": n,
         "held_out_ids": [ids[i] for i in hold], "minutes": round((time.time() - t_start) / 60, 1),
         "cams": a.cams, "iters": a.iters, "pose_opt": a.pose_opt, "masked_fraction": round(float(1 - mask.mean()), 3)}
    if a.pose_opt:
        d = pose_delta.detach().cpu().numpy()
        m["pose_corr_mm_median"] = round(float(np.median(np.linalg.norm(d[train, 3:], axis=1)) * 1000), 1)
        m["pose_corr_deg_median"] = round(float(np.degrees(np.median(np.linalg.norm(d[train, :3], axis=1)))), 2)
    json.dump(m, open(out / "metrics.json", "w"), indent=1)
    print(json.dumps(m))


if __name__ == "__main__":
    main()
