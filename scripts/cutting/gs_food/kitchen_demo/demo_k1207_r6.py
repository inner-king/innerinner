# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D food (MPM particles as Gaussians, skin fit r3d, causal binding), the ElRobot arm and the knife, drawn on a
teammate's 3DGS kitchen (k1207) from three cameras, CPU only.

Versions r1-r6 (kept in docs/gs_food_kitchen_demo_r1/README.md): r1 food + box knife on the kitchen; r2 + the arm
from the URDF meshes posed by FK and a stand-in pedestal; r3 + soft shadows from one light taken from the kitchen's
env map; r4 + any episode of the v2 s0 run (--ep); r5 + the sim's own knife model (v5b visual meshes and textures)
as metal discs that reflect the env map; r6 + the skin fit moved into each episode's food placement (the fit is in
episode 0's world frame, so r4 and r5 drew a second, misplaced skin over episodes 1-4). This file is r6.

Everything is Gaussians: the kitchen (1.83 M, SH degree 1, k1207_sfm.ply) is rendered once per fixed camera (per
tick for the wrist); food, knife, arm and pedestal per tick, composited over the kitchen with their own alpha.
Placement: our sim world -> k1207 frame by one rigid map (minus our robot base's yaw; our tofu spot on the board
top goes to the real tofu spot). Our robot stands on a 15 cm pedestal, the real one on the counter.

Inputs (read under $SIMFOUNDRY_LOGS, which must be set): the task D prototype run (render_gs_food_2026-12/proto_r1:
episodes ep_v2_s0*, particle replays particles_v2_s0*_cuda.npz, fit result, causal timing, photo inventories), the
teammate's Drive download (gs_synth_drive_20261211/gs_synth: gaussian/k1207_sfm.{ply,json}, assets/_assets/
{surf.npz, views.json, env.hdr}) and the knife triangles (KNIFE_TRIS, made by extract_knife_usd.py).

usage: python -I demo_k1207_r6.py --ep K --out DIR [--ticks T ...] [--views top oblique wrist]
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

GSF = Path(__file__).resolve().parents[1]   # scripts/cutting/gs_food
sys.path.insert(0, str(GSF))
import gs_food_r1 as G  # noqa: E402  (puts the repository on sys.path)
import render_r1 as R  # noqa: E402
import splat_cpu_r1 as SP  # noqa: E402

LOGS = os.environ["SIMFOUNDRY_LOGS"]
PROTO = Path(LOGS) / "render_gs_food_2026-12/proto_r1"
DL = Path(LOGS) / "gs_synth_drive_20261211/gs_synth"
KNIFE_TRIS = Path(os.environ.get("KNIFE_TRIS", str(Path(LOGS) / "gs_synth_drive_20261211/demo_r5/knife_v5b_visual_tris.npz")))
C0, C1 = 0.28209479177387814, 0.4886025119029199
TOFU_K = np.array([0.18, 0.24])   # real tofu centre in the k1207 frame (scenario 01d note: kitchen (0.18, 0.24))


def load_kitchen():
    p = DL / "gaussian/k1207_sfm.ply"
    f = open(p, "rb"); hdr = []
    while True:
        line = f.readline().decode("ascii").strip(); hdr.append(line)
        if line == "end_header":
            break
    n = int([h for h in hdr if h.startswith("element vertex")][0].split()[-1])
    props = [h.split()[-1] for h in hdr if h.startswith("property")]
    a = np.fromfile(f, dtype="<f4", count=n * len(props)).reshape(n, len(props))
    ix = {k: i for i, k in enumerate(props)}
    M = np.array(json.loads((DL / "gaussian/k1207_sfm.json").read_text())["M_base_file"], float)
    xyz = a[:, [ix["x"], ix["y"], ix["z"]]].astype(np.float64)
    q = a[:, [ix["rot_0"], ix["rot_1"], ix["rot_2"], ix["rot_3"]]].astype(np.float64)  # w x y z
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    Rq = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
                   np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
                   np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)
    s = np.exp(a[:, [ix["scale_0"], ix["scale_1"], ix["scale_2"]]].astype(np.float64))
    RS = (M[:3, :3] @ Rq) * s[:, None, :]
    dc = a[:, [ix["f_dc_0"], ix["f_dc_1"], ix["f_dc_2"]]].astype(np.float64)
    rest = a[:, [ix[f"f_rest_{i}"] for i in range(9)]].astype(np.float64).reshape(n, 3, 3)  # (channel, coeff)
    opa = 1 / (1 + np.exp(-a[:, ix["opacity"]].astype(np.float64)))
    return dict(M=M, xyz_file=xyz, means=xyz @ M[:3, :3].T + M[:3, 3], RS=RS, dc=dc, rest=rest, opa=opa)


def kitchen_colours(kit, sel, cam_pos_k):
    """SH degree 1 colour towards the camera, in the file frame (sRGB as trained)."""
    M = kit["M"]
    cam_f = M[:3, :3].T @ (cam_pos_k - M[:3, 3])
    d = kit["xyz_file"][sel] - cam_f; d /= np.linalg.norm(d, axis=1, keepdims=True)
    sh = kit["rest"][sel]
    c = 0.5 + C0 * kit["dc"][sel] + C1 * (-d[:, 1:2] * sh[:, :, 0] + d[:, 2:3] * sh[:, :, 1] - d[:, 0:1] * sh[:, :, 2])
    return np.clip(c, 0, 1)


def cull(kit, K, Tcv, W, H, margin=0.15):
    Rw, t = Tcv[:3, :3], Tcv[:3, 3]
    p = (kit["means"] - t) @ Rw
    z = p[:, 2]
    ok = z > 0.03
    u = K[0, 0] * p[:, 0] / np.maximum(z, 1e-6) + K[0, 2]; v = K[1, 1] * p[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok &= (u > -margin * W) & (u < (1 + margin) * W) & (v > -margin * H) & (v < (1 + margin) * H) & (kit["opa"] > 1 / 255)
    return np.nonzero(ok)[0]


def render_kitchen(kit, K, Tcv, W, H):
    sel = cull(kit, K, Tcv, W, H)
    RS = kit["RS"][sel]
    covs = RS @ RS.transpose(0, 2, 1)
    cols = kitchen_colours(kit, sel, Tcv[:3, 3])
    img, al, dep = SP.render(kit["means"][sel], covs, cols, kit["opa"][sel], K, Tcv, W, H)
    return img + (1 - al[..., None]) * 0.5, len(sel), dep


def pixel_points(K, Tcv, dep):
    """World point of every pixel from the kitchen's expected depth (camera z)."""
    H, W = dep.shape
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * dep, (v - K[1, 2]) / K[1, 1] * dep, dep], -1)
    return pc @ Tcv[:3, :3].T + Tcv[:3, 3]


# r3 shadows: one soft light from the upper hemisphere's luminance-weighted mean direction of the teammate's env.hdr
# (k1207 frame; the map's brightest patch is unscanned white, not a lamp, so it is not used), a near-orthographic light
# camera 8 m away (1 mm per pixel at the food), the occluders' alpha blurred by 4 mm, strength 0.5 on the kitchen only.
L_DIR = np.array([-0.052, -0.28, 0.958]); L_DIR /= np.linalg.norm(L_DIR)
SH_STRENGTH, SH_BLUR_PX, LW = 0.5, 4.0, 1000


def light_map(M_, C_, op_, TL, KL):
    import cv2
    _, aL, dL = SP.render(M_, C_, np.ones((len(M_), 3)), op_, KL, TL, LW, LW)
    aLb = cv2.GaussianBlur(aL, (0, 0), SH_BLUR_PX)
    dz = np.where(aL > 0.05, dL, 1e9).astype(np.float32)
    dz = cv2.erode(dz, np.ones((21, 21), np.uint8))   # the occluder depth also covers the blurred penumbra
    return aLb.astype(np.float32), dz


def shadow_on(back, Xw, TL, KL, aLb, dz):
    import cv2
    p = (Xw - TL[:3, 3]) @ TL[:3, :3]
    z = np.maximum(p[..., 2], 1e-6)
    u = (KL[0, 0] * p[..., 0] / z + KL[0, 2] - 0.5).astype(np.float32); v = (KL[1, 1] * p[..., 1] / z + KL[1, 2] - 0.5).astype(np.float32)
    a = cv2.remap(aLb, u, v, cv2.INTER_LINEAR, borderValue=0.0)
    d = cv2.remap(dz, u, v, cv2.INTER_NEAREST, borderValue=1e9)
    a = np.where(p[..., 2] > d + 0.004, a, 0.0)        # only what lies behind an occluder, seen from the light
    lin = G.srgb_to_linear(np.clip(back, 0, 1)) * (1 - SH_STRENGTH * a)[..., None]
    return G.linear_to_srgb(lin)


def look_at(eye, target, up=(0, 0, 1)):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    zc = target - eye; zc /= np.linalg.norm(zc)
    xc = np.cross(zc, up); xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = xc, yc, zc, eye
    return T


def fisheye_map(K_out, dist, W, H, f_pin):
    """Pixel map from the fisheye image (OpenCV fisheye k1 k2) to a centred pinhole canvas of focal f_pin."""
    k1, k2 = dist[0], dist[1]
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    xd = (u - K_out[0, 2]) / K_out[0, 0]; yd = (v - K_out[1, 2]) / K_out[1, 1]
    rd = np.hypot(xd, yd)
    th = rd.copy()
    for _ in range(30):   # theta_d = theta (1 + k1 theta^2 + k2 theta^4)
        f = th * (1 + k1 * th ** 2 + k2 * th ** 4) - rd
        df = 1 + 3 * k1 * th ** 2 + 5 * k2 * th ** 4
        th -= f / df
    s = np.where(rd > 1e-9, np.tan(th) / np.maximum(rd, 1e-9), 1.0)
    return xd * s * f_pin, yd * s * f_pin


def disc_cov(n, s_t, s_n):
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    a = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1, axis=1, keepdims=True); t2 = np.cross(n, t1)
    Rm = np.stack([t1, t2, n], 2)
    return Rm @ np.diag([s_t ** 2, s_t ** 2, s_n ** 2]) @ Rm.transpose(0, 2, 1)


def sample_arm():
    """Surface points, normals and albedo of every URDF link mesh, in the link frame (white print, black servos)."""
    import os, trimesh
    sys.path.insert(0, str(GSF.parents[1] / "elrobot" / "twoarm"))
    import elrobot_kin as EKN
    rbk = EKN.Robot(); udir = os.path.dirname(str(EKN.URDF))
    np.random.seed(0)
    arm = []
    for name, L in rbk.links.items():
        if not L.get("mesh"):
            continue
        m = trimesh.load(os.path.join(udir, L["mesh"]), force="mesh")
        m.apply_scale(float(L["mesh_scale"][0]))
        m.apply_transform(EKN.tf(EKN.rpy_matrix(*L["mesh_rpy"]), L["mesh_xyz"]))
        cnt = max(300, int(1.5 * m.area / 0.0019 ** 2))
        pts, fi = trimesh.sample.sample_surface(m, cnt)
        col = [0.025, 0.025, 0.028] if name.startswith("ST3215") else [0.72, 0.72, 0.70]
        arm.append((name, np.asarray(pts), np.asarray(m.face_normals[fi]), np.tile(col, (len(pts), 1))))
    return rbk, arm


def pedestal_points(z_top):
    """Our sim's pedestal as a stand-in box under the robot base (base frame; base footprint + 1 cm, counter to base)."""
    x0, x1, y0, y1, z0, z1 = -0.06, 0.06, -0.021, 0.067, -z_top, 0.0
    g = 0.002
    out_p, out_n = [], []
    xs_, ys_, zs_ = np.arange(x0, x1, g), np.arange(y0, y1, g), np.arange(z0, z1, g)
    for xv, nx in ((x0, -1), (x1, 1)):
        Y, Z = np.meshgrid(ys_, zs_); out_p.append(np.stack([np.full(Y.size, xv), Y.ravel(), Z.ravel()], 1)); out_n.append(np.tile([nx, 0, 0], (Y.size, 1)))
    for yv, ny in ((y0, -1), (y1, 1)):
        X, Z = np.meshgrid(xs_, zs_); out_p.append(np.stack([X.ravel(), np.full(X.size, yv), Z.ravel()], 1)); out_n.append(np.tile([0, ny, 0], (X.size, 1)))
    X, Y = np.meshgrid(xs_, ys_); out_p.append(np.stack([X.ravel(), Y.ravel(), np.full(X.size, z1 - 0.0005)], 1)); out_n.append(np.tile([0, 0, 1], (X.size, 1)))
    return np.concatenate(out_p), np.concatenate(out_n).astype(float)


def fit_for_episode(fit_path, W_ep, out_dir):
    """The skin fit (fit_result_r3d) for this episode's food placement.

    The fit's disc rest positions and covariances are in episode 0's world frame (fit on episode 0's rest state).
    Every episode of the v2 s0 run has the same particles in the solver's frame (x0_sim) and its own placement W, so
    the map from episode 0's world to this episode's world is W_ep @ inv(W_0). Episode 0 gets its file unchanged.
    """
    W0 = R.rest_state(PROTO / "ep_v2_s0", "ep_00000")["W"]
    T = np.asarray(W_ep, float) @ np.linalg.inv(np.asarray(W0, float))
    if np.allclose(T, np.eye(4), atol=1e-12):
        return fit_path
    f = dict(np.load(fit_path))
    Rm = T[:3, :3]
    assert abs(np.linalg.det(Rm) - 1.0) < 1e-6, "placement is not a rotation"
    f["disc_s0"] = f["disc_s0"] @ Rm.T + T[:3, 3]
    f["disc_cov"] = np.einsum("ij,njk,lk->nil", Rm, f["disc_cov"], Rm)
    out = Path(out_dir) / "fit_result_r3d_this_episode.npz"
    np.savez(out, **f)
    return out


def knife_model(npz, half_length, spacing=0.0005):
    """Surface samples of the knife's visual meshes: points and outward normals (MPM knife frame), linear albedo from
    the textures, and a roughness per part (blade 0.2, handle and bolster 0.3)."""
    import cv2
    z = np.load(npz); info = json.loads(str(z["info"]))
    rng = np.random.default_rng(0)
    P_, N_, A_, Rg = [], [], [], []
    for name in ("blade", "bolster", "handle"):
        P = z[f"{name}_P"]; T = z[f"{name}_T"]; UV = z[f"{name}_UV"]
        tri = P[T]; cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); area = 0.5 * np.linalg.norm(cr, axis=1)
        n = int(area.sum() / spacing ** 2)
        f = rng.choice(len(T), n, p=area / area.sum())
        r1, r2 = rng.random(n), rng.random(n); s1 = np.sqrt(r1)
        b = np.stack([1 - s1, s1 * (1 - r2), s1 * r2], 1)
        pts = np.einsum("nk,nkd->nd", b, tri[f]); nrm = cr[f] / np.maximum(2 * area[f], 1e-12)[:, None]
        # outward: away from the part's own centre line (the blade is a thin closed wedge, the handle a closed bar)
        c = P.mean(0); sgn = np.sign(((pts - c) * nrm).sum(1)); sgn[sgn == 0] = 1; nrm *= sgn[:, None]
        uv = np.einsum("nk,nkd->nd", b, UV[f])
        img = cv2.imread(info[name]["texture"], cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255
        h_, w_ = img.shape[:2]
        x = np.clip((uv[:, 0] % 1.0) * w_, 0, w_ - 1).astype(int); y = np.clip((1 - uv[:, 1] % 1.0) * h_, 0, h_ - 1).astype(int)
        P_.append(pts); N_.append(nrm); A_.append(G.srgb_to_linear(img[y, x])); Rg.append(np.full(n, 0.2 if name == "blade" else 0.3))
        print(json.dumps({"knife_part": name, "n": n, "area_cm2": round(area.sum() * 1e4, 1)}), flush=True)
    P = np.concatenate(P_) - np.array([half_length, 0, 0])
    return P, np.concatenate(N_), np.concatenate(A_), np.concatenate(Rg)


def load_env(path):
    """The teammate's equirect env map (k1207 frame: azimuth from +x counter-clockwise, elevation up), linear, blurred
    into a reflection lobe for brushed steel and downsampled."""
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32)
    small = cv2.resize(im, (512, 256), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (0, 0), 4.0)   # ~2.8 deg per px -> ~11 deg lobe


def metal_colors(X, n, alb, rough, eye, env):
    """Metal: albedo x the env map in the mirror direction (no diffuse term); the lobe width comes from load_env."""
    v = X - eye; v /= np.linalg.norm(v, axis=1, keepdims=True)
    r = v - 2 * (v * n).sum(1, keepdims=True) * n
    H, W = env.shape[:2]
    th = np.arctan2(r[:, 1], r[:, 0]); ph = np.arcsin(np.clip(r[:, 2], -1, 1))
    x = ((th + np.pi) / (2 * np.pi) * W - 0.5).astype(int) % W; y = np.clip(((np.pi / 2 - ph) / np.pi * H - 0.5).astype(int), 0, H - 1)
    return alb * env[y, x]


def field_schedule_matched(CB, pieces, began):
    """CB.field_schedule, but a begun cut that split nothing in the replay is dropped: each group change takes the
    latest cut that began at or before it. The GPU replay can leave a cut unfinished where the episode finished it
    (ep 1: two cuts began, one split), and the render must follow the replay's particles."""
    pc = np.asarray(pieces)
    changes = [k for k in range(1, len(pc)) if not np.array_equal(pc[k], pc[k - 1])]
    kept = []
    for c in changes:
        cand = [b for b in began if b <= c and b not in kept]
        if not cand:
            raise ValueError(f"group change at tick {c} with no cut begun before it")
        kept.append(max(cand))
    if len(kept) < len(began):
        print(json.dumps({"cuts_begun": list(map(int, began)), "cuts_split_in_replay": kept}), flush=True)
    return CB.field_schedule(pieces, kept)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, nargs="+", default=[-1])
    ap.add_argument("--views", nargs="+", default=["top", "oblique", "wrist"])
    ap.add_argument("--scale", type=float, default=0.5, help="output size / 1280x720 (top, oblique)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ep", type=int, default=0, help="episode of the v2 s0 run (0 = ep_v2_s0, k = ep_v2_s0_e<k>)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    from PIL import Image
    import cv2
    import causal_bind_r1 as CB
    import gs_food_dense_r1 as GD
    import skin_fit_r1 as SFT
    import skin_floor_r1 as FLR
    import cams_r1
    from simfoundry.cutting import food_albedo as FA
    import elrobot_knife as EK

    EPK = a.ep
    EPN = f"ep_{EPK:05d}"
    ep = PROTO / ("ep_v2_s0" if EPK == 0 else f"ep_v2_s0_e{EPK}")
    rs = R.rest_state(ep, EPN)
    args = rs["args"]; material = args["material"]
    W_ = rs["W"]; x0w = rs["x0_sim"] @ W_[:3, :3].T + W_[:3, 3]
    h = float(args["dx"]) / 2
    P = np.load(PROTO / ("particles_v2_s0_cuda.npz" if EPK == 0 else f"particles_v2_s0_e{EPK}_cuda.npz"))
    xs, Fs, pieces = P["x"], P["F_world"], P["piece"]
    final_piece = pieces[-1]
    tex, canon, _ = R.source_texture(rs, Path(LOGS + "/final_veg/yt/runs/Data/lidar_kitchen_f20293_da3_r1/s8_pose/canonical_mesh/iter_3.glb"),
                                     Path(LOGS + "/onearm_dice_policy/veg_cucumber_mesh_r1/cucumber_b_recon_end60_high.obj"))
    albedo = FA.material_albedo(x0w, rs["skin"], material)
    skin_rgb = np.asarray(FA.food_colors(material)[0], float)
    Gs = G.FoodGaussians(x0w, h, albedo, rs["food_ep"], tex, canon, final_piece, skin_rgb)
    from scipy.spatial import cKDTree
    skin = rs["skin"] & (cKDTree(Gs.s0).query(x0w)[0] < 1.5 * h)
    xsec = np.load(PROTO.parent / "inventory_r2/slice_appearance_r2.npz")
    Gs.alb_in, _ = G.cross_section_albedo(x0w, skin, xsec)
    board_photo = np.load(PROTO.parent / "inventory_r2/photo_board_r2.npz")["board_lin"]
    Gs = GD.DenseFoodGaussians(Gs, final_piece)
    Gs.alb_in, _ = GD.cross_section_albedo_at(Gs.X0, x0w, skin, xsec, Gs.parent)
    Gs.photo_in = Gs.alb_in.copy(); Gs.photo_board = board_photo
    FLR.floor_rule(Gs, rs["food_ep"], final_piece, (x0w, skin, xsec), k=2.0)
    SFT.apply_fit(Gs, fit_for_episode(PROTO / "fit/run_pkg_r3/out/fit_result_r3d.npz", rs["W"], a.out), final_piece)
    sched, _ = field_schedule_matched(CB, pieces, CB.load_began(Path(__file__).resolve().parent / f"cut_timing/cut_timing_ep{EPK}.json"))
    binder = CB.CausalBinder(Gs, sched)
    geom = EK.get(args["knife"])["mpm"]["geometry"]
    kp_old = R.knife_points(geom, n_u=320, n_w=90)
    # close the handle into a box (top, bottom and end faces) and give the blade a spine face, so the knife does not
    # read as separate lines when seen from above or edge-on
    hl, Hk, Lh = geom.half_length, geom.height, geom.handle_length
    uu, yy = np.meshgrid(np.linspace(-hl - Lh, -hl, 220), np.linspace(-0.008, 0.008, 24))
    extra = [np.stack([uu.ravel(), yy.ravel(), np.full(uu.size, w_)], 1) for w_ in (0.005, Hk * 0.8)]
    yy2, ww2 = np.meshgrid(np.linspace(-0.008, 0.008, 24), np.linspace(0.005, Hk * 0.8, 70))
    extra += [np.stack([np.full(yy2.size, -hl - Lh), yy2.ravel(), ww2.ravel()], 1)]
    us, ys = np.meshgrid(np.linspace(-hl, hl, 320), np.linspace(-geom.spine_thickness / 2, geom.spine_thickness / 2, 3))
    extra += [np.stack([us.ravel(), ys.ravel(), np.full(us.size, Hk)], 1)]
    # r5: the knife the sim draws (knife_v5b_visual_tris.npz, extract_knife_usd.py), link frame -> MPM knife frame:
    # the link sits 80 mm (half_length) back along the knife's x from the MPM frame (memory: hull = commanded @ Tx(-hl))
    kp, kn, kalb, krough = knife_model(KNIFE_TRIS, geom.half_length)
    kcov0 = disc_cov(kn, 0.00045, 0.00008)
    env_lin = load_env(DL / "assets/_assets/env.hdr")
    tick_step = P["tick_step"].astype(int); knife_world = P["knife_world"]

    # sim world -> k1207 frame
    base = _base = json.loads(Path(_lit_path(args["robot_base_json"])).read_text())
    yaw = float(base["yaw_rad"]); spot = np.asarray(base["tofu_spot"]["check_world"]["xy_m"], float)
    board_top_sim = float(base["board_top_m"])
    surf = np.load(DL / "assets/_assets/surf.npz")
    i, j = ((TOFU_K - surf["lo"]) / float(surf["c"])).astype(int)
    win = surf["H"][i - 7:i + 8, j - 7:j + 8][surf["keep"][i - 7:i + 8, j - 7:j + 8]]
    board_top_k = float(np.median(win))
    c, s = np.cos(-yaw), np.sin(-yaw)
    Rk = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    tk = np.r_[TOFU_K, board_top_k] - Rk @ np.r_[spot, board_top_sim]
    Tsk = np.eye(4); Tsk[:3, :3] = Rk; Tsk[:3, 3] = tk

    # r2: the arm (FK from the episode's joint state) and the pedestal, both straight into the k1207 frame
    from scipy.spatial.transform import Rotation as Rot
    z_ep = np.load(ep / f"{EPN}.npz")
    epj = json.loads((ep / f"{EPN}.json").read_text())
    rob = json.loads((ep / "setup.json").read_text())["scene_changes"]["robot"]
    Bw = np.eye(4); Bw[:3, :3] = Rot.from_euler("z", rob["base_yaw_rad"]).as_matrix(); Bw[:3, 3] = rob["base_pos_m"]
    BK = Tsk @ Bw
    gear = float(json.loads((ep / "setup.json").read_text())["elrobot"]["drives"]["gear_closed_rad"])
    rbk, arm = sample_arm()
    Lk = np.array([0.25, -0.2, 0.95]); Lk /= np.linalg.norm(Lk)
    pp, pn = pedestal_points(float(rob["base_pos_m"][2]))
    ped_m = pp @ BK[:3, :3].T + BK[:3, 3]; ped_n = pn @ BK[:3, :3].T
    ped_c = np.tile([0.30, 0.30, 0.31], (len(pp), 1)) * (0.4 + 0.6 * np.clip(ped_n @ Lk, 0, 1))[:, None]
    ped_cov = disc_cov(ped_n, 0.0013, 0.0003)

    c0 = np.r_[TOFU_K, board_top_k]
    TL = look_at(c0 + 8.0 * L_DIR, c0)
    KL = np.array([[8000.0, 0, LW / 2], [0, 8000.0, LW / 2], [0, 0, 1]])

    kit = load_kitchen()
    # board colour next to the food spot in the k1207 splat (DC only), linear, against the photo's board
    near = (np.linalg.norm(kit["means"][:, :2] - TOFU_K, axis=1) < 0.06) & (np.abs(kit["means"][:, 2] - board_top_k) < 0.006) & (kit["opa"] > 0.5)
    board_k = np.median(np.clip(0.5 + C0 * kit["dc"][near], 0, 1), 0)
    kb = G.srgb_to_linear(board_k) / board_photo
    meta = dict(board_top_k=board_top_k, board_top_sim=board_top_sim, yaw=yaw, Tsk=Tsk.round(6).tolist(), n_kitchen=len(kit["opa"]),
                n_board_gauss=int(near.sum()), board_k_srgb=board_k.round(4).tolist(), kb=kb.round(4).tolist(), t_setup_s=round(time.time() - t0, 1))
    print(json.dumps(meta), flush=True)

    # cameras (OpenCV axes, camera -> k1207)
    views = json.loads((DL / "assets/_assets/views.json").read_text())
    sc = a.scale
    Wv, Hv = int(1280 * sc), int(720 * sc)
    cams = {}
    if "top" in a.views:
        tv = views["top"]; Kf = np.array(tv["K"], float) * np.array([[sc], [sc], [1]])
        f_pin = Kf[0, 0]
        mx, my = fisheye_map(Kf, tv["dist"], Wv, Hv, f_pin)
        Wc, Hc = int(2 * np.abs(mx).max()) + 8, int(2 * np.abs(my).max()) + 8
        Kc = np.array([[f_pin, 0, Wc / 2], [0, f_pin, Hc / 2], [0, 0, 1]])
        cams["top"] = dict(K=Kc, T=np.array(tv["T_base_cam"], float), W=Wc, H=Hc,
                           remap=((mx + Wc / 2 - 0.5).astype(np.float32), (my + Hc / 2 - 0.5).astype(np.float32)))
    if "oblique" in a.views:
        ov = views["oblique"]
        f_o = 0.5 * Hv / np.tan(np.radians(ov["vfov"]) / 2)
        cams["oblique"] = dict(K=np.array([[f_o, 0, Wv / 2], [0, f_o, Hv / 2], [0, 0, 1]]),
                               T=look_at(ov["eye"], [TOFU_K[0] - 0.02, TOFU_K[1] - 0.01, board_top_k + 0.01]), W=Wv, H=Hv)
    wr = None
    if "wrist" in a.views:
        _, wr = cams_r1.load(str(ep / "setup.json"), str(ep / f"{EPN}.npz"))

    bg = {}
    for name, cm in cams.items():
        t1 = time.time()
        bg[name], n, dk = render_kitchen(kit, cm["K"], cm["T"], cm["W"], cm["H"])
        cm["X"] = pixel_points(cm["K"], cm["T"], dk)
        print(json.dumps({"kitchen": name, "n": n, "s": round(time.time() - t1, 1)}), flush=True)
        Image.fromarray((np.clip(_finish(bg[name], cm), 0, 1) * 255 + 0.5).astype(np.uint8)).save(a.out / f"kitchen_{name}.png")

    ticks = range(len(xs)) if a.ticks == [-1] else a.ticks
    rows = []
    # camera record for the dataset: k1207 frame (= the teammate's robot-base frame), OpenCV axes, camera -> world
    cam_rec = {}
    if "top" in a.views:
        cam_rec["top_K_fisheye"] = Kf; cam_rec["top_dist"] = np.asarray(views["top"]["dist"], float)
        cam_rec["top_T_world_cam"] = cams["top"]["T"]; cam_rec["top_size"] = np.array([Wv, Hv])
    if "oblique" in a.views:
        cam_rec["oblique_K"] = cams["oblique"]["K"]; cam_rec["oblique_T_world_cam"] = cams["oblique"]["T"]
        cam_rec["oblique_size"] = np.array([Wv, Hv])
    wr_K, wr_T, wr_tick = [], [], []
    for k in ticks:
        t1 = time.time()
        binder.set_tick(k)
        x = np.asarray(xs[k], float); F = np.asarray(Fs[k], float)
        means, covs, cols, opa = Gs.at(x, F)
        cols = cols * R.shade(Gs, Gs.n_in)[:, None]
        colsO = kb * cols
        colsO[:Gs.n_in] = kb * Gs.per_gauss(Gs.photo_in)
        Kw = knife_world[tick_step[k]]
        kX = kp @ Kw[:3, :3].T + Kw[:3, 3]
        kcov = np.einsum("ij,njk,lk->nil", Kw[:3, :3], kcov0, Kw[:3, :3])
        knK = kn @ (Rk @ Kw[:3, :3]).T                     # knife normals in the k1207 frame
        kcol = np.tile([0.5, 0.5, 0.5], (len(kX), 1))     # replaced per view (reflection)
        ks = len(means); ke = ks + len(kX)
        M_ = np.concatenate([means, kX]) @ Rk.T + tk
        C_ = np.einsum("ij,njk,lk->nil", Rk, np.concatenate([covs, kcov]), Rk)
        col_ = np.concatenate([colsO, kcol]); op_ = np.concatenate([opa, np.full(len(kX), 0.95)])
        st = z_ep["state"][k]
        qd = {f"rev_motor_0{i + 1}": float(st[i]) for i in range(7)}; qd["rev_motor_08"] = gear
        Tl, _ = rbk.fk(qd)
        Am, An, Ac = [], [], []
        for nm, pts, nrm, col in arm:
            Tw = BK @ Tl[nm]
            Am.append(pts @ Tw[:3, :3].T + Tw[:3, 3]); An.append(nrm @ Tw[:3, :3].T); Ac.append(col)
        Am, An, Ac = np.concatenate(Am), np.concatenate(An), np.concatenate(Ac)
        Ac = Ac * (0.45 + 0.55 * np.abs(An @ Lk))[:, None]   # two-sided: the meshes have inner faces
        M_ = np.concatenate([M_, Am, ped_m]); C_ = np.concatenate([C_, disc_cov(An, 0.0017, 0.0004), ped_cov])
        col_ = np.concatenate([col_, Ac, ped_c]); op_ = np.concatenate([op_, np.full(len(Am) + len(ped_m), 0.98)])
        aLb, dz = light_map(M_, C_, op_, TL, KL)
        for name in a.views:
            if name == "wrist":
                cw = wr[k]
                Kc, Tcv = cw.K_cv()
                Tcv = Tsk @ Tcv
                cm = dict(K=Kc, T=Tcv, W=cw.W, H=cw.H)
                wr_K.append(Kc); wr_T.append(Tcv); wr_tick.append(k); cam_rec["wrist_size"] = np.array([cw.W, cw.H])
                back, _, dk = render_kitchen(kit, Kc, Tcv, cw.W, cw.H)
                cm["X"] = pixel_points(Kc, Tcv, dk)
            else:
                cm = cams[name]; back = bg[name]
            back = shadow_on(back, cm["X"], TL, KL, aLb, dz)
            keep = slice(None)
            if name == "wrist":   # the camera sits on the gripper: drop what is closer than 3 cm (its own mount)
                zc = (M_ - cm["T"][:3, 3]) @ cm["T"][:3, 2]
                keep = zc > 0.03
            col_v = col_.copy()
            col_v[ks:ke] = metal_colors(M_[ks:ke], knK, kalb, krough, cm["T"][:3, 3], env_lin)
            rgb, al, _ = SP.render(M_[keep], C_[keep], col_v[keep], op_[keep], cm["K"], cm["T"], cm["W"], cm["H"])
            fg = G.linear_to_srgb(rgb / np.maximum(al[..., None], 1e-6))
            out = fg * al[..., None] + back * (1 - al[..., None])
            out = _finish(out, cm)
            Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)).save(a.out / f"{name}_t{k:03d}.png")
        rows.append(dict(tick=k, s=round(time.time() - t1, 1)))
        print(json.dumps(rows[-1]), flush=True)
    meta.update(rows=rows, t_total_s=round(time.time() - t0, 1), ep=EPK)
    if wr_T:
        cam_rec.update(wrist_K=np.array(wr_K), wrist_T_world_cam=np.array(wr_T), wrist_tick=np.array(wr_tick))
    np.savez(a.out / "cameras.npz", **cam_rec)
    (a.out / "demo_meta.json").write_text(json.dumps(meta, indent=1))


def _finish(img, cm):
    import cv2
    if "remap" in cm:
        return cv2.remap(img.astype(np.float32), cm["remap"][0], cm["remap"][1], cv2.INTER_LINEAR, borderValue=(0.5, 0.5, 0.5))
    return img


def _lit_path(p):
    return p if Path(p).exists() else p


if __name__ == "__main__":
    main()
