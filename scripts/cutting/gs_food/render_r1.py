# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D prototype r1: re-draw a recorded episode's food as Gaussians bound to its MPM particles, CPU only.

For each requested tick, the runner's own camera frame (top 304x224, wrist 224x224) gets its food replaced:
the v2 food pixels are inpainted away, then the Gaussians are composited over, behind the knife where the
knife is closer. Exposure: one scalar per camera, fitted between the recorded frame and the same renderer's
drawing of the v2 points (so D and its baseline share the calibration).

usage: render_r1.py --episode DIR [--particles NPZ] --ticks 129 [...] --out DIR [--texture-src MESH] [--material NAME]
  Without --particles only the last tick can be drawn (final_x_world, F = I).
"""
import argparse, ast, json, math, os, sys, time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gs_food_r1 as G  # noqa: E402  (puts the runner tree on sys.path)
import cams_r1  # noqa: E402
import splat_cpu_r1 as SP  # noqa: E402


def _lit(v):
    return ast.literal_eval(v) if isinstance(v, str) and v[:1] in "{[" else v


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rest_state(ep_dir, ep="ep_00000"):
    """The solver's rest particles, built the way the runner builds them (no stepping), and the world maps."""
    import warp as wp
    wp.config.quiet = True
    wp.init()
    from simfoundry.cutting.real2sim import fit_food, load_reconstruction
    from simfoundry.cutting.materials import PRESETS
    from simfoundry.cutting.mpm import MPMCuttingSim, SimConfig
    import elrobot_knife as EK
    from PIL import Image
    setup = json.loads((ep_dir / "setup.json").read_text()); a = _lit(setup["args"])
    rec = load_reconstruction(Path(a["scene"]))
    fitted = fit_food(rec, Image.open(a["photo"]).size, board=a["fit_support"], shape=a["food_shape"],
                      fit=not a["no_photo_fit"])
    place = fitted.placement
    sim = MPMCuttingSim(PRESETS[a["material"]], place.block_size, knife=EK.get(a["knife"])["mpm"]["geometry"],
                        config=SimConfig(dx=a["dx"]), device="cpu",
                        inside=None if a["food_shape"] == "box" else place.inside)
    z = np.load(ep_dir / f"{ep}.npz")
    blk = z["block"].astype(float)
    W = np.eye(4); W[:3, :3] = rz(blk[3])
    W[:3, 3] = blk[:3] - W[:3, :3] @ (0.5 * (sim.block_min + sim.block_max))
    S_rec = place.sim_from_world(sim.block_min)                          # reconstruction world -> solver
    food_sim = place.local_mesh.copy(); food_sim.vertices = food_sim.vertices + np.asarray(sim.block_min)
    food_ep = food_sim.copy(); food_ep.apply_transform(W)
    return dict(args=a, setup=setup, rec=rec, fitted=fitted, sim=sim, W=W, S_rec=S_rec, food_ep=food_ep,
                x0_sim=np.asarray(sim.x0, float), skin=np.asarray(sim.skin, bool), h=float(a["dx"]) / sim.config.particles_per_axis
                if hasattr(sim, "config") else float(a["dx"]) / 2)


def source_texture(rs, texture_src, frame_mesh=None):
    """The textured source mesh and the map from episode-world points into its frame.

    The scene's food OBJ (same vertex order as the loaded reconstruction mesh) is in the source mesh's frame;
    a similarity between the two vertex sets gives reconstruction-world <- source frame exactly.
    """
    import trimesh
    a = rs["args"]; food = rs["fitted"].food
    info = json.loads((Path(a["scene"]) / "s11_sim" / "scene_objects_info.json").read_text())
    ent = next(e for e in info.values() if e["name"] == food.name)
    obj = (Path(a["scene"]) / "s11_sim" / "objects" / ent["category"] / ent["model"] / "urdf" / "shape" / "visual"
           / f"{ent['category']}_{ent['model']}_link_textured_mesh.obj")
    file_v = np.asarray(trimesh.load(obj, process=False, force="mesh").vertices, float)
    s, R, t = G.similarity(file_v, np.asarray(food.mesh.vertices, float))
    resid = np.linalg.norm(s * file_v @ R.T + t - food.mesh.vertices, axis=1).max()
    rec_from_canon = np.eye(4); rec_from_canon[:3, :3] = s * R; rec_from_canon[:3, 3] = t
    if frame_mesh is not None:   # the scene's OBJ is the piece re-posed; frame_mesh is the piece in the texture's frame
        fv = np.asarray(trimesh.load(frame_mesh, process=False, force="mesh").vertices, float)
        s2, R2, t2 = G.similarity(file_v, fv)
        resid2 = np.linalg.norm(s2 * file_v @ R2.T + t2 - fv, axis=1).max()
        canon_from_file = np.eye(4); canon_from_file[:3, :3] = s2 * R2; canon_from_file[:3, 3] = t2
        rec_from_canon = rec_from_canon @ np.linalg.inv(canon_from_file)
        resid = max(resid, resid2)
    canon_from_ep = np.linalg.inv(rs["W"] @ rs["S_rec"] @ rec_from_canon)
    tex = trimesh.load(texture_src, force="mesh")
    return tex, canon_from_ep, dict(obj=str(obj), similarity_scale=float(s), similarity_resid_m=float(resid))


def knife_points(geom, n_u=640, n_w=180):  # ~0.25 mm apart: the wrist camera sees ~2 px/mm at 0.17 m
    """Points on both faces of the blade and on the handle, in the solver's knife frame (x edge, z spine, y normal)."""
    hl, H = geom.half_length, geom.height
    u = np.linspace(-hl, hl, n_u); w = np.linspace(0, H, n_w)
    U, Wm = np.meshgrid(u, w)
    pts = [np.stack([U.ravel(), np.full(U.size, s * geom.spine_thickness / 2), Wm.ravel()], 1) for s in (-1, 1)]
    uh = np.linspace(-hl - geom.handle_length, -hl, 220); wh = np.linspace(0.005, H * 0.8, 70)
    U, Wm = np.meshgrid(uh, wh)
    pts += [np.stack([U.ravel(), np.full(U.size, s * 0.008), Wm.ravel()], 1) for s in (-1, 1)]
    return np.concatenate(pts)


def zbuffer(cam, X, W, H):
    uv, z = cam.project(X)
    D = np.full((H, W), np.inf, np.float32)
    ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    ui, vi = uv[ok, 0].astype(int), uv[ok, 1].astype(int)
    np.minimum.at(D, (vi, ui), z[ok].astype(np.float32))
    import cv2
    return cv2.erode(D, np.ones((3, 3), np.uint8))  # min filter: close the gaps between samples


def splat(cam, means, covs, cols, opa, W, H, antialiased=True, sort_bias=None):
    K, Tcv = cam.K_cv()
    return SP.render(means, covs, cols, opa, K, Tcv, W, H, antialiased=antialiased, sort_bias=sort_bias)


def shade(G_, n_in):
    """Lambert from above (world +z) with a fill: skin discs by their deformed normals, inside Gaussians flat."""
    L = np.array([0.25, -0.2, 0.95]); L /= np.linalg.norm(L)
    s_skin = 0.45 + 0.55 * np.clip(np.abs(G_.normals @ L), 0, 1)
    return np.concatenate([np.full(n_in, 0.85), s_skin])


def interior_sort_bias(Gd):
    """skin r2 (GATES_proto_skin_r2_posthoc_ko.md): 2 sigma of a small interior Gaussian for every interior Gaussian,
    0 for the skin discs."""
    sg = float(np.sqrt(Gd.sub_cov0[0, 0]))
    return np.concatenate([np.full(Gd.n_in, 2.0 * sg), np.zeros(len(Gd.s0))])


def frame_food_mask(frame):
    """Food-coloured pixels of a recorded frame (HSV hue 35-170 deg, saturation >= 0.15): green skin and pale flesh,
    not the beige board, the pink counter or the white knife."""
    import cv2
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0].astype(float) * 2
    return (hue >= 35) & (hue <= 170) & (hsv[..., 1] >= 0.15 * 255)


def composite(frame, cam, Gs, x, F, knife_X, W, H, tone=None, remove_frame_food=False):
    """frame uint8 (H,W,3) -> (D composite, v2 stand-in alpha, D alpha, gain, knife mask)."""
    import cv2
    means, covs, cols, opa = Gs.at(x, F)
    cols = cols * shade(Gs, getattr(Gs, "n_in", len(x)))[:, None]   # dense: several interior Gaussians per particle
    sb = getattr(Gs, "sort_bias", None)   # skin r2: interior Gaussians sort behind the skin discs (ordering only)
    rgbD, aD, dD = splat(cam, means, covs, cols, opa, W, H, sort_bias=sb)
    pm, pc, pcol, po = Gs.points_v2(x)
    rgbP, aP, dP = splat(cam, pm, pc, pcol * 0.85, po, W, H, antialiased=False)  # USD points are solid discs
    kz = zbuffer(cam, knife_X, W, H)
    knife_front_D = (kz < dD - 0.001) & (aD > 0.01)
    knife_front_P = (kz < dP - 0.001) & (aP > 0.01)
    fr = frame.astype(np.float32) / 255.0
    lin = G.srgb_to_linear(fr)
    food = (aP > 0.9) & ~knife_front_P
    # exposure + tone: y = a x^g on the food pixels (one curve for all channels), fitted between the recorded
    # frame and this renderer's drawing of the v2 points; RTX's ACES compresses darks and brights differently,
    # so a single scale over-darkens the pale flesh
    # Two anchors, per channel: the median dark (skin) and bright (flesh) stand-in pixels against the frame's.
    # A pooled or binned pixel fit is pulled flat by the noise in x (measured 00:4x: wrist fit g ~1.0-1.1 while
    # the two group medians give g ~1.6); with one group only (no cut face in view), a scale with g = 1.
    xs_ = rgbP[food] / np.maximum(aP[food, None], 1e-6); ys_ = np.maximum(lin[food], 1e-4)
    if tone is not None:
        a_, g_ = tone[0], tone[1]
    else:
        g_, a_ = np.ones(3), np.ones(3)
        if len(xs_) > 30:
            Lx = xs_.mean(1); thr = 0.5 * (np.percentile(Lx, 5) + np.percentile(Lx, 95))
            lo, hi = Lx < thr, Lx >= thr
            if lo.sum() > 15 and hi.sum() > 15 and np.percentile(Lx, 95) > 2 * np.percentile(Lx, 5):
                x1, y1 = np.log(np.median(xs_[lo], 0)), np.log(np.median(ys_[lo], 0))
                x2, y2 = np.log(np.median(xs_[hi], 0)), np.log(np.median(ys_[hi], 0))
                # one exponent from luminance (two greenish anchors cannot say how white or orange will come out per
                # channel), per-channel scale kept within 15 % of grey (the light's warmth, not the food's hue)
                g1 = float(np.clip((y2.mean() - y1.mean()) / max(x2.mean() - x1.mean(), 1e-3), 0.5, 2.5))
                g_ = np.full(3, g1)
                a_ = np.exp(0.5 * ((y1 - g_ * x1) + (y2 - g_ * x2)))
                a_ = np.clip(a_, 0.85 * a_.mean(), 1.15 * a_.mean())
            else:
                a_ = np.median(ys_, 0) / np.maximum(np.median(xs_, 0), 1e-4)
    gain = (a_, g_)
    photo = getattr(Gs, "photo_in", None)
    if photo is not None:
        # r2b: interior colours are photo-space (the capture's own sRGB, already lit). Move them to this frame with
        # k = frame background / photo board (DESIGN_D_r2 section 4.2); everything else keeps r1's tone curve.
        if tone is not None and len(tone) > 2:
            k_ = np.asarray(tone[2], float)
        else:
            near = (aP > 0.05) | (aD > 0.05)
            ring = (cv2.dilate(near.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) & ~(cv2.dilate(near.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
            kz_ = zbuffer(cam, knife_X, W, H)
            ring &= ~(cv2.dilate(np.isfinite(kz_).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~frame_food_mask(frame)
            Lf = lin.mean(-1); ring &= (Lf > 0.15) & (Lf < 0.95)
            k_ = np.median(lin[ring], 0) / np.asarray(Gs.photo_board, float) if ring.sum() > 50 else np.ones(3)
        gain = (a_, g_, k_)
        n_in = getattr(Gs, "n_in", len(x))
        colsO = np.asarray(a_) * np.maximum(cols, 1e-6) ** np.asarray(g_)
        colsO[:n_in] = k_ * (Gs.per_gauss(photo) if hasattr(Gs, "per_gauss") else np.asarray(photo, float))
        msk = getattr(Gs, "photo_skin_mask", None)
        if msk is not None and len(msk) == n_in:   # r2c: particles under the skin take their nearest texture disc's colour, on the skin's tone curve
            colsO[:n_in][msk] = np.asarray(a_) * np.maximum(Gs.photo_skin_col[msk] * 0.85, 1e-6) ** np.asarray(g_)
        rgbO, aO, _ = splat(cam, means, covs, colsO, opa, W, H, sort_bias=sb)
    # remove the v2 food, keep the knife
    hole = (cv2.dilate((aP > 0.15).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~knife_front_P
    if remove_frame_food:   # positions from a replay drift from the recorded run after a cut: clear the recorded food too
        r = int(0.06 * W) | 1  # every food-coloured blob that reaches within ~6 % of the width of the drawn food
        roi = cv2.dilate(((aP > 0.05) | (aD > 0.05)).astype(np.uint8), np.ones((r, r), np.uint8)) > 0
        ff = frame_food_mask(frame)
        n_, lab = cv2.connectedComponents(ff.astype(np.uint8), connectivity=8)
        keep = np.unique(lab[roi & ff]); keep = keep[keep > 0]
        hole |= cv2.dilate(np.isin(lab, keep).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    hole = hole.astype(np.uint8)
    bg = cv2.inpaint(frame, hole, 3, cv2.INPAINT_TELEA)
    a = aD * (~knife_front_D)
    if photo is not None:
        fg = G.linear_to_srgb(rgbO / np.maximum(aO[..., None], 1e-6))
    else:
        fg = G.linear_to_srgb(a_ * np.maximum(rgbD / np.maximum(aD[..., None], 1e-6), 1e-6) ** g_)
    out = fg * a[..., None] + bg.astype(np.float32) / 255.0 * (1 - a[..., None])
    # knife pixels that the v2 frame shows in front of the food stay as recorded
    out = np.where(knife_front_D[..., None], fr, out)
    changed = cv2.dilate(((hole > 0) | (aD > 0.004)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    composite.changed = changed
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8), aP, aD, gain, knife_front_D, bg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=Path, required=True)
    ap.add_argument("--ep", default="ep_00000")
    ap.add_argument("--particles", type=Path)
    ap.add_argument("--ticks", type=int, nargs="+", required=True, help="-1: every tick")
    ap.add_argument("--estimate-F", action="store_true", help="F from rest/current positions (G.estimate_F), not the solver's")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--frame-lag", type=int, default=1, help="the runner's frame at tick k shows the world at tick k-lag "
                    "(measured 01:0x on ep 0's replay: wrist overlap 0.35 -> 0.90 at tick 30, 0.75 -> 0.92 at 85 with lag 1)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--texture-src", type=Path)
    ap.add_argument("--texture-frame-mesh", type=Path, help="the scene's food piece in --texture-src's frame (same vertex order as the scene OBJ)")
    ap.add_argument("--cross-section", type=Path, help="r2: interior colour from a real cross-section (slice_appearance_r2.npz)")
    ap.add_argument("--skin-from-texture", action="store_true", help="r2c: skin particles take the nearest texture disc colour")
    ap.add_argument("--photo-board", type=Path, help="r2b: treat the cross-section colours as photo-space and map them with this board reference (photo_board_r2.npz)")
    ap.add_argument("--causal-pieces", type=Path, help="causal r1: bind by the fields of the cuts begun by each tick (cut_timing json); needs --dense --particles")
    ap.add_argument("--skin-floor", type=float, default=None, help="skin fit r3: move small interior Gaussians less than k sigma below the outer surface to k sigma (skin_floor_r1); needs --dense")
    ap.add_argument("--skin-fit", type=Path, default=None, help="skin fit r1: fitted skin discs (npz from fit_train_r1.py); needs --dense")
    ap.add_argument("--skin-inside", action="store_true", help="skin r3: move small interior Gaussians outside the food mesh to sigma inside it; needs --dense")
    ap.add_argument("--skin-sort-bias", action="store_true", help="skin r2: sort interior Gaussians 2 sigma (1.1 mm) behind the skin discs; needs --dense")
    ap.add_argument("--dense", action="store_true", help="dense r1: 8 interior Gaussians per particle on a 1 mm grid (gs_food_dense_r1)")
    ap.add_argument("--material", help="override the run's --material (T7: same code, another food)")
    ap.add_argument("--save-rest", type=Path, help="cache the rest state's arrays here")
    a = ap.parse_args()
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    from simfoundry.cutting import food_albedo as FA
    import elrobot_knife as EK
    import cv2
    from PIL import Image
    rs = rest_state(a.episode, a.ep)
    args = rs["args"]; material = a.material or args["material"]
    W = rs["W"]; x0w = rs["x0_sim"] @ W[:3, :3].T + W[:3, 3]
    h = float(args["dx"]) / 2
    z = np.load(a.episode / f"{a.ep}.npz"); epj = json.loads((a.episode / f"{a.ep}.json").read_text())
    if a.particles:
        P = np.load(a.particles)
        xs, Fs, pieces = P["x"], P["F_world"], P["piece"]
        final_piece = pieces[-1]
    else:
        xs = {len(z["t"]) - 1: z["final_x_world"]}; Fs = None; final_piece = z["final_piece"]
    meta = dict(material=material, n=len(x0w), h=h, t_rest_s=round(time.time() - t0, 1))
    skin = rs["skin"].copy()
    tex = canon = None
    if a.texture_src and a.material is None:
        tex, canon, tmeta = source_texture(rs, a.texture_src, a.texture_frame_mesh)
        meta.update(tmeta)
    albedo = FA.material_albedo(x0w, skin, material)
    albedo_v2 = FA.material_albedo(x0w, rs["skin"], args["material"])   # what the v2 frame was drawn with
    skin_rgb = np.asarray(FA.food_colors(material)[0], float)
    Gs = G.FoodGaussians(x0w, h, albedo, rs["food_ep"], tex, canon, final_piece, skin_rgb)
    Gs.alb_v2 = albedo_v2
    if tex is not None:
        # a skin particle stays skin only next to a kept skin disc: the faces the scene's author cut off the
        # source object (end60's cap) and anything the texture does not cover are flesh
        from scipy.spatial import cKDTree
        near = cKDTree(Gs.s0).query(x0w)[0] < 1.5 * h
        skin = rs["skin"] & near
        Gs.alb_in = FA.material_albedo(x0w, skin, material)
        meta["skin_particles"] = [int(rs["skin"].sum()), int(skin.sum())]
    if a.cross_section and a.material is None:
        Gs.alb_in, _ = G.cross_section_albedo(x0w, skin, np.load(a.cross_section))
        meta["cross_section"] = str(a.cross_section)
        if a.photo_board:
            Gs.photo_in = Gs.alb_in.copy(); Gs.photo_board = np.load(a.photo_board)["board_lin"]
            meta["photo_board"] = str(a.photo_board)
            if a.skin_from_texture:
                G.set_skin_from_texture(Gs, skin)
                meta["skin_from_texture"] = True
    if a.dense:
        import gs_food_dense_r1 as GD
        Gs = GD.DenseFoodGaussians(Gs, final_piece)
        if a.cross_section and a.material is None:   # the cross-section colour at each small Gaussian's own place
            Gs.alb_in, _ = GD.cross_section_albedo_at(Gs.X0, x0w, skin, np.load(a.cross_section), Gs.parent)
            if a.photo_board:
                Gs.photo_in = Gs.alb_in.copy()
        meta["dense"] = dict(n_in=int(Gs.n_in), sub=GD.SUB, k=GD.SUB_K)
    if a.skin_inside:
        assert a.dense, "--skin-inside needs --dense"
        import skin_inside_r3 as SI
        rc = (x0w, skin, np.load(a.cross_section)) if (a.cross_section and a.material is None) else None
        meta["skin_inside"] = SI.inside_rule(Gs, rs["food_ep"], final_piece, rc)
    if a.skin_floor is not None:
        assert a.dense, "--skin-floor needs --dense"
        import skin_floor_r1 as FLR
        rcf = (x0w, skin, np.load(a.cross_section)) if (a.cross_section and a.material is None) else None
        meta["skin_floor"] = FLR.floor_rule(Gs, rs["food_ep"], final_piece, rcf, k=a.skin_floor)
    if a.skin_fit:
        assert a.dense, "--skin-fit needs --dense"
        import skin_fit_r1 as SFT
        meta["skin_fit"] = SFT.apply_fit(Gs, a.skin_fit, final_piece)
    if a.skin_sort_bias:
        assert a.dense, "--skin-sort-bias needs --dense"
        Gs.sort_bias = interior_sort_bias(Gs)
        meta["skin_sort_bias_m"] = float(Gs.sort_bias[0])
    binder = None
    if a.causal_pieces:
        import causal_bind_r1 as CB
        assert a.dense and a.particles, "--causal-pieces needs --dense and --particles"
        sched, changes = CB.field_schedule(pieces, CB.load_began(a.causal_pieces))
        binder = CB.CausalBinder(Gs, sched)
        meta["causal"] = dict(began=[t for t, _ in sched[1:]], group_changes=changes, timing=str(a.causal_pieces))
    meta.update(n_skin_discs=len(Gs.s0), t_build_s=round(time.time() - t0, 1))
    top, wrists = cams_r1.load(str(a.episode / "setup.json"), str(a.episode / f"{a.ep}.npz"))
    geom = EK.get(args["knife"])["mpm"]["geometry"]
    kp = knife_points(geom)
    K_in_E = np.asarray(epj["knife_in_eef"], float)
    rb = _lit(rs["setup"]["robot_files"])["robot_base"]["content"]
    B = np.eye(4); B[:3, :3] = rz(rb["yaw_rad"]); B[:3, 3] = rb["pos_m"]
    from scipy.spatial.transform import Rotation as Rot
    tones = {}
    if a.particles:
        # the replay drifts from the recorded run after a cut, so fit each camera's tone once, at the last tick,
        # where the episode's own final positions are exact (F estimated from them), and keep it for every tick
        kl = len(z["t"]) - 1; xl = z["final_x_world"].astype(float)
        Fl = G.estimate_F(x0w, xl, z["final_piece"], h)
        for name, cam, frame in (("top", top, z["images_top"][kl]), ("wrist", wrists[kl], z["images_wrist"][kl])):
            if name == "wrist":
                cam = cams_r1.Pinhole(cam.T, cam.f, cam.W, cam.H)
                frame = np.asarray(Image.fromarray(frame).resize((cam.W, cam.H), Image.BILINEAR))
            tones[name] = composite(frame, cam, Gs, xl, Fl, np.zeros((1, 3)) + 1e3, cam.W, cam.H)[3]
        meta["tone_fixed_from_tick"] = kl
        meta["tones"] = {k_: [np.round(np.asarray(t_), 4).tolist() for t_ in v] for k_, v in tones.items()}
    rows = []
    ticks = range(len(z["t"])) if a.ticks == [-1] else a.ticks
    for k in ticks:
        kw = max(k - a.frame_lag, 0) if a.particles else k   # the world the frame at tick k shows
        if binder is not None:
            binder.set_tick(kw)
        x = np.asarray(xs[kw], float)
        if not np.isfinite(x).all():
            continue
        if a.estimate_F:
            F = G.estimate_F(x0w, x, final_piece, h)
        else:
            F = np.tile(np.eye(3), (len(x), 1, 1)) if Fs is None else np.asarray(Fs[kw], float)
        st = z["state"][kw]
        Eb = np.eye(4); Eb[:3, :3] = Rot.from_quat(st[12:16]).as_matrix(); Eb[:3, 3] = st[9:12]
        Kw = B @ Eb @ K_in_E
        kX = kp @ Kw[:3, :3].T + Kw[:3, 3]
        for name, cam, frame in (("top", top, z["images_top"][k]), ("wrist", wrists[kw], z["images_wrist"][k])):
            if name == "wrist":   # the runner renders 448x252 and resizes to 224x224 (PIL bilinear)
                c2 = cams_r1.Pinhole(cam.T, cam.f, cam.W, cam.H)
                big = np.asarray(Image.fromarray(frame).resize((cam.W, cam.H), Image.BILINEAR))
                t1 = time.time()
                out, aP, aD, gain, kf, bg = composite(big, c2, Gs, x, F, kX, cam.W, cam.H, tones.get(name), bool(a.particles))
                dt = time.time() - t1
                out = np.asarray(Image.fromarray(out).resize((frame.shape[1], frame.shape[0]), Image.BILINEAR))
                # outside the food the runner's own 224x224 pixels stay as they were (no second resampling)
                ch = np.asarray(Image.fromarray(composite.changed.astype(np.uint8) * 255).resize((frame.shape[1], frame.shape[0]), Image.BILINEAR)) / 255.0
                out = (out * ch[..., None] + frame * (1 - ch[..., None]) + 0.5).astype(np.uint8)
                aDs = np.asarray(Image.fromarray((aD * 255).astype(np.uint8)).resize((frame.shape[1], frame.shape[0]), Image.BILINEAR)) / 255.0
            else:
                t1 = time.time()
                out, aP, aD, gain, kf, bg = composite(frame, cam, Gs, x, F, kX, cam.W, cam.H, tones.get(name), bool(a.particles))
                dt = time.time() - t1
                aDs = aD
            stem = f"{name}_t{k:03d}"
            Image.fromarray(out).save(a.out / f"{stem}_D.png")
            Image.fromarray(frame).save(a.out / f"{stem}_v2.png")
            Image.fromarray((np.clip(aDs, 0, 1) * 255).astype(np.uint8)).save(a.out / f"{stem}_D_alpha.png")
            np.savez_compressed(a.out / f"{stem}_maps.npz", aP=aP.astype(np.float16), aD=aD.astype(np.float16), knife=kf)
            rows.append(dict(tick=k, cam=name, tone=[np.round(np.asarray(t_), 3).tolist() for t_ in gain], render_s=round(dt, 2)))
            if not a.quiet:
                print(rows[-1], flush=True)
    meta["rows"] = rows; meta["t_total_s"] = round(time.time() - t0, 1)
    (a.out / "render_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "rows"}))


if __name__ == "__main__":
    main()
