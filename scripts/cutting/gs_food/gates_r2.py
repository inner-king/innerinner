# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D r2: pick the wrist ticks where a cut face shows (geometry only) and measure R1/R2 (GATES_proto_r2_ko.md).

usage:
  gates_r2.py select  --out ticks.json                 (geometry only: no colour is computed)
  gates_r2.py measure --ticks ticks.json --out r2.json  (T3 and cut-face vs skin CIEDE2000, r1 and r2 colours)
"""
import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render_r1 as R  # noqa: E402
import gs_food_r1 as G  # noqa: E402
import cams_r1  # noqa: E402

EP = HERE / "ep_v2_s0"
PART = HERE / "particles_v2_s0_cuda.npz"
TEX = os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + "/final_veg/yt/runs/Data/lidar_kitchen_f20293_da3_r1/s8_pose/canonical_mesh/iter_3.glb"
TEXF = os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + "/onearm_dice_policy/veg_cucumber_mesh_r1/cucumber_b_recon_end60_high.obj"
XS = HERE.parent / "inventory_r2" / "slice_appearance_r2.npz"
BOARD = HERE.parent / "inventory_r2" / "photo_board_r2.npz"
LAG = 1


def build():
    from scipy.spatial import cKDTree
    from simfoundry.cutting import food_albedo as FA
    import elrobot_knife as EK
    rs = R.rest_state(EP)
    a = rs["args"]; W = rs["W"]; x0w = rs["x0_sim"] @ W[:3, :3].T + W[:3, 3]; h = float(a["dx"]) / 2
    z = np.load(EP / "ep_00000.npz"); P = np.load(PART)
    tex, canon, _ = R.source_texture(rs, TEX, TEXF)
    Gs = G.FoodGaussians(x0w, h, FA.material_albedo(x0w, rs["skin"], a["material"]), rs["food_ep"], tex, canon,
                         P["piece"][-1], None)
    Gs.alb_v2 = FA.material_albedo(x0w, rs["skin"], a["material"])
    skin = rs["skin"] & (cKDTree(Gs.s0).query(x0w)[0] < 1.5 * h)
    alb = {"r1": FA.material_albedo(x0w, skin, a["material"]), "r2": G.cross_section_albedo(x0w, skin, np.load(XS))[0]}
    top, wrists = cams_r1.load(str(EP / "setup.json"), str(EP / "ep_00000.npz"))
    kp = R.knife_points(EK.get(a["knife"])["mpm"]["geometry"])
    rb = R._lit(rs["setup"]["robot_files"])["robot_base"]["content"]
    B = np.eye(4); B[:3, :3] = R.rz(rb["yaw_rad"]); B[:3, 3] = rb["pos_m"]
    K_in_E = np.asarray(json.loads((EP / "ep_00000.json").read_text())["knife_in_eef"], float)
    alb["r2b"] = alb["r2"]; alb["r2c"] = alb["r2"]
    # the recorded final state binds skin discs to the episode's own pieces (not the replay's)
    Gf = G.FoodGaussians(x0w, h, alb["r1"], rs["food_ep"], tex, canon, z["final_piece"], None)
    Gf.alb_v2 = Gs.alb_v2
    return dict(rs=rs, x0w=x0w, h=h, z=z, P=P, Gs=Gs, Gf=Gf, skin=skin, alb=alb, top=top, wrists=wrists, kp=kp, B=B,
                K_in_E=K_in_E, board=np.load(BOARD)["board_lin"])


def set_version(Gx, S, ver):
    Gx.alb_in = S["alb"][ver]
    Gx.photo_skin_mask = None
    if ver in ("r2b", "r2c"):
        Gx.photo_in = S["alb"][ver]; Gx.photo_board = S["board"]
        if ver == "r2c":
            G.set_skin_from_texture(Gx, S["skin"])
    else:
        Gx.photo_in = None


def near_cut(x0w, piece, h):
    from scipy.spatial import cKDTree
    nb = cKDTree(x0w).query_ball_point(x0w, 1.005 * h)
    return np.array([any(piece[j] != piece[i] for j in js) for i, js in enumerate(nb)])


def state_at(S, k, final=False):
    """(x, F, piece, kw) of the world that the frame at tick k shows."""
    if final:
        z = S["z"]; x = z["final_x_world"].astype(float); pc = z["final_piece"]
        return x, G.estimate_F(S["x0w"], x, pc, S["h"]), pc, k
    kw = max(k - LAG, 0)
    return S["P"]["x"][kw].astype(float), S["P"]["F_world"][kw].astype(float), S["P"]["piece"][-1], kw


def knife_X(S, kw):
    from scipy.spatial.transform import Rotation as Rot
    st = S["z"]["state"][kw]
    Eb = np.eye(4); Eb[:3, :3] = Rot.from_quat(st[12:16]).as_matrix(); Eb[:3, 3] = st[9:12]
    Kw = S["B"] @ Eb @ S["K_in_E"]
    return S["kp"] @ Kw[:3, :3].T + Kw[:3, 3]


def visible_cut(S, cam, x, F, nc, kX, Gx=None):
    m, c, col, o = (Gx or S["Gs"]).at(x, F)
    _, aD, dD = R.splat(cam, m, c, col, o, cam.W, cam.H)
    sel = np.flatnonzero(nc)
    _, aS, dS = R.splat(cam, m[sel], c[sel], col[sel], o[sel], cam.W, cam.H)
    kz = R.zbuffer(cam, kX, cam.W, cam.H)
    kf = (kz < dD - 0.001) & (aD > 0.01)
    vis = (aS > 0.5) & (dS <= dD + 0.001) & ~kf
    n = len(x); sk = np.arange(n, len(m))
    _, aK, dK = R.splat(cam, m[sk], c[sk], col[sk], o[sk], cam.W, cam.H)
    skin_vis = (aK > 0.5) & (dK <= dD + 0.001) & ~kf & ~vis
    return vis, skin_vis


def cam_for(S, name, kw):
    if name == "top":
        return S["top"]
    c = S["wrists"][kw]
    return cams_r1.Pinhole(c.T, c.f, c.W, c.H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["select", "measure"])
    ap.add_argument("--ticks", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--versions", nargs="+", default=["r1", "r2"])
    a = ap.parse_args()
    S = build()
    z = S["z"]; T = len(z["t"])
    if a.mode == "select":
        nc = near_cut(S["x0w"], S["P"]["piece"][-1], S["h"])
        rows = []
        for k in range(1, T):
            x, F, pc, kw = state_at(S, k)
            vis, _ = visible_cut(S, cam_for(S, "wrist", kw), x, F, nc, knife_X(S, kw))
            rows.append({"tick": k, "visible_cut_px": int(vis.sum())})
        chosen = [r["tick"] for r in rows if r["visible_cut_px"] >= 300]
        a.out.write_text(json.dumps({"rule": "wrist 448x252, visible cut-face px >= 300 (GATES_proto_r2_ko.md)",
                                     "chosen": chosen, "rows": rows}, indent=1))
        print("chosen", len(chosen), chosen)
        return
    from PIL import Image
    from skimage import color
    chosen = json.loads(a.ticks.read_text())["chosen"]
    # fixed tone per camera from the last tick (as render_r1 does for a replay)
    kl = T - 1
    xl, Fl, pl, _ = state_at(S, kl, final=True)
    tones = {}
    for name in ("top", "wrist"):
        cam = cam_for(S, name, kl)
        fr = z["images_top"][kl] if name == "top" else np.asarray(Image.fromarray(z["images_wrist"][kl]).resize((cam.W, cam.H), Image.BILINEAR))
        set_version(S["Gf"], S, "r2b")
        tones[name] = R.composite(fr, cam, S["Gf"], xl, Fl, knife_X(S, kl), cam.W, cam.H)[3]
        set_version(S["Gf"], S, "r1")
    out = {"chosen": chosen, "rows": []}
    for k, final in [(t, False) for t in chosen] + [(kl, True)]:
        x, F, pc, kw = state_at(S, k, final)
        Gx = S["Gf"] if final else S["Gs"]
        nc = near_cut(S["x0w"], pc, S["h"]) if final else near_cut(S["x0w"], S["P"]["piece"][-1], S["h"])
        kX = knife_X(S, kw)
        row = {"tick": k, "final_recorded": final}
        for name in ("wrist", "top"):
            cam = cam_for(S, name, kw)
            fr = z["images_top"][k] if name == "top" else np.asarray(Image.fromarray(z["images_wrist"][k]).resize((cam.W, cam.H), Image.BILINEAR))
            vis, skin_vis = visible_cut(S, cam, x, F, nc, kX, Gx)
            ta, tg = tones[name][0], tones[name][1]
            tone = lambda c_: G.linear_to_srgb(ta * np.maximum(c_, 1e-6) ** tg)
            for ver in a.versions:
                set_version(Gx, S, ver)
                o_ = R.composite(fr, cam, Gx, x, F, kX, cam.W, cam.H, tones[name], not final)[0].astype(float) / 255.0
                if ver in ("r2b", "r2c"):
                    flesh_ref = G.linear_to_srgb(np.asarray(tones[name][2]) * S["alb"][ver][~S["skin"]].mean(0))
                else:
                    flesh_ref = tone(0.85 * S["alb"][ver][~S["skin"]].mean(0))
                skin_ref = tone(Gx.skin_col.mean(0) * 0.75)
                cut_px = o_[vis]
                t3 = float((np.linalg.norm(cut_px - flesh_ref, axis=1) < np.linalg.norm(cut_px - skin_ref, axis=1)).mean()) if vis.sum() else float("nan")
                if vis.sum() > 10 and skin_vis.sum() > 10:
                    lc = color.rgb2lab(np.median(cut_px, 0)[None, None])[0, 0]; ls = color.rgb2lab(np.median(o_[skin_vis], 0)[None, None])[0, 0]
                    de = float(color.deltaE_ciede2000(lc, ls))
                else:
                    lc = ls = None; de = float("nan")
                sL = color.rgb2lab(o_[skin_vis][None])[0][:, 0] if skin_vis.sum() > 10 else np.array([np.nan])
                row[f"{name}_{ver}"] = {"T3": round(t3, 3), "dE00_cut_vs_skin": round(de, 2), "n_cut_px": int(vis.sum()),
                                        "skin_L_median": round(float(np.median(sL)), 2), "skin_L_std": round(float(np.std(sL)), 2),
                                        "n_skin_px": int(skin_vis.sum()),
                                        "cut_lab": None if lc is None else np.round(lc, 1).tolist(),
                                        "skin_lab": None if ls is None else np.round(ls, 1).tolist()}
        out["rows"].append(row)
        print(k, {kk: (v["T3"], v["dE00_cut_vs_skin"], v["n_cut_px"]) for kk, v in row.items() if isinstance(v, dict)}, flush=True)
    for ver in a.versions:
        t3s = [r[f"wrist_{ver}"]["T3"] for r in out["rows"] if not r["final_recorded"]]
        des = [r[f"wrist_{ver}"]["dE00_cut_vs_skin"] for r in out["rows"] if not r["final_recorded"]]
        fin = [r for r in out["rows"] if r["final_recorded"]][0][f"wrist_{ver}"]
        sLm = [r[f"wrist_{ver}"]["skin_L_median"] for r in out["rows"] if not r["final_recorded"]]
        sLs = [r[f"wrist_{ver}"]["skin_L_std"] for r in out["rows"] if not r["final_recorded"]]
        out[f"summary_{ver}"] = {"R1_median_T3": float(np.nanmedian(t3s)) if t3s else None, "R1_final_T3": fin["T3"],
                                 "R2_median_dE00": float(np.nanmedian(des)) if des else None, "n_ticks": len(t3s),
                                 "R5_skin_L_median": float(np.nanmedian(sLm)), "R6_skin_L_std_median": float(np.nanmedian(sLs))}
    out["tones"] = {n_: [np.round(np.asarray(t_), 4).tolist() for t_ in v] for n_, v in tones.items()}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k.startswith("summary")}, indent=1))


if __name__ == "__main__":
    main()
