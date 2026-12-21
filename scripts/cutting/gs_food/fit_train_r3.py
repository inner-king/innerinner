# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D skin fit r3, step 2 (GPU, gsplat 1.5.3): skin floor + narrow limits + ray-cast ground truth
(GATES_proto_skin_fit_r3_ko.md). One setting = one attempt; each starts from its own initial state, seed 0.

Per setting: floor k picks the frozen interior (in_means_k1/k2, in_cols_k1/k2), gt picks gt_old/skin_old or
gt_new/skin_new, lambda weights the disc colour smoothing (6 nearest discs). No silhouette term (fit r2a: it grew
the discs). Limits: delta in [-1.0, +0.3] mm (sigmoid), sigma_t in [0.5, 1.2] x 0.45 mm.
Writes out/fit_result_<tag>.npz, out/renders_<tag>.npz (before = this setting's initial state), out/log_r3.json.
usage: python fit_train_r3.py fit_package_r3.npz cpu_ref_init_r3_views0-3.npy out
"""
import json, os, sys, time
import numpy as np
import torch

STEPS, SEED = 3000, 0
LR = {"u": 0.01, "v": 0.01, "w": 0.05, "c": 0.01}
SETTINGS = [("r3a", 2, "old", 0.0), ("r3b", 2, "new", 0.0), ("r3c", 1, "new", 0.0), ("r3d", 2, "new", 8.0)]
K_NB = 6
D_LO, D_HI = -0.0010, 0.0003
S_LO, S_HI = 0.5, 1.2


def main():
    from gsplat import rasterization
    import gsplat
    from scipy.spatial import cKDTree
    pkg, ref_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    dev = "cuda"
    pk = np.load(pkg)
    t = lambda a: torch.as_tensor(np.asarray(a), device=dev, dtype=torch.float32)
    IN = {k: (t(pk[f"in_means_k{k}"]), t(pk[f"in_cols_k{k}"])) for k in (1, 2)}
    GT = {g: (t(pk[f"gt_{g}"]), torch.as_tensor(pk[f"skin_{g}"], device=dev)) for g in ("old", "new")}
    n_in = IN[2][0].shape[0]; sig_in = float(pk["in_sigma"])
    in_cov = (sig_in ** 2) * torch.eye(3, device=dev).expand(n_in, 3, 3)
    in_opa = torch.full((n_in,), float(pk["in_opa"]), device=dev)
    s0, nrm, t1, t2 = t(pk["disc_s0"]), t(pk["disc_n"]), t(pk["disc_t1"]), t(pk["disc_t2"])
    D = s0.shape[0]
    Rm = torch.stack([t1, t2, nrm], -1)
    sig_t, sig_n = float(pk["disc_sigma_t"]), float(pk["disc_sigma_n"])
    col0 = t(pk["disc_col"]).clamp(1e-3, 1 - 1e-3)
    nb = torch.as_tensor(cKDTree(np.asarray(pk["disc_s0"], float)).query(np.asarray(pk["disc_s0"], float), k=K_NB + 1)[1][:, 1:],
                         device=dev, dtype=torch.long)
    vm = t(pk["viewmats"]); K = t(pk["K"]); W = H = int(pk["img"])
    hold = [int(i) for i in pk["holdout"]]; train = [i for i in range(vm.shape[0]) if i not in hold]
    lo, hi = float(np.log(S_LO)), float(np.log(S_HI))
    u0 = float(np.log((0 - D_LO) / (D_HI - 0)))   # sigmoid(u0) puts delta at 0
    dummy_q = torch.zeros(n_in + D, 4, device=dev); dummy_q[:, 0] = 1
    dummy_s = torch.ones(n_in + D, 3, device=dev)
    P = {}
    CUR = {}

    def init():
        torch.manual_seed(SEED)
        P["u"] = torch.full((D,), u0, device=dev, requires_grad=True)
        P["v"] = torch.zeros(D, device=dev, requires_grad=True)
        P["w"] = torch.full((D,), float(np.log(0.95 / 0.05)), device=dev, requires_grad=True)
        P["c"] = torch.log(col0 / (1 - col0)).clone().requires_grad_(True)

    def discs():
        u, v, w, c = P["u"], P["v"], P["w"], P["c"]
        dm = s0 + (D_LO + (D_HI - D_LO) * torch.sigmoid(u))[:, None] * nrm
        st = sig_t * torch.exp(v.clamp(lo, hi))
        S = torch.stack([st ** 2, st ** 2, torch.full_like(st, sig_n ** 2)], -1)
        cov = Rm @ torch.diag_embed(S) @ Rm.transpose(1, 2)
        return dm, cov, torch.sigmoid(w), torch.sigmoid(c)

    def render(i):
        dm, dcov, do, dc = discs()
        in_means, in_cols = CUR["in"]
        img, alpha, _ = rasterization(torch.cat([in_means, dm]), dummy_q, dummy_s, torch.cat([in_opa, do]),
                                      torch.cat([in_cols, dc]), vm[i:i + 1], K[None], W, H, near_plane=0.01,
                                      far_plane=1e10, eps2d=0.3, packed=False, rasterize_mode="antialiased",
                                      covars=torch.cat([in_cov, dcov]))
        return img[0], alpha[0], dc

    def render_all():
        with torch.no_grad():
            r = [render(i)[:2] for i in range(vm.shape[0])]
        return torch.stack([a for a, _ in r]).cpu().numpy(), torch.stack([b for _, b in r]).cpu().numpy()

    init(); CUR["in"] = IN[2]
    t0 = time.time()
    before, a_before = render_all()
    ref = np.load(ref_path)
    parity = {"mean_abs": float(np.abs(before[:4] - ref).mean()), "max_abs": float(np.abs(before[:4] - ref).max()),
              "build_and_first_render_s": round(time.time() - t0, 1)}
    print("parity vs CPU renderer (views 0-3, floor k2 initial state):", parity, flush=True)
    log = {"steps": STEPS, "seed": SEED, "lr": LR, "k_nb": K_NB, "delta_lim_m": [D_LO, D_HI], "sigma_lim": [S_LO, S_HI],
           "parity": parity, "gsplat": gsplat.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "settings": {}}
    for tag, kfl, gname, lam in SETTINGS:
        CUR["in"] = IN[kfl]; gt, skin = GT[gname]
        init()
        before, a_before = render_all()
        opt = torch.optim.Adam([{"params": [P["u"]], "lr": LR["u"]}, {"params": [P["v"]], "lr": LR["v"]},
                                {"params": [P["w"]], "lr": LR["w"]}, {"params": [P["c"]], "lr": LR["c"]}])
        order = np.random.default_rng(SEED).choice(train, STEPS)
        curve = []
        t1_ = time.time()
        for step, i in enumerate(order):
            img, alpha, dc = render(int(i))
            m = skin[i]
            l_rgb = (img[m] - gt[i][m]).abs().mean()
            l_sm = (dc - dc[nb].mean(1)).abs().mean()
            l_sil = torch.zeros(())
            loss = l_rgb + lam * l_sm
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step % 100 == 0 or step == STEPS - 1:
                curve.append([step, float(l_rgb.detach()), float(l_sil.detach()), float(l_sm.detach())])
                print(tag, step, [round(x, 5) for x in curve[-1][1:]], round(time.time() - t1_, 1), flush=True)
        after, a_after = render_all()
        with torch.no_grad():
            dm, dcov, do, dc = discs()
            delta = (D_LO + (D_HI - D_LO) * torch.sigmoid(P["u"])).cpu().numpy(); st = (sig_t * torch.exp(P["v"].clamp(lo, hi))).cpu().numpy()
        np.savez_compressed(os.path.join(out, f"fit_result_{tag}.npz"), disc_s0=dm.cpu().numpy(), disc_cov=dcov.cpu().numpy(),
                            disc_col=dc.cpu().numpy(), disc_opa=do.cpu().numpy(), delta_m=delta, sigma_t_m=st)
        np.savez_compressed(os.path.join(out, f"renders_{tag}.npz"), before=before, after=after, alpha_before=a_before, alpha_after=a_after)
        log["settings"][tag] = {"lambda": lam, "floor_k": kfl, "gt": gname, "curve": curve, "train_s": round(time.time() - t1_, 1),
                                "delta_mm_p5_p50_p95": [round(float(x) * 1000, 3) for x in np.percentile(delta, [5, 50, 95])],
                                "sigma_t_mm_p5_p50_p95": [round(float(x) * 1000, 3) for x in np.percentile(st, [5, 50, 95])],
                                "opa_p5_p50_p95": [round(float(x), 3) for x in np.percentile(do.cpu().numpy(), [5, 50, 95])]}
        json.dump(log, open(os.path.join(out, "log_r3.json"), "w"), indent=1)
        print(tag, "SETTING DONE", flush=True)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "curve"} for k, v in log["settings"].items()}), flush=True)
    print("FIT DONE", flush=True)


if __name__ == "__main__":
    main()
