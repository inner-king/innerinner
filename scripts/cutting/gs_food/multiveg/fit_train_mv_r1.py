# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D multi-vegetable r1, step 2 (GPU, gsplat 1.5.3): dense r1 (B) vs fit r3d (M) on each vegetable
(GATES_multiveg_skin_r1_ko.md c8a7765b). The fit is fit_train_r3.py's r3d setting unchanged: floor k2 interior,
delta in [-1.0, +0.3] mm, sigma_t in [0.5, 1.2] x 0.45 mm, lambda 8 colour smoothing over 6 neighbours, 3000 steps,
same learning rates, seed 0, no silhouette term.

Per package: B = k0 interior + discs as built; M0 = k2 interior + discs as built; M = M0 after the fit.
Each state is rendered at all 32 views (colour, alpha) and, at the holdout views, with interior colour 1 and disc
colour 0 (the interior share). P1 mode (a package with gt_new, i.e. fit_package_r3.npz): only M0 and M, on gt_new.
usage: python fit_train_mv_r1.py out <tag>=<package.npz>[:<cpu_ref.npy>] ...
"""
import json, os, sys, time
import numpy as np
import torch

STEPS, SEED = 3000, 0
LR = {"u": 0.01, "v": 0.01, "w": 0.05, "c": 0.01}
LAM, K_NB = 8.0, 6
D_LO, D_HI = -0.0010, 0.0003
S_LO, S_HI = 0.5, 1.2


def run_one(tag, pkg_path, ref_path, out, log):
    from gsplat import rasterization
    from scipy.spatial import cKDTree
    dev = "cuda"
    pk = np.load(pkg_path)
    t = lambda a: torch.as_tensor(np.asarray(a), device=dev, dtype=torch.float32)
    p1 = "gt_new" in pk.files
    gt = t(pk["gt_new"] if p1 else pk["gt"]); skin = torch.as_tensor(pk["skin_new"] if p1 else pk["skin"], device=dev)
    IN = {2: (t(pk["in_means_k2"]), t(pk["in_cols_k2"]))}
    if not p1:
        IN[0] = (t(pk["in_means_k0"]), t(pk["in_cols_k0"]))
    sig_in = float(pk["in_sigma"]); in_opa_v = float(pk["in_opa"])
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
    u0 = float(np.log((0 - D_LO) / (D_HI - 0)))
    P, CUR = {}, {}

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

    def render(i, share=False):
        dm, dcov, do, dc = discs()
        in_means, in_cols = CUR["in"]
        n_in = in_means.shape[0]
        in_cov = (sig_in ** 2) * torch.eye(3, device=dev).expand(n_in, 3, 3)
        in_opa = torch.full((n_in,), in_opa_v, device=dev)
        if share:
            in_cols, dc = torch.ones_like(in_cols), torch.zeros_like(dc)
        q = torch.zeros(n_in + D, 4, device=dev); q[:, 0] = 1
        img, alpha, _ = rasterization(torch.cat([in_means, dm]), q, torch.ones(n_in + D, 3, device=dev), torch.cat([in_opa, do]),
                                      torch.cat([in_cols, dc]), vm[i:i + 1], K[None], W, H, near_plane=0.01,
                                      far_plane=1e10, eps2d=0.3, packed=False, rasterize_mode="antialiased",
                                      covars=torch.cat([in_cov, dcov]))
        return img[0], alpha[0], dc

    def render_all():
        with torch.no_grad():
            r = [render(i)[:2] for i in range(vm.shape[0])]
            s = [render(i, share=True)[0][..., 0] for i in hold]
        return (torch.stack([a for a, _ in r]).cpu().numpy().astype(np.float32),
                torch.stack([b for _, b in r]).cpu().numpy()[..., 0].astype(np.float16),
                torch.stack(s).cpu().numpy().astype(np.float16))

    res, rec = {}, {"p1_mode": p1, "n_disc": D, "img": W}
    t0 = time.time()
    if not p1:
        init(); CUR["in"] = IN[0]
        res["B"] = render_all()
        if ref_path:
            ref = np.load(ref_path)
            b4 = res["B"][0][:4].astype(np.float32)
            rec["parity_B_vs_cpu"] = {"mean_abs": float(np.abs(b4 - ref).mean()), "max_abs": float(np.abs(b4 - ref).max())}
            print(tag, "parity", rec["parity_B_vs_cpu"], flush=True)
    init(); CUR["in"] = IN[2]
    res["M0"] = render_all()
    opt = torch.optim.Adam([{"params": [P["u"]], "lr": LR["u"]}, {"params": [P["v"]], "lr": LR["v"]},
                            {"params": [P["w"]], "lr": LR["w"]}, {"params": [P["c"]], "lr": LR["c"]}])
    order = np.random.default_rng(SEED).choice(train, STEPS)
    curve = []; t1_ = time.time()
    for step, i in enumerate(order):
        img, alpha, dc = render(int(i))
        m = skin[i]
        l_rgb = (img[m] - gt[i][m]).abs().mean()
        l_sm = (dc - dc[nb].mean(1)).abs().mean()
        loss = l_rgb + LAM * l_sm
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 100 == 0 or step == STEPS - 1:
            curve.append([step, float(l_rgb.detach()), float(l_sm.detach())])
            if step % 500 == 0 or step == STEPS - 1:
                print(tag, step, [round(x, 5) for x in curve[-1][1:]], round(time.time() - t1_, 1), flush=True)
    res["M"] = render_all()
    with torch.no_grad():
        dm, dcov, do, dc = discs()
        delta = (D_LO + (D_HI - D_LO) * torch.sigmoid(P["u"])).cpu().numpy(); st = (sig_t * torch.exp(P["v"].clamp(lo, hi))).cpu().numpy()
    np.savez_compressed(os.path.join(out, f"fit_{tag}.npz"), disc_s0=dm.cpu().numpy(), disc_col=dc.cpu().numpy(),
                        disc_opa=do.cpu().numpy(), delta_m=delta, sigma_t_m=st)
    np.savez_compressed(os.path.join(out, f"renders_{tag}.npz"),
                        **{f"{k}_{n}": v[j] for k, v in res.items() for j, n in enumerate(("img", "alpha", "share"))})
    rec.update(curve=curve, train_s=round(time.time() - t1_, 1), total_s=round(time.time() - t0, 1),
               delta_mm_p5_p50_p95=[round(float(x) * 1000, 3) for x in np.percentile(delta, [5, 50, 95])],
               sigma_t_mm_p5_p50_p95=[round(float(x) * 1000, 3) for x in np.percentile(st, [5, 50, 95])],
               opa_p5_p50_p95=[round(float(x), 3) for x in np.percentile(do.cpu().numpy(), [5, 50, 95])],
               mem_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    log["runs"][tag] = rec
    json.dump(log, open(os.path.join(out, "log_mv_r1.json"), "w"), indent=1)
    print(tag, "VEG DONE", {k: v for k, v in rec.items() if k != "curve"}, flush=True)
    del res; torch.cuda.empty_cache()


def main():
    import gsplat
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    log = {"steps": STEPS, "seed": SEED, "lr": LR, "lambda": LAM, "k_nb": K_NB, "delta_lim_m": [D_LO, D_HI],
           "sigma_lim": [S_LO, S_HI], "gsplat": gsplat.__version__, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0), "runs": {}}
    for arg in sys.argv[2:]:
        tag, rest = arg.split("=", 1)
        pkg, ref = (rest.split(":", 1) + [None])[:2]
        run_one(tag, pkg, ref, out, log)
    print("FIT DONE", flush=True)


if __name__ == "__main__":
    main()
