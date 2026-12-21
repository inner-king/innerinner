"""[12-09 밤] 두부 Warp 판 화면 합성(탑뷰·손목) — gen_tofu_episode_w.py 의 그림 부분(v3 그대로 + 조각별 밀도 법선)을 클래스로 뗀 것.
닫힌 고리 시험(closed_loop_w.py)이 학습 데이터와 똑같은 그림을 그리려고 쓴다(meta.json 의 증강 값 그대로).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tofu_gs"))
from robot import ArmGaussians, KnifeGaussians, load_cams  # noqa: E402
from tofu_cut_gs import density_normals  # noqa: E402
from gen_tofu_episode import LIGHT, Cam, backproject, rasterize  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DEF = dict(top_cam=str(ROOT / "reports/89_tofu_gs/calib_top2/top_cam_refined.json"), top_bg=str(ROOT / "reports/89_tofu_gs/top_bg2/top_bg_raw.jpg"),
           paste=str(ROOT / "reports/89_tofu_gs/wrist_paste"), wrist_index=str(ROOT / "data/tofu_gs/wrist_index"),
           tofu_px=(466, 256, 617, 413), board_px=(290, 190, 750, 515), counter_z=0.0, wrist_feather_px=48.0)


def piece_normals(x_, pc_, grid_cell=0.002):
    nrm_ = torch.zeros_like(x_)
    nrm_[:, 2] = 1.0
    for j_ in torch.unique(pc_).tolist():
        m_ = pc_ == j_
        xs_ = x_[m_]
        if len(xs_) < 30:
            continue
        lo_ = xs_.min(0).values - 3 * grid_cell
        n_ = int(float((xs_.max(0).values - lo_).max()) / grid_cell) + 4
        nn_, _ = density_normals(xs_, lo_, grid_cell, n_)
        nrm_[m_] = nn_
    return nrm_


def piece_normals_lattice(x_t, pc_, lat_lo, lat_sp, Rz):
    """[w] 조각마다 밀도 법선을 입자 격자 번호 공간(두부 좌표, 칸 = 입자 간격)에서 구해 FK 방향으로 돌린다.
    x_t (N,3) 두부 좌표 실제 m, lat_lo·lat_sp (3,) WarpTofu.lattice(), Rz (3,3) 두부 → FK 돌림. 모두 torch."""
    xi = (x_t - lat_lo) / lat_sp
    nrm = torch.zeros_like(xi)
    nrm[:, 2] = 1.0
    for j in torch.unique(pc_).tolist():
        m = pc_ == j
        xs = xi[m]
        if len(xs) < 30:
            continue
        lo = torch.floor(xs.min(0).values) - 4
        n = int(float((xs.max(0).values - lo).max())) + 6
        nn, _ = density_normals(xs, lo, 1.0, n)
        nrm[m] = nn
    nrm = nrm / lat_sp
    nrm = nrm / nrm.norm(dim=1, keepdim=True).clamp_min(1e-9)
    return nrm @ Rz.T


class Renderer:
    def __init__(self, kin, board_z, vis, aug, n_particles, sp_fk, seed, dev="cuda", **kw):
        o = dict(DEF, **kw)
        self.o, self.kin, self.bz, self.vis, self.dev, self.sp = o, kin, float(board_z), vis, dev, float(sp_fk)
        tc = json.load(open(o["top_cam"]))
        wr = load_cams()["wrist"]
        self.tc, self.wr = tc, wr
        self.T_top = np.array(tc["T_base_cam"])
        self.cam_t = Cam(tc["K"], tc["dist"], tc["w"], tc["h"], dev)
        self.cam_w = Cam(wr["K"], wr["dist"], wr["w"], wr["h"], dev)
        self.T_link_cam = np.array(wr["T_link_cam"])
        bg_raw = cv2.imread(o["top_bg"])
        self.bg_t = torch.tensor(bg_raw[:, :, ::-1].copy(), device=dev, dtype=torch.float32) / 255
        bg_und = cv2.undistort(bg_raw, np.array(tc["K"]), np.array(tc["dist"]))
        self.bg_und_wh = (bg_und.shape[1], bg_und.shape[0])
        self.bg_und_t = torch.tensor(bg_und[:, :, ::-1].copy(), device=dev, dtype=torch.float32).permute(2, 0, 1)[None] / 255
        self.paste_rgb = torch.tensor(cv2.imread(str(Path(o["paste"]) / "paste_rgb.png"))[:, :, ::-1].copy(), device=dev, dtype=torch.float32) / 255
        self.paste_a = torch.tensor(cv2.imread(str(Path(o["paste"]) / "paste_mask.png"), 0), device=dev, dtype=torch.float32)[..., None] / 255
        self.chan_t = torch.tensor(vis["chan"], device=dev, dtype=torch.float32)

        def jit_mat(j, w_, h_):
            M = cv2.getRotationMatrix2D((w_ / 2, h_ / 2), j[2], j[3])
            M[:, 2] += (j[0], j[1])
            return M
        self.M_top = jit_mat(vis["top_jit"], tc["w"], tc["h"]) if aug else None
        self.M_wr = jit_mat(vis["wr_jit"], wr["w"], wr["h"]) if aug else None
        self.arm = ArmGaussians(kin, dev)
        self.kg = KnifeGaussians(dev)
        self.Lt = torch.tensor(LIGHT, device=dev, dtype=torch.float32)
        med = cv2.imread(str(ROOT / "reports/89_tofu_gs/top_bg/median_raw.jpg"))
        mx0, my0, mx1, my1 = [int(v) for v in o["tofu_px"]]
        top_rgb = np.median(med[my0 + 15:my1 - 15, mx0 + 15:mx1 - 15].reshape(-1, 3), 0)[::-1] / 255
        self.tofu_rgb = torch.tensor(np.clip(top_rgb / (0.62 + 0.38 * LIGHT[2]) * np.array(vis["tofu_col"]), 0, 1), device=dev, dtype=torch.float32)
        rng = np.random.default_rng(seed)
        self.tofu_var = torch.tensor(1 + (rng.random((n_particles, 1)) - 0.5) * 0.04, device=dev, dtype=torch.float32)
        widx = Path(o["wrist_index"]) if o["wrist_index"] and (Path(o["wrist_index"]) / "index.npz").exists() else None
        self.widx = widx
        self.widx_T = np.load(widx / "index.npz")["T"] if widx is not None else None
        self.wcache = {}
        pa = (self.paste_a[..., 0].cpu().numpy() * 255).astype(np.uint8)
        pa = cv2.GaussianBlur(cv2.dilate(pa, np.ones((41, 41), np.uint8)), (0, 0), 10)
        self.paste_big_chw = torch.tensor(pa, device=dev, dtype=torch.float32)[None, None] / 255
        bp = o["board_px"]
        bc = backproject([tuple(bp[:2]), (bp[2], bp[1]), tuple(bp[2:]), (bp[0], bp[3])], tc["K"], tc["dist"], self.T_top, self.bz)
        self.board_rect = (float(bc[:, 0].min()), float(bc[:, 1].min()), float(bc[:, 0].max()), float(bc[:, 1].max()))
        Kc = self.cam_w.Kc
        uu, vv = torch.meshgrid(torch.arange(self.cam_w.W, device=dev, dtype=torch.float32) + 0.5,
                                torch.arange(self.cam_w.H, device=dev, dtype=torch.float32) + 0.5, indexing="xy")
        self.dirs = torch.stack([(uu - Kc[0, 2]) / Kc[0, 0], (vv - Kc[1, 2]) / Kc[1, 1], torch.ones_like(uu)], -1)
        self.wtarget = None
        self.fpx = max(float(o["wrist_feather_px"]), 1.0)

    def color_tf(self, img):
        v = self.vis
        o = ((img - 0.5) * v["contrast"] + 0.5) * v["gain"] * self.chan_t
        if v["noise"] > 0:
            o = o + torch.randn_like(o) * v["noise"]
        return o.clamp(0, 1)

    def render(self, x, F, pcs, R, p, q7, nrm=None):
        """x (N,3) FK, F (N,3,3), pcs (N,) 조각 번호 — torch(dev). 돌려주는 것: 탑뷰·손목 BGR uint8 (720×1280)."""
        dev, vis, Lt, bz, sp = self.dev, self.vis, self.Lt, self.bz, self.sp
        cam_t, cam_w = self.cam_t, self.cam_w
        cov_t = (F @ F.transpose(1, 2)) * (0.7 * sp) ** 2 + torch.eye(3, device=dev) * (0.2 * sp) ** 2
        if nrm is None:
            nrm = piece_normals(x, pcs)
        lam = (nrm @ Lt).clamp_min(0)[:, None]
        col_t = (self.tofu_rgb * (0.62 + 0.38 * lam) * self.tofu_var).clamp(0, 1)
        op_t = torch.full((len(x),), 0.95, device=dev)
        mk, ck, colk, opk = self.kg(R, p)
        nk = (torch.tensor(R, device=dev, dtype=torch.float32) @ self.kg.n.T).T
        colk = (colk * (0.55 + 0.45 * (nk @ Lt).abs()[:, None]) + 0.3 * ((nk @ Lt).abs() ** 8)[:, None]
                * (colk.sum(1, keepdim=True) > 1)).clamp(0, 1)
        ma, ca, cola, opa = self.arm(q7)
        means = torch.cat([x, mk, ma])
        covs = torch.cat([cov_t, ck, ca])
        cols = torch.cat([col_t, colk, cola])
        ops = torch.cat([op_t, opk, opa])
        s_ = ((means[:, 2:3] - bz) / Lt[2]).clamp_min(0)
        sh_m = means - s_ * Lt
        sh_m[:, 2] = bz + 1e-4
        sh_c = torch.diag_embed(torch.tensor([1.0, 1.0, 0.01], device=dev).expand(len(means), 3)) * (1.5 * sp) ** 2
        sh_o = (0.10 * torch.exp(-s_[:, 0] / 0.04)).clamp(0, 0.10)
        img, al = rasterize(means, covs, cols, ops, self.T_top, cam_t, dev)
        shimg, shal = rasterize(sh_m, sh_c, torch.zeros(len(means), 1, device=dev), sh_o, self.T_top, cam_t, dev)
        layer = cam_t.warp(torch.cat([img[..., :3], al, shal], -1))
        rgb_l, a_l, s_l = layer[..., :3], layer[..., 3:4], layer[..., 4:5]
        comp = self.color_tf(rgb_l + (1 - a_l) * self.bg_t * (1 - vis["shadow"] * s_l))
        top_img = (comp * 255).byte().cpu().numpy()[:, :, ::-1]
        if self.M_top is not None:
            top_img = cv2.warpAffine(top_img, self.M_top, (top_img.shape[1], top_img.shape[0]), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT101)
        # ---- 손목
        T_w = self.kin.fk(q7) @ self.T_link_cam
        Rw = torch.tensor(T_w[:3, :3], device=dev, dtype=torch.float32)
        cw = torch.tensor(T_w[:3, 3], device=dev, dtype=torch.float32)
        dw = self.dirs @ Rw.T
        sb = (bz - cw[2]) / dw[..., 2].clamp(max=-1e-4)
        Pb = cw + sb[..., None] * dw
        br = self.board_rect
        inb = (Pb[..., 0] > br[0]) & (Pb[..., 0] < br[2]) & (Pb[..., 1] > br[1]) & (Pb[..., 1] < br[3])
        sc = (self.o["counter_z"] - cw[2]) / dw[..., 2].clamp(max=-1e-4)
        Pg = torch.where(inb[..., None], Pb, cw + sc[..., None] * dw)
        Tt = torch.tensor(np.linalg.inv(self.T_top), device=dev, dtype=torch.float32)
        Pc = Pg @ Tt[:3, :3].T + Tt[:3, 3]
        Kt_ = torch.tensor(cam_t.K, device=dev, dtype=torch.float32)
        uq = Kt_[0, 0] * Pc[..., 0] / Pc[..., 2] + Kt_[0, 2]
        vq = Kt_[1, 1] * Pc[..., 1] / Pc[..., 2] + Kt_[1, 2]
        g = torch.stack([uq / self.bg_und_wh[0] * 2 - 1, vq / self.bg_und_wh[1] * 2 - 1], -1)[None]
        ground = torch.nn.functional.grid_sample(self.bg_und_t, g, mode="bilinear", padding_mode="border",
                                                 align_corners=False)[0].permute(1, 2, 0)
        if self.widx is not None:
            dpos = np.linalg.norm(self.widx_T[:, :3, 3] - T_w[:3, 3], axis=1) * 100
            cosang = np.clip((np.einsum("nij,ij->n", self.widx_T[:, :3, :3], T_w[:3, :3]) - 1) / 2, -1, 1)
            cost = dpos + 0.5 * np.degrees(np.arccos(cosang))
            order = np.argsort(cost)[:3]
            k1, k2, p1, p2 = [float(v_) for v_ in list(cam_w.D[:4])]
            k3 = float(cam_w.D[4]) if len(cam_w.D) > 4 else 0.0
            for j in order[::-1]:
                j = int(j)
                if j not in self.wcache:
                    if len(self.wcache) > 64:
                        self.wcache.pop(next(iter(self.wcache)))
                    im = cv2.imread(str(self.widx / f"{j:05d}.jpg"))
                    self.wcache[j] = torch.tensor(im[:, :, ::-1].copy(), device=dev, dtype=torch.float32).permute(2, 0, 1)[None] / 255
                Tr_t = torch.tensor(np.linalg.inv(self.widx_T[j]), device=dev, dtype=torch.float32)
                Pr = Pg @ Tr_t[:3, :3].T + Tr_t[:3, 3]
                zr = Pr[..., 2]
                xn, yn = Pr[..., 0] / zr.clamp_min(1e-4), Pr[..., 1] / zr.clamp_min(1e-4)
                r2 = xn * xn + yn * yn
                rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
                xd = xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
                yd = yn * rad + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
                ur = cam_w.K[0, 0] * xd + cam_w.K[0, 2]
                vr = cam_w.K[1, 1] * yd + cam_w.K[1, 2]
                gr_ = torch.stack([ur / cam_w.w * 2 - 1, vr / cam_w.h * 2 - 1], -1)[None]
                real = torch.nn.functional.grid_sample(torch.cat([self.wcache[j], self.paste_big_chw], 1), gr_, mode="bilinear",
                                                       padding_mode="zeros", align_corners=False)[0].permute(1, 2, 0)
                bu = torch.minimum((ur - 2.0) / self.fpx, (cam_w.w - 3.0 - ur) / self.fpx)
                bv = torch.minimum((vr - 2.0) / self.fpx, (cam_w.h - 3.0 - vr) / self.fpx)
                brr = (1.5 - r2) / 0.25
                okr = torch.minimum(torch.minimum(bu, bv), brr).clamp(0.0, 1.0)
                okr = (okr * (zr > 0.01).float())[..., None] * (1 - real[..., 3:4]).clamp(0, 1)
                ground = real[..., :3] * okr + ground * (1 - okr)
        imw, alw = rasterize(x, cov_t, col_t, op_t, T_w, cam_w, dev)
        nt_ = len(x)
        shw, shaw = rasterize(sh_m[:nt_], sh_c[:nt_], torch.zeros(nt_, 1, device=dev), sh_o[:nt_], T_w, cam_w, dev)
        lw = cam_w.warp(torch.cat([imw[..., :3], alw, shaw, ground], -1))
        rgb_w, a_w, s_w, gr = lw[..., :3], lw[..., 3:4], lw[..., 4:5], lw[..., 5:8]
        base = gr * (1 - vis["shadow"] * s_w)
        if self.wtarget is None and self.widx is not None:
            self.wtarget = torch.ones(3, device=dev)
        if self.wtarget is None:
            pm = self.paste_a[..., 0] < 0.1
            real_bg = self.paste_rgb[pm].mean(0)
            self.wtarget = (real_bg / base[pm].mean(0).clamp_min(1e-3)).clamp(0.6, 1.6)
        compw = rgb_w * self.wtarget + (1 - a_w) * base * self.wtarget
        compw = self.color_tf(compw * (1 - self.paste_a) + self.paste_rgb * self.paste_a)
        wr_img = (compw * 255).byte().cpu().numpy()[:, :, ::-1]
        if self.M_wr is not None:
            wr_img = cv2.warpAffine(wr_img, self.M_wr, (wr_img.shape[1], wr_img.shape[0]), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT101)
        return top_img, wr_img
