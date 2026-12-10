"""[12-09] 두부 v2 닫힌 고리 시험(시뮬 쪽) — 떼어 둔 판의 장면(meta.json)을 그대로 다시 만들고, 0.1 초마다 정책 서버
(policy_server_tofu.py)에 탑뷰·손목 화면과 관절 8 칸을 보내 받은 관절 목표로 팔을 움직여 MPM 두부를 썬다.

장면·물리·그림은 학습 데이터 생성기(scripts/cutting/tofu_gs/gen_tofu_episode_v2.py, 12-09 11:36 판)와 같게 옮겨 왔다(생성기는 import 만, 고치지 않음).
  - 두부: meta 의 크기·자리·돌림·물성(단단함·균열)·칼 면 마찰·물막 접착(τ·σ)·MPM 칸·dt 그대로
  - 칼 쥠: meta 의 처짐(sag)·칼 면 기울기(roll). 칼날이 도마 아래로 가면 집게 안에서 돌려 들어 올림(keep_above_board, 생성기와 같음)
  - 화면: meta 의 증강 값(밝기·대비·색·잡음·그림자·두부 색·카메라 흔들림) 그대로, 1280×720 → JPEG 92 → 640×360 쌍선형(to_lerobot.py 와 같음)
  - 행동(도, 다음 0.1 초 뒤 관절 목표)을 60 Hz 6 걸음에 나눠 선형으로 옮겨 감(생성기의 60 Hz 계획처럼 칼이 MPM 에 들어감)
  - 학습 데이터와 다른 점: ① 학습 화면은 AV1(crf 30)로 한 번 압축됐지만 여기는 안 함 ② 칼에서 먼 두부 얼리기를 기본으로 끔
    (정책이 엉뚱한 자리를 썰 수 있어서. 얇게 판은 계산이 약 2배) ③ 시작 자세는 그 판의 첫 프레임 관절
쓰는 법(Colab sim 파이썬, 정책 서버를 먼저 띄움):
  python closed_loop_tofu.py --ep ep0010 --task own --policy server --port 6100 --out /content/tofu_cl/<실행>/ep0010_own
  --task own(판의 지시문)·swap(다른 과제)·thick·thin, --policy server·replay(데이터 행동 그대로 — 시뮬 확인용)·hold(가만히)
나오는 것: result.json(칼질 선 자리·깊이·편 두께·붙음·성공), traj.npz(관절·칼 자세), video.mp4(정책이 본 탑뷰|손목 + 글자)
"""
import argparse
import io
import json
import math
import subprocess
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts/cutting/tofu_gs"))
from robot import KNIFE, ArmGaussians, Kin, KnifeGaussians, load_cams  # noqa: E402
from tofu_cut_gs import density_normals  # noqa: E402
from gen_tofu_episode import FRAME_S, LIGHT, Cam, backproject, keep_above_board, rasterize  # noqa: E402
from gen_tofu_episode_v2 import JOINT_LIM_DEG, TASKS, knife_from_link2  # noqa: E402

AUTH = b"tofu"
TARGET = {"thick": (3.2, (2.4, 4.0)), "thin": (0.8, (0.5, 1.2))}   # 한 편 두께 가운데·성공 범위(실제 cm). 생성기 ±2σ 보다 넓게


def pack(a):
    a = np.ascontiguousarray(a)
    return (a.dtype.str, a.shape, a.tobytes())


def unpack(t):
    return np.frombuffer(t[2], dtype=t[0]).reshape(t[1]).copy()


def policy_img(bgr):
    """생성기 JPEG(품질 92) → to_lerobot.py(PIL RGB, 640×360 쌍선형)와 같은 길"""
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    im = Image.open(io.BytesIO(enc.tobytes())).convert("RGB").resize((640, 360), Image.BILINEAR)
    return np.asarray(im)


class Scene:
    def __init__(self, meta, a, dev="cuda", seed=0):
        import taichi as ti
        import mpm_tofu_film as mt
        ti.init(arch=ti.cuda, log_level=ti.WARN, offline_cache=True)
        mt._INIT = True
        self.ti, self.meta, self.dev = ti, meta, dev
        rng = np.random.default_rng(seed)
        tc = json.load(open(a.top_cam))
        wr = load_cams()["wrist"]
        self.tc, self.wr = tc, wr
        self.T_top = np.array(tc["T_base_cam"])
        self.cam_t = Cam(tc["K"], tc["dist"], tc["w"], tc["h"], dev)
        self.cam_w = Cam(wr["K"], wr["dist"], wr["w"], wr["h"], dev)
        self.T_link_cam = np.array(wr["T_link_cam"])
        bg_raw = cv2.imread(a.top_bg)
        self.bg_t = torch.tensor(bg_raw[:, :, ::-1].copy(), device=dev, dtype=torch.float32) / 255
        bg_und = cv2.undistort(bg_raw, np.array(tc["K"]), np.array(tc["dist"]))
        self.bg_und_wh = (bg_und.shape[1], bg_und.shape[0])
        self.bg_und_t = torch.tensor(bg_und[:, :, ::-1].copy(), device=dev, dtype=torch.float32).permute(2, 0, 1)[None] / 255
        self.paste_rgb = torch.tensor(cv2.imread(str(Path(a.paste) / "paste_rgb.png"))[:, :, ::-1].copy(), device=dev,
                                      dtype=torch.float32) / 255
        self.paste_a = torch.tensor(cv2.imread(str(Path(a.paste) / "paste_mask.png"), 0), device=dev, dtype=torch.float32)[..., None] / 255

        # ---- 두부(meta 그대로)
        self.bz = bz = float(meta["board_z"])
        tofu = tuple(float(v) for v in meta["tofu_size_m"])
        centre = tuple(float(v) for v in meta["tofu_centre"])
        yaw = float(meta["tofu_yaw_deg"])
        psi = math.radians(yaw)
        self.u2 = np.array([math.cos(psi), math.sin(psi)])
        self.v2 = np.array([-self.u2[1], self.u2[0]])
        ext = max(abs(math.cos(psi)) * tofu[0] + abs(math.sin(psi)) * tofu[1], abs(math.sin(psi)) * tofu[0] + abs(math.cos(psi)) * tofu[1])
        size = ext + a.margin
        mat, adh = meta["material"], meta["adhesion"]
        self.sim = sim = mt.TofuMPM(centre=centre, floor_z=bz, size=size, n_grid=int(meta["n_grid"]), tofu=tofu, dt=float(meta["dt_ms"]) / 1e3,
                                    mu_eq=mat["mu_eq_kPa"] * 1e3, mu_neq=mat["mu_neq_kPa"] * 1e3, crack_stretch=mat["crack_stretch"],
                                    blade_mu=float(meta["blade_mu"]), blade_len=KNIFE["blade"]["len"], blade_h=KNIFE["blade"]["h"],
                                    blade_t=KNIFE["blade"]["t"], tofu_yaw=yaw, film_tau=float(adh.get("tau_Pa", 0.0)),
                                    film_sigma=float(adh.get("sigma_Pa", 0.0)), film_cells=float(adh.get("cells", 2.5)),
                                    film_side=int(adh.get("side", -1)))
        self.tofu, self.centre = tofu, np.array(centre)
        self.x_init = sim.x.to_numpy() + sim.origin
        self.u_init = (self.x_init[:, :2] - self.centre) @ self.u2 + tofu[0] / 2
        self.freeze = None
        if a.freeze_gap_cm > 0:                  # 생성기처럼 마지막 '데이터' 칼질 선 + 간격 밖을 얼림(기본 끔)
            u_f = float(np.cumsum(meta["thick_fk_m"])[-1] + a.freeze_gap_cm / 100)
            if float((self.u_init > u_f).mean()) >= 0.2:
                for _ in range(int(round(1.0 / FRAME_S))):
                    sim.step_frame(FRAME_S)
                sim.freeze_beyond(u_f)
                self.freeze = dict(sim.freeze)
        # ---- 칼 쥠·화면 증강(meta 그대로)
        self.sag, self.roll = float(meta["sag_deg"]), float(meta["roll_deg"])
        self.L = KNIFE["blade"]["len"]
        self.vis = vis = meta["visual"]
        self.chan_t = torch.tensor(vis["chan"], device=dev, dtype=torch.float32)

        def jit_mat(j, w_, h_):
            M = cv2.getRotationMatrix2D((w_ / 2, h_ / 2), j[2], j[3])
            M[:, 2] += (j[0], j[1])
            return M
        self.M_top = jit_mat(vis["top_jit"], tc["w"], tc["h"]) if meta.get("aug", True) else None
        self.M_wr = jit_mat(vis["wr_jit"], wr["w"], wr["h"]) if meta.get("aug", True) else None
        # ---- 가우시안(생성기와 같음)
        self.kin = Kin()
        self.arm = ArmGaussians(self.kin, dev)
        self.kg = KnifeGaussians(dev)
        self.Lt = torch.tensor(LIGHT, device=dev, dtype=torch.float32)
        med = cv2.imread(str(ROOT / "reports/89_tofu_gs/top_bg/median_raw.jpg"))
        mx0, my0, mx1, my1 = [int(v) for v in a.tofu_px]
        top_rgb = np.median(med[my0 + 15:my1 - 15, mx0 + 15:mx1 - 15].reshape(-1, 3), 0)[::-1] / 255
        self.tofu_rgb = torch.tensor(np.clip(top_rgb / (0.62 + 0.38 * LIGHT[2]) * np.array(vis["tofu_col"]), 0, 1), device=dev,
                                     dtype=torch.float32)
        self.tofu_var = torch.tensor(1 + (rng.random((sim.np, 1)) - 0.5) * 0.04, device=dev, dtype=torch.float32)
        self.origin = torch.tensor(sim.origin, device=dev)
        self.grid_cell = 0.002
        self.grid_n = int(round(sim.size / self.grid_cell))
        widx = Path(a.wrist_index) if a.wrist_index and (Path(a.wrist_index) / "index.npz").exists() else None
        self.widx = widx
        self.widx_T = np.load(widx / "index.npz")["T"] if widx is not None else None
        self.wcache = {}
        self.wtarget = None
        pa = (self.paste_a[..., 0].cpu().numpy() * 255).astype(np.uint8)
        pa = cv2.GaussianBlur(cv2.dilate(pa, np.ones((41, 41), np.uint8)), (0, 0), 6)
        self.paste_big_chw = torch.tensor(pa, device=dev, dtype=torch.float32)[None, None] / 255
        bc = backproject([tuple(a.board_px[:2]), (a.board_px[2], a.board_px[1]), tuple(a.board_px[2:]), (a.board_px[0], a.board_px[3])],
                         tc["K"], tc["dist"], self.T_top, bz)
        self.board_rect = (float(bc[:, 0].min()), float(bc[:, 1].min()), float(bc[:, 0].max()), float(bc[:, 1].max()))
        Kc = self.cam_w.Kc
        uu, vv = torch.meshgrid(torch.arange(self.cam_w.W, device=dev, dtype=torch.float32) + 0.5,
                                torch.arange(self.cam_w.H, device=dev, dtype=torch.float32) + 0.5, indexing="xy")
        self.dirs = torch.stack([(uu - Kc[0, 2]) / Kc[0, 0], (vv - Kc[1, 2]) / Kc[1, 1], torch.ones_like(uu)], -1)
        self.s_edge = np.linspace(0, self.L, 25)
        sim.step_frame(FRAME_S)

    # ---------------------------------------------------------------- 칼·물리
    def knife(self, q7):
        Rk, pk = knife_from_link2(self.kin.fk(q7), self.sag, self.roll)
        return keep_above_board(Rk, pk, self.bz, self.L)

    def advance(self, q_from, q_to, n=6):
        for i in range(n):
            q = q_from + (q_to - q_from) * (i + 1) / n
            R, p, rot = self.knife(q)
            self.sim.set_knife(R, p, FRAME_S)
            self.sim.step_frame(FRAME_S)
        return R, p, rot

    def edge_geo(self, R, p):
        """칼날 선: 가장 낮은 점의 도마 위 높이(FK m), 두부 발자국 안 칼날 점들의 u 평균(FK m, 왼쪽 끝에서), 발자국 안인가"""
        e = p[None] + self.s_edge[:, None] * R[:, 1][None]
        rel = e[:, :2] - self.centre
        u = rel @ self.u2 + self.tofu[0] / 2
        v = rel @ self.v2
        inside = (np.abs(v) < self.tofu[1] / 2) & (u > -0.005) & (u < self.tofu[0] + 0.005)
        if inside.any():
            return float(e[inside, 2].min() - self.bz), float(u[inside].mean()), True
        return float(e[:, 2].min() - self.bz), float(u[np.argmin(np.abs(v))]), False

    def stuck(self, cuts_u):
        """처음 윗면보다 4 mm 넘게 올라가 있는 입자 비율 — 정책이 썬 선(FK m)으로 나눈 띠마다(왼쪽부터, 마지막 = 남은 덩어리)"""
        self.ti.sync()
        al = self.sim.alive.to_numpy().astype(bool)
        xs = self.sim.x.to_numpy() + self.sim.origin
        up = (xs[:, 2] > self.bz + self.tofu[2] + 0.004) & al
        band = np.searchsorted(np.sort(np.asarray(cuts_u, float)), self.u_init)
        return [round(float(up[band == j].sum() / max((band == j).sum(), 1)), 3) for j in range(len(cuts_u) + 1)]

    # ---------------------------------------------------------------- 그림(생성기 main() 의 그림 부분을 그대로)
    def color_tf(self, img):
        v = self.vis
        o = ((img - 0.5) * v["contrast"] + 0.5) * v["gain"] * self.chan_t
        if v["noise"] > 0:
            o = o + torch.randn_like(o) * v["noise"]
        return o.clamp(0, 1)

    def render(self, q7, R, p):
        ti, sim, dev, vis, Lt, bz = self.ti, self.sim, self.dev, self.vis, self.Lt, self.bz
        tc, cam_t, cam_w = self.tc, self.cam_t, self.cam_w
        ti.sync()
        sp = sim._spacing
        alive = sim.alive.to_torch(device=dev).bool()
        x = sim.x.to_torch(device=dev)[alive] + self.origin
        F = sim.F.to_torch(device=dev)[alive]
        cov_t = (F @ F.transpose(1, 2)) * (0.7 * sp) ** 2 + torch.eye(3, device=dev) * (0.2 * sp) ** 2
        nrm, mag = density_normals(x, self.origin, self.grid_cell, self.grid_n)
        lam = (nrm @ Lt).clamp_min(0)[:, None]
        col_t = (self.tofu_rgb * (0.62 + 0.38 * lam) * self.tofu_var[alive]).clamp(0, 1)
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
        sc = (0.0 - cw[2]) / dw[..., 2].clamp(max=-1e-4)        # 조리대 높이 0(생성기 --counter_z 기본값)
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
                okr = ((zr > 0.01) & (ur > 2) & (ur < cam_w.w - 3) & (vr > 2) & (vr < cam_w.h - 3) & (r2 < 1.5)).float()[..., None]
                okr = okr * (1 - real[..., 3:4]).clamp(0, 1)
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


# -------------------------------------------------------------------- 칼질 찾기·판정
def find_cuts(low, aim, inside, tofu_h, fk_per_real, depth_mm=3.0, merge_mm=4.0, through_mm=4.0):
    """칼날 가장 낮은 점이 두부 발자국 안에서 두부 윗면 − depth_mm 보다 내려간 연속 구간 = 칼질. 자리가 merge_mm(FK) 안이면 같은 선.
    돌려주는 것: 선마다 dict(u_cm 실제, low_mm 실제, through, frames)"""
    low = np.asarray(low) * 1000
    aim = np.asarray(aim) * 1000
    inside = np.asarray(inside, bool)
    into = inside & (low < tofu_h * 1000 - depth_mm)
    strokes, i = [], 0
    while i < len(into):
        if into[i]:
            j = i
            while j + 1 < len(into) and into[j + 1]:
                j += 1
            seg = slice(i, j + 1)
            lo = low[seg]
            deep = lo <= lo.min() + 5.0
            strokes.append(dict(u=float(np.median(aim[seg][deep])), low=float(lo.min()), f0=i, f1=j))
            i = j + 1
        else:
            i += 1
    lines = []
    for s in strokes:
        for ln in lines:
            if abs(ln["u"] - s["u"]) < merge_mm:
                if s["low"] < ln["low"]:
                    ln.update(u=s["u"], low=s["low"])
                ln["strokes"] += 1
                ln["frames"].append((s["f0"], s["f1"]))
                break
        else:
            lines.append(dict(u=s["u"], low=s["low"], strokes=1, frames=[(s["f0"], s["f1"])]))
    lines.sort(key=lambda d: d["u"])
    out = []
    for ln in lines:
        out.append(dict(u_cm=round(ln["u"] / 10 / fk_per_real, 3), u_fk_mm=round(ln["u"], 1), low_mm=round(ln["low"] / fk_per_real, 2),
                        through=bool(ln["low"] < through_mm), strokes=ln["strokes"], frames=ln["frames"]))
    return out


def judge(lines, told):
    """성공: 끝까지 썬 선이 정확히 2 개(왼쪽 끝 쪽부터)이고 두 편(조각) 두께가 과제 범위 안"""
    thr = [ln for ln in lines if ln["through"]]
    us = [ln["u_cm"] for ln in thr]
    th = [round(us[0], 3)] + [round(us[i] - us[i - 1], 3) for i in range(1, len(us))] if us else []
    lo, hi = TARGET[told][1]
    ok_th = [lo <= t <= hi for t in th[:2]]
    return {"cut_through_lines": len(thr), "piece_cm": th, "piece_ok": ok_th,
            "success": bool(len(thr) == 2 and all(ok_th) and len(ok_th) == 2),
            "first_cut_ok": bool(len(ok_th) >= 1 and ok_th[0]), "range_cm": [lo, hi]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ep", required=True, help="떼어 둔 판 이름(예: ep0010) — --src/<ep>/meta.json·states.jsonl")
    ap.add_argument("--src", default=str(ROOT / "data/tofu_gs/episodes_v2_keep"))
    ap.add_argument("--task", default="own", choices=("own", "swap", "thick", "thin"))
    ap.add_argument("--policy", default="server", choices=("server", "replay", "hold"))
    ap.add_argument("--port", type=int, default=6100)
    ap.add_argument("--seed", type=int, default=0, help="정책 잡음 seed(판 seed × 1000 + 이 값)")
    ap.add_argument("--max_s", type=float, default=0.0, help="최대 길이(초). 0 = 데이터 길이 + 20 초")
    ap.add_argument("--idle_s", type=float, default=4.0, help="두부 위에서 관절이 거의 안 움직인 채 이만큼이면 끝냄")
    ap.add_argument("--freeze_gap_cm", type=float, default=0.0, help="> 0 이면 생성기처럼 데이터 마지막 칼질 선 + 이만큼 밖 두부를 얼림")
    ap.add_argument("--top_cam", default=str(ROOT / "reports/89_tofu_gs/calib_top2/top_cam_refined.json"))
    ap.add_argument("--top_bg", default=str(ROOT / "reports/89_tofu_gs/top_bg2/top_bg_raw.jpg"))
    ap.add_argument("--paste", default=str(ROOT / "reports/89_tofu_gs/wrist_paste"))
    ap.add_argument("--wrist_index", default=str(ROOT / "data/tofu_gs/wrist_index"))
    ap.add_argument("--tofu_px", type=float, nargs=4, default=(466, 256, 617, 413))
    ap.add_argument("--board_px", type=float, nargs=4, default=(290, 190, 750, 515))
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--save_frames", type=int, nargs="*", default=[0], help="이 프레임의 1280×720 원본 화면을 png 로(데이터와 비교용)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    src = Path(a.src) / a.ep
    meta = json.load(open(src / "meta.json"))
    rows = [json.loads(l) for l in open(src / "states.jsonl")]
    kind = meta["kind"]
    told = {"own": kind, "swap": "thin" if kind == "thick" else "thick", "thick": "thick", "thin": "thin"}[a.task]
    task = TASKS[told]
    fps = float(meta.get("fps", 10.0))
    n_sub = int(round(1 / (fps * FRAME_S)))
    max_s = a.max_s or (len(rows) / fps + 20.0)
    sc = Scene(meta, a, seed=int(meta["seed"]))
    print(f"[{a.ep} {kind} 장면, 지시 {told}] 입자 {sc.sim.np}, 격자 {meta['n_grid']}³, 얼림 {sc.freeze}, 준비 {time.time() - T0:.0f}초", flush=True)
    lim = np.radians(JOINT_LIM_DEG)
    grip8 = float(meta["grip8_deg"])
    q = np.radians(np.asarray(rows[0]["q_deg"][:7], float))
    conn = None
    if a.policy == "server":
        conn = Client(("127.0.0.1", a.port), authkey=AUTH)
        conn.send({"cmd": "reset", "seed": int(meta["seed"]) * 1000 + a.seed, "task": task})
        assert conn.recv() == "ok"
    q_cmd_data = np.radians(np.array([r["q_cmd_deg"][:7] for r in rows], float))
    R, p, rot = sc.knife(q)
    sc.sim.set_knife(R, p, FRAME_S)
    sc.sim.step_frame(FRAME_S)
    vid_tmp = out / "video_raw.mp4"
    vw = cv2.VideoWriter(str(vid_tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 400))
    log = dict(q=[], act=[], R=[], p=[], rot=[], low=[], aim=[], inside=[], infer_ms=[], clipped=[])
    tm = dict(sim=0.0, render=0.0, policy=0.0)
    idle, fi = 0, 0
    n_max = int(round(max_s * fps))
    stop = "max_s"
    while True:
        t1 = time.time()
        top, wr = sc.render(q, R, p)
        if fi in a.save_frames:
            cv2.imwrite(str(out / f"frame{fi:04d}_top.jpg"), top, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(out / f"frame{fi:04d}_wrist.jpg"), wr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        top_p, wr_p = policy_img(top), policy_img(wr)
        t2 = time.time()
        tm["render"] += t2 - t1
        low, aim, inside = sc.edge_geo(R, p)
        state = np.r_[np.degrees(q), grip8].astype(np.float32)
        if a.policy == "server":
            conn.send({"cmd": "act", "state": pack(state), "top": pack(top_p), "wrist": pack(wr_p)})
            act = unpack(conn.recv()).astype(float)
        elif a.policy == "replay":
            act = np.r_[np.degrees(q_cmd_data[min(fi + 1, len(rows) - 1)]), grip8]
        else:
            act = state.astype(float)
        t3 = time.time()
        tm["policy"] += t3 - t2
        q_t = np.radians(act[:7])
        q_c = np.clip(q_t, lim[:, 0], lim[:, 1])
        for k, v in (("q", np.degrees(q)), ("act", act), ("R", R), ("p", p), ("rot", rot), ("low", low), ("aim", aim), ("inside", inside),
                     ("infer_ms", (t3 - t2) * 1000), ("clipped", bool(np.any(np.abs(q_c - q_t) > 1e-6)))):
            log[k].append(v)
        bar = np.zeros((40, 1280, 3), np.uint8)
        txt = (f"{a.ep} ({kind} scene)  told: {told}  t={fi / fps:5.1f}s  blade low {low / meta['fk_per_real'] * 1000:6.1f} mm  "
               f"aim {aim / meta['fk_per_real'] * 100:5.2f} cm  {a.policy}")
        cv2.putText(bar, txt, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(np.vstack([bar, np.hstack([top_p[:, :, ::-1], wr_p[:, :, ::-1]])]))
        fi += 1
        if fi >= n_max or (a.policy == "replay" and fi >= len(rows)):
            stop = "max_s" if a.policy != "replay" else "replay_end"
            break
        moving = float(np.degrees(np.abs(q_c - q)).max())
        idle = idle + 1 if (moving < 0.3 and low > sc.tofu[2] + 0.02) else 0
        if idle >= int(a.idle_s * fps) and fi > 30:
            stop = "idle"
            break
        R, p, rot = sc.advance(q, q_c, n_sub)
        q = q_c
        tm["sim"] += time.time() - t3
        if fi % 100 == 0:
            print(f"  프레임 {fi} ({fi / fps:.0f}초): 시뮬 {tm['sim']:.0f} · 그림 {tm['render']:.0f} · 정책 {tm['policy']:.0f} 초, "
                  f"칼날 가장 낮은 점 {low * 1000:.1f} mm(FK)", flush=True)
    vw.release()
    if conn is not None:
        conn.send({"cmd": "bye"})
        conn.close()
    lines = find_cuts(log["low"], log["aim"], log["inside"], sc.tofu[2], meta["fk_per_real"])
    res = judge(lines, told)
    stuck = sc.stuck([ln["u_fk_mm"] / 1000 for ln in lines if ln["through"]])
    data_lines = np.round(np.cumsum(meta["thick_real_cm"]), 3).tolist()
    result = {"ep": a.ep, "scene_kind": kind, "told": told, "task": task, "policy": a.policy, "frames": fi, "sec": round(fi / fps, 1),
              "stop": stop, "lines": lines, **res, "data_cut_lines_cm": data_lines,
              "stuck_frac_by_band": stuck, "stuck_note": "정책이 끝까지 썬 선으로 나눈 띠마다(왼쪽부터, 마지막 = 남은 덩어리) 처음 윗면 + 4 mm 위 입자 비율",
              "knife_pressed_into_board_frames": int(sum(1 for r in log["rot"] if r > 0.5)),
              "joint_clipped_frames": int(sum(log["clipped"])),
              "max_joint_step_deg": round(float(np.abs(np.diff(np.array(log["q"]), axis=0)).max()), 2) if fi > 1 else None,
              "infer_ms_median": round(float(np.median(log["infer_ms"])), 1),
              "time_s": {k: round(v, 1) for k, v in tm.items()} | {"wall": round(time.time() - T0, 1)},
              "freeze": sc.freeze, "differences_from_data": "AV1 압축 없음, 얼리기 끔(기본), 다가가기도 정책"}
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    np.savez_compressed(out / "traj.npz", **{k: np.array(v) for k, v in log.items()})
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(vid_tmp), "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(out / "video.mp4")], check=True)
        vid_tmp.unlink()
    except Exception as e:  # noqa: BLE001
        print("ffmpeg 실패 — video_raw.mp4 그대로:", e)
    print(json.dumps({k: result[k] for k in ("ep", "scene_kind", "told", "policy", "sec", "stop", "cut_through_lines", "piece_cm",
                                            "success", "stuck_frac_by_band", "time_s")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
