"""[12-10 10:10] 감자·돼지 시뮬 장면 그림 — 오이 때(reports/81)처럼 흰 탁자 + 나무 도마, 앞·손목 카메라 모두 시뮬 (reports/92 7절).

render_w.Renderer(팀원 주방 사진 배경 + 실제 손목 프레임)와 부름꼴이 같다: render(x, F, pcs, R, p, q7, nrm) → (앞, 손목) BGR 1280×720.
  - 앞 카메라('top' 자리): 로봇 기준으로 고정. 재료 기본 자리(c0)를 도마 건너편 비스듬히 위에서 본다.
    재료는 판마다 ±12 mm 흔들리므로 화면 속 재료 자리가 위치 정보가 된다.
  - 손목 카메라: 집게 링크에 붙인 시뮬 카메라 — 칼 위에서 칼날과 재료를 내려다봄(오이 때 손목 화면처럼, 칼날이 가운데 세로선).
    실제 장착 자리(cameras.json T_link_cam)는 칼끝 먼 곳을 봐서 재료가 화면 밖이었다(실사 영상에서 재료가 안 보였던 까닭).
  - 배경: 화소마다 광선을 쏘아 탁자 평면(z = 0)과 도마 상자(윗면 z = board_z, 실제 도마 자리)를 맞혀 칠한다(나뭇결·옆면 어둡게).
    재료·칼·팔 그림자는 도마 높이 평면에 투영(render_w 와 같은 방법).
  - 팔: 받침대까지 그린다(render_w 는 실제 사진에 받침대가 있어 뺐다).
장면 값(카메라·도마·색)은 sim_scene_params() 가 vis["sim"] 에 넣어 meta 에 남고, 닫힌 고리가 같은 값으로 같은 그림을 그린다.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tofu_gs"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tofu_warp"))
from robot import ArmGaussians, KnifeGaussians  # noqa: E402
from gen_tofu_episode import LIGHT, Cam, backproject, rasterize  # noqa: E402
from gen_tofu_episode_v2 import knife_from_link2  # noqa: E402
from render_w import DEF as RW_DEF, piece_normals  # noqa: E402

WH = (1280, 720)


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """카메라 → 로봇(FK) 변환(OpenCV 축: x 오른쪽, y 아래, z 앞)."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


def sim_scene_params(c0, board_z, seed, aug, az_deg=25.0, el_deg=55.0, dist=0.46, fx=1000.0,
                     wrist_eye_k=(0.075, 0.0, 0.135), wrist_target_k=(0.125, 0.0, 0.0), wrist_fx=760.0, wrist_sag=9.0):
    """앞 카메라·도마·색. c0 = 재료 기본 자리(FK x, y — 판마다 같은 값), 도마 = 실제 탑뷰 도마 픽셀을 되돌린 자리."""
    tc = json.load(open(RW_DEF["top_cam"]))
    bp = RW_DEF["board_px"]
    bc = backproject([tuple(bp[:2]), (bp[2], bp[1]), tuple(bp[2:]), (bp[0], bp[3])], tc["K"], tc["dist"], np.array(tc["T_base_cam"]), board_z)
    board = [float(bc[:, 0].min()), float(bc[:, 1].min()), float(bc[:, 0].max()), float(bc[:, 1].max())]
    target = np.array([c0[0] - 0.02, c0[1] - 0.035, board_z + 0.02])
    a, e = math.radians(az_deg), math.radians(el_deg)
    eye = target + dist * np.array([math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)])
    rng = np.random.default_rng(seed + 7919)
    if aug:
        board_col = [float(v) for v in np.clip(np.array([0.80, 0.64, 0.44]) * rng.uniform(0.93, 1.05, 3), 0, 1)]
        table_v = float(rng.uniform(0.86, 0.94))
    else:
        board_col, table_v = [0.80, 0.64, 0.44], 0.90
    return {"scene": "sim_v1", "c0": [float(c0[0]), float(c0[1])], "eye": [float(v) for v in eye], "target": [float(v) for v in target],
            "fx": fx, "wh": list(WH), "board_rect": board, "board_col": board_col, "table_col": [table_v, table_v, table_v * 0.985],
            "wall_col": [0.93, 0.93, 0.94],
            # 손목 카메라(시뮬): 칼 좌표(칼날 뒤꿈치 기준, b = 칼끝 쪽, v = 칼 면 법선, w = 날 → 등)로 눈·보는 점을 정하고, 기본 처짐(sag)으로
            # 집게 링크에 붙인다. 실제 장착 자리(T_link_cam)는 칼끝 먼 곳을 봐서 재료가 화면 밖이었다(12-10 10:20 CPU 미리 보기).
            "wrist": {"eye_k": list(wrist_eye_k), "target_k": list(wrist_target_k), "fx": wrist_fx, "sag_deg": wrist_sag}}


class SimRenderer:
    def __init__(self, kin, board_z, vis, aug, n_particles, sp_fk, seed, dev="cuda", **kw):
        self.kin, self.bz, self.vis, self.dev, self.sp = kin, float(board_z), vis, dev, float(sp_fk)
        S = vis["sim"]
        self.S = S
        w, h = S["wh"]
        fx = float(S["fx"])
        K = [[fx, 0.0, w / 2], [0.0, fx, h / 2], [0.0, 0.0, 1.0]]
        self.T_top = look_at(S["eye"], S["target"])
        self.cam_t = Cam(K, np.zeros(5), w, h, dev)
        Wd = S["wrist"]
        Rk, pk = knife_from_link2(np.eye(4), float(Wd["sag_deg"]), 0.0)          # 링크 좌표의 칼(기본 처짐)
        b, v, wv = Rk[:, 1], Rk[:, 0], Rk[:, 2]
        k2l = lambda c: pk + c[0] * b + c[1] * v + c[2] * wv
        eye, tgt = k2l(Wd["eye_k"]), k2l(Wd["target_k"])
        z = (tgt - eye) / np.linalg.norm(tgt - eye)
        yv = b - (b @ z) * z                                                    # 화면 아래 = 칼끝 쪽(집게·손잡이가 위)
        yv /= np.linalg.norm(yv)
        self.T_link_cam = np.eye(4)
        self.T_link_cam[:3, 0], self.T_link_cam[:3, 1], self.T_link_cam[:3, 2], self.T_link_cam[:3, 3] = np.cross(yv, z), yv, z, eye
        fw = float(Wd["fx"])
        Kw = [[fw, 0.0, w / 2], [0.0, fw, h / 2], [0.0, 0.0, 1.0]]
        self.cam_w = Cam(Kw, np.zeros(5), w, h, dev)
        self.chan_t = torch.tensor(vis["chan"], device=dev, dtype=torch.float32)
        self.arm = ArmGaussians(kin, dev, skip=())
        self.kg = KnifeGaussians(dev)
        self.Lt = torch.tensor(LIGHT, device=dev, dtype=torch.float32)
        self.tofu_rgb = torch.tensor([0.9, 0.85, 0.6], device=dev, dtype=torch.float32)   # 생성기·닫힌 고리가 입자별 색으로 바꿔 넣음
        rng = np.random.default_rng(seed)
        self.tofu_var = torch.tensor(1 + (rng.random((n_particles, 1)) - 0.5) * 0.04, device=dev, dtype=torch.float32)
        br = S["board_rect"]
        self.box_lo = torch.tensor([br[0], br[1], 0.0], device=dev, dtype=torch.float32)
        self.box_hi = torch.tensor([br[2], br[3], self.bz], device=dev, dtype=torch.float32)
        self.board_col = torch.tensor(S["board_col"], device=dev, dtype=torch.float32)
        self.table_col = torch.tensor(S["table_col"], device=dev, dtype=torch.float32)
        self.wall_col = torch.tensor(S["wall_col"], device=dev, dtype=torch.float32)
        self.dirs_t = self._cam_dirs(K, w, h)
        self.dirs_w = self._cam_dirs(Kw, w, h)
        self.bg_top = self._background(self.T_top, self.dirs_t)          # 앞 카메라는 고정 → 한 번만

    def _cam_dirs(self, K, w, h):
        uu, vv = torch.meshgrid(torch.arange(w, device=self.dev, dtype=torch.float32) + 0.5,
                                torch.arange(h, device=self.dev, dtype=torch.float32) + 0.5, indexing="xy")
        return torch.stack([(uu - K[0][2]) / K[0][0], (vv - K[1][2]) / K[1][1], torch.ones_like(uu)], -1)

    def _background(self, T, dirs_c):
        """탁자 평면 + 도마 상자 + 먼 벽. T = 카메라 → FK, dirs_c = 카메라 좌표 광선(h, w, 3)."""
        dev = self.dev
        R = torch.tensor(T[:3, :3], device=dev, dtype=torch.float32)
        o = torch.tensor(T[:3, 3], device=dev, dtype=torch.float32)
        d = dirs_c @ R.T
        eps = 1e-9
        dd = torch.where(d.abs() < eps, torch.full_like(d, eps), d)
        t0 = (self.box_lo - o) / dd
        t1 = (self.box_hi - o) / dd
        tmin3, tmax3 = torch.minimum(t0, t1), torch.maximum(t0, t1)
        tmin, ax = tmin3.max(-1)
        tmax = tmax3.min(-1).values
        hitb = (tmax >= tmin) & (tmin > 0)
        down = d[..., 2] < -eps
        tz = (0.0 - o[2]) / torch.where(down, d[..., 2], torch.full_like(d[..., 2], -1.0))
        t = torch.where(hitb, tmin, tz)
        P = o + t[..., None] * d
        x, y = P[..., 0], P[..., 1]
        grain = torch.sin(y * 420.0 + 1.5 * torch.sin(x * 12.0)) + 0.5 * torch.sin(y * 1150.0 + x * 40.0)
        wood = self.board_col * (0.975 + 0.015 * grain + 0.02 * torch.sin(x * 6.0 + 0.7))[..., None]
        side = ax != 2
        wood = torch.where(side[..., None], self.board_col * 0.78, wood)
        table = self.table_col * (1.0 + 0.012 * torch.sin(x * 9.0 + 1.3) * torch.sin(y * 7.0))[..., None]
        n = torch.zeros_like(d)
        n[..., 2] = 1.0
        for k in range(2):
            m = hitb & (ax == k)
            n[..., k] = torch.where(m, -torch.sign(d[..., k]), n[..., k])
            n[..., 2] = torch.where(m, torch.zeros_like(n[..., 2]), n[..., 2])
        lam = (n @ self.Lt).clamp_min(0.0)
        shade = (0.62 + 0.38 * lam)[..., None]
        col = torch.where(hitb[..., None], wood, table) * shade
        dist = (t * d.norm(dim=-1)).clamp_min(0.0)
        fade = (1.0 - 0.18 * ((dist - 0.35) / 1.2).clamp(0.0, 1.0))[..., None]
        col = col * fade
        col = torch.where((hitb | down)[..., None], col, self.wall_col.expand_as(col))
        return col.clamp(0.0, 1.0)

    def color_tf(self, img):
        v = self.vis
        o = ((img - 0.5) * v["contrast"] + 0.5) * v["gain"] * self.chan_t
        if v["noise"] > 0:
            o = o + torch.randn_like(o) * v["noise"]
        return o.clamp(0, 1)

    def _view(self, means, covs, cols, ops, sh_m, sh_c, sh_o, T, cam, bg):
        dev = self.dev
        img, al = rasterize(means, covs, cols, ops, T, cam, dev)
        shimg, shal = rasterize(sh_m, sh_c, torch.zeros(len(sh_m), 1, device=dev), sh_o, T, cam, dev)
        layer = cam.warp(torch.cat([img[..., :3], al, shal], -1))
        rgb_l, a_l, s_l = layer[..., :3], layer[..., 3:4], layer[..., 4:5]
        comp = self.color_tf(rgb_l + (1 - a_l) * bg * (1 - self.vis["shadow"] * s_l))
        return (comp * 255).byte().cpu().numpy()[:, :, ::-1]

    def render(self, x, F, pcs, R, p, q7, nrm=None):
        """x (N,3) FK, F (N,3,3), pcs (N,) 조각 번호 — torch(dev). 돌려주는 것: 앞·손목 BGR uint8 (720×1280)."""
        dev, Lt, bz, sp = self.dev, self.Lt, self.bz, self.sp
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
        top_img = self._view(means, covs, cols, ops, sh_m, sh_c, sh_o, self.T_top, self.cam_t, self.bg_top)
        T_w = self.kin.fk(q7) @ self.T_link_cam
        bg_w = self._background(T_w, self.dirs_w)
        wr_img = self._view(means, covs, cols, ops, sh_m, sh_c, sh_o, T_w, self.cam_w, bg_w)
        return top_img, wr_img
