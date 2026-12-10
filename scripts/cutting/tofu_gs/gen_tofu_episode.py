"""두부 썰기 합성 에피소드 생성기 v1 (12-08, 지우 몫: 가우시안 부엌 + MPM 두부 합성 → 시뮬만으로 학습할 데이터).

한 에피소드 = 로봇(ElRobot)이 칼을 쥐고 도마 위 두부를 실제와 같은 방식으로 써는 장면.
  들어가는 것: 탑뷰 배경(실제 탑뷰 녹화의 픽셀별 중앙값, 두부·팔 지움), 다시 맞춘 탑뷰 카메라(calib_top2),
              손목 카메라(cameras.json), 손목에 늘 보이는 집게·칼 그림(make_wrist_paste.py), 팀원 MPM 두부·팔 가우시안
  하는 일   : ① 칼 궤적을 만든다(실제 2부 칼질 9번의 모양: 칼끝 숙여 대기 → 밀며 내리기 → 당겼다 밀기 → 손잡이부터 들기)
              ② 칼 자세 → 집게 링크 자세 → IK 로 관절 7개(60 Hz). 칼은 집게 안에서 9° 처짐(실측: 명령 +11°일 때 수평),
                 칼날이 도마 아래로 가면 집게 안에서 돌거나 밀려 올라간 것으로 본다(실제 녹화에서도 그렇게 보임)
              ③ MPM 두부를 칼로 자른다(vworld/mpm_tofu.py, 팀원 점탄성 물성 그대로)
              ④ 10 fps 마다 탑뷰·손목 화면을 그린다: 두부·칼·팔 가우시안(gsplat) + 그림자 → 실제 렌즈 왜곡을 되살려
                 원본 카메라와 같은 1280×720 그림으로
  나오는 것 : <out>/top/%04d.jpg, wrist/%04d.jpg (원본 카메라 꼴), states.jsonl(프레임마다 관절 8개[도] 등),
              meta.json(장면·궤적 값), preview.mp4(탑뷰|손목 나란히)
실행(에피소드 하나): ${PYTHON:-python3} scripts/cutting/tofu_gs/gen_tofu_episode.py --out <폴더> --seed 0

좌표: 로봇 베이스(FK, δ 없음) 좌표, m. 칼 좌표 = 원점 뒤꿈치 칼날 끝, x 칼 면 법선, y 뒤꿈치→칼끝, z 칼날→칼등.
가정(12-08, 팀 확인 전): 도마 윗면 z 1.9 cm(2부 칼질 9번 바닥 높이), 두부 높이 4 cm, 두부 자리·크기 = 탑뷰 그림을
z 5.9 cm 평면에 되투영(약 14 × 14 cm). 이 좌표계는 팀원 GS 도마(30 cm 가정)보다 약 1.4배 크다(문서 참고).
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robot import (AV, DRIVE, GRASP_R, KNIFE, ROOT, ArmGaussians, Kin, KnifeGaussians, ik_link,  # noqa: E402
                   knife_origin, load_cams, load_states)
from tofu_cut_gs import density_normals  # noqa: E402

FRAME_S = 1 / 60                       # 시뮬 프레임(칼 자세를 MPM 에 주는 간격)
LIGHT = np.array([0.35, -0.45, 1.0]) / np.linalg.norm([0.35, -0.45, 1.0])     # 그림자 방향: 실제 탑뷰와 같게 위·왼쪽으로
C_GRIP = np.array([0.0, -0.015, 0.039])  # 집게가 쥐는 점(TCP)의 칼 좌표: 뒤꿈치 1.5 cm 뒤(손잡이 쪽), 칼날 3.9 cm 위
SEED_Q_DEG = None                        # IK 시작값: 실제 2부 첫 칼질 바닥의 관절(load 때 채움)


# ---------------------------------------------------------------- 칼 ↔ 링크 (집게 안 처짐 포함)
def rot_x(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def knife_from_link(T_link, sag):
    """FK 링크 자세 → 실제 칼 자세(R, p). 강체 모델(팀원 fist 쥐기)에서 쥐는 점을 축으로 칼끝이 sag° 처짐"""
    R0 = T_link[:3, :3] @ GRASP_R
    p0 = T_link[:3, :3] @ knife_origin() + T_link[:3, 3]
    R = R0 @ rot_x(-sag)
    return R, p0 + R0 @ C_GRIP - R @ C_GRIP


def link_from_knife(R, p, sag):
    R0 = R @ rot_x(-sag).T
    p0 = p + R @ C_GRIP - R0 @ C_GRIP
    T = np.eye(4)
    T[:3, :3] = R0 @ GRASP_R.T
    T[:3, 3] = p0 - T[:3, :3] @ knife_origin()
    return T


def knife_R(yaw, pitch):
    """칼날 방향(뒤꿈치→칼끝) 수평각 yaw°, 숙임 pitch°(+ 칼끝 위), 칼 면은 수직(칼등 위)"""
    ps, be = math.radians(yaw), math.radians(pitch)
    y = np.array([math.cos(be) * math.cos(ps), math.cos(be) * math.sin(ps), math.sin(be)])
    z = np.array([0, 0, 1.0]) - y[2] * y
    z /= np.linalg.norm(z)
    return np.c_[np.cross(y, z), y, z]


def keep_above_board(R, p, board_z, L, clear=0.001):
    """칼날 선이 도마 아래로 가면: 먼저 쥐는 점을 축으로 칼끝을 들어 올리고(집게 안에서 돎), 그래도 낮으면 칼을 위로(미끄러짐)"""
    def low(R_, p_):
        e = p_[None] + np.linspace(0, L, 13)[:, None] * R_[:, 1][None]
        return e[:, 2]
    z = low(R, p)
    if z.min() >= board_z + clear:
        return R, p, 0.0
    rot = 0.0
    if z[-1] < board_z + clear:                                    # 칼끝이 낮음 → 칼끝 쪽으로 들어 올림
        c_w = p + R @ C_GRIP
        for _ in range(30):
            ang = math.degrees(math.asin(np.clip((board_z + clear - z[-1]) / L, -1, 1)))
            R2 = R @ rot_x(ang)
            p2 = c_w - R2 @ C_GRIP
            rot += ang
            R, p = R2, p2
            z = low(R, p)
            if z[-1] >= board_z + clear - 1e-5:
                break
    if z.min() < board_z + clear:                                  # 뒤꿈치 쪽이 낮음 → 위로 밀림
        p = p + np.array([0, 0, board_z + clear - z.min()])
    return R, p, rot


# ---------------------------------------------------------------- 칼 궤적 (실제 2부 칼질 모양)
def stroke_plan(rng, tofu_c, tofu_sz, board_z, cut_xs, yaw0, L, speed=1.0, feas=None):
    """칼 자세(실제 칼, 처짐 포함) 목록 [60 Hz]. 칼질 하나:
    1 공중 이동: 칼질 선 위, 뒤꿈치 = 두부 윗면 + 1.2 cm, 수평
    2 칼끝 숙이기: 뒤꿈치는 그대로, 칼끝을 -12°(실제 -10~-13°)까지 → 칼끝이 두부 너머 도마에 닿음
    3 밀며 내리기: 약 9 초 동안 뒤꿈치를 도마까지, 기울기 -12° → 0°, 칼날 방향으로 4.5 cm 앞으로(실제 4~6 cm)
    4 당겼다 밀기: 바닥에서 2.5 cm 당겼다 다시 밂(실제 2~4 cm)
    5 손잡이부터 들기: 칼끝은 도마에 둔 채 -10° 까지, 그다음 칼 전체를 공중 높이로
    시간은 실제(칼질 하나 27~40 초 중 실제로 움직인 시간)보다 약간 빠르게, 에피소드마다 ±20 % 무작위.
    feas(R, p) → IK 오차(mm + °): 칼끝 숙임·손잡이 들기가 관절 한계(특히 6번, 101°)에 걸리면 각도를 줄이고,
    수평 자세도 안 되면 칼 방향(yaw)을 조금씩 돌린다(실제 로봇도 오른쪽 칼질은 비스듬히 함)."""
    ok = (lambda R, p: True) if feas is None else (lambda R, p: feas(R, p) < 4.0)
    tz = board_z + tofu_sz[2]
    hover = tz + 0.012
    poses, phase = [], []

    def add(R, p, ph):
        poses.append((R, np.asarray(p, float)))
        phase.append(ph)

    def lerp_n(sec):
        return max(2, int(round(sec / speed / FRAME_S)))

    cur = None
    tilts, lifts, yaws = [], [], []
    for k, xc in enumerate(cut_xs):
        gap = rng.uniform(0.06, 0.08)                                  # 밀기 끝에서 뒤꿈치 ~ 두부 앞 모서리(실제 약 7 cm)
        push = rng.uniform(0.04, 0.05)
        yaw_r = yaw0 + rng.uniform(-2.0, 2.0)
        z_bot = board_z + 0.0015

        def geom(yaw):
            d = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
            half = abs(d[0]) * tofu_sz[0] / 2 + abs(d[1]) * tofu_sz[1] / 2  # 두부가 칼날 방향으로 차지하는 반 길이
            line_c = np.array([xc, tofu_c[1], 0.0])                     # 칼질 선은 (xc, 두부 가운데 y)를 지남
            heel_end = line_c - d * (half + gap)
            return d, heel_end, heel_end - d * push
        for dy in (0, -6, 6, -12, 12, -18, 18, -24, -30):                # 수평 자세(공중·바닥)가 되는 칼 방향
            yaw = yaw_r + dy
            d, heel_end, heel_start = geom(yaw)
            R_level = knife_R(yaw, 0.0)
            if ok(R_level, [heel_start[0], heel_start[1], hover]) and ok(R_level, [heel_end[0], heel_end[1], z_bot]):
                break
        P_start = np.array([heel_start[0], heel_start[1], hover])
        tilt = rng.uniform(-13.0, -10.0)
        while tilt < -1.0 and not ok(knife_R(yaw, tilt), P_start):      # 칼끝 숙임: 되는 만큼만
            tilt += 1.5
        tilts.append(round(tilt, 1)); yaws.append(round(yaw, 1))
        # 1 공중 이동(처음 칼질은 현재 자세 없이 바로 시작)
        if cur is not None:
            Rc, pc = cur
            up = np.array([pc[0], pc[1], max(pc[2], hover + 0.01)])
            n = lerp_n(1.0)
            for i in range(1, n + 1):
                s = 0.5 - 0.5 * math.cos(math.pi * i / n)
                add(Rc, pc + (up - pc) * s, f"lift{k}")
            n = lerp_n(max(1.2, np.linalg.norm(P_start - up) / 0.06))
            yaw_c = math.degrees(math.atan2(Rc[1, 1], Rc[0, 1]))
            for i in range(1, n + 1):
                s = 0.5 - 0.5 * math.cos(math.pi * i / n)
                add(knife_R(yaw_c + (yaw - yaw_c) * s, 0.0), up + (P_start - up) * s, f"move{k}")
        else:
            for _ in range(lerp_n(0.5)):
                add(R_level, P_start, "start")
        # 2 칼끝 숙이기
        n = lerp_n(rng.uniform(1.6, 2.4))
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * i / n)
            add(knife_R(yaw, tilt * s), P_start, f"tilt{k}")
        # 3 밀며 내리기
        n = lerp_n(rng.uniform(7.5, 10.5))
        for i in range(1, n + 1):
            s = i / n
            se = 0.5 - 0.5 * math.cos(math.pi * s)
            p = heel_start + d * push * s
            add(knife_R(yaw, tilt * (1 - se)), [p[0], p[1], hover + (z_bot - hover) * se], f"push{k}")
        # 4 당겼다 밀기
        back = rng.uniform(0.02, 0.03)
        n = lerp_n(rng.uniform(2.5, 3.5))
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(2 * math.pi * i / n)              # 0 → 1 → 0
            p = heel_end - d * back * s
            add(R_level, [p[0], p[1], z_bot], f"saw{k}")
        # 5 손잡이부터 들기: 칼끝(도마 위) 고정, 뒤꿈치를 올림
        tip = np.array([heel_end[0], heel_end[1], z_bot]) + R_level[:, 1] * L
        n = lerp_n(rng.uniform(1.5, 2.2))
        lift_deg = rng.uniform(-11.0, -8.0)
        while lift_deg < -1.0 and not ok(knife_R(yaw, lift_deg), tip - knife_R(yaw, lift_deg)[:, 1] * L):
            lift_deg += 1.5
        lifts.append(round(lift_deg, 1))
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * i / n)
            R = knife_R(yaw, lift_deg * s)
            add(R, tip - R[:, 1] * L, f"rock{k}")
        cur = poses[-1]
        Rc, pc = cur
        n = lerp_n(rng.uniform(1.8, 2.5))
        top = np.array([pc[0], pc[1], hover + 0.015])
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * i / n)
            add(knife_R(yaw, lift_deg * (1 - s)), pc + (top - pc) * s, f"up{k}")
        cur = poses[-1]
    for _ in range(lerp_n(1.0)):
        add(*cur, "rest")
    return poses, phase, dict(tilt_deg=tilts, lift_deg=lifts, yaw_deg=yaws)


# ---------------------------------------------------------------- 카메라: 왜곡 되살리기 지도
class Cam:
    """원본(왜곡) 1280×720 픽셀마다 '왜곡 없는 큰 캔버스'의 좌표. 캔버스에 그린 뒤 grid_sample 로 원본 꼴로 바꾼다."""
    def __init__(self, K, D, w, h, dev, pad_frac=0.8):
        self.K, self.D, self.w, self.h = np.asarray(K, float), np.asarray(D, float), w, h
        uu, vv = np.meshgrid(np.arange(w) + 0.0, np.arange(h) + 0.0)
        pts = np.stack([uu.ravel(), vv.ravel()], 1).reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts, self.K, self.D).reshape(h, w, 2)          # 정규 좌표
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        ux, uy = und[..., 0] * fx + cx, und[..., 1] * fy + cy                   # 같은 K 의 왜곡 없는 픽셀
        mx = int(math.ceil(max(-ux.min(), ux.max() - w, 0))) + 4
        my = int(math.ceil(max(-uy.min(), uy.max() - h, 0))) + 4
        mx, my = min(mx, int(w * pad_frac)), min(my, int(h * pad_frac))
        self.W, self.H, self.mx, self.my = w + 2 * mx, h + 2 * my, mx, my
        self.Kc = self.K.copy()
        self.Kc[0, 2] += mx
        self.Kc[1, 2] += my
        gx = (ux + mx + 0.5) / self.W * 2 - 1
        gy = (uy + my + 0.5) / self.H * 2 - 1
        self.grid = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)
        self.dev = dev
        print(f"  왜곡 지도 {w}×{h} → 캔버스 {self.W}×{self.H} (여백 {mx}, {my})", flush=True)

    def warp(self, img_hwc):
        """캔버스(H×W×C, torch) → 원본 꼴(h×w×C)"""
        t = img_hwc.permute(2, 0, 1)[None]
        o = torch.nn.functional.grid_sample(t, self.grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return o[0].permute(1, 2, 0)


def rasterize(means, covs, colors, opac, T_cam, cam, dev):
    from gsplat import rasterization
    V = torch.tensor(np.linalg.inv(T_cam), device=dev, dtype=torch.float32)[None]
    Kc = torch.tensor(cam.Kc, device=dev, dtype=torch.float32)[None]
    img, alpha, _ = rasterization(means, torch.zeros(len(means), 4, device=dev), torch.zeros(len(means), 3, device=dev),
                                  opac, colors, V, Kc, cam.W, cam.H, covars=covs, render_mode="RGB+ED",
                                  near_plane=0.01, packed=False)
    return img[0], alpha[0]


# ---------------------------------------------------------------- 장면 값
def backproject(px, K, D, T, z):
    und = cv2.undistortPoints(np.array(px, np.float64).reshape(-1, 1, 2), np.asarray(K), np.asarray(D)).reshape(-1, 2)
    rays = (T[:3, :3] @ np.c_[und, np.ones(len(und))].T).T
    c = T[:3, 3]
    s = (z - c[2]) / rays[:, 2]
    return c + s[:, None] * rays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top_cam", default=str(ROOT / "reports/89_tofu_gs/calib_top2/top_cam_refined.json"))
    ap.add_argument("--top_bg", default=str(ROOT / "reports/89_tofu_gs/top_bg2/top_bg_raw.jpg"))
    ap.add_argument("--paste", default=str(ROOT / "reports/89_tofu_gs/wrist_paste"))
    ap.add_argument("--board_z", type=float, default=0.019, help="도마 윗면 z [m] (2부 칼질 바닥 높이, 처짐 9° 모델)")
    ap.add_argument("--tofu_h", type=float, default=0.04)
    ap.add_argument("--tofu_px", type=float, nargs=4, default=(466, 256, 617, 413),
                    help="실제 탑뷰(원본 픽셀)에서 두부 윗면 x0 y0 x1 y1 (1부 중앙값 그림)")
    ap.add_argument("--jitter_xy", type=float, default=0.015, help="두부 자리 무작위 ±[m]")
    ap.add_argument("--jitter_size", type=float, default=0.06, help="두부 크기 무작위 ±비율")
    ap.add_argument("--plan", default="two_cuts", choices=("one_cut", "two_cuts"),
                    help="one_cut: 가운데 한 번, two_cuts: 1/3·2/3 자리 세로 두 번(실제 2부 앞 칼질과 같은 방향)")
    ap.add_argument("--sag", type=float, default=9.0, help="칼이 집게 안에서 처진 각도[°] (실측 FK 기울기 +9° = 실제 수평)")
    ap.add_argument("--speed", type=float, default=1.0, help="동작 빠르기 배율(1 = 칼질 하나 약 17 초)")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--n_grid", type=int, default=56)
    ap.add_argument("--max_frames", type=int, default=0, help="시험용: 출력 프레임 수 제한")
    ap.add_argument("--no_wrist", action="store_true")
    ap.add_argument("--wrist_index", default=str(ROOT / "data/tofu_gs/wrist_index"),
                    help="make_wrist_index.py 결과(실제 손목 프레임 + 자세). 없으면 탑뷰 배경 투영만")
    ap.add_argument("--counter_z", type=float, default=0.0, help="조리대 높이[m] (로봇 밑판이 조리대 위)")
    ap.add_argument("--board_px", type=float, nargs=4, default=(290, 190, 750, 515), help="탑뷰 원본 픽셀의 도마 x0 y0 x1 y1")
    a = ap.parse_args()

    import taichi as ti
    ti.init(arch=ti.cuda, log_level=ti.WARN, offline_cache=True)
    sys.path.insert(0, str(AV))
    import vworld.mpm_tofu as mt
    mt._INIT = True

    rng = np.random.default_rng(a.seed)
    dev = "cuda"
    out = Path(a.out)
    for d in ("top", "wrist"):
        (out / d).mkdir(parents=True, exist_ok=True)

    # ---- 카메라
    tc = json.load(open(a.top_cam))
    cams = load_cams()
    wr = cams["wrist"]
    T_top = np.array(tc["T_base_cam"])
    cam_t = Cam(tc["K"], tc["dist"], tc["w"], tc["h"], dev)
    cam_w = Cam(wr["K"], wr["dist"], wr["w"], wr["h"], dev)
    T_link_cam = np.array(wr["T_link_cam"])
    bg_raw = cv2.imread(a.top_bg)
    bg_t = torch.tensor(bg_raw[:, :, ::-1].copy(), device=dev, dtype=torch.float32) / 255
    # 손목 바닥 무늬: 탑뷰 배경(왜곡 없앤 것)을 도마 높이 평면에 투영해 손목 카메라에서 본다
    bg_und = cv2.undistort(bg_raw, np.array(tc["K"]), np.array(tc["dist"]))
    bg_und_t = torch.tensor(bg_und[:, :, ::-1].copy(), device=dev, dtype=torch.float32).permute(2, 0, 1)[None] / 255
    paste_rgb = torch.tensor(cv2.imread(str(Path(a.paste) / "paste_rgb.png"))[:, :, ::-1].copy(), device=dev, dtype=torch.float32) / 255
    paste_a = torch.tensor(cv2.imread(str(Path(a.paste) / "paste_mask.png"), 0), device=dev, dtype=torch.float32)[..., None] / 255

    # ---- 두부 자리·크기 (탑뷰 그림 → 두부 윗면 높이 평면)
    x0, y0, x1, y1 = a.tofu_px
    ztop = a.board_z + a.tofu_h
    P = backproject([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], tc["K"], tc["dist"], T_top, ztop)
    c0 = P.mean(0)[:2]
    sx = 0.5 * (abs(P[1, 0] - P[0, 0]) + abs(P[2, 0] - P[3, 0]))
    sy = 0.5 * (abs(P[0, 1] - P[3, 1]) + abs(P[1, 1] - P[2, 1]))
    f = 1 + rng.uniform(-a.jitter_size, a.jitter_size, 2)
    tofu = (float(sx * f[0]), float(sy * f[1]), float(a.tofu_h * (1 + rng.uniform(-0.05, 0.05))))
    centre = (float(c0[0] + rng.uniform(-a.jitter_xy, a.jitter_xy)), float(c0[1] + rng.uniform(-a.jitter_xy, a.jitter_xy)))
    size = max(tofu[0], tofu[1]) + 0.08
    sim = mt.TofuMPM(centre=centre, floor_z=a.board_z, size=size, n_grid=a.n_grid, tofu=tofu,
                     blade_len=KNIFE["blade"]["len"], blade_h=KNIFE["blade"]["h"], blade_t=KNIFE["blade"]["t"])
    sp = sim._spacing
    print(f"두부 {np.round(np.array(tofu) * 100, 1)} cm, 가운데 {np.round(centre, 3)}, 입자 {sim.np}, 격자 {a.n_grid}³ "
          f"(칸 {sim.dx * 1000:.1f} mm)", flush=True)

    # ---- 칼 궤적 → IK
    L = KNIFE["blade"]["len"]
    if a.plan == "one_cut":
        cut_xs = [centre[0] + rng.uniform(-0.01, 0.01)]
    else:
        cut_xs = [centre[0] - tofu[0] / 6 + rng.uniform(-0.006, 0.006), centre[0] + tofu[0] / 6 + rng.uniform(-0.006, 0.006)]
    yaw0 = 90.0 + rng.uniform(0.0, 5.0)                       # 실제 2부 앞 칼질: 92.8°
    speed = a.speed * rng.uniform(0.85, 1.2)
    kin = Kin()
    t_st, q_st, _ = load_states("tofu9_real_20261208_part2")
    q_seed = q_st[np.argmin(np.abs(t_st - (t_st[0] + 5.38 * 60)))][:7]

    def solve(R, p, q0):
        """IK: 앞 자세에서 이어 풀고, 오차가 크면 실제 칼질 바닥 자세·흔든 시작값에서 다시 풀어 가장 좋은 것"""
        T = link_from_knife(R, p, a.sag)
        best = ik_link(kin, T, q0, iters=150, restarts=0)
        if best[1] * 1000 + best[2] > 3.0:
            for qs0 in (q_seed, q0 + rng.normal(0, 0.15, 7), q_seed + rng.normal(0, 0.15, 7)):
                c = ik_link(kin, T, qs0, iters=300, restarts=0)
                if c[1] * 1000 + c[2] < best[1] * 1000 + best[2]:
                    best = c
        return best

    def feas(R, p):
        _, ep, er = solve(R, p, q_seed)
        return ep * 1000 + er
    poses, phase, plan_info = stroke_plan(rng, centre, tofu, a.board_z, cut_xs, yaw0, L, speed, feas)
    print(f"계획: {plan_info}", flush=True)
    grip8 = float(np.median(q_st[:, 7]))                     # 칼 쥔 집게(8번) 값: 2부 중앙값
    qs, ik_err, knife_real, grip_rot = [], [], [], []
    q = q_seed.copy()
    t0 = time.time()
    for R, p in poses:
        q, ep, er = solve(R, p, q)
        qs.append(q.copy())
        ik_err.append((ep, er))
        Rk, pk = knife_from_link(kin.fk(q), a.sag)                # 로봇이 실제로 간 자세(IK 오차 포함)
        Rk, pk, rot = keep_above_board(Rk, pk, a.board_z, L)
        knife_real.append((Rk, pk))
        grip_rot.append(rot)
    ik_err = np.array(ik_err)
    print(f"IK {len(poses)} 자세 {time.time() - t0:.1f} 초: 위치 오차 최대 {ik_err[:, 0].max() * 1000:.2f} mm, "
          f"각도 최대 {ik_err[:, 1].max():.2f}°, 집게 안에서 돈 최대 {max(grip_rot):.1f}°", flush=True)

    # ---- 가우시안 준비
    arm = ArmGaussians(kin, dev)
    kg = KnifeGaussians(dev)
    Lt = torch.tensor(LIGHT, device=dev, dtype=torch.float32)
    # 두부 색: 실제 탑뷰 두부 윗면 가운데 색 / 윗면 밝기(0.62 + 0.38·L.z)
    med = cv2.imread(str(ROOT / "reports/89_tofu_gs/top_bg/median_raw.jpg"))
    mx0, my0, mx1, my1 = [int(v) for v in a.tofu_px]
    top_rgb = np.median(med[my0 + 15:my1 - 15, mx0 + 15:mx1 - 15].reshape(-1, 3), 0)[::-1] / 255
    tofu_rgb = torch.tensor(np.clip(top_rgb / (0.62 + 0.38 * LIGHT[2]), 0, 1), device=dev, dtype=torch.float32)
    tofu_var = torch.tensor(1 + (rng.random((sim.np, 1)) - 0.5) * 0.04, device=dev, dtype=torch.float32)
    origin = torch.tensor(sim.origin, device=dev)
    grid_cell = 0.002
    grid_n = int(round(sim.size / grid_cell))
    wrist_target = None
    widx = Path(a.wrist_index) if a.wrist_index and (Path(a.wrist_index) / "index.npz").exists() else None
    widx_T = np.load(widx / "index.npz")["T"] if widx is not None else None
    wcache, wsel = {}, []
    pa = (paste_a[..., 0].cpu().numpy() * 255).astype(np.uint8)
    pa = cv2.GaussianBlur(cv2.dilate(pa, np.ones((41, 41), np.uint8)), (0, 0), 6)      # 실제 프레임 바닥 고를 때 집게 가장자리 넉넉히 빼기
    paste_big_chw = torch.tensor(pa, device=dev, dtype=torch.float32)[None, None] / 255
    bc = backproject([tuple(a.board_px[:2]), (a.board_px[2], a.board_px[1]), tuple(a.board_px[2:]), (a.board_px[0], a.board_px[3])],
                     tc["K"], tc["dist"], T_top, a.board_z)
    board_rect = (float(bc[:, 0].min()), float(bc[:, 1].min()), float(bc[:, 0].max()), float(bc[:, 1].max()))
    print(f"도마 사각형(로봇 좌표) x {board_rect[0]:.3f}~{board_rect[2]:.3f}, y {board_rect[1]:.3f}~{board_rect[3]:.3f}; "
          f"손목 실제 프레임 색인 {0 if widx_T is None else len(widx_T)} 장", flush=True)
    Kc = cam_w.Kc
    uu, vv = torch.meshgrid(torch.arange(cam_w.W, device=dev, dtype=torch.float32) + 0.5,
                            torch.arange(cam_w.H, device=dev, dtype=torch.float32) + 0.5, indexing="xy")
    dirs = torch.stack([(uu - Kc[0, 2]) / Kc[0, 0], (vv - Kc[1, 2]) / Kc[1, 1], torch.ones_like(uu)], -1)

    every = int(round(1 / (a.fps * FRAME_S)))
    log = open(out / "states.jsonl", "w")
    prev = cv2.VideoWriter(str(out / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (1280, 360))
    sim.step_frame(FRAME_S)
    fi = 0
    tm = {"sim": 0.0, "render": 0.0}
    for si, (R, p) in enumerate(knife_real):
        t1 = time.time()
        sim.set_knife(R, p, FRAME_S)
        sim.step_frame(FRAME_S)
        if si % every:
            continue
        ti.sync()
        t2 = time.time()
        tm["sim"] += t2 - t1
        # ---- 두부 가우시안
        alive = sim.alive.to_torch(device=dev).bool()
        x = sim.x.to_torch(device=dev)[alive] + origin
        F = sim.F.to_torch(device=dev)[alive]
        cr = sim.crack.to_torch(device=dev)[alive].float()
        cov_t = (F @ F.transpose(1, 2)) * (0.7 * sp) ** 2 + torch.eye(3, device=dev) * (0.2 * sp) ** 2
        nrm, mag = density_normals(x, origin, grid_cell, grid_n)
        lam = (nrm @ Lt).clamp_min(0)[:, None]
        col_t = (tofu_rgb * (0.62 + 0.38 * lam) * tofu_var[alive]).clamp(0, 1)
        op_t = torch.full((len(x),), 0.95, device=dev)
        # ---- 칼, 팔
        mk, ck, colk, opk = kg(R, p)
        nk = (torch.tensor(R, device=dev, dtype=torch.float32) @ kg.n.T).T
        colk = (colk * (0.55 + 0.45 * (nk @ Lt).abs()[:, None]) + 0.3 * ((nk @ Lt).abs() ** 8)[:, None]
                * (colk.sum(1, keepdim=True) > 1)).clamp(0, 1)
        ma, ca, cola, opa = arm(qs[si])
        # ---- 탑뷰: 두부+칼+팔, 그림자(도마 위로 빛 방향을 따라 눌러 붙임)
        means = torch.cat([x, mk, ma])
        covs = torch.cat([cov_t, ck, ca])
        cols = torch.cat([col_t, colk, cola])
        ops = torch.cat([op_t, opk, opa])
        s_ = ((means[:, 2:3] - a.board_z) / Lt[2]).clamp_min(0)
        sh_m = means - s_ * Lt
        sh_m[:, 2] = a.board_z + 1e-4
        sh_c = torch.diag_embed(torch.tensor([1.0, 1.0, 0.01], device=dev).expand(len(means), 3)) * (1.5 * sp) ** 2
        sh_o = (0.10 * torch.exp(-s_[:, 0] / 0.04)).clamp(0, 0.10)
        img, al = rasterize(means, covs, cols, ops, T_top, cam_t, dev)
        shimg, shal = rasterize(sh_m, sh_c, torch.zeros(len(means), 1, device=dev), sh_o, T_top, cam_t, dev)
        layer = cam_t.warp(torch.cat([img[..., :3], al, shal], -1))
        rgb_l, a_l, s_l = layer[..., :3], layer[..., 3:4], layer[..., 4:5]
        comp = rgb_l + (1 - a_l) * bg_t * (1 - 0.6 * s_l)
        top_img = (comp.clamp(0, 1) * 255).byte().cpu().numpy()[:, :, ::-1]
        cv2.imwrite(str(out / f"top/{fi:04d}.jpg"), top_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        # ---- 손목: 바닥(탑뷰 배경 투영) + 두부 + 그림자, 원본 꼴로 바꾼 뒤 집게·칼 붙이기
        if not a.no_wrist:
            T_w = kin.fk(qs[si]) @ T_link_cam
            Rw = torch.tensor(T_w[:3, :3], device=dev, dtype=torch.float32)
            cw = torch.tensor(T_w[:3, 3], device=dev, dtype=torch.float32)
            dw = dirs @ Rw.T
            # 바닥: 도마 윗면(z = board_z, 도마 사각형 안) 아니면 조리대(z = counter_z)
            sb = (a.board_z - cw[2]) / dw[..., 2].clamp(max=-1e-4)
            Pb = cw + sb[..., None] * dw
            inb = (Pb[..., 0] > board_rect[0]) & (Pb[..., 0] < board_rect[2]) & (Pb[..., 1] > board_rect[1]) & (Pb[..., 1] < board_rect[3])
            sc = (a.counter_z - cw[2]) / dw[..., 2].clamp(max=-1e-4)
            Pg = torch.where(inb[..., None], Pb, cw + sc[..., None] * dw)
            # (1) 탑뷰 배경 투영(늘 있음, 흐림)
            Tt = torch.tensor(np.linalg.inv(T_top), device=dev, dtype=torch.float32)
            Pc = Pg @ Tt[:3, :3].T + Tt[:3, 3]
            Kt_ = torch.tensor(cam_t.K, device=dev, dtype=torch.float32)
            u = Kt_[0, 0] * Pc[..., 0] / Pc[..., 2] + Kt_[0, 2]
            v = Kt_[1, 1] * Pc[..., 1] / Pc[..., 2] + Kt_[1, 2]
            g = torch.stack([u / bg_und.shape[1] * 2 - 1, v / bg_und.shape[0] * 2 - 1], -1)[None]
            ground = torch.nn.functional.grid_sample(bg_und_t, g, mode="bilinear", padding_mode="border",
                                                     align_corners=False)[0].permute(1, 2, 0)
            # (2) 자세가 가장 가까운 실제 손목 프레임을 같은 바닥 평면으로 옮겨 붙임(있는 곳만)
            if widx is not None:
                dpos = np.linalg.norm(widx_T[:, :3, 3] - T_w[:3, 3], axis=1) * 100
                cosang = np.clip((np.einsum("nij,ij->n", widx_T[:, :3, :3], T_w[:3, :3]) - 1) / 2, -1, 1)
                cost = dpos + 0.5 * np.degrees(np.arccos(cosang))
                order = np.argsort(cost)[:3]                           # 가까운 3 장: 먼 것부터 덮어 가장 가까운 것이 이김
                wsel.append((int(order[0]), round(float(cost[order[0]]), 2)))
                k1, k2, p1, p2 = [float(v_) for v_ in list(cam_w.D[:4])]
                k3 = float(cam_w.D[4]) if len(cam_w.D) > 4 else 0.0
                for j in order[::-1]:
                    j = int(j)
                    if j not in wcache:
                        if len(wcache) > 64:
                            wcache.pop(next(iter(wcache)))
                        im = cv2.imread(str(widx / f"{j:05d}.jpg"))
                        wcache[j] = torch.tensor(im[:, :, ::-1].copy(), device=dev, dtype=torch.float32).permute(2, 0, 1)[None] / 255
                    Tr_t = torch.tensor(np.linalg.inv(widx_T[j]), device=dev, dtype=torch.float32)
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
                    real = torch.nn.functional.grid_sample(torch.cat([wcache[j], paste_big_chw], 1), gr_, mode="bilinear",
                                                           padding_mode="zeros", align_corners=False)[0].permute(1, 2, 0)
                    okr = ((zr > 0.01) & (ur > 2) & (ur < cam_w.w - 3) & (vr > 2) & (vr < cam_w.h - 3) & (r2 < 1.5)).float()[..., None]
                    okr = okr * (1 - real[..., 3:4]).clamp(0, 1)       # 실제 프레임의 집게·칼 자리(넉넉히)는 바닥이 아님
                    ground = real[..., :3] * okr + ground * (1 - okr)
            imw, alw = rasterize(torch.cat([x]), cov_t, col_t, op_t, T_w, cam_w, dev)
            nt_ = len(x)
            shw, shaw = rasterize(sh_m[:nt_], sh_c[:nt_], torch.zeros(nt_, 1, device=dev), sh_o[:nt_], T_w, cam_w, dev)
            lw = cam_w.warp(torch.cat([imw[..., :3], alw, shaw, ground], -1))
            rgb_w, a_w, s_w, gr = lw[..., :3], lw[..., 3:4], lw[..., 4:5], lw[..., 5:8]
            base = gr * (1 - 0.6 * s_w)
            if wrist_target is None and widx is not None:
                wrist_target = torch.ones(3, device=dev)
            if wrist_target is None:                                 # 실제 손목 화면 바닥 밝기에 맞추는 이득(첫 프레임에서 한 번)
                pm = paste_a[..., 0] < 0.1
                real_bg = paste_rgb[pm].mean(0)
                wrist_target = (real_bg / base[pm].mean(0).clamp_min(1e-3)).clamp(0.6, 1.6)
            compw = rgb_w * wrist_target + (1 - a_w) * base * wrist_target
            compw = compw * (1 - paste_a) + paste_rgb * paste_a
            wr_img = (compw.clamp(0, 1) * 255).byte().cpu().numpy()[:, :, ::-1]
            cv2.imwrite(str(out / f"wrist/{fi:04d}.jpg"), wr_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        else:
            wr_img = np.zeros_like(top_img)
        prev.write(np.hstack([cv2.resize(top_img, (640, 360)), cv2.resize(wr_img, (640, 360))]))
        q8 = np.r_[np.degrees(qs[si]), np.degrees(grip8)]
        Tk = np.eye(4)
        Tk[:3, :3], Tk[:3, 3] = R, p
        log.write(json.dumps({"i": fi, "t": round(si * FRAME_S, 4), "phase": phase[si], "q_deg": np.round(q8, 3).tolist(),
                              "knife_T_base": np.round(Tk, 5).tolist(), "grip_rot_deg": round(grip_rot[si], 2),
                              "ik_err_mm": round(float(ik_err[si, 0]) * 1000, 3), "alive": int(len(x)),
                              "cracked": int(cr.sum().item())}) + "\n")
        tm["render"] += time.time() - t2
        fi += 1
        if fi % 50 == 0:
            print(f"  프레임 {fi} (시뮬 {si}/{len(poses)}), 시뮬 {tm['sim']:.0f} 초, 그림 {tm['render']:.0f} 초", flush=True)
        if a.max_frames and fi >= a.max_frames:
            break
    prev.release()
    log.close()
    meta = {"seed": a.seed, "frames": fi, "fps": a.fps, "plan": a.plan, "cut_xs": [round(c, 4) for c in cut_xs], **plan_info,
            "yaw0_deg": round(yaw0, 2), "speed": round(speed, 3), "sag_deg": a.sag, "board_z": a.board_z,
            "tofu_size_m": [round(v, 4) for v in tofu], "tofu_centre": [round(v, 4) for v in centre],
            "particles": sim.np, "n_grid": a.n_grid, "dx_mm": round(sim.dx * 1000, 2), "material": sim.material,
            "knife": {"blade_len": KNIFE["blade"]["len"], "blade_h": KNIFE["blade"]["h"], "grasp": "fist (vworld/world.py)"},
            "grip8_deg": round(math.degrees(grip8), 3), "ik_err_max_mm": round(float(ik_err[:, 0].max()) * 1000, 3),
            "grip_rot_max_deg": round(float(max(grip_rot)), 2),
            "wrist_bg": "실제 손목 프레임(자세 최근접) 바닥 평면 옮겨 붙이기" if widx is not None else "탑뷰 배경 투영",
            "wrist_match_cost_median": float(np.median([c for _, c in wsel])) if wsel else None,
            "cams": {"top": a.top_cam, "wrist": "cameras.json wrist (K, dist, T_link_cam)"},
            "images": "원본 카메라 꼴(왜곡 있음) 1280×720 JPEG", "time_s": {k: round(v, 1) for k, v in tm.items()},
            "assumptions": "도마 z 1.9 cm·두부 높이 4 cm·두부 자리=탑뷰 되투영(팀 확인 전), 칼 처짐 9° 고정"}
    json.dump(meta, open(out / "meta.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: meta[k] for k in ("frames", "tofu_size_m", "cut_xs", "ik_err_max_mm", "grip_rot_max_deg", "time_s")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
