"""두부 썰기 합성 에피소드 생성기 w1 (12-09 밤, reports/90): v3 의 칼 궤적·IK·DART·다가가기·화면 합성은 그대로 두고
물리만 팀원 Taichi 임시 MPM → 우리+팀원 Warp MPM(scripts/cutting/tofu_warp/warp_tofu.py)으로 바꿨다.

v3(scripts/cutting/tofu_gs/gen_tofu_episode_v3.py, 12-09 21:35 다른 세션)에서 가져온 것: up 단계 절단면 안 당기기·도달 높이 검사,
다가가기 경유점 고르기·칼/관절 속도 상한, 두부 색 증강(밝기·따뜻함 축), 손목 배경 48 px 페더링.
바꾼 것(물리):
  - 솔버: <simfoundry root>(조각마다 격자 장 → 입자 손실 0, 잘린 조각 다시 안 붙음, 빠른3).
  - 축척: 물리는 실제 크기(FK ÷ 1.35, 두부 약 9.8 × 10.5 × 3.0 cm), 화면·관절은 FK 그대로(warp_tofu.py 머리말).
  - 재료: food_variation.py 두부(E 26.4 kPa CV 10 %, G_c 3 J/m² CV 15 %, ρ 1060 CV 1 %, 이완 E/4) — seed 마다, 모서리 둥글기도.
  - 접착: warp_fixes film3 물막 × wet(얇게·두껍게 같은 규칙, wet = 붙드는 두께 h × --wet_per_cm), 조각 면 맞춤(anchor).
  - 칼질 시작(begin_cut): 그 줄 첫 칼질의 tilt 첫 프레임(칼이 두부 위 수평일 때). 같은 줄 다시 썰기는 이어서 가른다.
  - 칼 힘(실제 N)을 states.jsonl 에 남긴다.
  - 그림: 조각마다 따로 밀도 법선(맞닿은 조각 절단면이 뭉개지지 않게).

실행: ${PYTHON:-python3} scripts/cutting/tofu_warp/gen_tofu_episode_w.py --out <폴더> --seed 16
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tofu_gs"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "food"))
import dataclasses  # noqa: E402

import food_variation as fv  # noqa: E402
from warp_tofu import FIRM_TOFU, WarpTofu  # noqa: E402
from render_w import piece_normals_lattice  # noqa: E402
from robot import (GRASP_R, KNIFE, ROOT, ArmGaussians, Kin, KnifeGaussians, ik_link,  # noqa: E402
                   knife_origin, load_cams, load_states)
from tofu_cut_gs import density_normals  # noqa: E402
from gen_tofu_episode import (C_GRIP, FRAME_S, LIGHT, Cam, backproject, keep_above_board, knife_R,  # noqa: E402
                              rasterize, rot_x)
from gen_tofu_episode_v2 import JOINT_LIM_DEG, RHO_G, TASKS, knife_from_link2, link_from_knife2, smooth_ou_noise  # noqa: E402

# [v3] up 단계에서도 칼날이 두부 안에 잠겨 있으므로 CONTACT 에 포함(IK 정밀도 우선 + DART 0.2° 유지)
CONTACT_V3 = ("tilt", "push", "saw", "rock", "up")


# ---------------------------------------------------------------- 칼 궤적 v3 (절단면 내 뒤로 당기며 도달 가능한 up/lift)
def stroke_plan3(rng, passes, tofu_sz, tofu_yaw, board_z, L, speed, feas, thin):
    ok = (lambda R, p: True) if feas is None else (lambda R, p: feas(R, p) < 4.0)
    tz = board_z + tofu_sz[2]
    hover = tz + 0.012
    psi = math.radians(tofu_yaw)
    u = np.array([math.cos(psi), math.sin(psi), 0.0])
    w = np.array([-math.sin(psi), math.cos(psi), 0.0])
    poses, phase = [], []

    def add(R, p, ph):
        poses.append((R, np.asarray(p, float)))
        phase.append(ph)

    def lerp_n(sec):
        return max(2, int(round(sec / speed / FRAME_S)))

    dys = (0, -1.5, 1.5, -3, 3) if thin else (0, -6, 6, -12, 12, -18, 18, -24, -30)
    cur = None
    info = dict(tilt_deg=[], lift_deg=[], yaw_deg=[], z_bot_mm=[], up_z_mm=[])
    for k, ps in enumerate(passes):
        gap = rng.uniform(0.06, 0.08)
        push = rng.uniform(0.04, 0.05)
        z_bot = ps["z_bot"]
        line_c = np.array([ps["line"][0], ps["line"][1], 0.0])

        def geom(yaw):
            d = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
            half = abs(d @ u) * tofu_sz[0] / 2 + abs(d @ w) * tofu_sz[1] / 2
            heel_end = line_c - d * (half + gap)
            return d, heel_end, heel_end - d * push
        for dy in dys:
            yaw = ps["yaw"] + dy
            d, heel_end, heel_start = geom(yaw)
            R_level = knife_R(yaw, 0.0)
            if ok(R_level, [heel_start[0], heel_start[1], hover]) and ok(R_level, [heel_end[0], heel_end[1], z_bot]):
                break
        P_start = np.array([heel_start[0], heel_start[1], hover])
        tilt = rng.uniform(-13.0, -10.0)
        while tilt < -1.0 and not ok(knife_R(yaw, tilt), P_start):
            tilt += 1.5
        info["tilt_deg"].append(round(tilt, 1))
        info["yaw_deg"].append(round(yaw, 1))
        info["z_bot_mm"].append(round((z_bot - board_z) * 1000, 1))
        if cur is not None:
            Rc, pc = cur
            # 도달 가능한 공중 들기 높이 선택
            up_z = pc[2]
            for dz_l in (0.015, 0.010, 0.005, 0.0):
                cand_z = max(pc[2], hover + dz_l)
                if ok(Rc, [pc[0], pc[1], cand_z]):
                    up_z = cand_z
                    break
            up = np.array([pc[0], pc[1], up_z])
            n = lerp_n(0.9)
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
        n = lerp_n(rng.uniform(1.6, 2.4))
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * i / n)
            add(knife_R(yaw, tilt * s), P_start, f"tilt{k}")
        n = lerp_n(rng.uniform(7.5, 10.5))
        for i in range(1, n + 1):
            s = i / n
            se = 0.5 - 0.5 * math.cos(math.pi * s)
            p = heel_start + d * push * s
            add(knife_R(yaw, tilt * (1 - se)), [p[0], p[1], hover + (z_bot - hover) * se], f"push{k}")
        back = rng.uniform(0.02, 0.03)
        n = lerp_n(rng.uniform(2.5, 3.5))
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(2 * math.pi * i / n)
            p = heel_end - d * back * s
            add(R_level, [p[0], p[1], z_bot], f"saw{k}")
        tip = np.array([heel_end[0], heel_end[1], z_bot]) + R_level[:, 1] * L
        n = lerp_n(rng.uniform(1.5, 2.2))
        lift_deg = rng.uniform(-11.0, -8.0)
        while lift_deg < -1.0 and not ok(knife_R(yaw, lift_deg), tip - knife_R(yaw, lift_deg)[:, 1] * L):
            lift_deg += 1.5
        info["lift_deg"].append(round(lift_deg, 1))
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * i / n)
            R = knife_R(yaw, lift_deg * s)
            add(R, tip - R[:, 1] * L, f"rock{k}")
        # [v3] 빼 올리기(up): 절단면(같은 yaw·line_c) 안에서 heel_start 쪽으로 당기며 도달 가능한 높이로 상승
        cur = poses[-1]
        Rc, pc = cur
        top_z = hover
        for dz_u in (0.015, 0.010, 0.005, 0.0):
            if ok(R_level, [heel_start[0], heel_start[1], hover + dz_u]):
                top_z = hover + dz_u
                break
        info["up_z_mm"].append(round((top_z - tz) * 1000, 1))
        top = np.array([heel_start[0], heel_start[1], top_z])
        n = lerp_n(rng.uniform(1.8, 2.5))
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * i / n)
            add(knife_R(yaw, lift_deg * (1 - s)), pc + (top - pc) * s, f"up{k}")
        cur = poses[-1]
    for _ in range(lerp_n(1.0)):
        add(*cur, "rest")
    return poses, phase, info


def measure_up_plane_drift(knife_real, phase, ztop_t, L):
    """[v3 진단] up 구간 중 칼날 최저점이 두부 윗면(ztop_t - 2 mm) 아래에 있을 때,
    칼 자체 절단면 법선(R_start[:, 0]) 방향으로 벗어난 최대 거리(mm)."""
    max_lat = 0.0
    i = 0
    while i < len(phase):
        ph = phase[i]
        if ph.startswith("up"):
            j = i
            while j < len(phase) and phase[j] == ph:
                j += 1
            R0, p0 = knife_real[max(0, i - 1)]
            n0 = R0[:, 0]
            p0_mid = p0 + R0[:, 1] * (0.5 * L)
            for k in range(i, j):
                Rk, pk = knife_real[k]
                zs = [pk[2] + Rk[2, 1] * s for s in (0.0, 0.5 * L, L)]
                if min(zs) < ztop_t - 0.002:
                    pk_mid = pk + Rk[:, 1] * (0.5 * L)
                    lat = float((pk_mid - p0_mid) @ n0) * 1000.0
                    if abs(lat) > abs(max_lat):
                        max_lat = lat
            i = j
        else:
            i += 1
    return max_lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kind", default="auto", choices=("auto", "thin", "thick"))
    ap.add_argument("--aug", type=int, default=1)
    ap.add_argument("--top_cam", default=str(ROOT / "reports/89_tofu_gs/calib_top2/top_cam_refined.json"))
    ap.add_argument("--top_bg", default=str(ROOT / "reports/89_tofu_gs/top_bg2/top_bg_raw.jpg"))
    ap.add_argument("--paste", default=str(ROOT / "reports/89_tofu_gs/wrist_paste"))
    ap.add_argument("--board_z", type=float, default=0.019)
    ap.add_argument("--tofu_h", type=float, default=0.04)
    ap.add_argument("--tofu_px", type=float, nargs=4, default=(466, 256, 617, 413))
    ap.add_argument("--jitter_xy", type=float, default=0.015)
    ap.add_argument("--jitter_size", type=float, default=0.06)
    ap.add_argument("--fk_per_real", type=float, default=1.35)
    ap.add_argument("--thick_cm", type=float, default=3.2)
    ap.add_argument("--thick_sd", type=float, default=0.3)
    ap.add_argument("--thin_cm", type=float, default=0.8)
    ap.add_argument("--thin_sd", type=float, default=0.08)
    ap.add_argument("--n_thin", type=int, default=2)
    ap.add_argument("--hold_cm", type=float, default=1.0)
    ap.add_argument("--hold_sd", type=float, default=0.15)
    ap.add_argument("--film_k", type=float, default=0.55)
    ap.add_argument("--film_sigma_k", type=float, default=2.6)
    ap.add_argument("--film_cells", type=float, default=2.0)
    ap.add_argument("--dx_thin", type=float, default=0.0026)
    ap.add_argument("--dt_thin", type=float, default=2.5e-4)
    ap.add_argument("--dx_thick", type=float, default=0.0039)
    ap.add_argument("--dt_thick", type=float, default=4.0e-4)
    ap.add_argument("--kerf_edge_cells", type=float, default=0.75)
    ap.add_argument("--crack_cells", type=float, default=0.75)
    ap.add_argument("--crumb_mass_far", type=float, default=0.75)
    ap.add_argument("--crumb_mass_near", type=float, default=0.40)
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--recut_p", type=float, default=0.2)
    ap.add_argument("--dart_p", type=float, default=0.5)
    ap.add_argument("--dart_air_deg", type=float, default=0.7)
    ap.add_argument("--dart_cut_deg", type=float, default=0.2)
    ap.add_argument("--dart_smooth_s", type=float, default=0.2)
    ap.add_argument("--sag", type=float, default=9.0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--no_wrist", action="store_true")
    ap.add_argument("--wrist_index", default=str(ROOT / "data/tofu_gs/wrist_index"))
    ap.add_argument("--wrist_feather_px", type=float, default=48.0, help="[v3] 손목 실제 프레임 가장자리 페더링 폭(px)")
    ap.add_argument("--counter_z", type=float, default=0.0)
    ap.add_argument("--board_px", type=float, nargs=4, default=(290, 190, 750, 515))
    ap.add_argument("--arch", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--plan_only", action="store_true")
    ap.add_argument("--scene_only", action="store_true", help="물리·그림 없이 장면(meta.json)·계획 관절(states.jsonl)만 — 닫힌 고리 시험 장면용, CPU")
    ap.add_argument("--freeze_gap_cm", type=float, default=4.0)
    ap.add_argument("--ik_jump_w", type=float, default=2.0)
    ap.add_argument("--settle_s", type=float, default=1.0)
    ap.add_argument("--freeze_min", type=float, default=0.2)
    ap.add_argument("--ap_v_dn", type=float, default=0.08, help="[v3] 다가가기 내려오기 칼 최대 속도 상한(m/s FK)")
    ap.add_argument("--ap_w_dn", type=float, default=25.0, help="[v3] 다가가기 내려오기 관절 최대 속도 상한(°/s)")
    ap.add_argument("--ap_v_move", type=float, default=0.12, help="[v3] 시작→경유점 칼 최대 속도 상한(m/s FK)")
    ap.add_argument("--ap_w_move", type=float, default=30.0, help="[v3] 시작→경유점 관절 최대 속도 상한(°/s)")
    ap.add_argument("--dx_thin_w", type=float, default=2.5e-3, help="[w] Warp 격자(실제 m), 얇게")
    ap.add_argument("--dx_thick_w", type=float, default=3.0e-3, help="[w] Warp 격자(실제 m), 두껍게")
    ap.add_argument("--wet_per_cm", type=float, default=3.3, help="[w] film3 물막 세기 배율 = 붙드는 두께(cm) × 이 값(오이 film3: wet 1 → 약 3 mm)")
    ap.add_argument("--adh_thick", type=int, default=1, help="[w] 두껍게 썰기에도 같은 물막(1)")
    ap.add_argument("--vary_mat", type=int, default=1, help="[w] food_variation 두부 재료·모서리 뽑기")
    ap.add_argument("--settle_w", type=float, default=0.5, help="[w] 칼 들이기 전 내려앉히기(초)")
    ap.add_argument("--side_margin_w", type=float, default=None, help="계산 상자 옆 여백(실제 m). 기본: 얇게 0.07(붙은 편이 칼 빼 올리기·쉬기를 따라 옆 4.4 cm·위 6.4 cm 까지 감 — 12-09 ep0017·ep0103 벽 띠 경고), 두껍게 0.03")
    ap.add_argument("--top_margin_w", type=float, default=None, help="계산 상자 위 여백(실제 m). 기본: 얇게 0.09, 두껍게 0.07")
    ap.add_argument("--sep_damp", type=float, default=300.0)
    ap.add_argument("--bounce_damp", type=float, default=50.0)
    ap.add_argument("--spine_topple", type=float, default=4.0)
    ap.add_argument("--spine_below", type=float, default=0.75, help="[w2] 칼등 아래 입자 비율이 이 값 이하(윗부분 25%가 칼등 위로 밀림)일 때 칼등 넘어뜨리기·해당 조각 접착 해제")
    ap.add_argument("--spine_near", type=float, default=0.015, help="[w2] 칼등 넘어뜨리기 무게중심 칼 평면 거리 상한(실제 m)")
    ap.add_argument("--spine_adh_off", type=int, default=1, help="[w2] 칼등 위로 밀린 조각만 접착 해제(1)")
    ap.add_argument("--sep_active_only", type=int, default=1, help="[w2] 칼 옆 감쇠를 지금 칼질 대상 조각에만 적용(칼에 붙어 올라간 앞 조각 얼림 방지, 1)")
    ap.add_argument("--relax_ratio", type=float, default=0.0, help="[w2] 점탄성 이완 비율(0=이완 끔→내내 E≈26.4 kPa 부침용 단단함, 속도 손해 0%; 음수=원래 E/4)")
    a = ap.parse_args()
    T_START = time.time()


    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda" if not (a.plan_only or a.scene_only) else "cpu"
    kind = a.kind if a.kind != "auto" else ("thin" if a.seed % 2 else "thick")
    thin = kind == "thin"
    side_m = a.side_margin_w if a.side_margin_w is not None else (0.07 if thin else 0.03)
    top_m = a.top_margin_w if a.top_margin_w is not None else (0.09 if thin else 0.07)
    aug = bool(a.aug)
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
    bg_und = cv2.undistort(bg_raw, np.array(tc["K"]), np.array(tc["dist"]))
    bg_und_t = torch.tensor(bg_und[:, :, ::-1].copy(), device=dev, dtype=torch.float32).permute(2, 0, 1)[None] / 255
    paste_rgb = torch.tensor(cv2.imread(str(Path(a.paste) / "paste_rgb.png"))[:, :, ::-1].copy(), device=dev, dtype=torch.float32) / 255
    paste_a = torch.tensor(cv2.imread(str(Path(a.paste) / "paste_mask.png"), 0), device=dev, dtype=torch.float32)[..., None] / 255

    # ---- 두부 자리·크기·방향
    x0, y0, x1, y1 = a.tofu_px
    ztop = a.board_z + a.tofu_h
    P = backproject([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], tc["K"], tc["dist"], T_top, ztop)
    c0 = P.mean(0)[:2]
    sx = 0.5 * (abs(P[1, 0] - P[0, 0]) + abs(P[2, 0] - P[3, 0]))
    sy = 0.5 * (abs(P[0, 1] - P[3, 1]) + abs(P[1, 1] - P[2, 1]))
    f = 1 + rng.uniform(-a.jitter_size, a.jitter_size, 2)
    tofu = (float(sx * f[0]), float(sy * f[1]), float(a.tofu_h * (1 + rng.uniform(-0.05, 0.05))))
    jxy = 0.03 if aug else a.jitter_xy
    centre = (float(c0[0] + rng.uniform(-jxy, jxy)), float(c0[1] + rng.uniform(-jxy, jxy)))
    tofu_yaw = float(rng.uniform(-8.0, 8.0)) if aug else 0.0
    psi = math.radians(tofu_yaw)
    u2 = np.array([math.cos(psi), math.sin(psi)])
    ext = max(abs(math.cos(psi)) * tofu[0] + abs(math.sin(psi)) * tofu[1], abs(math.sin(psi)) * tofu[0] + abs(math.cos(psi)) * tofu[1])
    size = ext + a.margin
    dx_w = a.dx_thin_w if thin else a.dx_thick_w
    crack = 0.0
    blade_mu = float(FIRM_TOFU.knife_friction)
    hold_cm = float(np.clip(rng.normal(a.hold_cm, a.hold_sd), a.hold_cm - 2 * a.hold_sd, a.hold_cm + 2 * a.hold_sd)) if a.hold_sd > 0 else a.hold_cm
    wet = hold_cm * a.wet_per_cm if (thin or a.adh_thick) else None
    tau = 0.0
    fvv = fv.sample("tofu", a.seed)["values"] if a.vary_mat else None
    mat = FIRM_TOFU
    if fvv is not None:
        mat = dataclasses.replace(FIRM_TOFU, youngs_modulus=float(fvv["E"]), fracture_energy=float(fvv["Gc"]), density=float(fvv["rho"]),
                                  relaxed_modulus=float(fvv["relaxed_E"]), tensile_strength=float(fvv["E"]) / 10.0)
    if a.relax_ratio == 0.0:
        mat = dataclasses.replace(mat, relaxed_modulus=0.0, relaxation_time=0.0)
    elif a.relax_ratio > 0.0:
        mat = dataclasses.replace(mat, relaxed_modulus=float(mat.youngs_modulus) * float(a.relax_ratio))
    r_edge = float(fvv["r_edge"]) if fvv is not None else 0.003
    blk = np.array(tofu, float) / a.fk_per_real

    def inside(q):   # 둥근 모서리 상자(모든 모서리 반지름 r_edge), q = 상자 아래 모서리 기준(실제 m)
        h_ = blk / 2
        r_ = min(r_edge, 0.45 * float(h_.min()))
        d_ = np.abs(q - h_) - (h_ - r_)
        return np.linalg.norm(np.maximum(d_, 0.0), axis=1) <= r_
    sim = WarpTofu(centre, tofu_yaw, tofu, a.board_z, s=a.fk_per_real, mat=mat, dx=dx_w, inside=inside,
                   blade_len=KNIFE["blade"]["len"], blade_h=KNIFE["blade"]["h"], blade_t=KNIFE["blade"]["t"], wet=wet, seed=a.seed,
                   device=("cpu" if (a.plan_only or a.scene_only) else "cuda:0"), top_margin=top_m, side_margin=side_m, sep_damp=a.sep_damp,
                   bounce_damp=a.bounce_damp, spine_topple=a.spine_topple, spine_below=a.spine_below, spine_near=a.spine_near,
                   spine_adh_off=bool(a.spine_adh_off), spine_non_active=True, sep_active_only=bool(a.sep_active_only))
    sp = sim.spacing_fk()
    x_init = sim.positions_fk()

    # ---- 칼질 선
    if thin:
        th_cm = [float(np.clip(rng.normal(a.thin_cm, a.thin_sd), a.thin_cm - 2 * a.thin_sd, a.thin_cm + 2 * a.thin_sd)) for _ in range(a.n_thin)]
    else:
        th_cm = [float(np.clip(rng.normal(a.thick_cm, a.thick_sd), a.thick_cm - 2 * a.thick_sd, a.thick_cm + 2 * a.thick_sd)) for _ in range(2)]
    th_fk = [c / 100 * a.fk_per_real for c in th_cm]
    dist = np.cumsum(th_fk)
    lines = [np.array(centre) + u2 * (-tofu[0] / 2 + d_) for d_ in dist]
    yaw_base = 90.0 + tofu_yaw + (rng.uniform(0.0, 2.0) if thin else rng.uniform(0.0, 5.0))
    assert knife_R(yaw_base, 0.0)[:, 0] @ np.r_[u2, 0.0] > 0.9, "칼 x 축이 +u 가 아니면 film_side 를 바꿔야 함"
    passes, recut = [], []
    for k, ln in enumerate(lines):
        yaw_k = yaw_base + (rng.uniform(-0.5, 0.5) if thin else rng.uniform(-2.0, 2.0))
        rc = bool(aug and rng.random() < a.recut_p)
        recut.append(rc)
        if rc:
            passes.append(dict(line=ln, yaw=yaw_k, z_bot=a.board_z + rng.uniform(0.008, 0.015), cut=k))
        passes.append(dict(line=ln, yaw=yaw_k, z_bot=a.board_z + 0.0015, cut=k))
    uc = (x_init[:, :2] - np.array(centre)) @ u2 + tofu[0] / 2
    piece = np.searchsorted(dist, uc)
    freeze = None
    if not (a.plan_only or a.scene_only) and a.settle_w > 0:
        sim.settle(a.settle_w)
    print(f"[v3/{kind}] 두부 {np.round(np.array(tofu) * 100, 1)} cm 돌림 {tofu_yaw:.1f}°, 가운데 {np.round(centre, 3)}, "
          f"두께(실제) {np.round(th_cm, 2)} cm, 붙드는 두께 {hold_cm:.2f} cm(τ {tau:.0f} Pa), 다시 썰기 {recut}, "
          f"입자 {sim.n}, 격자 {sim.sim.grid_shape} (칸 {dx_w * 1000:.2f} mm 실제, dt {sim.sim.dt * 1e6:.0f} µs), 물막 wet {wet}, "
          f"E {mat.youngs_modulus / 1e3:.1f} kPa G_c {mat.fracture_energy:.2f} ρ {mat.density:.0f} 모서리 {r_edge * 1e3:.1f} mm", flush=True)

    # ---- 칼 궤적 → IK
    L = KNIFE["blade"]["len"]
    sag = float(rng.uniform(6.0, 12.0)) if aug else a.sag
    roll = float(rng.uniform(-4.0, 4.0)) if aug else 0.0
    speed = a.speed * rng.uniform(0.85, 1.2)
    kin = Kin()
    t_st, q_st, _ = load_states("tofu9_real_20261208_part2")
    q_seed = q_st[np.argmin(np.abs(t_st - (t_st[0] + 5.38 * 60)))][:7]

    def solve(R, p, q0):
        T = link_from_knife2(R, p, sag, roll)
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

    def solve_seq(R, p, q0, air=True):
        T = link_from_knife2(R, p, sag, roll)
        best = ik_link(kin, T, q0, iters=150, restarts=0)
        if best[1] * 1000 + best[2] > 3.0:
            def cost(c):
                return c[1] * 1000 + c[2] + (a.ik_jump_w if air else 0.0) * float(np.degrees(np.abs(np.asarray(c[0]) - q0)).max())
            cb = cost(best)
            for qs0 in (q_seed, q0 + rng.normal(0, 0.15, 7), q_seed + rng.normal(0, 0.15, 7)):
                c = ik_link(kin, T, qs0, iters=300, restarts=0)
                cc = cost(c)
                if cc < cb:
                    best, cb = c, cc
        return best

    poses, phase, plan_info = stroke_plan3(rng, passes, tofu, tofu_yaw, a.board_z, L, speed, feas, thin)
    print(f"계획: 칼질 {len(passes)}번 {plan_info}", flush=True)
    grip8 = float(np.median(q_st[:, 7]))
    t0 = time.time()
    q_nom, ik_err = [], []
    q = q_seed.copy()
    for (R, p), ph_ in zip(poses, phase):
        # [v3] up 은 칼이 두부 안에 있으므로 air=False(정밀도 우선)
        air = ph_.rstrip("0123456789") in ("lift", "move", "rest")
        q, ep, er = solve_seq(R, p, q, air) if a.ik_jump_w > 0 else solve(R, p, q)
        q_nom.append(q.copy())
        ik_err.append((ep, er))

    # ---- DART (up 도 CONTACT_V3 에 포함 → 칼이 두부 위로 빠질 때까지 0.2° 유지)
    lim = np.radians(JOINT_LIM_DEG)
    dart = bool(aug and rng.random() < a.dart_p)
    dart_amp = float(rng.uniform(0.5, 1.0)) if dart else 0.0
    q_exe = list(q_nom)
    if dart:
        n = len(poses)
        incut = np.array([any(phase[i].startswith(c) for c in CONTACT_V3) for i in range(n)], float)
        gk = np.exp(-0.5 * (np.arange(-24, 25) / 6.0) ** 2)
        incut = np.convolve(np.pad(incut, 24, mode="edge"), gk / gk.sum(), mode="valid")
        sd = np.radians(dart_amp * (a.dart_air_deg * (1 - incut) + a.dart_cut_deg * incut))
        ramp = np.clip(np.arange(n) / 30.0, 0.0, 1.0)
        sd = sd * (0.5 - 0.5 * np.cos(np.pi * ramp))
        nq = smooth_ou_noise(rng, n, 7, 0.6, FRAME_S, a.dart_smooth_s) * sd[:, None]
        q_exe = [np.clip(q_nom[i] + nq[i], lim[:, 0], lim[:, 1]) for i in range(n)]

    # ---- [v3] 다가가기: 도달 가능한 경유점 선택 + 칼·관절 속도 상한 적용
    ztop_t = a.board_z + tofu[2]
    wv = np.array([-u2[1], u2[0]])
    bl = np.linspace(0, L, 25)

    def min_gap(qs):
        g = 9.0
        for q_ in qs:
            Rk_, pk_ = knife_from_link2(kin.fk(q_), sag, roll)
            pts = pk_[None] + bl[:, None] * Rk_[:, 1][None]
            rel = pts[:, :2] - np.array(centre)
            inside = (np.abs(rel @ u2) < tofu[0] / 2 + 0.01) & (np.abs(rel @ wv) < tofu[1] / 2 + 0.01)
            if inside.any():
                g = min(g, float((pts[inside, 2] - ztop_t).min()))
        return g

    approach = {"tries": 0, "min_gap_mm": None, "descend_s": None, "wp_swing_deg": None, "descend_vmax_cm_s": None, "ap_wmax_deg_s": None}
    if aug:
        t1_, q1_, _ = load_states("tofu9_real_20261208")
        R0, p0 = poses[0]
        d0 = R0[:, 1]
        best_wp = None
        for dz_t, back_t in ((0.05, 0.0), (0.05, 0.02), (0.05, 0.04), (0.04, 0.02), (0.04, 0.04), (0.035, 0.03), (0.03, 0.04)):
            qt = np.asarray(q_nom[0])
            for frac in (0.25, 0.5, 0.75, 1.0):
                pt = p0 - d0 * (back_t * frac) + np.array([0.0, 0.0, dz_t * frac])
                qt, ep_, _ = ik_link(kin, link_from_knife2(R0, pt, sag, roll), qt, iters=60, restarts=0)
                qt = np.asarray(qt)
            err_mm = ep_ * 1000.0
            swing = float(np.degrees(np.abs(qt - np.asarray(q_nom[0]))).max())
            _, pwp = knife_from_link2(kin.fk(qt), sag, roll)
            dz_real = float(pwp[2] - p0[2])
            if dz_real >= 0.020:
                score = err_mm + 0.5 * swing
                if best_wp is None or score < best_wp[0]:
                    best_wp = (score, qt, err_mm, swing, dz_real)
        if best_wp is not None:
            q_wp = best_wp[1]
        else:
            q_wp = np.asarray(q_nom[0])
            for dz_ in (0.01, 0.02, 0.03, 0.04, 0.05):
                q_wp = np.asarray(ik_link(kin, link_from_knife2(R0, p0 + np.array([0, 0, dz_]), sag, roll), q_wp, iters=60, restarts=0)[0])
        _, p_wp = knife_from_link2(kin.fk(q_wp), sag, roll)
        dist_dn = float(np.linalg.norm(p_wp - p0))
        swing_dn = float(np.degrees(np.abs(q_wp - np.asarray(q_nom[0]))).max())
        t_dn = max(1.0 / speed, (math.pi / 2) * dist_dn / a.ap_v_dn, (math.pi / 2) * swing_dn / a.ap_w_dn)
        n_dn = int(round(t_dn / FRAME_S))
        base_ap_t = rng.uniform(2.0, 3.0) / speed
        cosr = lambda i, n_: 0.5 - 0.5 * math.cos(math.pi * i / n_)
        for tries in range(1, 11):
            qh = q1_[0][:7] + rng.uniform(0, 1) * (q_st[0][:7] - q1_[0][:7])
            q_start = np.clip(qh + np.radians(rng.normal(0, 3.0, 7)), lim[:, 0] + 0.01, lim[:, 1] - 0.01)
            _, p_st = knife_from_link2(kin.fk(q_start), sag, roll)
            dist_ap = float(np.linalg.norm(p_wp - p_st))
            swing_ap = float(np.degrees(np.abs(q_wp - q_start)).max())
            t_ap = max(base_ap_t, (math.pi / 2) * dist_ap / a.ap_v_move, (math.pi / 2) * swing_ap / a.ap_w_move)
            n_ap = int(round(t_ap / FRAME_S))
            q_ap = [q_start + (q_wp - q_start) * cosr(i, n_ap) for i in range(n_ap)] + \
                   [q_wp + (q_nom[0] - q_wp) * cosr(i, n_dn) for i in range(n_dn)]
            gap = min_gap(q_ap[::2])
            if gap > 0.006:
                break
        # 10 fps 기준 내려오기 칼 속도·다가가기 관절 속도 점검
        ap10 = np.degrees(np.array(q_ap[::6] + [q_nom[0]]))
        wmax_ap = float(np.abs(np.diff(ap10, axis=0)).max() * 10.0)
        dn_qs = q_ap[n_ap::6] + [q_nom[0]]
        P_dn = np.array([knife_from_link2(kin.fk(q_), sag, roll)[1] for q_ in dn_qs])
        vmax_dn = float(np.linalg.norm(np.diff(P_dn, axis=0), axis=1).max() * 10.0 * 100.0) if len(P_dn) > 1 else 0.0
        approach = {"tries": tries, "min_gap_mm": round(gap * 1000, 1) if gap < 9 else None,
                    "descend_s": round(t_dn, 2), "move_s": round(t_ap, 2),
                    "wp_swing_deg": round(swing_dn, 1), "descend_vmax_cm_s": round(vmax_dn, 1),
                    "ap_wmax_deg_s": round(wmax_ap, 1)}
        q_nom = q_ap + list(q_nom)
        q_exe = q_ap + list(q_exe)
        phase = ["approach"] * len(q_ap) + list(phase)
        ik_err = [(0.0, 0.0)] * len(q_ap) + ik_err

    ik_err = np.array(ik_err)
    knife_real, grip_rot = [], []
    for q in q_exe:
        Rk, pk = knife_from_link2(kin.fk(q), sag, roll)
        Rk, pk, rot = keep_above_board(Rk, pk, a.board_z, L)
        knife_real.append((Rk, pk))
        grip_rot.append(rot)
    up_lat_mm = measure_up_plane_drift(knife_real, phase, ztop_t, L)
    print(f"IK {len(q_nom)} 자세 {time.time() - t0:.1f} 초: 오차 최대 {ik_err[:, 0].max() * 1000:.2f} mm, "
          f"up 절단면 이탈 최대 {up_lat_mm:+.2f} mm, 다가가기 {approach['descend_vmax_cm_s']} cm/s·{approach['ap_wmax_deg_s']} °/s, "
          f"DART {dart} ({dart_amp:.2f})", flush=True)

    if a.plan_only:
        dqa = np.degrees(np.abs(np.array(q_exe) - np.array(q_nom)))
        dqn = np.degrees(np.diff(np.array(q_nom), axis=0))
        jmp = np.abs(dqn).max(1)
        ff = ((np.abs(dqn[1:]) > 1.0) & (np.abs(dqn[:-1]) > 1.0) & (np.sign(dqn[1:]) != np.sign(dqn[:-1]))).any(1).sum()
        # 10 fps QC metrics too
        qn10 = np.degrees(np.array(q_nom[::6]))
        qe10 = np.degrees(np.array(q_exe[::6]))
        dd10 = np.diff(qn10, axis=0)
        ff10 = int(((np.abs(dd10[1:]) > 3.0) & (np.abs(dd10[:-1]) > 3.0) & (np.sign(dd10[1:]) != np.sign(dd10[:-1]))).any(1).sum())
        jmp10 = float(max(np.abs(dd10).max(), np.abs(np.diff(qe10, axis=0)).max()))
        per = {}
        for i, ph in enumerate(phase):
            key = ''.join(c for c in ph if not c.isdigit())
            per[key] = max(per.get(key, 0.0), float(ik_err[i, 0]) * 1000)
        print(json.dumps({"kind": kind, "frames_60hz": len(phase), "sec": round(len(phase) * FRAME_S, 1),
                          "approach": approach, "up_blade_plane_drift_mm": round(up_lat_mm, 2),
                          "q_nom_jump_max_deg_60hz": round(float(jmp.max()), 2), "q_nom_flipflop_frames": int(ff),
                          "q_nom_jump_phase": phase[int(jmp.argmax()) + 1],
                          "qc_ff10": ff10, "qc_jump10_deg": round(jmp10, 2),
                          "ik_err_max_mm_by_phase": {k: round(v, 1) for k, v in per.items()},
                          "thick_real_cm": np.round(th_cm, 2).tolist(), "hold_cm": round(hold_cm, 2),
                          "wet": wet, "particles": sim.n, "grid": list(sim.sim.grid_shape)}, ensure_ascii=False), flush=True)
        return

    # ---- 화면 증강 값 ([v3] 두부가 연두색으로 뜨지 않게 밝기·따뜻함 축으로 조절)
    if aug:
        lum_t = float(rng.uniform(0.96, 1.04))
        warm_t = float(np.clip(rng.normal(0.005, 0.012), -0.02, 0.025))
        g_jit = float(np.clip(rng.normal(0.0, 0.006), -0.012, 0.012))
        tofu_col = [round(lum_t * (1.0 + warm_t), 4), round(lum_t * (1.0 + g_jit), 4), round(lum_t * (1.0 - warm_t), 4)]
        chan = [float(np.clip(v, 0.965, 1.035)) for v in rng.normal(1.0, 0.015, 3)]
        vis = dict(gain=float(rng.uniform(0.88, 1.12)), contrast=float(rng.uniform(0.9, 1.1)),
                   chan=chan, noise=float(rng.uniform(0.0, 0.01)),
                   shadow=float(rng.uniform(0.45, 0.75)), tofu_col=tofu_col,
                   top_jit=[float(rng.uniform(-12, 12)), float(rng.uniform(-12, 12)), float(rng.uniform(-1, 1)), float(rng.uniform(0.985, 1.015))],
                   wr_jit=[float(rng.uniform(-6, 6)), float(rng.uniform(-6, 6)), float(rng.uniform(-0.8, 0.8)), 1.0])
    else:
        vis = dict(gain=1.0, contrast=1.0, chan=[1.0, 1.0, 1.0], noise=0.0, shadow=0.6, tofu_col=[1.0, 1.0, 1.0],
                   top_jit=[0, 0, 0, 1.0], wr_jit=[0, 0, 0, 1.0])
    chan_t = torch.tensor(vis["chan"], device=dev, dtype=torch.float32)

    def color_tf(img):
        o = ((img - 0.5) * vis["contrast"] + 0.5) * vis["gain"] * chan_t
        if vis["noise"] > 0:
            o = o + torch.randn_like(o) * vis["noise"]
        return o.clamp(0, 1)

    def jit_mat(j, w_, h_):
        M = cv2.getRotationMatrix2D((w_ / 2, h_ / 2), j[2], j[3])
        M[:, 2] += (j[0], j[1])
        return M
    M_top = jit_mat(vis["top_jit"], tc["w"], tc["h"]) if aug else None
    M_wr = jit_mat(vis["wr_jit"], wr["w"], wr["h"]) if aug else None
    if a.scene_only:   # 닫힌 고리 시험 장면: 물리·그림 없이 meta(장면 값) + 10 fps 계획 관절만
        every_ = int(round(1 / (a.fps * FRAME_S)))
        with open(out / "states.jsonl", "w") as f_:
            for fi_, si_ in enumerate(range(0, len(q_nom), every_)):
                f_.write(json.dumps({"i": fi_, "t": round(si_ * FRAME_S, 4), "phase": phase[si_],
                                     "q_deg": np.round(np.r_[np.degrees(q_exe[si_]), np.degrees(grip8)], 3).tolist(),
                                     "q_cmd_deg": np.round(np.r_[np.degrees(q_nom[si_]), np.degrees(grip8)], 3).tolist()}) + "\n")
        meta_ = {"version": "w2", "scene_only": True, "seed": a.seed, "kind": kind, "task": TASKS[kind], "fps": a.fps,
                 "frames": len(range(0, len(q_nom), every_)),
                 "thick_real_cm": [round(v, 3) for v in th_cm], "thick_fk_m": [round(v, 4) for v in th_fk], "fk_per_real": a.fk_per_real,
                 "cut_lines": [[round(float(v), 4) for v in ln] for ln in lines], "sag_deg": round(sag, 2), "roll_deg": round(roll, 2),
                 "board_z": a.board_z, "tofu_size_m": [round(v, 4) for v in tofu], "tofu_centre": [round(v, 4) for v in centre],
                 "tofu_yaw_deg": round(tofu_yaw, 2), "dx_mm_real": round(dx_w * 1000, 2), "r_edge_mm": round(r_edge * 1e3, 2),
                 "material": {"E_Pa": round(mat.youngs_modulus, 1), "nu": mat.poisson_ratio, "rho": round(mat.density, 1),
                              "Gc": round(mat.fracture_energy, 3), "relaxed_E_Pa": round(mat.relaxed_modulus, 1),
                              "relax_s": mat.relaxation_time, "knife_friction": mat.knife_friction, "food_variation": fvv is not None},
                 "fixes": {"sep_damp": a.sep_damp, "bounce_damp": a.bounce_damp, "spine_topple": a.spine_topple, "board_tol": 0.6,
                      "spine_below": a.spine_below, "spine_near": a.spine_near, "spine_adh_off": bool(a.spine_adh_off),
                      "spine_non_active": True, "sep_active_only": bool(a.sep_active_only),
                      "adh_pa_cap": 350.0, "adh_sigma_base": 80.0, "adh_tau_scale": 2.5, "adh_one_side": True},
                 "adhesion": {"hold_real_cm": round(hold_cm, 3), "wet": (round(wet, 3) if wet else None), "wet_per_cm": a.wet_per_cm,
                              "film_on": bool(wet)},
                 "top_margin_m": top_m, "side_margin_m": side_m,
                 "aug": bool(aug), "visual": vis, "grip8_deg": round(math.degrees(grip8), 3)}
        json.dump(meta_, open(out / "meta.json", "w"), indent=1, ensure_ascii=False)
        print(f"[scene_only] {kind} 장면 저장: 두께 {np.round(th_cm, 2).tolist()} cm, 붙드는 두께 {hold_cm:.2f} cm, {meta_['frames']} 프레임", flush=True)
        return

    # ---- 가우시안 준비
    arm = ArmGaussians(kin, dev)
    kg = KnifeGaussians(dev)
    Lt = torch.tensor(LIGHT, device=dev, dtype=torch.float32)
    med = cv2.imread(str(ROOT / "reports/89_tofu_gs/top_bg/median_raw.jpg"))
    mx0, my0, mx1, my1 = [int(v) for v in a.tofu_px]
    top_rgb = np.median(med[my0 + 15:my1 - 15, mx0 + 15:mx1 - 15].reshape(-1, 3), 0)[::-1] / 255
    tofu_rgb = torch.tensor(np.clip(top_rgb / (0.62 + 0.38 * LIGHT[2]) * np.array(vis["tofu_col"]), 0, 1), device=dev, dtype=torch.float32)
    tofu_var = torch.tensor(1 + (rng.random((sim.n, 1)) - 0.5) * 0.04, device=dev, dtype=torch.float32)
    grid_cell = 0.002

    def piece_normals(x_, pc_):
        """[w] 조각마다 따로 밀도 법선: 맞닿은 두 조각의 절단면이 한 덩어리처럼 뭉개지지 않게."""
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
    wrist_target = None
    lat_lo_, lat_sp_ = sim.lattice()
    lat_lo_t = torch.tensor(lat_lo_, device=dev, dtype=torch.float32)
    lat_sp_t = torch.tensor(lat_sp_, device=dev, dtype=torch.float32)
    Rz_t = torch.tensor(sim.Rz, device=dev, dtype=torch.float32)
    ext_max = {}
    widx = Path(a.wrist_index) if a.wrist_index and (Path(a.wrist_index) / "index.npz").exists() else None
    widx_T = np.load(widx / "index.npz")["T"] if widx is not None else None
    wcache, wsel = {}, []
    pa = (paste_a[..., 0].cpu().numpy() * 255).astype(np.uint8)
    pa = cv2.GaussianBlur(cv2.dilate(pa, np.ones((41, 41), np.uint8)), (0, 0), 10)
    paste_big_chw = torch.tensor(pa, device=dev, dtype=torch.float32)[None, None] / 255
    bc = backproject([tuple(a.board_px[:2]), (a.board_px[2], a.board_px[1]), tuple(a.board_px[2:]), (a.board_px[0], a.board_px[3])],
                     tc["K"], tc["dist"], T_top, a.board_z)
    board_rect = (float(bc[:, 0].min()), float(bc[:, 1].min()), float(bc[:, 0].max()), float(bc[:, 1].max()))
    Kc = cam_w.Kc
    uu, vv = torch.meshgrid(torch.arange(cam_w.W, device=dev, dtype=torch.float32) + 0.5,
                            torch.arange(cam_w.H, device=dev, dtype=torch.float32) + 0.5, indexing="xy")
    dirs = torch.stack([(uu - Kc[0, 2]) / Kc[0, 0], (vv - Kc[1, 2]) / Kc[1, 1], torch.ones_like(uu)], -1)
    n_piece = len(dist) + 1

    def stuck_now():
        xs = sim.positions_fk()
        up = xs[:, 2] > a.board_z + tofu[2] + 0.004
        return [round(float(up[piece == j].sum() / max((piece == j).sum(), 1)), 3) for j in range(n_piece)]

    every = int(round(1 / (a.fps * FRAME_S)))
    log = open(out / "states.jsonl", "w")
    prev = cv2.VideoWriter(str(out / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (1280, 360))
    cut_start = set()
    for k_, ps_ in enumerate(passes):
        if (k_ == 0 or passes[k_ - 1]["cut"] != ps_["cut"]) and f"tilt{k_}" in phase:
            cut_start.add(phase.index(f"tilt{k_}"))
    print(f"[w] 칼질 시작 프레임 {sorted(cut_start)} (줄 {len(lines)}, 칼질 {len(passes)})", flush=True)
    fi = 0
    tm = {"sim": 0.0, "render": 0.0}
    stuck_pass = []
    t_mark = time.time()
    fpx = max(float(a.wrist_feather_px), 1.0)
    for si, (R, p) in enumerate(knife_real):
        # [12-09 23:05] 칼질 시작은 계획 프레임(tilt 첫 프레임)이 아니라 닿기 직전 칼 면으로(WarpTofu.want_cut, 닫힌 고리와 같은 규칙)
        sim.step(R, p, begin_cut=None, auto_cut=True, phase=("cut" if phase[si].rstrip("0123456789") in CONTACT_V3 else "move"))
        if phase[si].startswith("up") and (si + 1 == len(phase) or phase[si + 1] != phase[si]):
            stuck_pass.append(stuck_now())
        if si % every:
            continue
        t2 = time.time()
        tm["sim"] += t2 - t_mark
        x = torch.tensor(sim.positions_fk(), device=dev)
        F = torch.tensor(sim.F_fk(), device=dev)
        pcs = torch.tensor(sim.pieces(), device=dev)
        alive = torch.ones(len(x), dtype=torch.bool, device=dev)
        cov_t = (F @ F.transpose(1, 2)) * (0.7 * sp) ** 2 + torch.eye(3, device=dev) * (0.2 * sp) ** 2
        x_t_ = torch.tensor(sim.positions_t().astype(np.float32), device=dev)
        nrm = piece_normals_lattice(x_t_, pcs, lat_lo_t, lat_sp_t, Rz_t)   # [w] 입자 격자 칸 법선(바둑판 무늬 없앰)
        ext_ = sim.extent()
        lam = (nrm @ Lt).clamp_min(0)[:, None]
        col_t = (tofu_rgb * (0.62 + 0.38 * lam) * tofu_var[alive]).clamp(0, 1)
        op_t = torch.full((len(x),), 0.95, device=dev)
        mk, ck, colk, opk = kg(R, p)
        nk = (torch.tensor(R, device=dev, dtype=torch.float32) @ kg.n.T).T
        colk = (colk * (0.55 + 0.45 * (nk @ Lt).abs()[:, None]) + 0.3 * ((nk @ Lt).abs() ** 8)[:, None]
                * (colk.sum(1, keepdim=True) > 1)).clamp(0, 1)
        ma, ca, cola, opa = arm(q_exe[si])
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
        comp = color_tf(rgb_l + (1 - a_l) * bg_t * (1 - vis["shadow"] * s_l))
        top_img = (comp * 255).byte().cpu().numpy()[:, :, ::-1]
        if M_top is not None:
            top_img = cv2.warpAffine(top_img, M_top, (top_img.shape[1], top_img.shape[0]), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT101)
        cv2.imwrite(str(out / f"top/{fi:04d}.jpg"), top_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not a.no_wrist:
            T_w = kin.fk(q_exe[si]) @ T_link_cam
            Rw = torch.tensor(T_w[:3, :3], device=dev, dtype=torch.float32)
            cw = torch.tensor(T_w[:3, 3], device=dev, dtype=torch.float32)
            dw = dirs @ Rw.T
            sb = (a.board_z - cw[2]) / dw[..., 2].clamp(max=-1e-4)
            Pb = cw + sb[..., None] * dw
            inb = (Pb[..., 0] > board_rect[0]) & (Pb[..., 0] < board_rect[2]) & (Pb[..., 1] > board_rect[1]) & (Pb[..., 1] < board_rect[3])
            sc = (a.counter_z - cw[2]) / dw[..., 2].clamp(max=-1e-4)
            Pg = torch.where(inb[..., None], Pb, cw + sc[..., None] * dw)
            Tt = torch.tensor(np.linalg.inv(T_top), device=dev, dtype=torch.float32)
            Pc = Pg @ Tt[:3, :3].T + Tt[:3, 3]
            Kt_ = torch.tensor(cam_t.K, device=dev, dtype=torch.float32)
            uq = Kt_[0, 0] * Pc[..., 0] / Pc[..., 2] + Kt_[0, 2]
            vq = Kt_[1, 1] * Pc[..., 1] / Pc[..., 2] + Kt_[1, 2]
            g = torch.stack([uq / bg_und.shape[1] * 2 - 1, vq / bg_und.shape[0] * 2 - 1], -1)[None]
            ground = torch.nn.functional.grid_sample(bg_und_t, g, mode="bilinear", padding_mode="border",
                                                     align_corners=False)[0].permute(1, 2, 0)
            if widx is not None:
                dpos = np.linalg.norm(widx_T[:, :3, 3] - T_w[:3, 3], axis=1) * 100
                cosang = np.clip((np.einsum("nij,ij->n", widx_T[:, :3, :3], T_w[:3, :3]) - 1) / 2, -1, 1)
                cost = dpos + 0.5 * np.degrees(np.arccos(cosang))
                order = np.argsort(cost)[:3]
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
                    # [v3] 가장자리 fpx 픽셀 페더링으로 날카로운 사각 이음매 완화
                    bu = torch.minimum((ur - 2.0) / fpx, (cam_w.w - 3.0 - ur) / fpx)
                    bv = torch.minimum((vr - 2.0) / fpx, (cam_w.h - 3.0 - vr) / fpx)
                    br = (1.5 - r2) / 0.25
                    okr = torch.minimum(torch.minimum(bu, bv), br).clamp(0.0, 1.0)
                    okr = (okr * (zr > 0.01).float())[..., None] * (1 - real[..., 3:4]).clamp(0, 1)
                    ground = real[..., :3] * okr + ground * (1 - okr)
            imw, alw = rasterize(torch.cat([x]), cov_t, col_t, op_t, T_w, cam_w, dev)
            nt_ = len(x)
            shw, shaw = rasterize(sh_m[:nt_], sh_c[:nt_], torch.zeros(nt_, 1, device=dev), sh_o[:nt_], T_w, cam_w, dev)
            lw = cam_w.warp(torch.cat([imw[..., :3], alw, shaw, ground], -1))
            rgb_w, a_w, s_w, gr = lw[..., :3], lw[..., 3:4], lw[..., 4:5], lw[..., 5:8]
            base = gr * (1 - vis["shadow"] * s_w)
            if wrist_target is None and widx is not None:
                wrist_target = torch.ones(3, device=dev)
            if wrist_target is None:
                pm = paste_a[..., 0] < 0.1
                real_bg = paste_rgb[pm].mean(0)
                wrist_target = (real_bg / base[pm].mean(0).clamp_min(1e-3)).clamp(0.6, 1.6)
            compw = rgb_w * wrist_target + (1 - a_w) * base * wrist_target
            compw = color_tf(compw * (1 - paste_a) + paste_rgb * paste_a)
            wr_img = (compw * 255).byte().cpu().numpy()[:, :, ::-1]
            if M_wr is not None:
                wr_img = cv2.warpAffine(wr_img, M_wr, (wr_img.shape[1], wr_img.shape[0]), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REFLECT101)
            cv2.imwrite(str(out / f"wrist/{fi:04d}.jpg"), wr_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        else:
            wr_img = np.zeros_like(top_img)
        prev.write(np.hstack([cv2.resize(top_img, (640, 360)), cv2.resize(wr_img, (640, 360))]))
        Tk = np.eye(4)
        Tk[:3, :3], Tk[:3, 3] = R, p
        log.write(json.dumps({"i": fi, "t": round(si * FRAME_S, 4), "phase": phase[si],
                              "q_deg": np.round(np.r_[np.degrees(q_exe[si]), np.degrees(grip8)], 3).tolist(),
                              "q_cmd_deg": np.round(np.r_[np.degrees(q_nom[si]), np.degrees(grip8)], 3).tolist(),
                              "knife_T_base": np.round(Tk, 5).tolist(), "grip_rot_deg": round(grip_rot[si], 2),
                              "ik_err_mm": round(float(ik_err[si, 0]) * 1000, 3), "pieces": int(len(torch.unique(pcs))),
                              "knife_force_N": np.round(sim.last_force, 3).tolist(), "extent": ext_}) + "\n")
        for k_, v_ in ext_.items():
            ext_max[k_] = (min if k_ == "wall_gap_mm" else max)(ext_max.get(k_, v_), v_)
        tm["render"] += time.time() - t2
        t_mark = time.time()
        fi += 1
        if fi % 50 == 0:
            print(f"  프레임 {fi} (시뮬 {si}/{len(knife_real)}), 시뮬 {tm['sim']:.0f} 초, 그림 {tm['render']:.0f} 초", flush=True)
        if a.max_frames and fi >= a.max_frames:
            break
    prev.release()
    log.close()
    stuck_end = stuck_now()
    n_alive_end = sim.n
    n_kerf = n_crumb = 0
    wsum = sim.summary()
    print("[w] 물리 요약 " + json.dumps(wsum, ensure_ascii=False), flush=True)
    meta = {"version": "w2", "seed": a.seed, "kind": kind, "task": TASKS[kind], "frames": fi, "fps": a.fps,
            "thick_real_cm": [round(v, 3) for v in th_cm], "thick_fk_m": [round(v, 4) for v in th_fk], "fk_per_real": a.fk_per_real,
            "cut_lines": [[round(float(v), 4) for v in ln] for ln in lines], "recut": recut, "passes": len(passes), **plan_info,
            "speed": round(speed, 3), "sag_deg": round(sag, 2), "roll_deg": round(roll, 2), "dart": dart, "dart_amp": round(dart_amp, 3),
            "dart_joint_sd_deg": {"air": a.dart_air_deg, "cut": a.dart_cut_deg, "tau_s": 0.6, "smooth_s": a.dart_smooth_s},
            "ik_fix": {"jump_w": a.ik_jump_w, "up_in_contact": True, "up_pullback_in_plane": True},
            "up_blade_plane_drift_mm": round(up_lat_mm, 2), "approach": approach,
            "board_z": a.board_z, "tofu_size_m": [round(v, 4) for v in tofu], "tofu_centre": [round(v, 4) for v in centre],
            "tofu_yaw_deg": round(tofu_yaw, 2), "particles": sim.n, "particles_end": n_alive_end,
            "loss_frac": 0.0, "n_kerf": n_kerf, "n_crumb": n_crumb,
            "solver": "우리+팀원 Warp MPM(<simfoundry root>) + warp_fixes", "warp": wsum, "cut_start_frames_60hz_plan": sorted(cut_start), "cut_rule": "auto: 발자국 안 칼날이 윗면 + 1.5 mm 아래로 처음 내려올 때의 칼 면",
            "dx_mm_real": round(dx_w * 1000, 2), "dt_us": round(sim.sim.dt * 1e6, 1), "grid": list(sim.sim.grid_shape),
            "tofu_real_m": [round(v, 4) for v in sim.block.tolist()], "r_edge_mm": round(r_edge * 1e3, 2),
            "material": {"E_Pa": round(mat.youngs_modulus, 1), "nu": mat.poisson_ratio, "rho": round(mat.density, 1), "Gc": round(mat.fracture_energy, 3),
                         "relaxed_E_Pa": round(mat.relaxed_modulus, 1), "relax_s": mat.relaxation_time, "knife_friction": mat.knife_friction,
                         "food_variation": fvv is not None},
            "fixes": {"sep_damp": a.sep_damp, "bounce_damp": a.bounce_damp, "spine_topple": a.spine_topple, "board_tol": 0.6,
                      "spine_below": a.spine_below, "spine_near": a.spine_near, "spine_adh_off": bool(a.spine_adh_off),
                      "spine_non_active": True, "sep_active_only": bool(a.sep_active_only),
                      "adh_pa_cap": 350.0, "adh_sigma_base": 80.0, "adh_tau_scale": 2.5, "adh_one_side": True},
            "extent_max": ext_max, "top_margin_m": top_m, "side_margin_m": side_m,
            "blade_mu": round(blade_mu, 3),
            "adhesion": {"hold_real_cm": round(hold_cm, 3), "hold_mean_cm": a.hold_cm, "hold_sd_cm": a.hold_sd, "film_k": a.film_k,
                         "model": "warp_fixes ADHESION_FILM3 × wet, anchor", "wet": (round(wet, 3) if wet else None),
                         "wet_per_cm": a.wet_per_cm, "film_on": bool(wet)},
            "stuck_after_pass": stuck_pass, "stuck_end": stuck_end,
            "stuck_note": "편·조각(왼쪽부터, 마지막 = 남은 덩어리)마다 처음 윗면보다 4 mm 넘게 올라가 있는 입자 비율",
            "aug": bool(aug), "visual": vis,
            "knife": {"blade_len": KNIFE["blade"]["len"], "blade_h": KNIFE["blade"]["h"], "grasp": "fist (vworld/world.py)"},
            "grip8_deg": round(math.degrees(grip8), 3), "ik_err_max_mm": round(float(ik_err[:, 0].max()) * 1000, 3),
            "grip_rot_max_deg": round(float(max(grip_rot)), 2),
            "wrist_bg": f"실제 손목 프레임(자세 최근접, 페더링 {fpx:.0f}px) 바닥 평면 옮겨 붙이기" if widx is not None else "탑뷰 배경 투영",
            "wrist_match_cost_median": float(np.median([c for _, c in wsel])) if wsel else None,
            "images": "원본 카메라 꼴(왜곡 있음) 1280×720 JPEG",
            "time_s": dict({k: round(v, 1) for k, v in tm.items()}, wall=round(time.time() - T_START, 1)),
            "action_note": "행동 = 다음 프레임의 q_cmd_deg(흔들림 없는 계획 관절). DART 가 없으면 q_cmd = q",
            "assumptions": "도마 z 1.9 cm·두부 높이 4 cm(팀 확인 전), FK/실제 1.35배, 붙드는 두께 가우시안은 가정(두부 자료 없음)"}
    json.dump(meta, open(out / "meta.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: meta[k] for k in ("kind", "frames", "thick_real_cm", "recut", "dart", "loss_frac",
                                           "up_blade_plane_drift_mm", "stuck_after_pass", "stuck_end", "ik_err_max_mm", "time_s")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
