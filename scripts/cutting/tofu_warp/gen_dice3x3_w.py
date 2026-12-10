"""[12-10] 3×3 직각 교차 깍둑썰기(4칼질 → 9조각) Warp MPM(w2) 생성기.

- 작은 부침용 두부(기본 실제 5.1 × 3.3 × 2.2 cm, 이완 없음 E ≈ 26.4 kPa)를 도마 앞쪽 가운데(0.05, 0.25)에 두고 35° 돌림.
- 1~2번째 칼질(yaw 125°): 1.7 cm 띠 3개로 가름(무거워서 도마에 반듯하게 남음).
- 3~4번째 칼질(yaw 35°, 정확히 90° 직각 교차): 0.95 cm 간격으로 교차 썰기 → 작은 깍둑 조각 3개씩이 칼날 왼쪽 면에 붙어 올라감(총 9조각).
- 실행:
    ${PYTHON:-python3} scripts/cutting/tofu_warp/gen_dice3x3_w.py --out reports/90_tofu_warp/dice3x3/ep0301 --seed 301 [--plan_only]
"""
import argparse
import dataclasses
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
for p_ in ("scripts/cutting/tofu_warp", "scripts/cutting/tofu_gs", "scripts/cutting/food"):
    sys.path.insert(0, str(ROOT / p_))

import food_variation as fv  # noqa: E402
from warp_tofu import FIRM_TOFU, WarpTofu  # noqa: E402
from render_w import piece_normals_lattice  # noqa: E402
from robot import KNIFE, ArmGaussians, Kin, KnifeGaussians, ik_link, load_cams, load_states  # noqa: E402
from gen_tofu_episode import FRAME_S, LIGHT, Cam, backproject, keep_above_board, knife_R, rasterize  # noqa: E402
from gen_tofu_episode_v2 import JOINT_LIM_DEG, knife_from_link2, link_from_knife2  # noqa: E402
from gen_tofu_episode_w import CONTACT_V3  # noqa: E402


def plan_dice3x3(rng, passes, tofu_sz, tofu_yaw, board_z, L, speed, feas):
    """4칼질(방향 A 2번 + 90° 교차 방향 B 2번) 칼 궤적 생성. 각 방향 전환 시 두부 위 30 mm까지 안전 상승."""
    ok = (lambda R, p: True) if feas is None else (lambda R, p: feas(R, p) < 4.0)
    tz = board_z + tofu_sz[2]
    hover = tz + 0.015
    psi = math.radians(tofu_yaw)
    u = np.array([math.cos(psi), math.sin(psi), 0.0])
    w = np.array([-math.sin(psi), math.cos(psi), 0.0])
    poses, phase = [], []

    def add(R, p, ph):
        poses.append((R, np.asarray(p, float)))
        phase.append(ph)

    def lerp_n(sec):
        return max(2, int(round(sec / speed / FRAME_S)))

    cur = None
    info = dict(tilt_deg=[], lift_deg=[], yaw_deg=[], z_bot_mm=[], up_z_mm=[])
    for k, ps in enumerate(passes):
        yaw = float(ps["yaw"])
        d = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
        half = abs(d @ u) * tofu_sz[0] / 2 + abs(d @ w) * tofu_sz[1] / 2
        gap = 0.045
        push = 0.030
        z_bot = ps["z_bot"]
        line_c = np.array([ps["line"][0], ps["line"][1], 0.0])
        heel_end = line_c - d * (half + gap)
        heel_start = heel_end - d * push
        R_level = knife_R(yaw, 0.0)
        P_start = np.array([heel_start[0], heel_start[1], hover])

        tilt = -8.0
        while tilt < -1.0 and not ok(knife_R(yaw, tilt), P_start):
            tilt += 1.5
        info["tilt_deg"].append(round(tilt, 1))
        info["yaw_deg"].append(round(yaw, 1))
        info["z_bot_mm"].append(round((z_bot - board_z) * 1000, 1))

        if cur is not None:
            Rc, pc = cur
            yaw_c = math.degrees(math.atan2(Rc[1, 1], Rc[0, 1]))
            cross_turn = abs(((yaw - yaw_c + 180) % 360) - 180) > 25.0
            dz_cands = (0.035, 0.025, 0.015, 0.0) if cross_turn else (0.015, 0.010, 0.005, 0.0)
            up_z = pc[2]
            for dz_l in dz_cands:
                cand_z = max(pc[2], hover + dz_l)
                if ok(Rc, [pc[0], pc[1], cand_z]):
                    up_z = cand_z
                    break
            up = np.array([pc[0], pc[1], up_z])
            n = lerp_n(0.9 if cross_turn else 0.7)
            for i in range(1, n + 1):
                s = 0.5 - 0.5 * math.cos(math.pi * i / n)
                add(Rc, pc + (up - pc) * s, f"lift{k}")
            # 방향 전환(90° 회전)이면 두부 위 안전한 높이(up_z)로 먼저 옮겨 회전한 뒤 P_start 로 하강
            dyaw = ((yaw - yaw_c + 180) % 360) - 180
            if cross_turn:
                P_hi = np.array([heel_start[0], heel_start[1], up_z])
                n = lerp_n(2.4)
                for i in range(1, n + 1):
                    s = 0.5 - 0.5 * math.cos(math.pi * i / n)
                    add(knife_R(yaw_c + dyaw * s, 0.0), up + (P_hi - up) * s, f"move{k}")
                n = lerp_n(0.9)
                for i in range(1, n + 1):
                    s = 0.5 - 0.5 * math.cos(math.pi * i / n)
                    add(R_level, P_hi + (P_start - P_hi) * s, f"move{k}")
            else:
                n = lerp_n(max(1.0, np.linalg.norm(P_start - up) / 0.06))
                for i in range(1, n + 1):
                    s = 0.5 - 0.5 * math.cos(math.pi * i / n)
                    add(knife_R(yaw_c + dyaw * s, 0.0), up + (P_start - up) * s, f"move{k}")
        else:
            for _ in range(lerp_n(0.5)):
                add(R_level, P_start, "start")

        # tilt
        n = lerp_n(1.2)
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * i / n)
            add(knife_R(yaw, tilt * s), P_start, f"tilt{k}")
        # push (천천히 수직+앞밀기)
        n = lerp_n(5.5)
        for i in range(1, n + 1):
            s = i / n
            se = 0.5 - 0.5 * math.cos(math.pi * s)
            p = heel_start + d * push * s
            add(knife_R(yaw, tilt * (1 - se)), [p[0], p[1], hover + (z_bot - hover) * se], f"push{k}")
        # gentle saw
        back = 0.015
        n = lerp_n(1.6)
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(2 * math.pi * i / n)
            p = heel_end - d * back * s
            add(R_level, [p[0], p[1], z_bot], f"saw{k}")
        # rock
        tip = np.array([heel_end[0], heel_end[1], z_bot]) + R_level[:, 1] * L
        lift_deg = -7.0
        while lift_deg < -1.0 and not ok(knife_R(yaw, lift_deg), tip - knife_R(yaw, lift_deg)[:, 1] * L):
            lift_deg += 1.5
        info["lift_deg"].append(round(lift_deg, 1))
        n = lerp_n(1.0)
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * i / n)
            R = knife_R(yaw, lift_deg * s)
            add(R, tip - R[:, 1] * L, f"rock{k}")
        # up (절단면 안에서 곧장 위로)
        cur = poses[-1]
        Rc, pc = cur
        top_z = hover + 0.015
        for dz_u in (0.020, 0.015, 0.010, 0.005, 0.0):
            if ok(R_level, [heel_start[0], heel_start[1], hover + dz_u]):
                top_z = hover + dz_u
                break
        info["up_z_mm"].append(round((top_z - tz) * 1000, 1))
        top = np.array([heel_start[0], heel_start[1], top_z])
        n = lerp_n(1.6)
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * i / n)
            add(knife_R(yaw, lift_deg * (1 - s)), pc + (top - pc) * s, f"up{k}")
        cur = poses[-1]

    for _ in range(lerp_n(1.2)):
        add(*cur, "rest")
    return poses, phase, info


def make_h264(out_dir, meta):
    """탑뷰(두부 확대 포함) | 손목 H.264 영상 저장."""
    FONT = "/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf"
    f_big = ImageFont.truetype(FONT, 24)
    f_mid = ImageFont.truetype(FONT, 21)
    W, H, BAR = 960, 540, 84
    # 두부 중심 투영으로 확대 창 자동 잡기
    tc = json.load(open(ROOT / "reports/89_tofu_gs/calib_top2/top_cam_refined.json"))
    K, T = np.array(tc["K"]), np.linalg.inv(np.array(tc["T_base_cam"]))
    c_fk = np.array([meta["tofu_centre"][0], meta["tofu_centre"][1], meta["board_z"] + meta["tofu_size_m"][2] * 0.5])
    pc = T[:3, :3] @ c_fk + T[:3, 3]
    u0, v0 = int(K[0, 0] * pc[0] / pc[2] + K[0, 2]), int(K[1, 1] * pc[1] / pc[2] + K[1, 2])
    zw, zh = 280, 224
    x0 = max(0, min(tc["w"] - zw, u0 - zw // 2))
    y0 = max(0, min(tc["h"] - zh, v0 - zh // 2))
    zoom_box, zoom_size = (x0, y0, x0 + zw, y0 + zh), (440, 352)

    st = [json.loads(l) for l in open(out_dir / "states.jsonl")]
    sz_cm = [round(v * 100, 1) for v in meta["tofu_real_m"]]
    head = (f"[w2 3×3 직각 깍둑썰기] 두부 {sz_cm[0]}×{sz_cm[1]}×{sz_cm[2]} cm · "
            f"교차 각도 90° (125° → 35°) · 조각 {meta['warp']['n_pieces']}개 · 관통 {meta['warp']['max_straddle_n']}입자")
    PH = {"start": "시작", "tilt": "칼 기울이기", "push": "누르기", "saw": "톱질", "rock": "흔들기",
          "up": "빼 올리기", "lift": "들기", "move": "이동/회전", "rest": "쉬기"}
    mp4 = out_dir.parent / f"{out_dir.name}_dice3x3.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * W}x{H + BAR}", "-r", "10",
           "-i", "-", "-c:v", "libx264", "-crf", "22", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i, s in enumerate(st):
        canvas = Image.new("RGB", (2 * W, H + BAR), (24, 24, 24))
        top0 = Image.open(out_dir / f"top/{i:04d}.jpg").convert("RGB")
        canvas.paste(top0.resize((W, H), Image.LANCZOS), (0, BAR))
        wr = Image.open(out_dir / f"wrist/{i:04d}.jpg").convert("RGB").resize((W, H), Image.LANCZOS)
        canvas.paste(wr, (W, BAR))
        zx, zy = W - zoom_size[0] - 6, BAR + 6
        canvas.paste(top0.crop(zoom_box).resize(zoom_size, Image.LANCZOS), (zx, zy))
        dr = ImageDraw.Draw(canvas)
        dr.rectangle([zx - 2, zy - 2, zx + zoom_size[0] + 1, zy + zoom_size[1] + 1], outline=(255, 255, 255), width=2)
        dr.text((zx + 8, zy + zoom_size[1] - 30), "두부 확대", font=f_mid, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        dr.text((12, 8), head, font=f_big, fill=(255, 255, 255))
        name = s["phase"].rstrip("0123456789")
        k = s["phase"][len(name):]
        ph = PH.get(name, name) + (f" (칼질 {int(k) + 1}/4)" if k else "")
        dr.text((12, 46), f"{s['t']:5.1f} 초  {ph}  · 조각 {s['pieces']}개 · 칼 힘 {np.linalg.norm(s.get('knife_force_N') or [0, 0, 0]):.1f} N",
                font=f_mid, fill=(255, 230, 120))
        dr.text((12, H + BAR - 36), "탑뷰", font=f_mid, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        dr.text((W + 12, H + BAR - 36), "손목 카메라", font=f_mid, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        proc.stdin.write(np.asarray(canvas).tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"[dice3x3] 영상 저장 {mp4} ({len(st) / 10:.1f}초, {mp4.stat().st_size / 1e6:.1f} MB)", flush=True)
    return mp4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=301)
    ap.add_argument("--centre", type=float, nargs=2, default=(0.05, 0.25))
    ap.add_argument("--tofu_yaw", type=float, default=35.0)
    ap.add_argument("--tofu_real_cm", type=float, nargs=3, default=(5.1, 3.3, 2.2), help="실제 두부 크기(u, v, z cm)")
    ap.add_argument("--fk_per_real", type=float, default=1.35)
    ap.add_argument("--board_z", type=float, default=0.019)
    ap.add_argument("--dx_real_mm", type=float, default=2.0)
    ap.add_argument("--hold_cm", type=float, default=1.05)
    ap.add_argument("--wet_per_cm", type=float, default=3.3)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--plan_only", action="store_true")
    a = ap.parse_args()

    T0 = time.time()
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    dev = "cpu" if a.plan_only else "cuda"
    out = Path(a.out)
    for d_ in ("top", "wrist"):
        (out / d_).mkdir(parents=True, exist_ok=True)

    centre = tuple(float(v) for v in a.centre)
    tofu_yaw = float(a.tofu_yaw)
    tofu_real = np.array(a.tofu_real_cm, float) / 100.0
    tofu_fk = tuple((tofu_real * a.fk_per_real).tolist())
    psi = math.radians(tofu_yaw)
    u2 = np.array([math.cos(psi), math.sin(psi)])
    v2 = np.array([-math.sin(psi), math.cos(psi)])

    # 3×3 절단선:
    # - 방향 A (yaw = tofu_yaw + 90° = 125°): u 축을 3등분(1.7 cm씩) → 도마에 안정적으로 남음
    # - 방향 B (yaw = tofu_yaw = 35°, 정확히 90° 교차): v 축에서 왼쪽부터 0.95 cm, 0.95 cm(남은 1.4 cm) → 깍둑 조각 3개씩 칼에 붙음!
    du_fk = [tofu_fk[0] / 3.0, 2.0 * tofu_fk[0] / 3.0]
    dv_real = [0.0095, 0.0190]
    dv_fk = [v * a.fk_per_real for v in dv_real]
    yaw_a = tofu_yaw + 90.0
    yaw_b = tofu_yaw
    passes = [
        dict(line=np.array(centre) + u2 * (-tofu_fk[0] / 2 + du_fk[0]), yaw=yaw_a, z_bot=a.board_z + 0.0015, cut=0),
        dict(line=np.array(centre) + u2 * (-tofu_fk[0] / 2 + du_fk[1]), yaw=yaw_a, z_bot=a.board_z + 0.0015, cut=1),
        dict(line=np.array(centre) + v2 * (tofu_fk[1] / 2 - dv_fk[0]), yaw=yaw_b, z_bot=a.board_z + 0.0015, cut=2),
        dict(line=np.array(centre) + v2 * (tofu_fk[1] / 2 - dv_fk[1]), yaw=yaw_b, z_bot=a.board_z + 0.0015, cut=3),
    ]

    # IK
    L = KNIFE["blade"]["len"]
    sag, roll = 9.0, 0.0
    kin = Kin()
    t_st, q_st, _ = load_states("tofu9_real_20261208_part2")
    q_seed = q_st[np.argmin(np.abs(t_st - (t_st[0] + 5.38 * 60)))][:7]
    lim = np.radians(JOINT_LIM_DEG)

    def solve(R, p, q0):
        T = link_from_knife2(R, p, sag, roll)
        best = ik_link(kin, T, q0, iters=150, restarts=0)
        if best[1] * 1000 + best[2] > 2.5:
            for qs0 in (q_seed, q0 + rng.normal(0, 0.2, 7), q_seed + rng.normal(0, 0.3, 7), np.zeros(7)):
                c = ik_link(kin, T, np.clip(qs0, lim[:, 0], lim[:, 1]), iters=300, restarts=0)
                if c[1] * 1000 + c[2] < best[1] * 1000 + best[2]:
                    best = c
        return best

    def feas(R, p):
        _, ep, er = solve(R, p, q_seed)
        return ep * 1000 + er

    poses, phase, plan_info = plan_dice3x3(rng, passes, tofu_fk, tofu_yaw, a.board_z, L, a.speed, feas)
    q_nom, ik_err = [], []
    q = solve(poses[0][0], poses[0][1], q_seed)[0].copy()
    for R, p in poses:
        q, ep, er = solve(R, p, q)
        q_nom.append(q.copy())
        ik_err.append((ep, er))
    ik_err = np.array(ik_err)
    dq = np.degrees(np.diff(np.array(q_nom), axis=0))
    print(f"[dice3x3] IK {len(q_nom)} 프레임 ({len(q_nom) * FRAME_S:.1f}초): "
          f"위치 오차 최대 {ik_err[:, 0].max() * 1e3:.2f} mm, 각도 오차 최대 {ik_err[:, 1].max():.2f}°, "
          f"관절 최대 스텝 {np.abs(dq).max():.2f}°/frame, plan={plan_info}", flush=True)
    if a.plan_only:
        return

    knife_real = []
    for q in q_nom:
        Rk, pk = knife_from_link2(kin.fk(q), sag, roll)
        Rk, pk, _ = keep_above_board(Rk, pk, a.board_z, L)
        knife_real.append((Rk, pk))
    grip8 = float(np.median(q_st[:, 7]))

    # 물리 (w2: 부침용 단단함 + 관통 방지 + 칼등 자연 낙하)
    fvv = fv.sample("tofu", a.seed)["values"]
    mat = dataclasses.replace(FIRM_TOFU, youngs_modulus=float(fvv["E"]), fracture_energy=float(fvv["Gc"]),
                              density=float(fvv["rho"]), relaxed_modulus=0.0, relaxation_time=0.0,
                              tensile_strength=float(fvv["E"]) / 10.0)
    r_edge = 0.002
    blk = tofu_real
    def inside(q_):
        h_ = blk / 2
        r_ = min(r_edge, 0.45 * float(h_.min()))
        d_ = np.abs(q_ - h_) - (h_ - r_)
        return np.linalg.norm(np.maximum(d_, 0.0), axis=1) <= r_

    wet = a.hold_cm * a.wet_per_cm
    sim = WarpTofu(centre, tofu_yaw, tofu_fk, a.board_z, s=a.fk_per_real, mat=mat, dx=a.dx_real_mm / 1000.0,
                   inside=inside, blade_len=KNIFE["blade"]["len"], blade_h=KNIFE["blade"]["h"],
                   blade_t=KNIFE["blade"]["t"], wet=wet, seed=a.seed, device="cuda:0",
                   top_margin=0.08, side_margin=0.06, sep_damp=300.0, bounce_damp=50.0,
                   spine_topple=4.0, spine_below=0.75, spine_near=0.015, spine_adh_off=True,
                   spine_non_active=True, sep_active_only=True, adh_pa_cap=350.0,
                   adh_sigma_base=80.0, adh_tau_scale=2.5, adh_one_side=True)
    sim.settle(0.4)

    # 카메라·렌더 준비
    tc = json.load(open(ROOT / "reports/89_tofu_gs/calib_top2/top_cam_refined.json"))
    cams = load_cams()
    wr = cams["wrist"]
    T_top = np.array(tc["T_base_cam"])
    cam_t = Cam(tc["K"], tc["dist"], tc["w"], tc["h"], dev)
    cam_w = Cam(wr["K"], wr["dist"], wr["w"], wr["h"], dev)
    T_link_cam = np.array(wr["T_link_cam"])
    bg_raw = cv2.imread(str(ROOT / "reports/89_tofu_gs/top_bg2/top_bg_raw.jpg"))
    bg_t = torch.tensor(bg_raw[:, :, ::-1].copy(), device=dev, dtype=torch.float32) / 255
    bg_und = cv2.undistort(bg_raw, np.array(tc["K"]), np.array(tc["dist"]))
    bg_und_t = torch.tensor(bg_und[:, :, ::-1].copy(), device=dev, dtype=torch.float32).permute(2, 0, 1)[None] / 255
    paste_dir = ROOT / "reports/89_tofu_gs/wrist_paste"
    paste_rgb = torch.tensor(cv2.imread(str(paste_dir / "paste_rgb.png"))[:, :, ::-1].copy(), device=dev, dtype=torch.float32) / 255
    paste_a = torch.tensor(cv2.imread(str(paste_dir / "paste_mask.png"), 0), device=dev, dtype=torch.float32)[..., None] / 255
    arm = ArmGaussians(kin, dev)
    kg = KnifeGaussians(dev)
    Lt = torch.tensor(LIGHT, device=dev, dtype=torch.float32)
    med = cv2.imread(str(ROOT / "reports/89_tofu_gs/top_bg/median_raw.jpg"))
    top_rgb = np.median(med[271:398, 481:602].reshape(-1, 3), 0)[::-1] / 255
    tofu_rgb = torch.tensor(np.clip(top_rgb / (0.62 + 0.38 * LIGHT[2]), 0, 1), device=dev, dtype=torch.float32)
    tofu_var = torch.tensor(1 + (rng.random((sim.n, 1)) - 0.5) * 0.04, device=dev, dtype=torch.float32)
    sp = sim.spacing_fk()
    lat_lo_, lat_sp_ = sim.lattice()
    lat_lo_t = torch.tensor(lat_lo_, device=dev, dtype=torch.float32)
    lat_sp_t = torch.tensor(lat_sp_, device=dev, dtype=torch.float32)
    Rz_t = torch.tensor(sim.Rz, device=dev, dtype=torch.float32)
    widx = ROOT / "data/tofu_gs/wrist_index"
    widx_T = np.load(widx / "index.npz")["T"]
    wcache = {}
    pa = (paste_a[..., 0].cpu().numpy() * 255).astype(np.uint8)
    pa = cv2.GaussianBlur(cv2.dilate(pa, np.ones((41, 41), np.uint8)), (0, 0), 10)
    paste_big_chw = torch.tensor(pa, device=dev, dtype=torch.float32)[None, None] / 255
    bc = backproject([(290, 190), (750, 190), (750, 515), (290, 515)], tc["K"], tc["dist"], T_top, a.board_z)
    board_rect = (float(bc[:, 0].min()), float(bc[:, 1].min()), float(bc[:, 0].max()), float(bc[:, 1].max()))
    Kc = cam_w.Kc
    uu, vv = torch.meshgrid(torch.arange(cam_w.W, device=dev, dtype=torch.float32) + 0.5,
                            torch.arange(cam_w.H, device=dev, dtype=torch.float32) + 0.5, indexing="xy")
    dirs = torch.stack([(uu - Kc[0, 2]) / Kc[0, 0], (vv - Kc[1, 2]) / Kc[1, 1], torch.ones_like(uu)], -1)

    every = int(round(1 / (a.fps * FRAME_S)))
    log = open(out / "states.jsonl", "w")
    fi = 0
    tm = {"sim": 0.0, "render": 0.0}
    t_mark = time.time()
    stuck_by_up = []
    for si, (R, p) in enumerate(knife_real):
        sim.step(R, p, begin_cut=None, auto_cut=True, phase=("cut" if phase[si].rstrip("0123456789") in CONTACT_V3 else "move"))
        if phase[si].startswith("up") and (si + 1 == len(phase) or phase[si + 1] != phase[si]):
            xs = sim.positions_fk()
            pcs_np = sim.pieces()
            up_m = xs[:, 2] > a.board_z + tofu_fk[2] + 0.004
            stuck_by_up.append({int(j): round(float(up_m[pcs_np == j].mean()), 2)
                                for j in np.unique(pcs_np) if (pcs_np == j).sum() >= 200 and up_m[pcs_np == j].mean() > 0.2})
        if si % every:
            continue
        t2 = time.time()
        tm["sim"] += t2 - t_mark
        x = torch.tensor(sim.positions_fk(), device=dev)
        F = torch.tensor(sim.F_fk(), device=dev)
        pcs = torch.tensor(sim.pieces(), device=dev)
        cov_t = (F @ F.transpose(1, 2)) * (0.7 * sp) ** 2 + torch.eye(3, device=dev) * (0.2 * sp) ** 2
        x_t_ = torch.tensor(sim.positions_t().astype(np.float32), device=dev)
        nrm = piece_normals_lattice(x_t_, pcs, lat_lo_t, lat_sp_t, Rz_t)
        lam = (nrm @ Lt).clamp_min(0)[:, None]
        col_t = (tofu_rgb * (0.62 + 0.38 * lam) * tofu_var).clamp(0, 1)
        op_t = torch.full((len(x),), 0.95, device=dev)
        mk, ck, colk, opk = kg(R, p)
        nk = (torch.tensor(R, device=dev, dtype=torch.float32) @ kg.n.T).T
        colk = (colk * (0.55 + 0.45 * (nk @ Lt).abs()[:, None]) + 0.3 * ((nk @ Lt).abs() ** 8)[:, None]
                * (colk.sum(1, keepdim=True) > 1)).clamp(0, 1)
        ma, ca, cola, opa = arm(q_nom[si])
        means, covs = torch.cat([x, mk, ma]), torch.cat([cov_t, ck, ca])
        cols, ops = torch.cat([col_t, colk, cola]), torch.cat([op_t, opk, opa])
        s_ = ((means[:, 2:3] - a.board_z) / Lt[2]).clamp_min(0)
        sh_m = means - s_ * Lt
        sh_m[:, 2] = a.board_z + 1e-4
        sh_c = torch.diag_embed(torch.tensor([1.0, 1.0, 0.01], device=dev).expand(len(means), 3)) * (1.5 * sp) ** 2
        sh_o = (0.10 * torch.exp(-s_[:, 0] / 0.04)).clamp(0, 0.10)
        img, al = rasterize(means, covs, cols, ops, T_top, cam_t, dev)
        shimg, shal = rasterize(sh_m, sh_c, torch.zeros(len(means), 1, device=dev), sh_o, T_top, cam_t, dev)
        layer = cam_t.warp(torch.cat([img[..., :3], al, shal], -1))
        comp = (layer[..., :3] + (1 - layer[..., 3:4]) * bg_t * (1 - 0.6 * layer[..., 4:5])).clamp(0, 1)
        cv2.imwrite(str(out / f"top/{fi:04d}.jpg"), (comp * 255).byte().cpu().numpy()[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])

        # wrist
        T_w = kin.fk(q_nom[si]) @ T_link_cam
        Rw = torch.tensor(T_w[:3, :3], device=dev, dtype=torch.float32)
        cw = torch.tensor(T_w[:3, 3], device=dev, dtype=torch.float32)
        dw = dirs @ Rw.T
        Pb = cw + ((a.board_z - cw[2]) / dw[..., 2].clamp(max=-1e-4))[..., None] * dw
        inb = (Pb[..., 0] > board_rect[0]) & (Pb[..., 0] < board_rect[2]) & (Pb[..., 1] > board_rect[1]) & (Pb[..., 1] < board_rect[3])
        Pg = torch.where(inb[..., None], Pb, cw + ((0.0 - cw[2]) / dw[..., 2].clamp(max=-1e-4))[..., None] * dw)
        Tt = torch.tensor(np.linalg.inv(T_top), device=dev, dtype=torch.float32)
        Pc = Pg @ Tt[:3, :3].T + Tt[:3, 3]
        Kt_ = torch.tensor(cam_t.K, device=dev, dtype=torch.float32)
        g = torch.stack([(Kt_[0, 0] * Pc[..., 0] / Pc[..., 2] + Kt_[0, 2]) / bg_und.shape[1] * 2 - 1,
                         (Kt_[1, 1] * Pc[..., 1] / Pc[..., 2] + Kt_[1, 2]) / bg_und.shape[0] * 2 - 1], -1)[None]
        ground = torch.nn.functional.grid_sample(bg_und_t, g, mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0)
        dpos = np.linalg.norm(widx_T[:, :3, 3] - T_w[:3, 3], axis=1) * 100
        cosang = np.clip((np.einsum("nij,ij->n", widx_T[:, :3, :3], T_w[:3, :3]) - 1) / 2, -1, 1)
        order = np.argsort(dpos + 0.5 * np.degrees(np.arccos(cosang)))[:3]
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
            ur = cam_w.K[0, 0] * (xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)) + cam_w.K[0, 2]
            vr = cam_w.K[1, 1] * (yn * rad + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn) + cam_w.K[1, 2]
            gr_ = torch.stack([ur / cam_w.w * 2 - 1, vr / cam_w.h * 2 - 1], -1)[None]
            real = torch.nn.functional.grid_sample(torch.cat([wcache[j], paste_big_chw], 1), gr_, mode="bilinear",
                                                   padding_mode="zeros", align_corners=False)[0].permute(1, 2, 0)
            okr = torch.minimum(torch.minimum(torch.minimum((ur - 2.0) / 48.0, (cam_w.w - 3.0 - ur) / 48.0),
                                              torch.minimum((vr - 2.0) / 48.0, (cam_w.h - 3.0 - vr) / 48.0)),
                                (1.5 - r2) / 0.25).clamp(0.0, 1.0)
            okr = (okr * (zr > 0.01).float())[..., None] * (1 - real[..., 3:4]).clamp(0, 1)
            ground = real[..., :3] * okr + ground * (1 - okr)
        imw, alw = rasterize(x, cov_t, col_t, op_t, T_w, cam_w, dev)
        nt_ = len(x)
        shw, shaw = rasterize(sh_m[:nt_], sh_c[:nt_], torch.zeros(nt_, 1, device=dev), sh_o[:nt_], T_w, cam_w, dev)
        lw = cam_w.warp(torch.cat([imw[..., :3], alw, shaw, ground], -1))
        compw = (lw[..., :3] + (1 - lw[..., 3:4]) * lw[..., 5:8] * (1 - 0.6 * lw[..., 4:5]))
        compw = (compw * (1 - paste_a) + paste_rgb * paste_a).clamp(0, 1)
        cv2.imwrite(str(out / f"wrist/{fi:04d}.jpg"), (compw * 255).byte().cpu().numpy()[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])

        log.write(json.dumps({"i": fi, "t": round(si * FRAME_S, 4), "phase": phase[si],
                              "q_deg": np.round(np.r_[np.degrees(q_nom[si]), np.degrees(grip8)], 3).tolist(),
                              "pieces": int(len(torch.unique(pcs))),
                              "knife_force_N": np.round(sim.last_force, 3).tolist(),
                              "extent": sim.extent()}) + "\n")
        tm["render"] += time.time() - t2
        t_mark = time.time()
        fi += 1
        if fi % 60 == 0:
            print(f"  프레임 {fi} (시뮬 {si}/{len(knife_real)}), 시뮬 {tm['sim']:.0f}초, 그림 {tm['render']:.0f}초, 조각 {len(torch.unique(pcs))}", flush=True)
    log.close()
    wsum = sim.summary()
    meta = dict(version="w2_dice3x3", seed=a.seed, kind="dice3x3", task="Dice the tofu into nine small cubes.",
                frames=fi, fps=a.fps, board_z=a.board_z, tofu_size_m=list(tofu_fk), tofu_real_m=tofu_real.tolist(),
                tofu_centre=list(centre), tofu_yaw_deg=tofu_yaw, yaw_a=yaw_a, yaw_b=yaw_b,
                plan=plan_info, warp=wsum, stuck_by_up=stuck_by_up,
                time_s=dict(sim=round(tm["sim"], 1), render=round(tm["render"], 1), wall=round(time.time() - T0, 1)))
    json.dump(meta, open(out / "meta.json", "w"), indent=1, ensure_ascii=False)
    print("[dice3x3] 물리 요약 " + json.dumps(wsum, ensure_ascii=False), flush=True)
    print("[dice3x3] 칼질별 붙은 조각 " + json.dumps(stuck_by_up, ensure_ascii=False), flush=True)
    make_h264(out, meta)


if __name__ == "__main__":
    main()
