"""두부 썰기 합성 에피소드 생성기 v2 (12-08 밤): v1(gen_tofu_episode.py) + 얇게/두껍게 반반 + 칼 면 물막 접착 + 증강.

12-08 21:00 사용자 결정(나머지는 Claude 권장안, docs/plan_2026-12-08_tofu_sim_only_gs_composite.md 7-3 D4·D8):
  - 떼기 동작은 넣지 않는다(학습시키지 않음). 붙은 편은 붙은 채로 둔다.
  - 과제 두 가지 반반(--kind auto: seed 짝수 = 두껍게, 홀수 = 얇게), 지시문(task)도 따로:
      두껍게 = 왼쪽 끝부터 두 번 썰어 세 조각(한 조각 두께 실제 3.2 ± 0.3 cm, 가우시안 ±2σ 로 자름)
      얇게   = 왼쪽 끝에서 얇은 편 두 장(한 장 두께 실제 0.8 ± 0.08 cm, ±2σ 로 자름 = 0.64~0.96 cm)
  - 칼 면 물막 접착(mpm_tofu_film.py): 사용자 지시 "1 cm 정도를 기준으로 가우시안"에 따라 '붙어 있을 수 있는 두께' h 를
    판마다 가우시안(가운데 1.0, 표준편차 0.15, 실제 cm, ±2σ = 0.7~1.3 cm 로 자름)으로 뽑고 τ = film_k · ρ g h 로 둔다
    → 얇은 편(0.8 cm 안팎)은 약 88 % 붙고, 두꺼운 조각(3.2 cm 안팎)은 안 붙는다. --hold_sd 0 이면 1 cm 고정.
    시험(reports/89 film_test): 물막이 칼 면 격자 2~3층에 걸려 버티는 힘이 τ 보다 크고, 떼기 한도 σ 가 1.5 τ 면 편이 바깥으로
    젖혀져 떨어지는 쪽이 먼저 일어나 결과가 들쭉날쭉했다(1.2 cm 떨어짐·1.4 cm 붙음) → σ = 3 τ, τ = 0.6 ρ g h(h = 1 cm 일 때
    실제 0.8 cm 편은 칼을 들고 5 cm 옮겨도 붙어 있음, 1.2 cm 편은 들 때 붙었다가 옮길 때 떨어짐).
    물막은 얇게 썰기의 편 쪽 칼 면에만 켠다(두껍게는 끔 — 큰 덩어리 쪽 균열 띠 껍질이 묻어 오르는 인공물 피함).
  - 얇게 썰기는 MPM 칸을 2.6 mm(두껍게는 v1 그대로 약 3.9 mm)로 줄여 편 두께를 4~6 칸으로 푼다.
  증강(--aug 1, 기본):
  - 두부: 자리 ±3 cm, 돌림 ±8°, 단단함 ×0.8~1.25, 균열 늘어남 1.10~1.20, 칼 면 마찰 0~0.15
  - 칼 쥠: 처짐 6~12°(v1 9° 고정), 칼 면 기울기(칼날 축 돌림) ±4° — 계획은 실제 칼 자세 기준이라 손목이 그만큼 맞춰 돈다
  - 동작: 다시 썰기(칼질마다 20 %: 1번째는 도마 0.8~1.5 cm 위에서 멈춤), 흔들어 넣기(판의 절반, DART: 실행 관절 = 계획 관절 +
    부드러운 관절 흔들림(표준편차 공중 0.7°, 두부 안 0.2°, × 판마다 0.5~1, 시간 상수 0.6 초), 행동 = 흔들림 없는 계획 관절 q_cmd),
    시작 자세(실제 1·2부 시작 사이 + 3°)에서 첫 자세 5 cm 위를 거쳐 다가가기 2.8~3.8 초(칼이 두부 위 6 mm 아래로 안 가게)
  - 화면: 밝기 ×0.88~1.12, 대비 ×0.9~1.1, 색 ±2.5 %, 잡음 0~1 %, 카메라 흔들림(탑뷰 ±12 px·±1°·±1.5 %, 손목 ±6 px·±0.8°),
    그림자 세기 0.45~0.75, 두부 색 ±3 %
  좌표 단위: FK 단위가 실물보다 약 1.35배 크다는 추정(reports/89 README 2-2)에 따라 FK 두께 = 실제 cm × --fk_per_real.
  나오는 것: v1 과 같은 꼴 + states.jsonl 의 q_cmd_deg(행동으로 쓸 계획 관절), meta.json 의 kind·task·두께·접착·증강 값,
            편·조각마다 칼에 붙어 올라간 비율(stuck_end).
실행: ${PYTHON:-python3} scripts/cutting/tofu_gs/gen_tofu_episode_v2.py --out <폴더> --seed 1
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
from robot import (DRIVE, GRASP_R, KNIFE, ROOT, ArmGaussians, Kin, KnifeGaussians, ik_link,  # noqa: E402
                   knife_origin, load_cams, load_states)
from tofu_cut_gs import density_normals  # noqa: E402
from gen_tofu_episode import (C_GRIP, FRAME_S, LIGHT, Cam, backproject, keep_above_board, knife_R,  # noqa: E402
                              rasterize, rot_x)

JOINT_LIM_DEG = np.array([[-88.9, 88.9], [-92.4, 92.4], [-100.9, 100.9], [-100.5, 100.5], [-150.1, 186.3],
                          [-78.9, 101.1], [-183.4, 156.6]])
TASKS = {"thick": "Cut the tofu into three thick pieces.", "thin": "Cut two thin slices off the end of the tofu."}
CONTACT = ("tilt", "push", "saw", "rock")
RHO_G = 1060.0 * 9.81


def rot_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def grip_R(sag, roll):
    """집게 안에서 칼이 도는 것: 칼 면 안에서 칼끝 처짐(x 축) + 칼 면 기울기(칼날 y 축)"""
    return rot_x(-sag) @ rot_y(roll)


def knife_from_link2(T_link, sag, roll):
    R0 = T_link[:3, :3] @ GRASP_R
    p0 = T_link[:3, :3] @ knife_origin() + T_link[:3, 3]
    R = R0 @ grip_R(sag, roll)
    return R, p0 + R0 @ C_GRIP - R @ C_GRIP


def link_from_knife2(R, p, sag, roll):
    R0 = R @ grip_R(sag, roll).T
    p0 = p + R @ C_GRIP - R0 @ C_GRIP
    T = np.eye(4)
    T[:3, :3] = R0 @ GRASP_R.T
    T[:3, 3] = p0 - T[:3, :3] @ knife_origin()
    return T


def expm_so3(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def ou_noise(rng, n, dim, tau_s, dt):
    """정상 표준편차 1 인 부드러운 잡음(Ornstein–Uhlenbeck, 시간 상수 tau_s)"""
    a = math.exp(-dt / tau_s)
    s = math.sqrt(1 - a * a)
    x = np.zeros((n, dim))
    x[0] = rng.normal(size=dim)
    for i in range(1, n):
        x[i] = a * x[i - 1] + s * rng.normal(size=dim)
    return x


def smooth_ou_noise(rng, n, dim, tau_s, dt, sigma_s):
    """[12-09] OU 를 시간축 가우시안(표준편차 sigma_s 초)으로 거른 뒤 정상 표준편차 1 로 맞춘 잡음.
    OU 만 쓰면 걸음(1/60 초)마다 속도가 새로 뽑혀(0.7° 이면 관절 속도 약 10°/s 가 매 걸음 바뀜) 칼이 덜덜 떨렸고,
    v2 160판에서 DART 판 35개 모두 첫 편이 칼에서 털려 떨어졌다(DART 없는 판은 45개 중 40개 붙음). 크기(0.7°·0.2°)는 그대로,
    1 Hz 넘는 떨림만 뺀다. 난수 소비는 ou_noise 와 같아서 같은 seed 의 다른 무작위 값은 그대로다."""
    x = ou_noise(rng, n, dim, tau_s, dt)
    if sigma_s <= 0:
        return x
    h = int(math.ceil(4 * sigma_s / dt))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) * dt / sigma_s) ** 2)
    k /= k.sum()
    lag = np.abs(np.arange(-h, h + 1)[:, None] - np.arange(-h, h + 1)[None, :])
    var = float(k @ (math.exp(-dt / tau_s) ** lag) @ k)      # 거른 뒤 정상 상태 분산(OU 자기상관 a^|lag|)
    xp = np.pad(x, ((h, h), (0, 0)), mode="reflect")
    y = np.stack([np.convolve(xp[:, j], k, mode="valid") for j in range(dim)], 1)
    return y / math.sqrt(var)


# ---------------------------------------------------------------- 칼 궤적 (v1 stroke_plan 을 칼질 선·두부 방향·바닥 높이별로)
def stroke_plan2(rng, passes, tofu_sz, tofu_yaw, board_z, L, speed, feas, thin):
    """passes: [{line: 칼질 선 위 점(두부 가운데 줄), yaw: 칼날 방향°, z_bot: 칼날 바닥 높이, cut: 칼질 번호}]
    한 번(pass)의 모양은 v1 과 같다: 공중 이동 → 칼끝 숙이기 → 밀며 내리기 → 당겼다 밀기 → 손잡이부터 들기 → 들기."""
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

    # 얇은 편은 칼 방향이 조금만 틀어져도 쐐기꼴이 되므로 ±3° 안에서만 찾는다(13.7 cm 에 3° = 0.7 cm)
    dys = (0, -1.5, 1.5, -3, 3) if thin else (0, -6, 6, -12, 12, -18, 18, -24, -30)
    cur = None
    info = dict(tilt_deg=[], lift_deg=[], yaw_deg=[], z_bot_mm=[])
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
    return poses, phase, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kind", default="auto", choices=("auto", "thin", "thick"), help="auto: seed 짝수 두껍게, 홀수 얇게")
    ap.add_argument("--aug", type=int, default=1, help="1 = 증강(두부·칼 쥠·동작·화면), 0 = v1 과 같은 범위")
    ap.add_argument("--top_cam", default=str(ROOT / "reports/89_tofu_gs/calib_top2/top_cam_refined.json"))
    ap.add_argument("--top_bg", default=str(ROOT / "reports/89_tofu_gs/top_bg2/top_bg_raw.jpg"))
    ap.add_argument("--paste", default=str(ROOT / "reports/89_tofu_gs/wrist_paste"))
    ap.add_argument("--board_z", type=float, default=0.019)
    ap.add_argument("--tofu_h", type=float, default=0.04)
    ap.add_argument("--tofu_px", type=float, nargs=4, default=(466, 256, 617, 413))
    ap.add_argument("--jitter_xy", type=float, default=0.015, help="--aug 0 일 때 두부 자리 ±[m] (증강 때 0.03)")
    ap.add_argument("--jitter_size", type=float, default=0.06)
    ap.add_argument("--fk_per_real", type=float, default=1.35, help="FK 단위 / 실제 길이(README 2-2 추정)")
    ap.add_argument("--thick_cm", type=float, default=3.2)
    ap.add_argument("--thick_sd", type=float, default=0.3)
    ap.add_argument("--thin_cm", type=float, default=0.8)
    ap.add_argument("--thin_sd", type=float, default=0.08)
    ap.add_argument("--n_thin", type=int, default=2)
    ap.add_argument("--hold_cm", type=float, default=1.0, help="물막이 붙들 수 있는 편 두께(실제 cm), 가운데 값(사용자 12-08 21:00: 1 cm 기준)")
    ap.add_argument("--hold_sd", type=float, default=0.15, help="판마다 가우시안 표준편차(0 = 고정), ±2σ 로 자름")
    ap.add_argument("--film_k", type=float, default=0.6, help="τ = film_k·ρ g h (test_film.py 로 맞춘 배율: h 보다 얇은 편은 칼을 옮겨도 붙어 있고, 두꺼운 편은 들 때는 붙어도 옮기면 떨어짐)")
    ap.add_argument("--film_sigma_k", type=float, default=3.0, help="떼기(법선) 한도 σ = 이 값 × τ (1.5 면 편이 바깥으로 젖혀져 떨어짐)")
    ap.add_argument("--film_cells", type=float, default=2.5, help="물막 두께(칸). 1칸이면 균열 띠만 붙잡아 편이 쓰러짐(12-08 시험)")
    ap.add_argument("--dx_thin", type=float, default=0.0026)
    ap.add_argument("--dt_thin", type=float, default=2.5e-4)
    ap.add_argument("--dx_thick", type=float, default=0.0039)
    ap.add_argument("--dt_thick", type=float, default=4.0e-4)
    ap.add_argument("--margin", type=float, default=0.10, help="MPM 상자 = 두부 + 이만큼")
    ap.add_argument("--recut_p", type=float, default=0.2)
    ap.add_argument("--dart_p", type=float, default=0.5)
    ap.add_argument("--dart_air_deg", type=float, default=0.7, help="DART 관절 흔들림 표준편차(공중, × 판마다 0.5~1)")
    ap.add_argument("--dart_cut_deg", type=float, default=0.2, help="DART 관절 흔들림 표준편차(두부 안)")
    ap.add_argument("--dart_smooth_s", type=float, default=0.2,
                    help="[12-09] DART 잡음을 이 표준편차(초)의 가우시안으로 걸러 떨림을 뺌. 0 = 12-08 판(걸음마다 속도가 튀는 OU)")
    ap.add_argument("--sag", type=float, default=9.0, help="--aug 0 일 때 칼 처짐[°]")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--no_wrist", action="store_true")
    ap.add_argument("--wrist_index", default=str(ROOT / "data/tofu_gs/wrist_index"))
    ap.add_argument("--counter_z", type=float, default=0.0)
    ap.add_argument("--board_px", type=float, nargs=4, default=(290, 190, 750, 515))
    ap.add_argument("--arch", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--plan_only", action="store_true", help="IK·흔들림·다가가기까지만 하고 점검 숫자를 찍고 끝(그림 없음)")
    ap.add_argument("--freeze_gap_cm", type=float, default=4.0,
                    help="[12-09] 마지막 칼질 선 + 이만큼(FK cm) 밖 두부를 얼림(계산에서 빼고 그림에만, mpm_tofu_film freeze_beyond). 0 = 끔")
    ap.add_argument("--ik_jump_w", type=float, default=2.0, help="[12-09] 차례 IK 에서 관절 변화 1° 를 오차 몇 mm 로 칠지(0 = 12-08 판: 가장 정확한 후보)")
    ap.add_argument("--ik_smooth_s", type=float, default=0.0, help="[12-09] 관절이 60 Hz 에 2° 넘게 튀는 곳을 거르는 가우시안 σ(초). 0 = 끔(기본: 두 풀이 평균이 돼 칼이 5~9 cm 빗나가서 안 씀, 대신 품질 거르기)")
    ap.add_argument("--debug_acc", action="store_true", help="plan_only 에서 흔들림 가속도 최대 자리 찍기")
    ap.add_argument("--settle_s", type=float, default=1.0, help="[12-09] 얼리기 전에 두부를 내려앉히는 시간(초, 점탄성 τ 0.3 초의 3배 넘게)")
    ap.add_argument("--freeze_min", type=float, default=0.2, help="얼리는 입자 비율이 이보다 작으면 안 얼림(두껍게 썰기는 거의 안 줄어서 그대로)")
    a = ap.parse_args()
    T_START = time.time()

    import taichi as ti
    ti.init(arch=ti.cuda if a.arch == "cuda" else ti.cpu, log_level=ti.WARN, offline_cache=True)
    import mpm_tofu_film as mt
    mt._INIT = True

    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda" if not a.plan_only else "cpu"
    kind = a.kind if a.kind != "auto" else ("thin" if a.seed % 2 else "thick")
    thin = kind == "thin"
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
    dx_t, dt_t = (a.dx_thin, a.dt_thin) if thin else (a.dx_thick, a.dt_thick)
    n_grid = int(round(size / dx_t))
    # 물성·접착
    mscale = float(rng.uniform(0.8, 1.25)) if aug else 1.0
    crack = float(rng.uniform(1.10, 1.20)) if aug else 1.15
    blade_mu = float(rng.uniform(0.0, 0.15)) if aug else 0.0
    hold_cm = float(np.clip(rng.normal(a.hold_cm, a.hold_sd), a.hold_cm - 2 * a.hold_sd, a.hold_cm + 2 * a.hold_sd)) if a.hold_sd > 0 else a.hold_cm
    # 물막은 얇게 썰기에서만, 편 쪽 칼 면(−u 쪽 = 칼 x 축 반대, film_side −1)에만 켠다(12-08 21:35 시험 → mpm_tofu_film.py 머리말).
    # 두껍게 썰기는 끈다: 붙드는 두께가 최대 1.3 cm 라 조각(2.6 cm 이상)은 어차피 안 붙고, 켜면 칼 면에 균열 띠 껍질만 묻어 올라온다.
    tau = a.film_k * RHO_G * hold_cm / 100 * a.fk_per_real if thin else 0.0
    sim = mt.TofuMPM(centre=centre, floor_z=a.board_z, size=size, n_grid=n_grid, tofu=tofu, dt=dt_t,
                     mu_eq=2.0e3 * mscale, mu_neq=4.0e3 * mscale, crack_stretch=crack, blade_mu=blade_mu,
                     blade_len=KNIFE["blade"]["len"], blade_h=KNIFE["blade"]["h"], blade_t=KNIFE["blade"]["t"],
                     tofu_yaw=tofu_yaw, film_tau=tau, film_sigma=a.film_sigma_k * tau, film_cells=a.film_cells, film_side=-1)
    sp = sim._spacing
    x_init = sim.x.to_numpy() + sim.origin

    # ---- 칼질 선: 두부 왼쪽 끝(−u)부터 두께를 쌓아 감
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
    uc = (x_init[:, :2] - np.array(centre)) @ u2 + tofu[0] / 2       # 왼쪽 끝에서 잰 거리(입자 처음 자리)
    piece = np.searchsorted(dist, uc)                                  # 0 = 첫 편·조각, …, len(dist) = 남은 덩어리
    # ---- [12-09] 칼에서 먼 두부 끝 얼리기: 시뮬 비용이 입자 수에 비례 → 얇게 썰기에서 약 절반. 난수는 안 씀(같은 시드 = 같은 계획)
    freeze = None
    if a.freeze_gap_cm > 0:
        u_f = float(dist[-1] + a.freeze_gap_cm / 100)
        if float((uc > u_f).mean()) >= a.freeze_min:
            # [12-09] 얼리기 전에 두부 전체를 settle_s 초 먼저 제 무게로 내려앉힌다. 안 그러면 계산하는 쪽만 첫 1초에 1~2 mm
            # 내려앉아 얼린 경계에 단차가 생기고, 그것이 '마지막 칼질 선 + 4 cm' 자리에 세로 줄로 그려졌다(칼질 자리 단서가 될 수 있음)
            for _ in range(0 if a.plan_only else int(round(a.settle_s / FRAME_S))):
                sim.step_frame(FRAME_S)
            sim.freeze_beyond(u_f)
            freeze = dict(sim.freeze, gap_cm_fk=a.freeze_gap_cm, settle_s=a.settle_s)
            print(f"얼림: 왼쪽 끝에서 {u_f * 100:.1f} cm(FK) 밖 입자 {freeze['frozen']} 개({freeze['frozen_frac'] * 100:.0f} %)", flush=True)
    print(f"[{kind}] 두부 {np.round(np.array(tofu) * 100, 1)} cm 돌림 {tofu_yaw:.1f}°, 가운데 {np.round(centre, 3)}, "
          f"두께(실제) {np.round(th_cm, 2)} cm, 붙드는 두께 {hold_cm:.2f} cm(τ {tau:.0f} Pa), 다시 썰기 {recut}, "
          f"입자 {sim.np}, 격자 {n_grid}³ (칸 {sim.dx * 1000:.1f} mm, dt {dt_t * 1e3:.2f} ms)", flush=True)

    # ---- 칼 궤적 → IK (처짐·칼 면 기울기는 판마다, 계획은 실제 칼 자세 기준)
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
        """[12-09] 차례대로 풀 때 쓰는 IK: 다시 풀기 후보를 고를 때 앞 프레임에서 관절이 바뀐 만큼(최대 관절, 1° = 2 mm)을
        오차에 더한다. 손이 안 닿는 공중 자세(들기·쉬기)에서 후보마다 다른 가지로 풀려 계획 관절이 프레임마다 두 자세를 오갔다
        (v2 160판 중 16판, 10 fps 프레임 사이 최대 60°). 난수 소비는 solve 와 같다."""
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
    poses, phase, plan_info = stroke_plan2(rng, passes, tofu, tofu_yaw, a.board_z, L, speed, feas, thin)
    print(f"계획: 칼질 {len(passes)}번 {plan_info}", flush=True)
    grip8 = float(np.median(q_st[:, 7]))
    t0 = time.time()
    q_nom, ik_err = [], []
    q = q_seed.copy()
    for (R, p), ph_ in zip(poses, phase):
        air = ph_.rstrip("0123456789") in ("up", "lift", "move", "rest")      # 칼질 중(기울이기~흔들기)은 정확도가 먼저라 벌점 없음
        q, ep, er = solve_seq(R, p, q, air) if a.ik_jump_w > 0 else solve(R, p, q)
        q_nom.append(q.copy())
        ik_err.append((ep, er))
    # [12-09] 팔이 안 닿는 공중 자세(IK 오차 > 3, 주로 두꺼운 판의 들기·쉬기, 6번 관절이 한계)에서 계획 관절이 두 풀이를 오가거나
    # (60 Hz 마다 8° 안팎) 크게 튀었다(10 fps 프레임 사이 최대 60°) → 그 구간(앞뒤 0.3 초 포함)만 관절을 시간축 가우시안
    # (σ ik_smooth_s)으로 거른 값으로 바꾼다. 칼은 실제로 간 관절의 FK 를 쓰므로 그림·물리는 서로 맞고, 오차는 다시 잰다.
    ik_fix = 0
    if a.ik_smooth_s > 0:
        qn = np.array(q_nom)
        errs = np.array([e_[0] * 1000 + e_[1] for e_ in ik_err])
        jmp_ = np.r_[0.0, np.degrees(np.abs(np.diff(qn, axis=0))).max(1)]
        bad = jmp_ > 2.0          # 12-09 오후: IK 오차 > 3 구간 전체를 거르면 두 풀이 평균이 돼 칼이 6~8 cm 빗나갔다 → 튐만
        if bad.any():
            h = int(round(3 * a.ik_smooth_s / FRAME_S))
            g = np.exp(-0.5 * (np.arange(-h, h + 1) * FRAME_S / a.ik_smooth_s) ** 2)
            g /= g.sum()
            qs = np.stack([np.convolve(np.pad(qn[:, j], h, mode="edge"), g, mode="valid") for j in range(7)], 1)
            dil = np.convolve(bad.astype(float), np.ones(37), mode="same") > 0          # 앞뒤 0.3 초
            wgt = np.clip(np.convolve(np.pad(dil.astype(float), 12, mode="edge"), np.ones(25) / 25, mode="valid"), 0, 1)
            qn = (1 - wgt[:, None]) * qn + wgt[:, None] * qs
            for i in np.where(wgt > 0)[0]:
                Rk_, pk_ = knife_from_link2(kin.fk(qn[i]), sag, roll)
                R_, p_ = poses[i]
                ang = math.degrees(math.acos(float(np.clip((np.trace(Rk_.T @ R_) - 1) / 2, -1, 1))))
                ik_err[i] = (float(np.linalg.norm(pk_ - p_)), ang)
            q_nom = [qq for qq in qn]
            ik_fix = int((wgt > 0).sum())
    # 흔들어 넣기(DART): 실행 관절 = 계획 관절 + 부드러운 관절 흔들림, 행동 = 계획 관절
    # 12-08 21:30: 처음엔 칼 자세에 흔들림을 넣고 IK 로 풀었는데, 팔의 남는 자유도·관절 한계(6번 관절이 한계 근처) 탓에 관절이
    # 10~24° 튀었다(칼 자리 차이는 대개 1.5 mm) → 관절 공간에 직접 넣는다(IK 없음, 행동 표가 작고 매끄러운 되돌림이 됨).
    lim = np.radians(JOINT_LIM_DEG)
    dart = bool(aug and rng.random() < a.dart_p)
    dart_amp = float(rng.uniform(0.5, 1.0)) if dart else 0.0
    q_exe = list(q_nom)
    if dart:
        n = len(poses)
        incut = np.array([any(phase[i].startswith(c) for c in CONTACT) for i in range(n)], float)
        # 0.3 초에 걸쳐 바뀜. [12-09] 상자 거르기는 크기 곡선이 꺾여 꺾이는 곳마다 칼 가속이 튀어서 가우시안(σ 0.1 초)으로
        gk = np.exp(-0.5 * (np.arange(-24, 25) / 6.0) ** 2)
        incut = np.convolve(np.pad(incut, 24, mode="edge"), gk / gk.sum(), mode="valid")
        sd = np.radians(dart_amp * (a.dart_air_deg * (1 - incut) + a.dart_cut_deg * incut))
        # [12-09] 다가가기(흔들림 없음)가 끝나는 첫 프레임에서 흔들림이 0 → 약 1° 로 뛰어 칼이 한 프레임에 7 mm 움직였다(12-08 판에도 있음)
        # → 계획 동작 처음 0.5 초 동안 흔들림 크기를 0 에서 1 로 부드럽게 올린다
        ramp = np.clip(np.arange(n) / 30.0, 0.0, 1.0)
        sd = sd * (0.5 - 0.5 * np.cos(np.pi * ramp))
        nq = smooth_ou_noise(rng, n, 7, 0.6, FRAME_S, a.dart_smooth_s) * sd[:, None]
        q_exe = [np.clip(q_nom[i] + nq[i], lim[:, 0], lim[:, 1]) for i in range(n)]
    # 시작 자세에서 다가가기(실제 1·2부 시작 자세 사이 + 3°) → 첫 자세 5 cm 위 → 첫 자세
    # 12-08 21:30: 시작 자세에서 첫 자세로 바로 관절 보간하면 칼이 두부 윗면 14 mm 아래를 지나간 판이 있었다 → 위 거쳐 내려오기,
    # 그래도 두부(+1 cm) 위 6 mm 아래로 내려가면 시작 자세를 다시 뽑는다(10번까지).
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
    approach = {"tries": 0, "min_gap_mm": None}
    if aug:
        t1_, q1_, _ = load_states("tofu9_real_20261208")
        R0, p0 = poses[0]
        # [12-09] 한 번에 풀면 다른 가지로 풀려 내려오는 0.8 초에 4번 관절이 100° 돈 판이 있었다(seed 26·116) → 1 cm 씩 올려 가며 푼다
        q_wp = np.asarray(q_nom[0])
        for dz_ in (0.01, 0.02, 0.03, 0.04, 0.05):
            q_wp = np.asarray(ik_link(kin, link_from_knife2(R0, p0 + np.array([0, 0, dz_]), sag, roll), q_wp, iters=60, restarts=0)[0])
        n_ap = int(round(rng.uniform(2.0, 3.0) / speed / FRAME_S))
        n_dn = int(round(0.8 / speed / FRAME_S))
        cosr = lambda i, n_: 0.5 - 0.5 * math.cos(math.pi * i / n_)
        for tries in range(1, 11):
            qh = q1_[0][:7] + rng.uniform(0, 1) * (q_st[0][:7] - q1_[0][:7])
            q_start = np.clip(qh + np.radians(rng.normal(0, 3.0, 7)), lim[:, 0] + 0.01, lim[:, 1] - 0.01)
            q_ap = [q_start + (q_wp - q_start) * cosr(i, n_ap) for i in range(n_ap)] + \
                   [q_wp + (q_nom[0] - q_wp) * cosr(i, n_dn) for i in range(n_dn)]
            gap = min_gap(q_ap[::2])
            if gap > 0.006:
                break
        approach = {"tries": tries, "min_gap_mm": round(gap * 1000, 1) if gap < 9 else None}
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
    print(f"IK {len(q_nom)} 자세 {time.time() - t0:.1f} 초: 위치 오차 최대 {ik_err[:, 0].max() * 1000:.2f} mm, 처짐 {sag:.1f}°, "
          f"칼 면 기울기 {roll:.1f}°, DART {dart} ({dart_amp:.2f}), 집게 안에서 돈 최대 {max(grip_rot):.1f}°", flush=True)
    if a.plan_only:
        # 다가가기 중 칼날이 두부 위 높이 아래로 내려가는지(두부 돌림 상자 안에서), 실행-계획 차이, 단계별 IK 오차
        ztop_t = a.board_z + tofu[2]
        bl = np.linspace(0, L, 25)
        dip, gap_ap = 0.0, 9.0
        for i, ph in enumerate(phase):
            Rk, pk = knife_real[i]
            pts = pk[None] + bl[:, None] * Rk[:, 1][None]
            rel = pts[:, :2] - np.array(centre)
            inside = (np.abs(rel @ u2) < tofu[0] / 2) & (np.abs(rel @ np.array([-u2[1], u2[0]])) < tofu[1] / 2)
            if ph == "approach" and inside.any():
                gap_ap = min(gap_ap, float((pts[inside, 2] - ztop_t).min()))
        dqa = np.degrees(np.abs(np.array(q_exe) - np.array(q_nom)))
        dq = dqa.max(0)
        dkn = [float(np.linalg.norm(knife_from_link2(kin.fk(qe), sag, roll)[1] - knife_from_link2(kin.fk(qn), sag, roll)[1])) * 1000
               for qe, qn in zip(q_exe[::10], q_nom[::10])]
        # [12-09] 흔들림이 칼(쥔 곳)에 더하는 가속도: 60 Hz 칼 자리의 2차 차분, 실행 − 계획
        pe = np.array([knife_from_link2(kin.fk(q_), sag, roll)[1] for q_ in q_exe])
        pn = np.array([knife_from_link2(kin.fk(q_), sag, roll)[1] for q_ in q_nom])
        acc = np.linalg.norm(np.diff(pe - pn, 2, axis=0), axis=1) / FRAME_S ** 2
        dqn = np.degrees(np.diff(np.array(q_nom), axis=0))                     # 계획 관절의 60 Hz 프레임 사이 변화
        jmp = np.abs(dqn).max(1)
        ff = ((np.abs(dqn[1:]) > 1.0) & (np.abs(dqn[:-1]) > 1.0) & (np.sign(dqn[1:]) != np.sign(dqn[:-1]))).any(1).sum()
        if a.debug_acc:
            ia = int(acc.argmax()) + 1
            print("ACCDBG", ia, len(q_exe), phase[ia - 2:ia + 3] if ia < len(phase) else None,
                  np.round(np.degrees(np.array(q_exe[ia - 2:ia + 3]) - np.array(q_nom[ia - 2:ia + 3])), 3).tolist(),
                  np.round(np.degrees(np.array(q_nom[ia - 2:ia + 3])), 2).tolist(), np.round((pe - pn)[ia - 2:ia + 3] * 1000, 2).tolist())
        per = {}
        for i, ph in enumerate(phase):
            key = ''.join(c for c in ph if not c.isdigit())
            per[key] = max(per.get(key, 0.0), float(ik_err[i, 0]) * 1000)
        print(json.dumps({"kind": kind, "frames_60hz": len(phase), "sec": round(len(phase) * FRAME_S, 1),
                          "approach_min_gap_over_tofu_mm": round(gap_ap * 1000, 1) if gap_ap < 9 else None, "approach": approach,
                          "dart_max_dq_deg": np.round(dq, 2).tolist(), "dart_p99_dq_deg": np.round(np.percentile(dqa, 99, 0), 2).tolist(),
                          "dart_knife_offset_mm_p50_max": [round(float(np.median(dkn)), 1), round(float(max(dkn)), 1)], "dart_knife_extra_acc_ms2_p99_max": [round(float(np.percentile(acc, 99)), 2), round(float(acc.max()), 2)], "q_nom_jump_max_deg_60hz": round(float(jmp.max()), 2), "ik_frames_smoothed": ik_fix, "q_nom_flipflop_frames": int(ff), "q_nom_jump_phase": phase[int(jmp.argmax()) + 1], "ik_err_max_mm_by_phase": {k: round(v, 1) for k, v in per.items()},
                          "thick_real_cm": np.round(th_cm, 2).tolist(), "hold_cm": round(hold_cm, 2), "tau_Pa": round(tau, 1),
                          "particles": sim.np, "n_grid": n_grid, "freeze": freeze}, ensure_ascii=False), flush=True)
        return

    # ---- 화면 증강 값(판마다 하나)
    if aug:
        vis = dict(gain=float(rng.uniform(0.88, 1.12)), contrast=float(rng.uniform(0.9, 1.1)),
                   chan=[float(v) for v in rng.normal(1.0, 0.025, 3)], noise=float(rng.uniform(0.0, 0.01)),
                   shadow=float(rng.uniform(0.45, 0.75)), tofu_col=[float(v) for v in rng.normal(1.0, 0.03, 3)],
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

    # ---- 가우시안 준비(v1 과 같음)
    arm = ArmGaussians(kin, dev)
    kg = KnifeGaussians(dev)
    Lt = torch.tensor(LIGHT, device=dev, dtype=torch.float32)
    med = cv2.imread(str(ROOT / "reports/89_tofu_gs/top_bg/median_raw.jpg"))
    mx0, my0, mx1, my1 = [int(v) for v in a.tofu_px]
    top_rgb = np.median(med[my0 + 15:my1 - 15, mx0 + 15:mx1 - 15].reshape(-1, 3), 0)[::-1] / 255
    tofu_rgb = torch.tensor(np.clip(top_rgb / (0.62 + 0.38 * LIGHT[2]) * np.array(vis["tofu_col"]), 0, 1), device=dev, dtype=torch.float32)
    tofu_var = torch.tensor(1 + (rng.random((sim.np, 1)) - 0.5) * 0.04, device=dev, dtype=torch.float32)
    origin = torch.tensor(sim.origin, device=dev)
    grid_cell = 0.002
    grid_n = int(round(sim.size / grid_cell))
    wrist_target = None
    widx = Path(a.wrist_index) if a.wrist_index and (Path(a.wrist_index) / "index.npz").exists() else None
    widx_T = np.load(widx / "index.npz")["T"] if widx is not None else None
    wcache, wsel = {}, []
    pa = (paste_a[..., 0].cpu().numpy() * 255).astype(np.uint8)
    pa = cv2.GaussianBlur(cv2.dilate(pa, np.ones((41, 41), np.uint8)), (0, 0), 6)
    paste_big_chw = torch.tensor(pa, device=dev, dtype=torch.float32)[None, None] / 255
    bc = backproject([tuple(a.board_px[:2]), (a.board_px[2], a.board_px[1]), tuple(a.board_px[2:]), (a.board_px[0], a.board_px[3])],
                     tc["K"], tc["dist"], T_top, a.board_z)
    board_rect = (float(bc[:, 0].min()), float(bc[:, 1].min()), float(bc[:, 0].max()), float(bc[:, 1].max()))
    Kc = cam_w.Kc
    uu, vv = torch.meshgrid(torch.arange(cam_w.W, device=dev, dtype=torch.float32) + 0.5,
                            torch.arange(cam_w.H, device=dev, dtype=torch.float32) + 0.5, indexing="xy")
    dirs = torch.stack([(uu - Kc[0, 2]) / Kc[0, 0], (vv - Kc[1, 2]) / Kc[1, 1], torch.ones_like(uu)], -1)
    piece_t = torch.tensor(piece, device=dev)
    n_piece = len(dist) + 1

    def stuck_now():
        """편·조각마다 처음 윗면보다 4 mm 넘게 올라가 있는 입자 비율(= 칼에 붙어 올라감)"""
        al = sim.alive.to_numpy().astype(bool)
        xs = sim.x.to_numpy() + sim.origin
        up = (xs[:, 2] > a.board_z + tofu[2] + 0.004) & al
        return [round(float(up[piece == j].sum() / max((piece == j).sum(), 1)), 3) for j in range(n_piece)]

    every = int(round(1 / (a.fps * FRAME_S)))
    log = open(out / "states.jsonl", "w")
    prev = cv2.VideoWriter(str(out / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (1280, 360))
    sim.step_frame(FRAME_S)
    fi = 0
    tm = {"sim": 0.0, "render": 0.0}
    stuck_pass = []
    t_mark = time.time()    # [12-09] 시뮬 시간 = 앞 그림 끝 ~ 이번 그림 앞(동기화까지). 12-08 판은 그림 프레임의 한 걸음만 세어 약 1/6 로 적었다
    for si, (R, p) in enumerate(knife_real):
        sim.set_knife(R, p, FRAME_S)
        sim.step_frame(FRAME_S)
        if phase[si].startswith("up") and (si + 1 == len(phase) or phase[si + 1] != phase[si]):
            ti.sync()
            stuck_pass.append(stuck_now())
        if si % every:
            continue
        ti.sync()
        t2 = time.time()
        tm["sim"] += t2 - t_mark
        alive = sim.alive.to_torch(device=dev).bool()
        x = sim.x.to_torch(device=dev)[alive] + origin
        F = sim.F.to_torch(device=dev)[alive]
        cr = sim.crack.to_torch(device=dev)[alive].float()
        cov_t = (F @ F.transpose(1, 2)) * (0.7 * sp) ** 2 + torch.eye(3, device=dev) * (0.2 * sp) ** 2
        nrm, mag = density_normals(x, origin, grid_cell, grid_n)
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
                    okr = ((zr > 0.01) & (ur > 2) & (ur < cam_w.w - 3) & (vr > 2) & (vr < cam_w.h - 3) & (r2 < 1.5)).float()[..., None]
                    okr = okr * (1 - real[..., 3:4]).clamp(0, 1)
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
                              "ik_err_mm": round(float(ik_err[si, 0]) * 1000, 3), "alive": int(len(x)),
                              "cracked": int(cr.sum().item())}) + "\n")
        tm["render"] += time.time() - t2
        t_mark = time.time()
        fi += 1
        if fi % 50 == 0:
            print(f"  프레임 {fi} (시뮬 {si}/{len(knife_real)}), 시뮬 {tm['sim']:.0f} 초, 그림 {tm['render']:.0f} 초", flush=True)
        if a.max_frames and fi >= a.max_frames:
            break
    prev.release()
    log.close()
    ti.sync()
    stuck_end = stuck_now()
    meta = {"version": "v2", "seed": a.seed, "kind": kind, "task": TASKS[kind], "frames": fi, "fps": a.fps,
            "thick_real_cm": [round(v, 3) for v in th_cm], "thick_fk_m": [round(v, 4) for v in th_fk], "fk_per_real": a.fk_per_real,
            "cut_lines": [[round(float(v), 4) for v in ln] for ln in lines], "recut": recut, "passes": len(passes), **plan_info,
            "speed": round(speed, 3), "sag_deg": round(sag, 2), "roll_deg": round(roll, 2), "dart": dart, "dart_amp": round(dart_amp, 3),
            "dart_joint_sd_deg": {"air": a.dart_air_deg, "cut": a.dart_cut_deg, "tau_s": 0.6, "smooth_s": a.dart_smooth_s}, "ik_fix": {"jump_w": a.ik_jump_w, "smooth_s": a.ik_smooth_s, "frames_smoothed_60hz": ik_fix}, "approach": approach,
            "board_z": a.board_z, "tofu_size_m": [round(v, 4) for v in tofu], "tofu_centre": [round(v, 4) for v in centre],
            "tofu_yaw_deg": round(tofu_yaw, 2), "particles": sim.np, "sim_freeze": freeze, "n_grid": n_grid, "dx_mm": round(sim.dx * 1000, 2),
            "dt_ms": dt_t * 1e3, "material": sim.material, "blade_mu": round(blade_mu, 3),
            "adhesion": {"hold_real_cm": round(hold_cm, 3), "hold_mean_cm": a.hold_cm, "hold_sd_cm": a.hold_sd, "film_k": a.film_k,
                         "film_sigma_k": a.film_sigma_k, "film_on": bool(tau > 0), **sim.film},
            "stuck_after_pass": stuck_pass, "stuck_end": stuck_end,
            "stuck_note": "편·조각(왼쪽부터, 마지막 = 남은 덩어리)마다 처음 윗면보다 4 mm 넘게 올라가 있는 입자 비율",
            "aug": bool(aug), "visual": vis,
            "knife": {"blade_len": KNIFE["blade"]["len"], "blade_h": KNIFE["blade"]["h"], "grasp": "fist (vworld/world.py)"},
            "grip8_deg": round(math.degrees(grip8), 3), "ik_err_max_mm": round(float(ik_err[:, 0].max()) * 1000, 3),
            "grip_rot_max_deg": round(float(max(grip_rot)), 2),
            "wrist_bg": "실제 손목 프레임(자세 최근접) 바닥 평면 옮겨 붙이기" if widx is not None else "탑뷰 배경 투영",
            "wrist_match_cost_median": float(np.median([c for _, c in wsel])) if wsel else None,
            "images": "원본 카메라 꼴(왜곡 있음) 1280×720 JPEG",
            "time_s": dict({k: round(v, 1) for k, v in tm.items()}, wall=round(time.time() - T_START, 1)),
            "action_note": "행동 = 다음 프레임의 q_cmd_deg(흔들림 없는 계획 관절). DART 가 없으면 q_cmd = q",
            "assumptions": "도마 z 1.9 cm·두부 높이 4 cm(팀 확인 전), FK/실제 1.35배, 붙드는 두께 가우시안은 가정(두부 자료 없음)"}
    json.dump(meta, open(out / "meta.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: meta[k] for k in ("kind", "frames", "thick_real_cm", "recut", "dart", "stuck_end", "ik_err_max_mm", "time_s")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
