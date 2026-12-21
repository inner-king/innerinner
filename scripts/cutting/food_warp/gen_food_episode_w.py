"""[12-10] 감자·생 돼지 썰기 합성 에피소드 생성기 f1 (reports/92, 계획 docs/plan_2026-12-10_potato_pork_colab.md).

두부 Warp 생성기(scripts/cutting/tofu_warp/gen_tofu_episode_w.py, 12-10 02:xx 판)에서 IK·흔들기(DART)·다가가기·화면 합성·기록 꼴을 그대로 쓰고
재료·과제만 바꿨다. 원본 두부 파일은 고치지 않는다(다른 도구가 고치는 중).
  - 재료: scripts/cutting/food_warp/warp_food.py WarpFood(감자 potato_k30t / 생 돼지 pork_slab10, 점유 격자 모양, 안 보이는 손 상자로 누름).
  - 감자 = 두 단계(한 판에서 이어서):
      ① 편썰기: 감자 끝(두부 좌표 −x)에서 두께 t(기본 4 mm) 편 3~4장.  → <out>/slice/
      (순간 이동, 학습 안 함) 시뮬레이터가 편을 처음 모양으로 눕혀 감자 −x 쪽에 쌓는다(사용자 12-10 대안).
      ② 채썰기: 쌓은 편을 같은 칼 방향으로 3~4번.  → <out>/julienne/
    생 돼지 = 편썰기만(3~4장).  → <out>/slice/
  - 칼질 동작: 두부 stroke_plan3(기울여 밀며 내려가기 → 바닥 톱질 → 칼질 면 안에서 빼 올리기) 꼴, 시간은 재료마다 짧게(--timing),
    칼끝 굴리기(rock)는 뺌. 칼질 시작은 두부와 같이 '닿기 직전 칼 면'(auto_cut, 닫힌 고리와 같은 규칙).
  - 칼 접착 끔(자르기만, 처음 판).
  - 화면: scripts/cutting/tofu_warp/render_w.Renderer(탑뷰 실제 배경 + 손목 실제 프레임 바닥, 팔·칼 가우시안) — 재료 색만 입자별(food_colors).
  - 기록(단계마다): top/%04d.jpg·wrist/%04d.jpg(1280×720), states.jsonl(q_deg·q_cmd_deg·칼 자세·힘), meta.json(task 포함), preview.mp4.
실행: ${PYTHON:-python3} scripts/cutting/food_warp/gen_food_episode_w.py --food potato --out <폴더> --seed 0
계획만(CPU, IK 확인): … --plan_only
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(HERE), str(ROOT / "scripts/cutting/tofu_warp"), str(ROOT / "scripts/cutting/tofu_gs"), str(ROOT / "scripts/cutting/food")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from warp_food import FOODS, WarpFood  # noqa: E402
from robot import KNIFE, Kin, ik_link, load_states  # noqa: E402
from gen_tofu_episode import FRAME_S, backproject, keep_above_board, knife_R  # noqa: E402
from gen_tofu_episode_v2 import JOINT_LIM_DEG, knife_from_link2, link_from_knife2, smooth_ou_noise  # noqa: E402

TASKS = {
    "potato_slice": "Slice the potato into thin slices with the knife.",
    "potato_julienne": "Cut the stacked potato slices into thin strips with the knife.",
    "pork_slice": "Slice the pork into thin slices with the knife.",
}
CONTACT = ("tilt", "push", "saw", "up")
# 단계 시간(초, 속도 배율 전). (lo, hi) 는 판마다 고르게 뽑음.
TIMING = {
    "potato_slice": dict(tilt=(0.5, 0.8), push=(2.2, 3.0), saw=(0.8, 1.2), up=(0.9, 1.2), lift=0.5, move_min=0.8, rest=0.8),
    "potato_julienne": dict(tilt=(0.4, 0.6), push=(1.3, 1.8), saw=(0.6, 0.9), up=(0.7, 0.9), lift=0.4, move_min=0.7, rest=0.8),
    "pork_slice": dict(tilt=(0.4, 0.6), push=(1.5, 2.1), saw=(0.9, 1.3), up=(0.7, 0.9), lift=0.4, move_min=0.7, rest=0.8),
}


# ---------------------------------------------------------------- 칼 궤적(두부 stroke_plan3 에서 rock 을 빼고 시간을 매개변수로)
WET_DEFAULT = {"potato": 1.256, "pork": 0.5}     # reports/61 감자(물막 1.256)·생 돼지(접착 0.5)


def adhesion_kwargs(wet):
    """[12-10 13:50] 칼 접착을 reports/54·61(og_veg_cut.py --wet, 기본 --adh_release top)과 같은 꼴로: film3 의 p_a·c_n·c_t·tau 에 wet 을 곱하고
    sigma 0, 양쪽 면, 칼이 들려 옮길 때(phase 'move') 접착을 꺼 붙은 편을 떨어뜨림. WarpTofu 기본(두부 w2: 한쪽 면·떼기 저항 80×wet·미끄럼 2.5배·
    흡인 상한 350 Pa·떼지 않음)과 다르다. 붙잡기 구역(anchor)은 두부 꼴 그대로(0~0.6 mm)."""
    if not wet or wet <= 0:
        return {"wet": None}
    return {"wet": float(wet), "adh_release": "top", "adh_pa_cap": None, "adh_sigma_base": 0.0, "adh_tau_scale": 1.0, "adh_one_side": False}


def adhesion_meta(wet):
    if not wet or wet <= 0:
        return None
    return {"model": "film3 × wet (reports/61 og_veg_cut 꼴)", **adhesion_kwargs(wet)}


def stroke_plan_food(rng, passes, fp_fk, centre, yaw_deg, top_z, L, speed, feas, tm, cur=None):
    """passes: [dict(line=(x, y) FK, yaw, z_bot)], fp_fk: (길이 u, 너비 w) FK, centre: 발자국 가운데 FK(x, y), top_z: 윗면 FK z.
    cur: 앞 단계 끝 칼 자세(R, p) — 주면 첫 칼질도 들기·옮기기로 시작."""
    ok = (lambda R, p: True) if feas is None else (lambda R, p: feas(R, p) < 4.0)
    hover = top_z + 0.012
    psi = math.radians(yaw_deg)
    u = np.array([math.cos(psi), math.sin(psi), 0.0])
    w = np.array([-math.sin(psi), math.cos(psi), 0.0])
    poses, phase = [], []
    U = lambda key: rng.uniform(*tm[key]) if isinstance(tm[key], tuple) else tm[key]

    def add(R, p, ph):
        poses.append((R, np.asarray(p, float)))
        phase.append(ph)

    def lerp_n(sec):
        return max(2, int(round(sec / speed / FRAME_S)))

    dys = (0, -3, 3, -6, 6, -10, 10, -15, 15)
    info = dict(tilt_deg=[], yaw_deg=[], z_bot_mm=[], up_z_mm=[], yaw_shift_deg=0.0)
    gaps = [rng.uniform(0.05, 0.07) for _ in passes]
    pushes = [rng.uniform(0.035, 0.045) for _ in passes]

    def geom_of(k, yaw):
        d = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
        half = abs(d @ u) * fp_fk[0] / 2 + abs(d @ w) * fp_fk[1] / 2
        line_c = np.array([passes[k]["line"][0], passes[k]["line"][1], 0.0])
        heel_end = line_c - d * (half + gaps[k])
        return d, heel_end, heel_end - d * pushes[k]

    # [12-10] 칼 방향은 모든 칼질에 하나(편·채가 쐐기꼴이 되지 않게): 모든 칼질의 시작·바닥 자세에 팔이 닿는 방향 바꿈 dy 를 고른다.
    # 두부 stroke_plan3 는 칼질마다 따로 골라, 감자(높이 5.3 cm FK)에서 칼질마다 79~86° 로 달라졌다(CPU 시험 seed 1).
    dy_best, cost_best = 0.0, None
    for dy in dys:
        cost = 0.0
        for k, ps in enumerate(passes):
            yaw_ = ps["yaw"] + dy
            d, heel_end, heel_start = geom_of(k, yaw_)
            R_level = knife_R(yaw_, 0.0)
            if feas is not None:
                cost = max(cost, feas(R_level, [heel_start[0], heel_start[1], hover]), feas(R_level, [heel_end[0], heel_end[1], ps["z_bot"]]))
            if cost >= 4.0:
                break
        if cost_best is None or cost < cost_best:
            dy_best, cost_best = dy, cost
        if cost < 4.0:
            break
    info["yaw_shift_deg"] = float(dy_best)
    for k, ps in enumerate(passes):
        push = pushes[k]
        z_bot = ps["z_bot"]
        yaw = ps["yaw"] + dy_best
        d, heel_end, heel_start = geom_of(k, yaw)
        R_level = knife_R(yaw, 0.0)
        P_start = np.array([heel_start[0], heel_start[1], hover])
        tilt = rng.uniform(-12.0, -8.0)
        while tilt < -1.0 and not ok(knife_R(yaw, tilt), P_start):
            tilt += 1.5
        info["tilt_deg"].append(round(tilt, 1))
        info["yaw_deg"].append(round(yaw, 1))
        info["z_bot_mm"].append(round(z_bot * 1000, 1))
        if cur is not None:
            Rc, pc = cur
            up_z = pc[2]
            for dz_l in (0.015, 0.010, 0.005, 0.0):
                cand_z = max(pc[2], hover + dz_l)
                if ok(Rc, [pc[0], pc[1], cand_z]):
                    up_z = cand_z
                    break
            upp = np.array([pc[0], pc[1], up_z])
            n = lerp_n(tm["lift"])
            for i in range(1, n + 1):
                s = 0.5 - 0.5 * math.cos(math.pi * i / n)
                add(Rc, pc + (upp - pc) * s, f"lift{k}")
            n = lerp_n(max(tm["move_min"], np.linalg.norm(P_start - upp) / 0.08))
            yaw_c = math.degrees(math.atan2(Rc[1, 1], Rc[0, 1]))
            for i in range(1, n + 1):
                s = 0.5 - 0.5 * math.cos(math.pi * i / n)
                add(knife_R(yaw_c + (yaw - yaw_c) * s, 0.0), upp + (P_start - upp) * s, f"move{k}")
        else:
            for _ in range(lerp_n(0.4)):
                add(R_level, P_start, "start")
        n = lerp_n(U("tilt"))
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * i / n)
            add(knife_R(yaw, tilt * s), P_start, f"tilt{k}")
        n = lerp_n(U("push"))
        for i in range(1, n + 1):
            s = i / n
            se = 0.5 - 0.5 * math.cos(math.pi * s)
            p = heel_start + d * push * s
            add(knife_R(yaw, tilt * (1 - se)), [p[0], p[1], hover + (z_bot - hover) * se], f"push{k}")
        back = rng.uniform(0.015, 0.025)
        n = lerp_n(U("saw"))
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(2 * math.pi * i / n)
            p = heel_end - d * back * s
            add(R_level, [p[0], p[1], z_bot], f"saw{k}")
        cur = poses[-1]
        Rc, pc = cur
        top_zz = hover
        for dz_u in (0.015, 0.010, 0.005, 0.0):
            if ok(R_level, [heel_start[0], heel_start[1], hover + dz_u]):
                top_zz = hover + dz_u
                break
        info["up_z_mm"].append(round((top_zz - top_z) * 1000, 1))
        top = np.array([heel_start[0], heel_start[1], top_zz])
        n = lerp_n(U("up"))
        for i in range(1, n + 1):
            s = 0.5 - 0.5 * math.cos(math.pi * i / n)
            add(R_level, pc + (top - pc) * s, f"up{k}")
        cur = poses[-1]
    for _ in range(lerp_n(tm["rest"])):
        add(*cur, "rest")
    return poses, phase, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--food", required=True, choices=sorted(FOODS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aug", type=int, default=1)
    ap.add_argument("--board_z", type=float, default=0.019)
    ap.add_argument("--tofu_h", type=float, default=0.04, help="두부 자리(화면 tofu_px)를 되돌려 셀 높이(FK m) — 두부 생성기와 같은 가운데")
    ap.add_argument("--tofu_px", type=float, nargs=4, default=(466, 256, 617, 413))
    ap.add_argument("--fk_per_real", type=float, default=1.35)
    ap.add_argument("--shift_u_fk", type=float, default=0.0, help="재료 가운데를 두부 자리 가운데에서 재료 u 축으로 옮김(FK m). "
                    "12-10 계획 시험: 감자 +0.02 까지 IK 오차 2 mm 안, +0.04 는 팔이 못 닿음(183 mm)")
    ap.add_argument("--jitter_xy", type=float, default=0.012, help="재료 자리 흔들기(FK m, ±)")
    ap.add_argument("--yaw_c", type=float, default=None, help="재료 방향 가운데(°). 기본 감자 −8(팔이 칼을 직각으로 댈 수 있는 쪽, 12-10 계획 시험), 돼지 0")
    ap.add_argument("--yaw_jit", type=float, default=None, help="재료 방향 흔들기(°, ±). 기본 감자 6, 돼지 10")
    ap.add_argument("--slice_mm", type=float, default=4.0)
    ap.add_argument("--slice_sd", type=float, default=0.25)
    ap.add_argument("--n_slices", type=int, nargs="+", default=(3, 4))
    ap.add_argument("--jul_mm", type=float, default=4.0)
    ap.add_argument("--jul_sd", type=float, default=0.25)
    ap.add_argument("--n_jul", type=int, nargs="+", default=(3, 4))
    ap.add_argument("--stage", default="all", choices=("all", "slice"), help="감자: all = 편썰기 + 채썰기")
    ap.add_argument("--dx", type=float, default=None, help="Warp 격자(실제 m). 기본 감자 2.0 mm, 돼지 1.67 mm")
    ap.add_argument("--e_scale", type=float, default=1.0, help="영률·인장·G_c 배율(빠르기용 근사)")
    ap.add_argument("--side_margin_w", type=float, default=None, help="계산 상자 옆 여백(실제 m). 기본 감자 0.09(쌓을 자리·넘어지는 채), 돼지 0.035")
    ap.add_argument("--top_margin_w", type=float, default=None, help="계산 상자 위 여백(실제 m). 기본 0.06, 감자 + 접착이면 0.10(붙어 올라가는 편, reports/61 은 0.11)")
    ap.add_argument("--wet", type=float, default=None,
                    help="칼 접착(물막) 세기 배율. 기본 감자 1.256·돼지 0.5(reports/61 과 같음, 12-10 13:45 사용자 '지금 바로 켜'), 0 = 끔")
    ap.add_argument("--hold_gap", type=float, default=0.006, help="손 상자 앞 끝 = 마지막 칼질 + 이 값(실제 m)")
    ap.add_argument("--stack_gap", type=float, default=0.008, help="쌓을 더미의 +x 끝과 처음 재료 −x 끝 사이(실제 m)")
    # [12-10 08:55] 두 값 0.001 → 0.0005(FK m, 실제 0.37 mm). 두부 꼴 0.001(실제 0.74 mm)은 돼지 격자(입자 간격 0.83 mm)에서 바닥 입자 층까지
    # 여유가 거의 없어, 흔들림으로 칼날 한쪽이 하한에 걸려 들리면 재료 안 칼날이 1.2 mm 넘게 떠 마지막 층이 안 잘렸다(돼지 ep0014·0028, reports/92 5절).
    ap.add_argument("--z_bot", type=float, default=0.0005, help="칼 바닥(도마 위, FK m)")
    ap.add_argument("--board_clear", type=float, default=0.0005, help="칼날 전체가 도마 위 이만큼(FK m) 아래로 못 감(keep_above_board, 두부 0.001)")
    ap.add_argument("--dart_p", type=float, default=0.5)
    ap.add_argument("--dart_air_deg", type=float, default=0.7)
    ap.add_argument("--dart_cut_deg", type=float, default=0.2)
    ap.add_argument("--dart_smooth_s", type=float, default=0.2)
    ap.add_argument("--same_plane", type=float, default=0.0015, help="새 칼질이 기존 칼질 면에서 이 거리(실제 m) 안이면 같은 면으로 봄(두부 0.003)")
    ap.add_argument("--cut_any_phase", action="store_true", help="(비교용) 칼질 시작을 모든 단계에서 받음(두부 꼴). 기본: 기울이기·밀기만")
    ap.add_argument("--dart_lead_s", type=float, default=0.3, help="칼질 단계(기울이기) 시작 이만큼 전부터 흔들림을 칼질 수준으로(초)")
    ap.add_argument("--sag", type=float, default=9.0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--settle_w", type=float, default=0.4)
    ap.add_argument("--settle_stack", type=float, default=0.3, help="쌓은 뒤 내려앉히기(초)")
    ap.add_argument("--ik_jump_w", type=float, default=2.0)
    ap.add_argument("--ap_v_dn", type=float, default=0.08)
    ap.add_argument("--ap_w_dn", type=float, default=25.0)
    ap.add_argument("--ap_v_move", type=float, default=0.12)
    ap.add_argument("--ap_w_move", type=float, default=30.0)
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--plan_only", action="store_true")
    ap.add_argument("--no_render", action="store_true", help="물리만(속도 재기)")
    ap.add_argument("--device", default="cuda:0", help="물리 장치. cpu 는 --no_render 와 함께(코드 흐름 시험용, 느림)")
    ap.add_argument("--scene_only", action="store_true", help="물리·그림 없이 장면 값(meta)과 편썰기 계획 관절(states)만 — 닫힌 고리 시험 장면용(CPU, 몇 초)")
    ap.add_argument("--scene", default="sim", choices=("sim", "kitchen"),
                    help="화면: sim = 시뮬 장면(흰 탁자 + 나무 도마, 앞·손목 카메라 모두 시뮬, 12-10 10:10 사용자 결정) · kitchen = 팀원 주방 사진 배경 + 실제 손목 프레임")
    ap.add_argument("--save_wh", type=int, nargs=2, default=(640, 360), help="저장 그림 크기(줄여 저장 — LeRobot 변환이 어차피 640×360). 0 0 = 원본 1280×720")
    a = ap.parse_args()
    if a.save_wh and a.save_wh[0] <= 0:
        a.save_wh = None
    T_START = time.time()
    rng = np.random.default_rng(a.seed + (0 if a.food == "potato" else 7_000_000))
    torch.manual_seed(a.seed)
    dev = "cpu" if (a.plan_only or a.device == "cpu" or a.scene_only) else "cuda"
    if a.device == "cpu" or a.scene_only:
        a.no_render = True
    food = a.food
    aug = bool(a.aug)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dx = a.dx if a.dx is not None else (2.0e-3 if food == "potato" else 1.67e-3)
    # 12-10 07:00: 감자 채썰기에서 4 mm 폭·높이 18~23 mm 채 더미가 바깥(−x)으로 넘어져 계산 상자 벽 띠(6.5 cm 여백)에 닿음 → 9 cm
    side_m = a.side_margin_w if a.side_margin_w is not None else (0.09 if food == "potato" else 0.035)
    wet = float(a.wet) if a.wet is not None else WET_DEFAULT[food]
    a.top_margin_w = a.top_margin_w if a.top_margin_w is not None else (0.10 if (food == "potato" and wet > 0) else 0.06)
    adh_kw = adhesion_kwargs(wet)
    shift_u = a.shift_u_fk
    s = a.fk_per_real

    # ---- 재료 자리·방향(두부 생성기의 두부 자리 가운데 + 흔들기)
    tc = json.load(open(ROOT / "reports/89_tofu_gs/calib_top2/top_cam_refined.json"))
    T_top = np.array(tc["T_base_cam"])
    x0, y0, x1, y1 = a.tofu_px
    P = backproject([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], tc["K"], tc["dist"], T_top, a.board_z + a.tofu_h)
    c0 = P.mean(0)[:2]
    yaw_c = a.yaw_c if a.yaw_c is not None else (-8.0 if food == "potato" else 0.0)
    yaw_j = a.yaw_jit if a.yaw_jit is not None else (6.0 if food == "potato" else 10.0)
    yaw = float(yaw_c + rng.uniform(-yaw_j, yaw_j)) if aug else yaw_c
    psi = math.radians(yaw)
    u2 = np.array([math.cos(psi), math.sin(psi)])
    w2 = np.array([-u2[1], u2[0]])
    jit = rng.uniform(-a.jitter_xy, a.jitter_xy, 2) if aug else np.zeros(2)
    centre = c0 + u2 * shift_u + jit
    sim = WarpFood(food, (float(centre[0]), float(centre[1])), yaw, a.board_z, s=s, e_scale=a.e_scale, dx=dx, seed=a.seed, same_plane=a.same_plane,
                   device=("cpu" if dev == "cpu" else a.device), side_margin=side_m, top_margin=a.top_margin_w, verbose=True, **adh_kw)
    blk = sim.block                                  # 실제 m (u, w, 높이)
    dims_fk = blk * s
    sp = sim.spacing_fk()

    # ---- 칼질 두께·선
    def thick_list(mean_mm, sd_mm, n):
        return [float(np.clip(rng.normal(mean_mm, sd_mm), mean_mm - 2 * sd_mm, mean_mm + 2 * sd_mm)) if sd_mm > 0 else mean_mm for _ in range(n)]
    n_sl = int(rng.choice(a.n_slices))
    th_mm = thick_list(a.slice_mm, a.slice_sd, n_sl)
    dist_real = np.cumsum(th_mm) / 1000.0
    lines_t = [(-blk[0] / 2 + d_, 0.0) for d_ in dist_real]                 # 두부 좌표(실제 m)
    hold_body = (-blk[0] / 2 + dist_real[-1] + a.hold_gap, blk[0] / 2 + 0.005, -blk[1] / 2 - 0.005, blk[1] / 2 + 0.005)
    two_stage = food == "potato" and a.stage == "all"
    n_jl = int(rng.choice(a.n_jul)) if two_stage else 0
    jth_mm = thick_list(a.jul_mm, a.jul_sd, n_jl) if two_stage else []
    # 쌓을 자리: 처음 재료 −x 끝에서 stack_gap 더 −x 로, 눕힌 편의 x 길이 = 재료 높이
    stack_len = float(blk[2])
    stack_c = (-blk[0] / 2 - a.stack_gap - stack_len / 2, 0.0)
    yaw_knife = 90.0 + yaw + (rng.uniform(-2.0, 2.0) if aug else 0.0)
    assert knife_R(yaw_knife, 0.0)[:, 0] @ np.r_[u2, 0.0] > 0.9
    print(f"[f1/{food}] 크기(실제) {np.round(blk * 1000, 1)} mm, 방향 {yaw:.1f}°, 가운데 {np.round(centre, 3)}, 편 {n_sl}장 {np.round(th_mm, 2)} mm, "
          f"채 {n_jl}번 {np.round(jth_mm, 2)} mm, 입자 {sim.n:,}, dt {sim.sim.dt * 1e6:.1f} µs, E {sim.sim.material.youngs_modulus / 1e6:.3f} MPa, "
          f"손 상자 x {hold_body[0] * 1000:.1f}~{hold_body[1] * 1000:.1f} mm", flush=True)

    # ---- IK 도구(두부 생성기와 같음)
    L = KNIFE["blade"]["len"]
    sag = float(rng.uniform(6.0, 12.0)) if aug else a.sag
    roll = float(rng.uniform(-4.0, 4.0)) if aug else 0.0
    speed = a.speed * (rng.uniform(0.9, 1.15) if aug else 1.0)
    kin = Kin()
    t_st, q_st, _ = load_states("tofu9_real_20261208_part2")
    q_seed = q_st[np.argmin(np.abs(t_st - (t_st[0] + 5.38 * 60)))][:7]
    lim = np.radians(JOINT_LIM_DEG)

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

    def ik_poses(poses, phase, q0):
        q_nom, ik_err = [], []
        q = np.asarray(q0, float).copy()
        for (R, p), ph_ in zip(poses, phase):
            air = ph_.rstrip("0123456789") in ("lift", "move", "rest", "start")
            q, ep, er = solve_seq(R, p, q, air) if a.ik_jump_w > 0 else solve(R, p, q)
            q_nom.append(np.asarray(q).copy())
            ik_err.append((ep, er))
        return q_nom, ik_err

    def dart_noise(phase):
        on = bool(aug and rng.random() < a.dart_p)
        amp = float(rng.uniform(0.5, 1.0)) if on else 0.0
        n = len(phase)
        if not on:
            return np.zeros((n, 7)), on, amp
        incut = np.array([any(phase[i].startswith(c) for c in CONTACT) for i in range(n)], float)
        # [12-10 07:50] 칼질 단계 시작 dart_lead_s 전부터 칼질 수준으로 줄인다. 두부 꼴(앞당김 없음)은 기울이기 시작 때 관절 흔들림이
        # 공중 수준(RMS 0.5°)이라 처음 닿는 순간 칼이 계획 면에서 2~4 mm 어긋났다 — 4 mm 편에서는 칼질이 빠지거나 면 이탈.
        lead = int(round(a.dart_lead_s / FRAME_S))
        if lead > 0:
            for i0 in np.flatnonzero(np.diff(np.r_[0.0, incut]) > 0):
                incut[max(0, i0 - lead):i0] = 1.0
        gk = np.exp(-0.5 * (np.arange(-24, 25) / 6.0) ** 2)
        incut = np.convolve(np.pad(incut, 24, mode="edge"), gk / gk.sum(), mode="valid")
        sd = np.radians(amp * (a.dart_air_deg * (1 - incut) + a.dart_cut_deg * incut))
        ramp = np.clip(np.arange(n) / 30.0, 0.0, 1.0)
        sd = sd * (0.5 - 0.5 * np.cos(np.pi * ramp))
        return smooth_ou_noise(rng, n, 7, 0.6, FRAME_S, a.dart_smooth_s) * sd[:, None], on, amp

    def to_fk_xy(pt):
        return sim.t_to_fk(np.array([pt[0], pt[1], 0.0]))[:2]

    # ---- ① 편썰기 계획 → IK → 다가가기
    def passes_for(lines, yaw_k_base, jit_deg):
        out_ = []
        for ln in lines:
            out_.append(dict(line=to_fk_xy(ln), yaw=yaw_k_base + (rng.uniform(-jit_deg, jit_deg) if aug else 0.0), z_bot=a.board_z + a.z_bot))
        return out_
    task1 = f"{food}_slice"
    tm1 = TIMING[task1]
    top_fk = a.board_z + dims_fk[2]
    yaw_tries = []
    for _try in range(4):
        passes1 = passes_for(lines_t, yaw_knife, 0.3)
        poses1, phase1, info1 = stroke_plan_food(rng, passes1, (dims_fk[0], dims_fk[1]), centre, yaw, top_fk, L, speed, feas, tm1)
        yaw_tries.append([round(yaw, 2), info1["yaw_shift_deg"]])
        if abs(info1["yaw_shift_deg"]) < 1e-6 or _try == 3:
            break
        # 칼을 비틀면 처음 끝면과 첫 칼질이 비스듬해 첫 편이 쐐기꼴이 된다 → 칼 대신 재료를 그만큼 돌려 다시 놓고 다시 계획
        yaw += info1["yaw_shift_deg"]
        psi = math.radians(yaw)
        u2 = np.array([math.cos(psi), math.sin(psi)])
        w2 = np.array([-u2[1], u2[0]])
        centre = c0 + u2 * shift_u + jit
        sim = WarpFood(food, (float(centre[0]), float(centre[1])), yaw, a.board_z, s=s, e_scale=a.e_scale, dx=dx, seed=a.seed, same_plane=a.same_plane,
                       device=("cpu" if dev == "cpu" else a.device), side_margin=side_m, top_margin=a.top_margin_w, verbose=False, **adh_kw)
        yaw_knife = 90.0 + yaw + (rng.uniform(-2.0, 2.0) if aug else 0.0)
    info1["yaw_tries"] = yaw_tries
    if abs(info1["yaw_shift_deg"]) > 1e-6:
        print(f"[f1] !! 칼 방향을 {info1['yaw_shift_deg']}° 비틂(재료 다시 놓기 4번 실패) — 첫 편이 쐐기꼴일 수 있음", flush=True)
    q_nom1, ik1 = ik_poses(poses1, phase1, q_seed)
    # 다가가기(두부 v3 와 같은 규칙: 도달 가능한 경유점 + 칼·관절 속도 상한)
    approach = {}
    if aug:
        t1_, q1_, _ = load_states("tofu9_real_20261208")
        R0, p0 = poses1[0]
        d0 = R0[:, 1]
        best_wp = None
        for dz_t, back_t in ((0.05, 0.0), (0.05, 0.02), (0.05, 0.04), (0.04, 0.02), (0.04, 0.04), (0.035, 0.03), (0.03, 0.04)):
            qt = np.asarray(q_nom1[0])
            for frac in (0.25, 0.5, 0.75, 1.0):
                pt = p0 - d0 * (back_t * frac) + np.array([0.0, 0.0, dz_t * frac])
                qt, ep_, _ = ik_link(kin, link_from_knife2(R0, pt, sag, roll), qt, iters=60, restarts=0)
                qt = np.asarray(qt)
            swing = float(np.degrees(np.abs(qt - np.asarray(q_nom1[0]))).max())
            _, pwp = knife_from_link2(kin.fk(qt), sag, roll)
            if float(pwp[2] - p0[2]) >= 0.020:
                score = ep_ * 1000.0 + 0.5 * swing
                if best_wp is None or score < best_wp[0]:
                    best_wp = (score, qt)
        q_wp = best_wp[1] if best_wp is not None else np.asarray(q_nom1[0])
        _, p_wp = knife_from_link2(kin.fk(q_wp), sag, roll)
        dist_dn = float(np.linalg.norm(p_wp - p0))
        swing_dn = float(np.degrees(np.abs(q_wp - np.asarray(q_nom1[0]))).max())
        t_dn = max(0.8 / speed, (math.pi / 2) * dist_dn / a.ap_v_dn, (math.pi / 2) * swing_dn / a.ap_w_dn)
        n_dn = int(round(t_dn / FRAME_S))
        qh = q1_[0][:7] + rng.uniform(0, 1) * (q_st[0][:7] - q1_[0][:7])
        q_start = np.clip(qh + np.radians(rng.normal(0, 3.0, 7)), lim[:, 0] + 0.01, lim[:, 1] - 0.01)
        _, p_st = knife_from_link2(kin.fk(q_start), sag, roll)
        dist_ap = float(np.linalg.norm(p_wp - p_st))
        swing_ap = float(np.degrees(np.abs(q_wp - q_start)).max())
        t_ap = max(rng.uniform(1.6, 2.4) / speed, (math.pi / 2) * dist_ap / a.ap_v_move, (math.pi / 2) * swing_ap / a.ap_w_move)
        n_ap = int(round(t_ap / FRAME_S))
        cosr = lambda i, n_: 0.5 - 0.5 * math.cos(math.pi * i / n_)
        q_ap = [q_start + (q_wp - q_start) * cosr(i, n_ap) for i in range(n_ap)] + \
               [q_wp + (q_nom1[0] - q_wp) * cosr(i, n_dn) for i in range(n_dn)]
        approach = {"descend_s": round(t_dn, 2), "move_s": round(t_ap, 2)}
        q_nom1 = q_ap + list(q_nom1)
        phase1 = ["approach"] * len(q_ap) + list(phase1)
        ik1 = [(0.0, 0.0)] * len(q_ap) + ik1
    nq1, dart1, damp1 = dart_noise(phase1)
    q_exe1 = [np.clip(q_nom1[i] + nq1[i], lim[:, 0], lim[:, 1]) for i in range(len(q_nom1))]
    ik1 = np.array(ik1)
    print(f"① 편썰기 계획: 칼질 {len(passes1)}번 {info1}, 프레임 {len(phase1)}(60 Hz) = {len(phase1) * FRAME_S:.1f} 초, "
          f"IK 오차 최대 {ik1[:, 0].max() * 1000:.2f} mm, DART {dart1}", flush=True)

    # ---- ② 채썰기 계획(쌓은 자리 어림으로 미리 IK 확인 — 실제 쌓은 높이로 다시 계획)
    def plan_julienne(stack_lo, stack_hi, stack_top_t, q_from, cur_pose):
        dist_j = np.cumsum(jth_mm) / 1000.0
        lines_j = [(stack_lo[0] + d_, 0.5 * (stack_lo[1] + stack_hi[1])) for d_ in dist_j]
        passes_ = passes_for(lines_j, yaw_knife, 0.3)
        fp_fk = ((stack_hi[0] - stack_lo[0]) * s, (stack_hi[1] - stack_lo[1]) * s)
        ctr = to_fk_xy((0.5 * (stack_lo[0] + stack_hi[0]), 0.5 * (stack_lo[1] + stack_hi[1])))
        top_j = a.board_z + stack_top_t * s
        poses_, phase_, info_ = stroke_plan_food(rng, passes_, fp_fk, ctr, yaw, top_j, L, speed, feas, TIMING["potato_julienne"], cur=cur_pose)
        qn_, ik_ = ik_poses(poses_, phase_, q_from)
        return lines_j, passes_, poses_, phase_, info_, qn_, np.array(ik_)

    if a.plan_only:
        est_top = sum(th_mm) / 1000.0 + n_sl * sim.spacing
        lo_ = (stack_c[0] - stack_len / 2, stack_c[1] - blk[1] / 2)
        hi_ = (stack_c[0] + stack_len / 2, stack_c[1] + blk[1] / 2)
        rep = {"food": food, "n_slices": n_sl, "slice_mm": np.round(th_mm, 2).tolist(), "frames1_60hz": len(phase1),
               "sec1": round(len(phase1) * FRAME_S, 1), "ik1_max_mm": round(float(ik1[:, 0].max()) * 1000, 2),
               "ik1_by_phase": {}, "approach": approach, "particles": sim.n, "dt_us": round(sim.sim.dt * 1e6, 2)}
        for i, ph in enumerate(phase1):
            key = ''.join(c for c in ph if not c.isdigit())
            rep["ik1_by_phase"][key] = round(max(rep["ik1_by_phase"].get(key, 0.0), float(ik1[i, 0]) * 1000), 2)
        if two_stage:
            Rk_, pk_ = knife_from_link2(kin.fk(q_nom1[-1]), sag, roll)
            lj, pj, po2, ph2, inf2, qn2, ik2 = plan_julienne(lo_, hi_, est_top, q_nom1[-1], (Rk_, pk_))
            rep.update(n_jul=n_jl, jul_mm=np.round(jth_mm, 2).tolist(), frames2_60hz=len(ph2), sec2=round(len(ph2) * FRAME_S, 1),
                       ik2_max_mm=round(float(ik2[:, 0].max()) * 1000, 2), stack_est_top_mm=round(est_top * 1000, 1))
        # 칼질 시작 판정 점검(물리 없이): 흔들린 실행 궤적으로 want_cut 규칙만 돌려 계획한 칼질이 모두 시작되는지 본다(12-10 07:50)
        starts, saw_z = [], {}
        for si, q in enumerate(q_exe1):
            Rk_, pk_ = knife_from_link2(kin.fk(q), sag, roll)
            Rk_, pk_, _ = keep_above_board(Rk_, pk_, a.board_z, L, clear=a.board_clear)
            _, info_k = sim.knife_pose(Rk_, pk_)
            ph = phase1[si].rstrip("0123456789")
            if ph == "saw":
                pin_ = sim.edge_inside(info_k)
                if len(pin_):
                    k_ = int(phase1[si][3:])
                    saw_z[k_] = min(saw_z.get(k_, 9.9), float(pin_[:, 2].min()) * 1000)
            if (a.cut_any_phase or ph in ("tilt", "push")) and sim.want_cut(info_k, True):
                near = [abs(float((info_k["mid"] - pt) @ nv)) for pt, nv in sim.cut_planes]
                sim.cut_planes.append((info_k["mid"].copy(), info_k["v"].copy()))
                starts.append([si, phase1[si], round(min(near) * 1000, 2) if near else None])
            sim._note_zin(info_k)
        rep.update(dart=dart1, dart_amp=round(damp1, 3), cut_starts=starts, cut_starts_ok=len(starts) == len(passes1),
                   saw_zmin_mm=[round(saw_z.get(k_, 9.9), 2) for k_ in range(len(passes1))], spacing_mm=round(sim.spacing * 1000, 3))
        print(json.dumps(rep, ensure_ascii=False), flush=True)
        return

    # ---- 화면 준비
    from render_w import Renderer, piece_normals_lattice
    if aug:
        lum = float(rng.uniform(0.95, 1.05))
        warm = float(np.clip(rng.normal(0.0, 0.012), -0.025, 0.025))
        food_col = [round(lum * (1.0 + warm), 4), round(lum, 4), round(lum * (1.0 - warm), 4)]
        chan = [float(np.clip(v, 0.965, 1.035)) for v in rng.normal(1.0, 0.015, 3)]
        vis = dict(gain=float(rng.uniform(0.88, 1.12)), contrast=float(rng.uniform(0.9, 1.1)), chan=chan, noise=float(rng.uniform(0.0, 0.01)),
                   shadow=float(rng.uniform(0.45, 0.75)), tofu_col=[1.0, 1.0, 1.0], food_col=food_col,
                   top_jit=[float(rng.uniform(-12, 12)), float(rng.uniform(-12, 12)), float(rng.uniform(-1, 1)), float(rng.uniform(0.985, 1.015))],
                   wr_jit=[float(rng.uniform(-6, 6)), float(rng.uniform(-6, 6)), float(rng.uniform(-0.8, 0.8)), 1.0])
    else:
        vis = dict(gain=1.0, contrast=1.0, chan=[1.0, 1.0, 1.0], noise=0.0, shadow=0.6, tofu_col=[1.0, 1.0, 1.0], food_col=[1.0, 1.0, 1.0],
                   top_jit=[0, 0, 0, 1.0], wr_jit=[0, 0, 0, 1.0])
    vis["scene"] = a.scene
    if a.scene == "sim":
        from render_sim import SimRenderer, sim_scene_params
        vis["sim"] = sim_scene_params(c0, a.board_z, a.seed, aug)
        vis["top_jit"], vis["wr_jit"] = [0, 0, 0, 1.0], [0, 0, 0, 1.0]     # 시뮬 카메라는 고정(그림 흔들기 없음)
    rend = None
    lat_lo_t = lat_sp_t = Rz_t = None
    if not a.no_render:
        rend = (SimRenderer if a.scene == "sim" else Renderer)(kin, a.board_z, vis, aug, sim.n, sp, a.seed, dev="cuda")
        base = torch.tensor(np.clip(sim.colors() * np.array(vis["food_col"]), 0, 1), device="cuda", dtype=torch.float32)
        rend.tofu_rgb = base                      # (N,3) 입자별 재료 색(두부 한 색 자리에)
        lat_lo, lat_sp = sim.lattice()
        lat_lo_t = torch.tensor(lat_lo, device="cuda", dtype=torch.float32)
        lat_sp_t = torch.tensor(lat_sp, device="cuda", dtype=torch.float32)
        Rz_t = torch.tensor(sim.Rz, device="cuda", dtype=torch.float32)

    if not a.scene_only:
        sim.settle(a.settle_w)
    n_held = sim.hold_boxes([hold_body])
    print(f"[f1] 손 상자 입자 {n_held:,}", flush=True)
    every = int(round(1 / (a.fps * FRAME_S)))
    grip8 = float(np.median(q_st[:, 7]))
    tm = {"sim": 0.0, "render": 0.0}

    def run_stage(name, q_nom, q_exe, phase, ik_err):
        """한 단계를 물리로 풀고 10 fps 로 그림·관절을 남긴다. 돌려주는 것: 프레임 수, 칼 자세 목록(마지막 포함)."""
        d = out / name
        for sub in ("top", "wrist"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        log = open(d / "states.jsonl", "w")
        prev = cv2.VideoWriter(str(d / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (1280, 360)) if rend else None
        knife_real = []
        for q in q_exe:
            Rk, pk = knife_from_link2(kin.fk(q), sag, roll)
            Rk, pk, rot = keep_above_board(Rk, pk, a.board_z, L, clear=a.board_clear)
            knife_real.append((Rk, pk, rot))
        fi = 0
        t_mark = time.time()
        for si, (R, p, rot) in enumerate(knife_real):
            ph = phase[si].rstrip("0123456789")
            # [12-10 07:50] 칼질 시작은 기울이기·밀기에서만 받는다. 감자 ep0002: 옮기기 중 공중 흔들림으로 칼끝이 처져
            # '발자국 상자 안 + 가장 높은 곳 − 3 mm' 에 들어와 공중에서 가짜 칼질이 생기고, 뒤의 진짜 칼질이 그 면으로 묻혔다.
            sim.step(R, p, begin_cut=None, auto_cut=(a.cut_any_phase or ph in ("tilt", "push")), phase=("cut" if ph in CONTACT else "move"))
            if si % every:
                continue
            t2 = time.time()
            tm["sim"] += t2 - t_mark
            Tk = np.eye(4)
            Tk[:3, :3], Tk[:3, 3] = R, p
            pcs_np = sim.pieces()
            if rend is not None:
                x = torch.tensor(sim.positions_fk(), device="cuda")
                F = torch.tensor(sim.F_fk(), device="cuda")
                pcs = torch.tensor(pcs_np, device="cuda")
                x_t_ = torch.tensor(sim.positions_t().astype(np.float32), device="cuda")
                nrm = piece_normals_lattice(x_t_, pcs, lat_lo_t, lat_sp_t, Rz_t)
                top_img, wr_img = rend.render(x, F, pcs, R, p, q_exe[si], nrm=nrm)
                if a.save_wh:
                    top_img = cv2.resize(top_img, tuple(a.save_wh), interpolation=cv2.INTER_AREA)
                    wr_img = cv2.resize(wr_img, tuple(a.save_wh), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(d / f"top/{fi:04d}.jpg"), top_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                cv2.imwrite(str(d / f"wrist/{fi:04d}.jpg"), wr_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                prev.write(np.hstack([cv2.resize(top_img, (640, 360)), cv2.resize(wr_img, (640, 360))]))
            log.write(json.dumps({"i": fi, "t": round(si * FRAME_S, 4), "phase": phase[si],
                                  "q_deg": np.round(np.r_[np.degrees(q_exe[si]), np.degrees(grip8)], 3).tolist(),
                                  "q_cmd_deg": np.round(np.r_[np.degrees(q_nom[si]), np.degrees(grip8)], 3).tolist(),
                                  "knife_T_base": np.round(Tk, 5).tolist(), "grip_rot_deg": round(rot, 2),
                                  "ik_err_mm": round(float(ik_err[si, 0]) * 1000, 3), "pieces": int(len(np.unique(pcs_np))),
                                  "knife_force_N": np.round(sim.last_force, 3).tolist()}) + "\n")
            tm["render"] += time.time() - t2
            t_mark = time.time()
            fi += 1
            if fi % 50 == 0:
                print(f"  [{name}] 프레임 {fi} (시뮬 {si}/{len(knife_real)}), 시뮬 {tm['sim']:.0f} 초, 그림 {tm['render']:.0f} 초, "
                      f"건너뜀 {sim.skipped}", flush=True)
            if a.max_frames and fi >= a.max_frames:
                break
        log.close()
        if prev is not None:
            prev.release()
        return fi, knife_real

    def piece_report():
        x = sim.positions_t()
        pc = sim.pieces()
        ids, cnt = np.unique(pc, return_counts=True)
        rows = []
        for j, c in zip(ids.tolist(), cnt.tolist()):
            m = pc == j
            e = np.ptp(x[m], axis=0)
            rows.append(dict(id=int(j), n=int(c), centre_mm=np.round(x[m].mean(0) * 1000, 1).tolist(), extent_mm=np.round(e * 1000, 1).tolist()))
        return rows

    def meta_common(stage, task, frames, info, passes, th, dart_, damp_, ik_err, extra):
        mat = sim.sim.material
        return {"version": "f1", "food": food, "stage": stage, "seed": a.seed, "task": TASKS[task], "task_key": task,
                "frames": frames, "fps": a.fps, "thick_real_mm": [round(v, 3) for v in th], "passes": len(passes),
                "cut_lines_fk": [[round(float(v), 4) for v in ps["line"]] for ps in passes], **info,
                "speed": round(speed, 3), "sag_deg": round(sag, 2), "roll_deg": round(roll, 2), "dart": dart_, "dart_amp": round(damp_, 3),
                "dart_joint_sd_deg": {"air": a.dart_air_deg, "cut": a.dart_cut_deg, "smooth_s": a.dart_smooth_s, "lead_s": a.dart_lead_s},
                "cut_rule": {"same_plane_mm": round(sim.same_plane * 1000, 2), "start_phases": "all" if a.cut_any_phase else ["tilt", "push"]},
                "board_clear_fk_m": a.board_clear,
                "board_z": a.board_z, "fk_per_real": s, "food_centre_fk": [round(float(v), 4) for v in centre], "food_yaw_deg": round(yaw, 2),
                "food_real_mm": np.round(blk * 1000, 2).tolist(), "shape": FOODS[food]["shape"], "particles": sim.n,
                "dx_mm_real": round(dx * 1000, 2), "dt_us": round(sim.sim.dt * 1e6, 2), "e_scale": a.e_scale,
                "side_margin_m": side_m, "top_margin_m": a.top_margin_w, "stack_gap_m": a.stack_gap,
                "material": {"E_Pa": round(mat.youngs_modulus, 1), "nu": mat.poisson_ratio, "rho": round(mat.density, 1),
                             "Gc": round(mat.fracture_energy, 3), "knife_friction": mat.knife_friction},
                "adhesion": adhesion_meta(wet), "hold_boxes_t_m": sim.fixes.hold_box, "hold_n": sim.hold_n,
                "ik_err_max_mm": round(float(ik_err[:, 0].max()) * 1000, 3), "aug": aug, "visual": vis,
                "grip8_deg": round(math.degrees(grip8), 3), "knife": {"blade_len": KNIFE["blade"]["len"], "blade_h": KNIFE["blade"]["h"]},
                "images": (f"시뮬 장면(흰 탁자 + 나무 도마) 앞·손목 카메라 1280×720 을 {a.save_wh or (1280, 720)} 로 줄인 JPEG" if a.scene == "sim"
                           else f"원본 카메라 꼴(왜곡 있음) 1280×720 을 {a.save_wh or (1280, 720)} 로 줄인 JPEG"),
                "scene": a.scene, "food_centre_nominal_fk": [round(float(v), 4) for v in c0],
                "action_note": "행동 = 다음 프레임의 q_cmd_deg(흔들림 없는 계획 관절). DART 가 없으면 q_cmd = q",
                "solver": "우리+팀원 Warp MPM(simfoundry) + warp_fixes, 접착 끔",
                "assumptions": ("손 상자(안 보이는 손)가 재료 뒤쪽을 붙잡음, 감자 편 쌓기는 순간 이동(학습 안 함), FK/실제 1.35배(두부와 같음)"
                                + (f", 칼 접착 film3 × {wet}(칼이 들려 옮길 때 접착 끔 — 붙은 편이 거기서 떨어짐)" if wet > 0 else ", 칼 접착 끔")),
                **extra}

    # ---- 닫힌 고리 시험 장면만(물리·그림 없음)
    if a.scene_only:
        d1 = out / "slice"
        d1.mkdir(parents=True, exist_ok=True)
        with open(d1 / "states.jsonl", "w") as f_:
            for fi_, si_ in enumerate(range(0, len(q_nom1), every)):
                f_.write(json.dumps({"i": fi_, "t": round(si_ * FRAME_S, 4), "phase": phase1[si_],
                                     "q_deg": np.round(np.r_[np.degrees(q_exe1[si_]), np.degrees(grip8)], 3).tolist(),
                                     "q_cmd_deg": np.round(np.r_[np.degrees(q_nom1[si_]), np.degrees(grip8)], 3).tolist()}) + "\n")
        m1_ = meta_common("slice", task1, len(range(0, len(q_nom1), every)), info1, passes1, th_mm, dart1, damp1, ik1,
                          {"approach": approach, "scene_only": True, "warp": None, "pieces_end": None})
        json.dump(m1_, open(d1 / "meta.json", "w"), indent=1, ensure_ascii=False)
        if two_stage:
            d2 = out / "julienne"
            d2.mkdir(parents=True, exist_ok=True)
            m2_ = meta_common("julienne", "potato_julienne", 0, {}, [{"line": (0.0, 0.0)}] * n_jl, jth_mm, False, 0.0, np.zeros((1, 2)),
                              {"scene_only": True, "stack": None, "hold_gap_m": a.hold_gap})
            json.dump(m2_, open(d2 / "meta.json", "w"), indent=1, ensure_ascii=False)
        print(f"[scene_only] {food} 장면: 편 {n_sl}장 {np.round(th_mm, 2).tolist()} mm, 채 {n_jl}번, 편썰기 {m1_['frames']} 프레임", flush=True)
        return

    # ---- ① 편썰기 실행
    fr1, kr1 = run_stage("slice", q_nom1, q_exe1, phase1, ik1)
    s1 = sim.summary()
    pr1 = piece_report()
    meta1 = meta_common("slice", task1, fr1, info1, passes1, th_mm, dart1, damp1, ik1,
                        {"approach": approach, "warp": s1, "pieces_end": pr1, "time_s": {k: round(v, 1) for k, v in tm.items()}})
    json.dump(meta1, open(out / "slice/meta.json", "w"), indent=1, ensure_ascii=False)
    print(f"[f1] ① 끝: 프레임 {fr1}, 조각 {len(pr1)}, 칼질 {s1['cuts']}, 시뮬 {tm['sim']:.0f} 초, 그림 {tm['render']:.0f} 초, "
          f"건너뜀 {sim.skipped}/{sim.frame}", flush=True)
    if not two_stage:
        print(json.dumps({"food": food, "frames": fr1, "cuts": s1["cuts"], "pieces": len(pr1), "wall_s": round(time.time() - T_START, 1),
                          "time_s": meta1["time_s"]}, ensure_ascii=False))
        return

    # ---- 편 쌓기(순간 이동)
    x = sim.positions_t()
    pc = sim.pieces()
    ids, cnt = np.unique(pc, return_counts=True)
    body = int(ids[np.argmax(cnt)])
    sl = [int(j) for j, c in zip(ids, cnt) if j != body and c >= 200]
    if not sl:
        print("[f1] !! 쌓을 편이 없음(편썰기가 안 됨) → 채썰기 건너뜀", flush=True)
        json.dump(dict(meta1, julienne_skipped="no_slices"), open(out / "slice/meta.json", "w"), indent=1, ensure_ascii=False)
        return
    st = sim.stack_pieces(sl, stack_c)
    lo_s, hi_s = st["lo"], st["hi"]
    stack_top = st["top"]
    fp = (lo_s[0] - 0.002, hi_s[0] + 0.002, lo_s[1] - 0.002, hi_s[1] + 0.002)
    sim.set_target(fp, stack_top)
    dist_j = np.cumsum(jth_mm) / 1000.0
    hold_stack = (lo_s[0] + dist_j[-1] + a.hold_gap, hi_s[0] + 0.004, lo_s[1] - 0.004, hi_s[1] + 0.004)
    for _ in range(int(round(a.settle_stack / FRAME_S))):
        R_, p_, _ = kr1[-1]
        sim.step(R_, p_, begin_cut=False, phase="move", allow_skip=False)
    n_held2 = sim.hold_boxes([hold_body, hold_stack])
    print(f"[f1] 쌓기: 편 {st['order']}(입자 {st['n']:,}) → x {lo_s[0] * 1000:.1f}~{hi_s[0] * 1000:.1f}, y {lo_s[1] * 1000:.1f}~{hi_s[1] * 1000:.1f} mm, "
          f"높이 {stack_top * 1000:.1f} mm, 손 상자 입자 {n_held2:,}", flush=True)

    # ---- ② 채썰기 계획·실행
    Rl, pl, _ = kr1[-1]
    lines_j, passes2, poses2, phase2, info2, q_nom2, ik2 = plan_julienne(lo_s, hi_s, stack_top, q_nom1[-1], (Rl, pl))
    nq2, dart2, damp2 = dart_noise(phase2)
    q_exe2 = [np.clip(q_nom2[i] + nq2[i], lim[:, 0], lim[:, 1]) for i in range(len(q_nom2))]
    q_exe2[0] = q_exe1[-1] if not dart2 else q_exe2[0]
    print(f"② 채썰기 계획: 칼질 {len(passes2)}번 {info2}, 프레임 {len(phase2)}(60 Hz), IK 오차 최대 {ik2[:, 0].max() * 1000:.2f} mm, DART {dart2}",
          flush=True)
    tm["sim"], tm["render"] = 0.0, 0.0
    sk0, fr0 = sim.skipped, sim.frame
    fr2, kr2 = run_stage("julienne", q_nom2, q_exe2, phase2, ik2)
    s2 = sim.summary()
    pr2 = piece_report()
    meta2 = meta_common("julienne", "potato_julienne", fr2, info2, passes2, jth_mm, dart2, damp2, ik2,
                        {"stack": dict(st, fp_t_m=list(fp), hold_t_m=list(hold_stack)), "warp": s2, "pieces_end": pr2,
                         "skipped": sim.skipped - sk0, "frames_60hz": sim.frame - fr0, "time_s": {k: round(v, 1) for k, v in tm.items()},
                         "slice_meta": "../slice/meta.json"})
    json.dump(meta2, open(out / "julienne/meta.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({"food": food, "frames": [fr1, fr2], "cuts": s2["cuts"], "pieces": len(pr2), "stack_top_mm": round(stack_top * 1000, 1),
                      "wall_s": round(time.time() - T_START, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
