"""[12-09 밤] 두부 Warp MPM 물리 감싸개 — ElRobot FK 칼 자세(60 Hz)로 우리+팀원 Warp MPM 을 움직인다(reports/90).

무엇을 묶나:
  - 솔버: 팀원 SimFoundry Warp MPM 에 우리 패치를 얹은 복사본 `<simfoundry root>`
    (도마 접촉 board_minz, 칼날 너머 조각 분리 blade_split, 칼 접촉 쪽 knife_side, 조각끼리 틈 접촉 gap_contact, 빠른3 = 결과 같은 가속).
    조각마다 따로 된 격자 장(multi-field)이라 입자를 지우지 않고(입자 손실 0) 잘린 조각끼리 다시 붙지 않는다.
  - 재료: 팀원 FIRM_TOFU(E 26.4 kPa, ν 0.40, ρ 1060, G_c 3 J/m², 이완 E/4·2 s) — food_variation.py 로 판마다 바꾼 값을 넘길 수 있다.
  - 보정: scripts/cutting/food/warp_fixes.py 의 Fixes — 칼 옆 조각 감쇠(sep_damp), film3 물막 접착(× wet, 조각 면 맞춤 anchor),
    도마 튕김 감쇠(bounce_damp), 칼등 위 넘어뜨리기(spine_topple), 도마 닿음 문턱(board_tol).
좌표(축척: FK 단위가 실제보다 1.35 배 크다는 추정, reports/89 README 2-2):
  FK 세계(로봇 밑판, FK 단위 m) → 두부 좌표(실제 m, 두부 가운데·도마 면 원점, x = 두부 u 축): p_t = Rz(-ψ)(p_fk − c) / s
  두부 좌표 → 솔버 좌표: p_s = p_t + off.  그림은 거꾸로 p_fk = Rz(ψ) (p_s − off) s + c  → 물리는 실제 크기, 화면·관절은 FK 그대로.
  두부를 격자 축에 나란히 두고 칼 자세만 반대로 돌리므로 돌린 두부에서도 격자 계단이 생기지 않는다.
칼: FK 칼 좌표 R = [n, b, w](열; 원점 = 뒤꿈치 칼날 끝, b = 칼날 방향(뒤꿈치→칼끝), w = 칼등 쪽, n = b × w)
  → 솔버 KnifePose(원점 = 칼날 가운데, e_u = b, e_w = w, e_v = e_w × e_u = −n), yaw·pitch·roll 로 풀어 넘긴다(되돌림 오차 점검 포함).
칼질 시작(begin_cut): 솔버는 칼질마다 그때의 칼 면으로 조각을 나눈 뒤 칼 아래 균열을 키운다.
  - 계획을 아는 생성기는 begin_cut=True 를 칼질 첫 프레임에 직접 준다.
  - 정책 시험(닫힌 고리)은 auto_cut: 날 끝이 두부 윗면 근처로 내려오고, 지금 칼 면이 앞선 칼질 면과 다를 때(3 mm·5° 넘게) 시작.
"""
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

SOLVER = Path(os.environ.get("SIMFOUNDRY_ROOT", str(Path(__file__).resolve().parents[3])))
ROOT = Path(__file__).resolve().parents[3]
for _p in (str(SOLVER), str(ROOT / "scripts/cutting/food")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import warp as wp  # noqa: E402

wp.config.quiet = True
from simfoundry.cutting.knife import KnifeGeometry, KnifePose, KnifeTrajectory  # noqa: E402
from simfoundry.cutting.materials import PRESETS  # noqa: E402
from simfoundry.cutting.mpm import MPMCuttingSim, SimConfig  # noqa: E402
from warp_fixes import ADHESION_FILM3, Fixes  # noqa: E402

FIRM_TOFU = PRESETS["firm_tofu"]


def rotz(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def axes_to_ypr(e_u, e_v, e_w):
    """솔버 knife._axes(yaw, pitch, roll) 의 역: e_u = Rz(yaw)·Ry 꼴 → (yaw, pitch, roll) [rad]."""
    e_u = e_u / np.linalg.norm(e_u)
    pitch = -math.asin(float(np.clip(e_u[2], -1.0, 1.0)))
    yaw = math.atan2(float(e_u[1]), float(e_u[0]))
    ev0 = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    ew0 = np.array([math.sin(pitch) * math.cos(yaw), math.sin(pitch) * math.sin(yaw), math.cos(pitch)])
    roll = math.atan2(float(e_v @ ew0), float(e_v @ ev0))
    return yaw, pitch, roll


def ypr_axes(yaw, pitch, roll):
    e_u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    e_w = np.array([0.0, 0.0, 1.0])
    e_v = np.cross(e_w, e_u)
    cp, sp = math.cos(pitch), math.sin(pitch)
    e_u, e_w = cp * e_u - sp * e_w, sp * e_u + cp * e_w
    cr, sr = math.cos(roll), math.sin(roll)
    e_v, e_w = cr * e_v + sr * e_w, -sr * e_v + cr * e_w
    return e_u, e_v, e_w


class WarpTofu:
    """두부 한 판의 Warp MPM. step(R, p) 를 1/60 초마다 부른다(R, p = FK 칼 좌표)."""

    def __init__(self, centre, tofu_yaw_deg, tofu_fk, board_z, *, s=1.35, mat=None, dx=2.5e-3, inside=None,
                 blade_len=0.245, blade_h=0.05, blade_t=0.0015, wet=None, adh_release="none", seed=0, device="cuda:0",
                 side_margin=0.03, top_margin=0.07, sep_damp=300.0, bounce_damp=50.0, spine_topple=4.0,
                 spine_below=0.75, spine_near=0.015, spine_adh_off=True, spine_non_active=True, sep_active_only=True,
                 adh_pa_cap=350.0, adh_sigma_base=80.0, adh_tau_scale=2.5, adh_one_side=True,
                 gap_contact=1.0, face_tan=True, reside=False, fast=True, frame_s=1 / 60, verbose=True):
        self.c = np.array([centre[0], centre[1], board_z], float)
        self.yaw_deg = float(tofu_yaw_deg)
        self.Rz = rotz(self.yaw_deg)
        self.s = float(s)
        self.frame_s = float(frame_s)
        self.device = device
        self.block = np.array(tofu_fk, float) / self.s                      # 실제 m
        self.mat = mat if mat is not None else FIRM_TOFU
        cfg = SimConfig(dx=dx, side_margin=side_margin, top_margin=top_margin, seed=int(seed))
        self.knife_geo = KnifeGeometry(half_length=blade_len / 2 / self.s, height=blade_h / self.s, edge_thickness=0.3e-3,
                                       spine_thickness=max(blade_t / self.s, 0.8e-3), bevel_height=min(0.02, 0.6 * blade_h / self.s),
                                       handle_length=0.10 / self.s)
        t0 = time.time()
        sim = MPMCuttingSim(self.mat, tuple(self.block), knife=self.knife_geo, config=cfg, device=device, inside=inside)
        self.sim = sim
        if fast:  # 빠른3(결과 같음, reports/62·63): og_veg_cut.py --fast3 와 같은 켜기
            sim.fast_box, sim.box_margin, sim.fast_diag = 2, 3, 1
            sim.fast_launch = 1
            sim.fast_py = 1
            sim.fast_fuse = 1
            sim.fast_gmask = 1
        sim.blade_split = 1
        sim.knife_side = 1
        if gap_contact > 0:
            sim.enable_gap_contact(gap_contact)
            if face_tan:
                sim.face_tan = 1
        if reside:
            sim.reside = 1
        # 두부 좌표(아래 모서리 = (−bx/2, −by/2, 0)) → 솔버 좌표
        self.off = sim.block_min - np.array([-self.block[0] / 2, -self.block[1] / 2, 0.0])
        self.z_top = float(self.block[2])
        adh = None
        self.wet = wet
        if wet is not None and wet > 0:
            adh = dict(ADHESION_FILM3)
            adh["c_n"] *= float(wet)
            adh["c_t"] *= float(wet) * float(adh_tau_scale)
            adh["tau"] *= float(wet) * float(adh_tau_scale)
            # [12-10] 25 kPa 두부에서 p_a 를 wet 배(≈900 Pa) 하면 두부가 1.1 mm 칼날을 뚫고 반대편(-2.7~-4.8 mm)으로 빨려 감(diag_ep0117).
            # 떨어지지 않게 버티는 힘은 떼기 저항(sigma·c_n, vn > 0 일 때만 작용 → 칼 안으로 안 밀어 넣음)과 미끄럼 저항(tau·c_t)으로 맡기고
            # 안쪽 흡인 p_a 는 adh_pa_cap(100 Pa)으로 제한, anchor_lo=0 으로 음수 shift 방지.
            adh["sigma"] = float(adh_sigma_base) * float(wet)
            adh["p_a"] = min(float(adh["p_a"]) * float(wet), float(adh_pa_cap)) if adh_pa_cap is not None else float(adh["p_a"]) * float(wet)
            adh.update(anchor=1, anchor_q=0.1, anchor_lo=0.0, anchor_hi=0.6e-3)
        self.fixes = Fixes(sim, self.off, self.z_top, device=device, hold_box=None, sep_damp=sep_damp, sep_r=0.015, sep_after=0.06,
                           board_tol=0.6, step_dt=self.frame_s, adhesion=adh, adh_release=adh_release, bounce_damp=bounce_damp,
                           spine_topple=spine_topple, spine_below=spine_below, spine_near=spine_near,
                           spine_adh_off=spine_adh_off, spine_non_active=spine_non_active, sep_active_only=sep_active_only,
                           adh_one_side=adh_one_side)
        self.fixes.fast_select = 2
        self.max_straddle_n = 0
        self.max_straddle_frac = 0.0
        self.max_straddle_frame = -1
        self.n = int(sim.n_particles)
        self.spacing = sim.dx / sim.config.particles_per_axis
        self.x_rest_t = (np.asarray(sim.x0, float) - self.off)              # 처음 자리(두부 좌표, 실제 m)
        self.t = 0.0
        self.prev_pose = None
        self.cut_planes = []          # (점, 법선) 두부 좌표
        self.cut_frames = []          # begin_cut 한 프레임 번호
        self.plane_dev = []           # 칼질 면마다 칼날이 벗어난 최대 거리(실제 m)
        self.cut_only_log = []        # 칼질마다 가를 수 있다고 넘긴 조각 번호
        self._armed = True            # [12-10 02:11] 칼질 한 번(내려가기)에 시작은 한 번: 시작하면 잠그고, 칼이 빠지면(발자국 안 날 끝이 윗면 + rearm 위) 다시 엶
        self.rearm = 0.005
        self.cut_trigger = 0.0015     # 칼질 시작: 발자국 안 칼날이 윗면 + 이만큼 아래로 내려올 때
        self._prev_zin = float('inf')  # 지난 프레임 발자국 안 칼날 가장 낮은 높이
        self.frame = 0
        self.skipped = 0
        self.wall = {"phys": 0.0}
        self.force_log = []
        self.last_force = np.zeros(3)
        if verbose:
            print(f"[warp] 두부 {np.round(self.block * 100, 2)} cm(실제), 입자 {self.n:,}, 격자 {sim.grid_shape} (dx {dx * 1e3:.2f} mm), "
                  f"dt {sim.dt * 1e6:.1f} µs, 접착 {'film3 × %.2f' % wet if adh else '없음'}, 준비 {time.time() - t0:.1f} s", flush=True)

    # ------------------------------------------------------------------ 좌표
    def fk_to_t(self, p):
        return (np.asarray(p, float) - self.c) @ self.Rz / self.s       # = Rz^T (p − c) / s (행 벡터)

    def t_to_fk(self, q):
        return np.asarray(q, float) * self.s @ self.Rz.T + self.c

    def knife_pose(self, R, p):
        """FK 칼 좌표 → 솔버 KnifePose(솔버 좌표)와 두부 좌표의 칼날 가운데·법선·날 끝 가장 낮은 점."""
        R = np.asarray(R, float)
        b, w = R[:, 1], R[:, 2]
        bt, wt = self.Rz.T @ b, self.Rz.T @ w
        ut = bt / np.linalg.norm(bt)
        wt = wt - (wt @ ut) * ut
        wt /= np.linalg.norm(wt)
        vt = np.cross(wt, ut)
        yaw, pitch, roll = axes_to_ypr(ut, vt, wt)
        mid_t = self.fk_to_t(np.asarray(p, float) + 0.5 * self.s * 2 * self.knife_geo.half_length * b)
        pose = KnifePose(origin=mid_t + self.off, yaw=yaw, pitch=pitch, roll=roll)
        hl = self.knife_geo.half_length
        ends = [mid_t + ut * hl, mid_t - ut * hl]
        low = min(ends, key=lambda e: e[2])
        return pose, dict(mid=mid_t, u=ut, v=vt, w=wt, low=low, ends=ends)

    def check_pose(self, R, p):
        """되돌림 오차(솔버 축과 FK 칼 축 차이, 길이 1 벡터의 최대 차)."""
        pose, info = self.knife_pose(R, p)
        e_u, e_v, e_w = ypr_axes(pose.yaw, pose.pitch, pose.roll)
        return float(max(np.abs(e_u - info["u"]).max(), np.abs(e_v - info["v"]).max(), np.abs(e_w - info["w"]).max()))

    # ------------------------------------------------------------------ 칼질 시작 판정(닫힌 고리)
    def edge_inside(self, info, n=41):
        """칼날 선(날 가운데 ± 반 길이) 위 n 점(두부 좌표) 중 두부 발자국(처음 자리) 안에 든 점들."""
        hl = self.knife_geo.half_length
        pts = info["mid"][None] + np.linspace(-hl, hl, n)[:, None] * info["u"][None]
        b = self.block
        ins = (np.abs(pts[:, 0]) <= b[0] / 2) & (np.abs(pts[:, 1]) <= b[1] / 2)
        return pts[ins]

    def want_cut(self, info, descending):
        """[12-09 23:05 고침] 칼날 중 두부 발자국 안에 든 부분의 가장 낮은 점이 윗면 + cut_trigger(1.5 mm) 아래로 처음 내려올 때(닿기 직전)
        그 프레임 칼 면으로 칼질을 시작한다. 이전에는 계획의 tilt 첫 프레임(아직 공중, DART 흔들림이 0.7° → 0.2° 로 바뀌는 중)에 시작해
        칼질 면과 실제 칼 자리가 2 mm 까지 어긋났다(ep0103). 생성기·닫힌 고리 모두 이 규칙."""
        if not self._armed:                  # [12-10 02:11] 이번 칼질에 이미 판정함(seed 116: 칼끝 숙임 → 밀기에서 IK 가 칼 면을 3 mm 넘게 비틀어 같은 칼질 안에서 둘째 면이 생김)
            return False
        pin = self.edge_inside(info)
        if len(pin) == 0:
            return False
        zmin = float(pin[:, 2].min())
        if not zmin < self._prev_zin - 1e-6:   # 발자국 안 칼날이 내려가는 중일 때만(칼 끝 쪽 높이가 아니라)
            return False
        if zmin > self.z_top + self.cut_trigger or zmin < self.z_top - 0.004:
            return False
        if abs(info["v"][2]) > 0.7:          # 칼이 거의 눕혀짐(솔버가 거부)
            return False
        self._armed = False                  # [12-10 02:11] 처음 닿는 순간 한 번만 판정: 기존 면 가까이면 그 면을 다시 써는 것으로 보고, 뒤에 IK 비틀림으로 3 mm 넘게 벗어나도 새 면 안 만듦
        for (pt, nv) in self.cut_planes:
            if abs((info["mid"] - pt) @ nv) < 0.003 and abs(float(nv @ info["v"])) > math.cos(math.radians(5)):
                return False
        return True

    def cut_eligible(self, info, frac=0.5):
        """[12-09 23:45] 이번 칼질이 가를 수 있는 조각 = 입자의 frac(절반) 이상이 칼날 선 아래(칼 면 안 '위' 방향 w 로 날 끝보다 낮음)인 조각.
        두부 본체·도마 위 조각은 들고, 칼 면에 붙어 들려 온 편(입자 대부분이 날 끝 위 칼 옆)은 뺀다.
        빼지 않으면 붙은 편 밑동이 날 끝 아래로 칼 너머까지 번진 부분이 새 조각이 되어 칼 반대편으로 넘어간다(seed 105 삼각형 날개)."""
        x = self.positions_t()
        pc = np.asarray(self.sim.pieces())
        kw = (x - info["mid"][None]) @ info["w"]      # 날 끝 선 위 높이(칼 면 안 위 방향), 음수 = 날 끝 아래
        out = set()
        for j in np.unique(pc).tolist():
            m = pc == j
            if m.sum() and float((kw[m] < 0).mean()) >= frac:
                out.add(int(j))
        return out

    def _note_zin(self, info):
        pin = self.edge_inside(info)
        self._prev_zin = float(pin[:, 2].min()) if len(pin) else float("inf")
        if self._prev_zin > self.z_top + self.rearm:   # 칼이 두부에서 빠짐 → 다음 칼질 시작을 받음
            self._armed = True

    def _track_straddle(self, info, v_tol=0.0015):
        """[12-10] 현재 칼질 대상이 아닌 조각이 칼날 사각형(0 ≤ kw ≤ H, |ku| ≤ hl) 안에서 칼 양쪽(±v_tol 밖)에 동시에 걸쳐 관통했는지 기록."""
        sim = self.sim
        if sim.active_cut < 0 or not hasattr(sim, "field_member"):
            return
        fm = sim.field_member.numpy()
        pc = sim.pieces()
        x = self.positions_t()
        r = x - info["mid"][None]
        ku = r @ info["u"]
        kv = r @ info["v"]
        kw = r @ info["w"]
        hl = self.knife_geo.half_length
        H = self.knife_geo.height
        in_blade = (np.abs(ku) <= hl) & (kw >= 0.0) & (kw <= H)
        if not in_blade.any():
            return
        for j in np.unique(pc[in_blade]).tolist():
            if fm[j] != 0:
                continue
            mj = pc == j
            tot = int(mj.sum())
            if tot < 200:
                continue
            mb = mj & in_blade
            npos = int((kv[mb] > v_tol).sum())
            nneg = int((kv[mb] < -v_tol).sum())
            st = min(npos, nneg)
            if st > self.max_straddle_n:
                self.max_straddle_n = st
                self.max_straddle_frac = round(st / tot, 4)
                self.max_straddle_frame = int(self.frame)

    def _track_plane(self, info):
        """칼질 중(발자국 안 칼날이 윗면 2 mm 아래) 칼날이 가장 가까운 칼질 면에서 벗어난 거리(실제 m) 최대값을 면마다 기록."""
        if not self.cut_planes:
            return
        pin = self.edge_inside(info)
        if len(pin) == 0 or float(pin[:, 2].min()) > self.z_top - 0.002:
            return
        c = pin.mean(0)
        ds = [abs(float((c - pt) @ nv)) for (pt, nv) in self.cut_planes]
        k = int(np.argmin(ds))
        self.plane_dev[k] = max(self.plane_dev[k], ds[k])

    # ------------------------------------------------------------------ 한 프레임
    def step(self, R, p, begin_cut=None, phase=None, auto_cut=False, allow_skip=True):
        """칼을 지난 프레임 자세에서 (R, p) 로 1/60 초 동안 옮기며 물리를 푼다.
        begin_cut: True 면 이 프레임 시작에 칼질 시작(계획을 아는 생성기). auto_cut: 높이·면으로 스스로 판정(정책 시험).
        phase: 보정에 넘길 단계 이름(None 이면 칼 높이로 'cut'/'move')."""
        pose, info = self.knife_pose(R, p)
        prev = self.prev_pose if self.prev_pose is not None else (pose, info)
        descending = info["low"][2] < prev[1]["low"][2] - 1e-6
        start = bool(begin_cut) or (auto_cut and self.want_cut(info, descending))
        if begin_cut is False:
            start = False
        if phase is None:
            phase = "cut" if info["low"][2] < self.z_top + 0.003 else "move"
        sim = self.sim
        t0, t1 = self.t, self.t + self.frame_s
        far = info["low"][2] > self.z_top + 0.03 and prev[1]["low"][2] > self.z_top + 0.03
        if allow_skip and far and not start and self.frame > 10 and self._settled():
            self._note_zin(info)
            self.prev_pose = (pose, info)
            self.t = t1
            self.frame += 1
            self.skipped += 1
            self.last_force = np.zeros(3)
            return self.last_force
        pa = prev[0]
        # 각도 감기(±π) 풀기: 끝 자세를 시작 자세 가까이로
        dy = (pose.yaw - pa.yaw + math.pi) % (2 * math.pi) - math.pi
        dr = (pose.roll - pa.roll + math.pi) % (2 * math.pi) - math.pi
        pb = KnifePose(origin=np.asarray(pose.origin, float), yaw=pa.yaw + dy, pitch=pose.pitch, roll=pa.roll + dr)
        if start:   # 칼질 시작: 이 프레임 끝 자세(pb)의 칼 면으로 나눈다(지난 자세는 멀리 있던 칼일 수 있음 — 12-09 첫 측정 버그).
            sim.set_knife(pb)                 # 조각 상자는 바로 뒤 advance 처음에 다시 셈
            sim.cut_only = self.cut_eligible(info)   # [12-09 23:45] 칼 면에 붙어 들려 온 편은 가르지 않음(patches/make_warp_cut_only.py)
            self._armed = False
            self.cut_only_log.append(sorted(sim.cut_only))
            sim.begin_cut()
            self.cut_planes.append((info["mid"].copy(), info["v"].copy()))
            self.cut_frames.append(self.frame)
            self.plane_dev.append(0.0)
        traj = KnifeTrajectory.linear(sim.time, sim.time + self.frame_s, pa, pb)
        tw = time.time()
        f, _ = sim.advance(sim.time + self.frame_s, traj)
        self.fixes.update(self.frame, phase, False, np.r_[info["mid"], math.atan2(info["v"][1], info["v"][0])])
        self.wall["phys"] += time.time() - tw
        self._track_plane(info)
        if self.frame % 6 == 0 and self.sim.n_cuts >= 1:
            self._track_straddle(info)
        self._note_zin(info)
        self.prev_pose = (pose, info)
        self.t = t1
        self.frame += 1
        self.last_force = self.Rz @ np.asarray(f, float)     # 두부 좌표 → FK 방향(크기는 실제 N)
        return self.last_force

    def _settled(self, vmax=2e-3):
        if self.frame % 6:
            return getattr(self, "_settled_last", False)
        v = self.sim.v.numpy()
        self._settled_last = bool(np.abs(v).max() < vmax)
        return self._settled_last

    def settle(self, sec=0.5, R=None, p=None):
        """칼을 멀리 둔 채 내려앉히기."""
        if R is None:
            R = np.c_[[1, 0, 0], [0, 1, 0], [0, 0, 1.0]].astype(float)
            p = self.c + np.array([0.0, 0.0, 0.25])
        for _ in range(int(round(sec / self.frame_s))):
            self.step(R, p, begin_cut=False, phase="move", allow_skip=False)

    # ------------------------------------------------------------------ 읽기
    def positions_t(self):
        return self.sim.positions() - self.off

    def positions_fk(self):
        return self.t_to_fk(self.positions_t()).astype(np.float32)

    def pieces(self):
        return self.sim.pieces()

    def F_fk(self):
        F = self.sim.F.numpy().astype(np.float32)
        Rz = self.Rz.astype(np.float32)
        return Rz[None] @ F @ Rz.T[None]

    def lattice(self):
        """입자 격자(흔들기 전)의 칸 경계 원점·축별 간격(두부 좌표, 실제 m). 처음 입자 = lo + (i + 0.5)·sp (± 흔들기 0.1 sp).
        그림 법선을 이 칸으로 구하면 입자 간격과 법선 격자가 어긋나 생기는 바둑판 무늬(맥놀이)가 없다(12-09 밤 얇게 스모크에서 발견)."""
        h = self.sim.dx / self.sim.config.particles_per_axis
        counts = np.array([max(1, int(round(v / h))) for v in self.block], float)
        return np.array([-self.block[0] / 2, -self.block[1] / 2, 0.0]), self.block / counts

    def extent(self):
        """입자가 두부 처음 자리 밖으로 나간 정도(실제 mm): 윗면 위 최고 높이, x·y 로 처음 면 밖 최대 거리, 계산 상자 벽까지 남은 거리"""
        xt = self.positions_t()
        b = self.block
        dom = np.asarray(self.sim.domain_size, float)
        lo_dom = -self.off                       # 계산 상자 아래 모서리(두부 좌표)
        hi_dom = lo_dom + dom
        return {"z_over_top_mm": round(float(xt[:, 2].max() - b[2]) * 1e3, 1),
                "x_out_mm": round(float(np.abs(xt[:, 0]).max() - b[0] / 2) * 1e3, 1),
                "y_out_mm": round(float(np.abs(xt[:, 1]).max() - b[1] / 2) * 1e3, 1),
                "wall_gap_mm": round(float(min((xt[:, :2] - lo_dom[:2]).min(), (hi_dom - xt).min())) * 1e3, 1)}

    def spacing_fk(self):
        return self.spacing * self.s

    def summary(self):
        sim = self.sim
        x = self.positions_t()
        pc = self.pieces()
        ids, cnt = np.unique(pc, return_counts=True)
        big = [(int(i), int(c)) for i, c in zip(ids, cnt) if c >= 200]
        comp = []
        for ci in range(sim.n_cuts):
            try:
                comp.append(bool(sim.cut_complete(ci)))
            except Exception:
                comp.append(None)
        up = x[:, 2] > self.z_top + 0.004
        return dict(n_pieces=len(ids), pieces_200=big, cuts=int(sim.n_cuts), cut_frames=self.cut_frames, cut_complete=comp,
                    plane_dev_mm=[round(v * 1e3, 2) for v in self.plane_dev],
                    cut_only=self.cut_only_log,
                    spine_events=self.fixes.spine_events[:20],
                    max_straddle_n=int(self.max_straddle_n), max_straddle_frac=float(self.max_straddle_frac),
                    max_straddle_frame=int(self.max_straddle_frame),
                    above_top_frac=round(float(up.mean()), 4), skipped_frames=self.skipped, frames=self.frame,
                    phys_wall_s=round(self.wall["phys"], 1), warnings=list(getattr(sim, "warnings", []))[:5])
