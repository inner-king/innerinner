"""[12-10] 감자·생 돼지 Warp MPM 감싸개 (reports/92, 계획 docs/plan_2026-12-10_potato_pork_colab.md).

두부 감싸개(scripts/cutting/tofu_warp/warp_tofu.py WarpTofu)를 물려받아 다음을 더한다. 원본 두부 파일은 고치지 않는다.
  - 모양: data/veg/shapes/<이름>.json·_occ.npz(0.25 mm 점유 격자). 모양 x 축을 뒤집어(mirror) 칼질 끝을 두부 좌표 −x 로 둔다
    (두부 생성기의 칼질 선이 −x 끝부터 잰다).
  - 재료: 감자(og_veg_cut.py 와 같은 값: E 3 MPa, ν 0.35, ρ 1090, G_c 300 J/m²) · 생 돼지(NEW_MATS 'pork': E 75 kPa, G_c 840).
    e_scale 로 영률을 줄여 계산 간격을 늘릴 수 있다(빠르기용 근사, meta 에 남김).
  - 손 상자(안 보이는 손): 여러 상자(x·y 범위, 두부 좌표)를 합친 자리의 입자를 붙잡는다(warp_fixes 'press').
  - 편 쌓기(순간 이동, 학습 안 함): 편(조각)을 처음 모양으로 눕혀(편 두께 → 위) 한 자리에 쌓는다(og_veg_cut.py relocate 의
    --stack_from_rest 와 같은 계산: 속도·C 0, F = I, 처음 자리 = 새 자리).
  - 칼질 판정 발자국·윗면을 바꿀 수 있다(쌓은 편 채썰기용).
  - 공중 건너뛰기: 칼날 가장 낮은 점이 모든 입자보다 6 mm 넘게 높고 조각이 다 멈춰 있으면 물리를 건너뛴다
    (두부 감싸개는 '윗면 + 3 cm' 규칙 — 감자는 두부보다 약 100배 단단해 계산 간격이 잘아 공중 계산을 줄여야 한다).
좌표: 두부 감싸개와 같다(두부 좌표 = 재료 가운데·도마 면 원점, 실제 m, x = 재료 u 축).
"""
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(Path(__file__).resolve().parent), str(ROOT / "scripts/cutting/tofu_warp"), str(ROOT / "scripts/cutting/food")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import warp_tofu as wt  # noqa: E402
from warp_tofu import KnifePose, KnifeTrajectory, WarpTofu, wp  # noqa: E402

PRESETS = wt.PRESETS
R_LAY = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])  # 눕힘: x(편 두께) → z, z(높이) → −x (og_veg_cut.py 와 같음)
SHAPES = ROOT / "data/veg/shapes"
FOODS = {
    "potato": dict(shape="potato_k30t", color="potato"),
    "pork": dict(shape="pork_slab10", color="pork_slab10"),
}


def food_material(food, e_scale=1.0):
    if food == "potato":
        m = dataclasses.replace(PRESETS["cucumber"], name="potato", youngs_modulus=3.0e6, poisson_ratio=0.35, density=1090.0,
                                fracture_energy=300.0, tensile_strength=3.0e5)
    elif food == "pork":
        m = dataclasses.replace(PRESETS["firm_tofu"], name="pork", youngs_modulus=7.5e4, poisson_ratio=0.45, density=1055.0,
                                fracture_energy=840.0, knife_friction=0.30, relaxed_modulus=3.75e4, relaxation_time=1.0,
                                tensile_strength=1.0e5)
    else:
        raise ValueError(food)
    if e_scale != 1.0:  # 영률·인장 강도·파괴 에너지를 같이 줄인다(Pi = G_c/(E dx) 그대로 → 균열 열림 같음, 칼 힘은 e_scale 배)
        rel = m.relaxed_modulus * e_scale if m.relaxed_modulus else m.relaxed_modulus
        m = dataclasses.replace(m, youngs_modulus=m.youngs_modulus * e_scale, tensile_strength=m.tensile_strength * e_scale,
                                fracture_energy=m.fracture_energy * e_scale, relaxed_modulus=rel)
    return m


class Shape:
    """점유 격자 모양. 모양 좌표(json bounds 기준, m) ↔ 상자 아래 모서리 기준 좌표 q(실제 m). mirror 면 q_x = x_max − s_x."""

    def __init__(self, name, mirror=True):
        self.name = name
        self.meta = json.load(open(SHAPES / f"{name}.json"))
        z = np.load(SHAPES / f"{name}_occ.npz")
        self.lo, self.h = np.asarray(z["lo"], float), float(z["h"])
        self.gshape = tuple(int(v) for v in z["shape"])
        self.occ = np.unpackbits(z["occ"])[:int(np.prod(self.gshape))].reshape(self.gshape).astype(bool)
        self.bounds = np.asarray(self.meta["bounds"], float)
        self.dims = self.bounds[1] - self.bounds[0]
        self.mirror = bool(mirror)
        self._depth = None

    def to_shape(self, q):
        q = np.asarray(q, float)
        s = self.bounds[0] + q
        if self.mirror:
            s[:, 0] = self.bounds[1, 0] - q[:, 0]
        return s

    def inside(self, q):
        s = self.to_shape(q)
        ijk = np.floor((s - self.lo) / self.h).astype(int)
        ok = np.all((ijk >= 0) & (ijk < np.array(self.gshape)), axis=1)
        res = np.zeros(len(q), bool)
        res[ok] = self.occ[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        return res

    def skin_depth(self, s):
        """모양 좌표 점들의 겉면(껍질)까지 깊이 [m]. 미리 자른 평면(pre_planes, x 축)은 겉면이 아니므로 x 방향으로 늘려 뺀다."""
        if self._depth is None:
            from scipy.ndimage import distance_transform_edt
            pp = bool(self.meta.get("pre_planes"))
            pad = 80                                        # 20 mm: 평면 쪽 끝 단면을 이만큼 되풀이
            occ = np.pad(self.occ, ((pad, pad), (0, 0), (0, 0)), mode="edge") if pp else self.occ
            d = distance_transform_edt(occ) * self.h
            self._depth = d[pad:-pad] if pp else d
        ijk = np.clip(np.floor((np.asarray(s, float) - self.lo) / self.h).astype(int), 0, np.array(self.gshape) - 1)
        return self._depth[ijk[:, 0], ijk[:, 1], ijk[:, 2]]


def rest_colors(color, shape, s_rest, spacing):
    """처음 자리(모양 좌표)로 입자 색(sRGB 0~1). scripts/render_surface.py 의 색 함수를 옮겨 씀(numpy 만, food_colors.py).
    껍질 = 겉면에서 입자 간격 0.9 배 안(맨 바깥 입자 한 겹)."""
    from food_colors import new_food_colors, potato_colors
    depth = shape.skin_depth(s_rest)
    if color == "potato":
        skin = (depth < 0.9 * spacing).astype(float)
        return potato_colors(s_rest, np.maximum(depth - 0.5 * spacing, 0.0), skin)
    c = shape.meta.get("colors", {})
    return new_food_colors(color, s_rest, depth, np.zeros(len(s_rest)), c.get("skin", (0.82, 0.44, 0.44)),
                           c.get("flesh", (0.86, 0.48, 0.47)))


class WarpFood(WarpTofu):
    """감자·돼지 한 판. 두부 감싸개와 같이 step(R, p) 를 1/60 초마다 부른다."""

    def __init__(self, food, centre, yaw_deg, board_z, *, s=1.35, e_scale=1.0, dx=2.0e-3, mirror=True, far_gap=0.006,
                 same_plane=0.0015, **kw):
        self.food = food
        self.same_plane = float(same_plane)
        self.shape = Shape(FOODS[food]["shape"], mirror=mirror)
        mat = food_material(food, e_scale)
        self.e_scale = float(e_scale)
        super().__init__(centre, yaw_deg, tuple(self.shape.dims * s), board_z, s=s, mat=mat, dx=dx, inside=self.shape.inside, **kw)
        self.far_gap = float(far_gap)
        b = self.block
        self.fp = (-b[0] / 2, b[0] / 2, -b[1] / 2, b[1] / 2)    # 칼질 판정 발자국(두부 좌표 x0, x1, y0, y1)
        self.x_rest0_t = self.x_rest_t.copy()                  # 색용 처음 자리(쌓기로 바뀌지 않음)
        self.stage_planes = []                                 # 앞 단계 칼질 면(쌓은 뒤 새 판정과 섞지 않음)
        self.hold_n = 0

    # ------------------------------------------------------------------ 모양·색
    def shape_coords_rest(self):
        """처음 자리 입자의 모양 좌표(m)."""
        b = self.block
        q = self.x_rest0_t + np.array([b[0] / 2, b[1] / 2, 0.0])
        return self.shape.to_shape(q)

    def colors(self):
        return rest_colors(FOODS[self.food]["color"], self.shape, self.shape_coords_rest(), self.spacing)

    # ------------------------------------------------------------------ 손 상자
    def hold_boxes(self, boxes):
        """boxes: [(x0, x1, y0, y1), …] 두부 좌표(실제 m). 그 x·y 범위(높이 전부) 안 입자를 붙잡는다(이전 손은 놓음)."""
        xo = self.positions_t()
        sel = np.zeros(len(xo), bool)
        for (x0, x1, y0, y1) in boxes:
            sel |= (xo[:, 0] >= x0) & (xo[:, 0] <= x1) & (xo[:, 1] >= y0) & (xo[:, 1] <= y1)
        idx = np.flatnonzero(sel)
        f = self.fixes
        if len(idx) == 0:
            f.hold = {"on": False}
            self.hold_n = 0
            return 0
        f.hold.update(on=True, n=len(idx), idx=wp.array(idx.astype(np.int32), dtype=int, device=self.device),
                      xp=wp.array(self.sim.positions()[idx].astype(np.float32), dtype=wp.vec3, device=self.device))
        f.hold_box = [[float(v) for v in bx] for bx in boxes]
        self.hold_n = int(len(idx))
        return self.hold_n

    # ------------------------------------------------------------------ 칼질 판정 발자국
    def set_target(self, fp, z_top):
        """칼질 판정 발자국(x0, x1, y0, y1)·윗면을 바꾼다(쌓은 편 채썰기). 앞 단계 칼질 면은 따로 둔다."""
        self.fp = tuple(float(v) for v in fp)
        self.z_top = float(z_top)
        self.fixes.z_top = float(z_top)
        self.stage_planes.append(list(self.cut_planes))
        self.cut_planes = []
        self._armed = True
        self._prev_zin = float("inf")

    def _track_plane(self, info):
        """두부 _track_plane 과 같고, 쌓은 뒤(set_target 뒤) 칼질 면 번호를 전체 plane_dev 번호로 옮긴다.
        [12-10 10:25] 고치기 전에는 채썰기 칼질 이탈이 앞 단계(편썰기) 칸에 적혀, 채썰기 칸은 늘 0 이었다(거르기가 채썰기 이탈을 못 봄)."""
        if not self.cut_planes:
            return
        pin = self.edge_inside(info)
        if len(pin) == 0 or float(pin[:, 2].min()) > self.z_top - 0.002:
            return
        c = pin.mean(0)
        ds = [abs(float((c - pt) @ nv)) for (pt, nv) in self.cut_planes]
        k = int(np.argmin(ds)) + len(self.plane_dev) - len(self.cut_planes)
        self.plane_dev[k] = max(self.plane_dev[k], ds[k - len(self.plane_dev) + len(self.cut_planes)])

    def edge_inside(self, info, n=41):
        hl = self.knife_geo.half_length
        pts = info["mid"][None] + np.linspace(-hl, hl, n)[:, None] * info["u"][None]
        x0, x1, y0, y1 = self.fp
        ins = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        return pts[ins]

    def want_cut(self, info, descending):
        """두부 want_cut 과 같고, '기존 면을 다시 써는 칼질' 거리만 3 mm → same_plane(1.5 mm).
        [12-10 07:30] 편·채 두께가 약 4 mm 라 3 mm 기준이면 DART 흔들림(칼 자리 약 1 mm)으로 새 칼질이 통째로 빠졌다
        (감자 ep0002·0007, 돼지 ep0004·0008: 가운데 칼질 하나가 cut_frames 에 없음)."""
        if not self._armed:
            return False
        pin = self.edge_inside(info)
        if len(pin) == 0:
            return False
        zmin = float(pin[:, 2].min())
        if not zmin < self._prev_zin - 1e-6:
            return False
        if zmin > self.z_top + self.cut_trigger or zmin < self.z_top - 0.004:
            return False
        if abs(info["v"][2]) > 0.7:
            return False
        self._armed = False
        for (pt, nv) in self.cut_planes:
            if abs((info["mid"] - pt) @ nv) < self.same_plane and abs(float(nv @ info["v"])) > math.cos(math.radians(5)):
                return False
        return True

    # ------------------------------------------------------------------ 편 쌓기(순간 이동)
    def stack_pieces(self, pids, centre_xy, gap=0.0):
        """조각 pids 를 처음 모양으로 눕혀(R_LAY) centre_xy(두부 좌표)에 쌓는다. 조각 번호가 큰 것(나중에 썬 편)이 맨 아래.
        돌려주는 것: 쌓은 더미의 x·y 범위, 맨 위 높이, 옮긴 입자 수, 쌓은 차례."""
        sim = self.sim
        X = sim.x.numpy().astype(float)
        lab = sim.pieces()
        xo = X - self.off
        new = xo.copy()
        moved = np.zeros(len(X), bool)
        z_next = 0.5 * self.spacing
        order = []
        lat_lo, lat_sp = self.lattice()
        for p in sorted(pids, reverse=True):
            m = lab == p
            if not m.any():
                continue
            Pm = (self.x_rest0_t[m] - self.x_rest0_t[m].mean(0)) @ R_LAY.T
            sh = np.array([centre_xy[0] - Pm[:, 0].mean(), centre_xy[1] - Pm[:, 1].mean(), z_next - Pm[:, 2].min()])
            # 그림 법선(piece_normals_lattice)은 입자 격자 칸으로 구한다 → 옮긴 입자도 칸 가운데(+0.5)에 오게 맞춘다(바둑판 무늬 막기)
            fr = ((Pm + sh - lat_lo) / lat_sp) % 1.0
            d = 0.5 - np.median(fr, axis=0)
            d = (d + 0.5) % 1.0 - 0.5
            d[2] = max(d[2], 0.0)                     # 아래로는 안 옮김(밑 편과 겹치지 않게)
            sh = sh + d * lat_sp
            new[m] = Pm + sh
            z_next = float(new[m][:, 2].max()) + self.spacing + gap
            moved |= m
            order.append(int(p))
        Xs = X.copy()
        Xs[moved] = new[moved] + self.off
        sim.x.assign(Xs.astype(np.float32))
        if getattr(sim, "fast_box", 0):
            sim._box_prev = None
        for arr in (sim.v, sim.C):
            a_ = arr.numpy()
            a_[moved] = 0.0
            arr.assign(a_)
        for arr in (sim.F, sim.Fn):
            a_ = arr.numpy()
            a_[moved] = np.eye(3, dtype=np.float32)
            arr.assign(a_)
        sim.x0[moved] = Xs[moved]
        sim.x0_dev.assign(np.asarray(sim.x0, np.float32))
        P = new[moved]
        top = float(P[:, 2].max()) + 0.5 * self.spacing
        self._zmax_t = None
        return dict(lo=P[:, :2].min(0).tolist(), hi=P[:, :2].max(0).tolist(), top=top, n=int(moved.sum()), order=order)

    # ------------------------------------------------------------------ 한 프레임(두부 step 에서 공중 건너뛰기 규칙만 바꿈)
    def _far(self, info, prev_info):
        if self.frame % 6 == 0 or getattr(self, "_zmax_t", None) is None:
            self._zmax_t = float(self.positions_t()[:, 2].max())
        lim = self._zmax_t + self.far_gap
        lo_now = min(e[2] for e in info["ends"])
        lo_prev = min(e[2] for e in prev_info["ends"])
        return lo_now > lim and lo_prev > lim

    def step(self, R, p, begin_cut=None, phase=None, auto_cut=False, allow_skip=True):
        pose, info = self.knife_pose(R, p)
        prev = self.prev_pose if self.prev_pose is not None else (pose, info)
        descending = info["low"][2] < prev[1]["low"][2] - 1e-6
        start = bool(begin_cut) or (auto_cut and self.want_cut(info, descending))
        if begin_cut is False:
            start = False
        if phase is None:
            phase = "cut" if info["low"][2] < self.z_top + 0.003 else "move"
        sim = self.sim
        t1 = self.t + self.frame_s
        if allow_skip and not start and self.frame > 10 and self._far(info, prev[1]) and self._settled():
            self._note_zin(info)
            self.prev_pose = (pose, info)
            self.t = t1
            self.frame += 1
            self.skipped += 1
            self.last_force = np.zeros(3)
            return self.last_force
        pa = prev[0]
        dy = (pose.yaw - pa.yaw + math.pi) % (2 * math.pi) - math.pi
        dr = (pose.roll - pa.roll + math.pi) % (2 * math.pi) - math.pi
        pb = KnifePose(origin=np.asarray(pose.origin, float), yaw=pa.yaw + dy, pitch=pose.pitch, roll=pa.roll + dr)
        if start:
            sim.set_knife(pb)
            sim.cut_only = self.cut_eligible(info)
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
        self.last_force = self.Rz @ np.asarray(f, float)
        return self.last_force

    def summary(self):
        d = super().summary()
        d.update(food=self.food, e_scale=self.e_scale, hold_n=self.hold_n, stage_planes=len(self.stage_planes))
        return d
