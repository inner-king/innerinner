"""[12-08 밤] 팀원(이해찬) vworld/mpm_tofu.py 를 복사해 고친 판 — 두부 합성 생성기 v2 용.
원본: third_party/arm_viewer_20261208/arm_viewer/vworld/mpm_tofu.py (드라이브 code/*.zip, 12-08). 고친 것:
  ① 칼 면 물막 접착(film): 칼 면에서 film_cells 칸 안의 격자 마디는 칼과의 상대 속도를
     떼기(법선) film_sigma Pa · 미끄럼(접선) film_tau Pa 까지 붙잡는다(마디 하나 = 칼 면 dx² 넓이, 한 서브스텝에
     속도를 τ·dx²·dt/m 까지 바꿈). 조각이 칼에 붙어 있으려면 대략 면적당 무게 ρ g t < τ (t = 조각 두께).
     우리 오이 물막 모형(scripts/cutting/food/warp_fixes.py film3: 흡인·한도·점성)을 줄인 판 — 점성·흡인은 뺐다.
     film_side(+1/−1)면 칼 면 한쪽(칼 x 축 방향 기준)에만 켠다(0 = 양쪽). 12-08 21:35 시험: 양쪽에 켜면 큰 덩어리 쪽의
     균열 띠(인장 없는 입자 2층)가 칼에 묻어 올라온다(덩어리 입자의 1~5 %) — 계산 방식이 만든 껍질이라 얇게 썰기에서는
     편 쪽 면에만 켠다(큰 덩어리는 어차피 무거워 안 붙음).
  ② 두부를 z 축으로 tofu_yaw° 돌려 놓기(입자 처음 자리만).
  ③ [12-09 0시] 얼린 부분 freeze_beyond(u): 두부 왼쪽 끝(−u)에서 u 보다 먼 입자는 계산에서 뺀다(alive = 2: P2G·G2P·
     상자 계산에서 빠지고 그림에는 처음 자리 그대로 남음). 그 경계면 너머 격자 마디는 속도 0(붙은 벽) — 남은 덩어리가
     거기서 얼린 부분에 붙어 있는 것과 같다. 칼은 마지막 칼질 선 밖으로 안 가므로 칼질 선 + 4 cm(FK) 밖을 얼리면
     칼·편·물막 계산은 그대로. 비용이 입자 수에 비례(아래 Speed: 입자당 12.5 ns, RTX 5060 노트북 실측도 같은 꼴)라
     얇게 썰기(편 2장 ≈ 2.2 cm)에서 입자 약 절반을 빼서 시뮬 시간이 약 절반.
그 밖(CPIC 절단, 균열, 점탄성, 도마)은 원본 그대로. 원본 설명은 아래.

[ours] MLS-MPM tofu on a cutting board, cut by a rigid kitchen knife (Taichi, Metal on Apple GPUs).

Frame: the robot base frame (URDF, z up, metres). The knife is kinematic: its pose comes from the robot
(gripper link · fixed grasp) every frame and is interpolated over the substeps; the material does not
push back on the robot.

Cutting a 1.5 mm blade on a 3–4 mm grid:
- CPIC (Hu et al. 2018, "A moving least squares material point method with displacement discontinuity
  and two-way rigid body coupling"): a particle and a grid node on opposite sides of the blade, both
  within its swept region, do not exchange mass or momentum. Where a particle would read an incompatible
  node it sees the blade instead (its own velocity, kept from moving into the blade). The material on
  the two sides therefore moves independently wherever the blade is, however thin it is.
- The blade's swept region = within its length, above its edge line (up to the spine + 3 cells),
  within 2 cells of its plane. Below the edge the material is whole, so a stroke only separates what
  the edge has passed.
- The edge presses: grid nodes just below the edge whose mass is mostly uncracked material cannot move up relative
  to the edge, so the knife indents the tofu until the material under it stretches past the crack limit; only then
  does the edge sink in (no cut without fracture).
- The particles the steel itself passes through as the edge advances (the kerf, about one particle
  column for a 1.5 mm blade) are removed; when the blade withdraws, material that springs back against
  its faces is pushed out to its side instead (removing it too ate ≈770 particles per lift, measured). Pushing them aside instead squeezed them out of the slot along the blade every
  substep and pumped energy into the block until it blew apart (measured, first version).
- After the blade leaves, CPIC no longer separates the halves (they would heal through the grid), so
  every particle within one cell of the blade plane that the edge has passed is marked cracked
  (permanently): a cracked particle carries no tension (its principal stretches are capped at 1),
  only compression. The halves can then fall apart or be pushed apart and still collide.

Material (firm tofu, 2026-12-08): two-branch Hencky viscoelasticity, a standard-linear-solid in log strain —
  equilibrium branch  μ_eq, λ (ν 0.4) on the total strain, the volume change lives here;
  Maxwell branch      μ_neq on its own isochoric strain, which relaxes with time constant τ (exponential return map,
                      unconditionally stable, so no explicit viscosity time-step limit).
  Numbers: St. Pierre et al. 2024 (npj Sci Food 8:94) firm tofu shear modulus 9.0 kPa (neo-Hooke fit, E 26.4 ± 4.0 kPa
  across tension/compression/shear, ±10 % stretch); St. Pierre/Kuhl 2026 (bioRxiv, tofu feature networks) confined
  compression to λ 0.7: firm peak stress −18.9 kPa but equilibrium only −2.4 kPa → most of the stiffness relaxes. Here
  μ_eq 2 kPa + μ_neq 4 kPa (τ 0.3 s): ≈ 6 kPa fast, 2 kPa held (the 9 kPa of the paper would need ν < 0.4 or a 3× smaller
  dt — wave speed). ν 0.4 not 0.5 for the same reason (water-rich tofu is nearly incompressible). ρ 1060 kg/m³.
  Fracture: a particle cracks (permanently, no tension) when its largest principal stretch exceeds 1.15 — tension-to-
  failure in St. Pierre 2024: extra-firm fails slightly above 10 % stretch, firm beyond 15 %.
  No plasticity (tofu breaks, it does not flow); a little velocity damping stays for the water/porous losses.
Cracked particles are damped hard (crumbs): without it a few of them (≈20 of 37k) spurted out of the
slot ends when the halves sprang back after the blade lifted (measured). A particle left alone (less
than 1.5 particle masses on its nodes) is a stray crumb and is removed.

Speed (M4 Pro, Metal): a substep costs ≈ 95 µs of dispatch + 1.4 ns per grid node + 12.5 ns per particle
(measured), so the grid loops only cover the particles' bounding box (+ 5 cells; speed capped at
0.6 m/s = 2.2 cells per 60 Hz frame), refreshed every frame.
Tofu constants are literature order of magnitude (firm tofu E ≈ 10–50 kPa), not measured.
"""
import math
import numpy as np
import taichi as ti

_INIT = False


def init_taichi():
    global _INIT
    if not _INIT:
        try:
            ti.init(arch=ti.gpu, log_level=ti.WARN, offline_cache=True)
        except Exception:
            ti.init(arch=ti.cpu, log_level=ti.WARN, offline_cache=True)
        _INIT = True


@ti.data_oriented
class TofuMPM:
    TEAR_STRETCH = 1.5                         # tearing away from the knife (dropping, crushing): far past the cut limit
    TELEPORT_M, TELEPORT_RAD = 0.03, 0.35      # knife moves larger than this in one frame are jumps (not swept)

    def __init__(self, centre=(0.0, 0.20), floor_z=0.0, size=0.18, n_grid=48,
                 tofu=(0.07, 0.05, 0.04), mu_eq=2.0e3, mu_neq=4.0e3, tau=0.3, nu=0.3, crack_stretch=1.15, rho=1060.0,
                 damping=2.0, blade_len=0.17, blade_h=0.04, blade_t=0.0015, dt=4.0e-4, v_max=0.6, crack_damping=40.0,
                 edge_press=0.0, blade_mu=0.0, board_mu=-1.0,
                 tofu_yaw=0.0, film_tau=0.0, film_sigma=-1.0, film_cells=1.0, film_side=0):
        init_taichi()
        self.n = n_grid
        self.dx = size / n_grid
        self.inv_dx = 1.0 / self.dx
        self.size = size
        self.dt = dt
        self.floor_z = floor_z
        # domain origin: the board surface sits 3 cells above the domain floor
        self.origin = np.array([centre[0] - size / 2, centre[1] - size / 2, floor_z - 3 * self.dx], np.float32)
        self.centre, self.tofu_size = centre, tofu
        self.mu, self.lam = mu_eq, 2 * mu_eq * nu / (1 - 2 * nu)
        self.mu_neq, self.relax = mu_neq, math.exp(-dt / tau)
        self.crack_stretch, self.rho = crack_stretch, rho
        self.blade_mu = float(blade_mu)               # Coulomb friction tofu ↔ blade faces (0 = frictionless, as before)
        self.board_mu = float(board_mu)               # tofu ↔ board: < 0 = sticky (as before), else Coulomb friction
        self.edge_press = float(edge_press)          # 0 = the edge does not press; else the share of the upward
                                                     # relative velocity it takes out per substep (soft, a penalty)
        self.material = {"mu_eq_kPa": mu_eq / 1e3, "mu_neq_kPa": mu_neq / 1e3, "tau_s": tau, "nu": nu, "rho": rho,
                         "crack_stretch": crack_stretch}
        self.damp = math.exp(-damping * dt)
        self.tofu_yaw = float(tofu_yaw)                  # [ours] 두부를 z 축으로 돌린 각도[°]
        self.film_tau = float(film_tau)                  # [ours] 칼 면 물막: 미끄럼 붙잡는 한도[Pa] (0 = 접착 없음)
        self.film_sigma = float(film_sigma if film_sigma >= 0 else 1.5 * film_tau)   # 떼기(법선) 한도[Pa]
        self.film_d = float(film_cells) * self.dx        # 칼 면 밖으로 물막이 닿는 두께
        self.film_side = int(film_side)                  # +1/−1: 칼 x 축 쪽 면만, 0: 양쪽
        self.film = {"tau_Pa": self.film_tau, "sigma_Pa": self.film_sigma, "cells": float(film_cells), "side": self.film_side}
        self.crack_damp = math.exp(-crack_damping * dt)
        self.v_max = v_max
        self.blade = (blade_len, blade_h, blade_t)

        sp = self.dx / 2                                  # 2 particles per cell per axis
        nx, ny, nz = (max(2, int(round(s / sp))) for s in tofu)
        self.np = nx * ny * nz
        self.p_vol = sp ** 3
        self.p_mass = self.p_vol * rho
        self.x = ti.Vector.field(3, ti.f32, self.np)
        self.v = ti.Vector.field(3, ti.f32, self.np)
        self.C = ti.Matrix.field(3, 3, ti.f32, self.np)
        self.F = ti.Matrix.field(3, 3, ti.f32, self.np)
        self.Fv = ti.Matrix.field(3, 3, ti.f32, self.np)    # Maxwell branch (isochoric, relaxes)
        self.crack = ti.field(ti.i32, self.np)            # 1 = the edge passed through it: no tension
        self.alive = ti.field(ti.i32, self.np)            # 0 = cut away by the steel (kerf)
        self.n_kerf = ti.field(ti.i32, ())                # removals so far: in the steel / stray crumbs (diagnostics)
        self.n_crumb = ti.field(ti.i32, ())
        self.grid_v = ti.Vector.field(3, ti.f32, (self.n,) * 3)
        self.grid_m = ti.field(ti.f32, (self.n,) * 3)
        self.grid_mc = ti.field(ti.f32, (self.n,) * 3)    # mass from uncracked particles (the edge presses on it)
        self.grid_a = ti.field(ti.i32, (self.n,) * 3)     # node in the swept region: 0, else its side ±1
        self.bmin = ti.Vector.field(3, ti.i32, ())         # particles' cell bounding box (this frame)
        self.bmax = ti.Vector.field(3, ti.i32, ())
        self.box = (np.zeros(3, np.int32), np.full(3, n_grid, np.int32))
        # blade motion over one frame: R(t) = exp([w] t) R0, p(t) = p0 + v t  (local = Rᵀ (x − p))
        self.bR0 = ti.Matrix.field(3, 3, ti.f32, ())
        self.bp0 = ti.Vector.field(3, ti.f32, ())
        self.bw = ti.Vector.field(3, ti.f32, ())
        self.bv = ti.Vector.field(3, ti.f32, ())
        self.bon = ti.field(ti.i32, ())
        # [ours 12-09] 얼린 부분의 경계 벽: 마디 자리(도메인 좌표)·wall_n > wall_d 이면 속도 0 (freeze_beyond)
        self.wall_on = ti.field(ti.i32, ())
        self.wall_n = ti.Vector.field(3, ti.f32, ())
        self.wall_d = ti.field(ti.f32, ())
        self.freeze = None
        self._spacing = sp
        self._dims = (nx, ny, nz)
        self.knife_pose = None                             # (R 3×3, p 3) at the end of the last frame (domain coords)
        self._bw, self._bv = np.zeros(3), np.zeros(3)
        self.reset()

    # ---------------------------------------------------------------- setup
    def place(self, centre):
        """[ours] move the tofu (and the simulation box with it) to a new centre on the board, then reset"""
        self.centre = (float(centre[0]), float(centre[1]))
        self.origin[:2] = np.array(self.centre, np.float32) - self.size / 2
        self.reset()

    def reset(self):
        nx, ny, nz = self._dims
        sp = self._spacing
        g = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).reshape(-1, 3)
        pts = (g + 0.5) * sp - np.array([nx * sp / 2, ny * sp / 2, 0.0])
        if self.tofu_yaw:                                    # [ours] 두부 돌리기(가운데 축)
            c_, s_ = math.cos(math.radians(self.tofu_yaw)), math.sin(math.radians(self.tofu_yaw))
            pts = pts @ np.array([[c_, s_, 0.0], [-s_, c_, 0.0], [0.0, 0.0, 1.0]])
        pts += np.array([self.centre[0], self.centre[1], self.floor_z])
        pts += (np.random.default_rng(0).random(pts.shape) - 0.5) * sp * 0.3     # break the lattice a little
        self.x.from_numpy((pts - self.origin).astype(np.float32))                # stored in domain coordinates
        self._reset_state()
        self.bon[None] = 0
        self.knife_pose = None
        self.wall_on[None] = 0                               # [ours 12-09] 얼린 부분 풀림(다시 부르면 됨)
        self.freeze = None

    def freeze_beyond(self, u_left):
        """[ours 12-09] 두부 왼쪽 끝(−u, 두부 자체 x 축)에서 u_left[m] 보다 먼 입자를 얼린다: alive = 2 (계산에서 빠지고
        그림에는 처음 자리로 남음), 경계면 너머 격자 마디는 속도 0. 첫 step_frame 전에 부른다. 얼린 비율을 돌려준다."""
        c_, s_ = math.cos(math.radians(self.tofu_yaw)), math.sin(math.radians(self.tofu_yaw))
        u_ax = np.array([c_, s_])
        xs = self.x.to_numpy() + self.origin
        u = (xs[:, :2] - np.array(self.centre)) @ u_ax + self.tofu_size[0] / 2
        al = self.alive.to_numpy()
        m = (u > u_left) & (al == 1)
        al[m] = 2
        self.alive.from_numpy(al.astype(np.int32))
        # 벽: 세계 점 centre + (u_left − L/2)·u_ax 를 지나고 법선 u_ax 인 면. 도메인 좌표로 d = n·(점 − origin)
        pw = np.array(self.centre) + (u_left - self.tofu_size[0] / 2) * u_ax
        self.wall_n[None] = [float(c_), float(s_), 0.0]
        self.wall_d[None] = float(u_ax @ (pw - self.origin[:2]))
        self.wall_on[None] = 1
        self.freeze = {"u_left_m": round(float(u_left), 4), "frozen": int(m.sum()), "frozen_frac": round(float(m.mean()), 3)}
        return float(m.mean())

    @ti.kernel
    def _reset_state(self):
        for p in range(self.np):
            self.v[p] = ti.Vector.zero(ti.f32, 3)
            self.C[p] = ti.Matrix.zero(ti.f32, 3, 3)
            self.F[p] = ti.Matrix.identity(ti.f32, 3)
            self.Fv[p] = ti.Matrix.identity(ti.f32, 3)
            self.crack[p] = 0
            self.alive[p] = 1

    # ---------------------------------------------------------------- blade helpers (domain coordinates)
    @ti.func
    def _rodrigues(self, w):
        th = w.norm()
        R = ti.Matrix.identity(ti.f32, 3)
        if th > 1e-9:
            k = w / th
            K = ti.Matrix([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
            R = R + ti.sin(th) * K + (1 - ti.cos(th)) * (K @ K)
        return R

    @ti.func
    def _blade_now(self, t):
        R = self._rodrigues(self.bw[None] * t) @ self.bR0[None]
        p = self.bp0[None] + self.bv[None] * t
        return R, p

    @ti.func
    def _swept(self, k):
        """side (±1) if a blade-local point is in the swept region, else 0"""
        L, H, T = ti.static(self.blade)
        a = 0
        if self.bon[None] == 1 and k[1] >= 0.0 and k[1] <= L and k[2] >= 0.0 and k[2] <= H + 3.0 * self.dx \
                and ti.abs(k[0]) < 2.0 * self.dx:
            a = 1 if k[0] >= 0.0 else -1
        return a

    @ti.func
    def _in_steel(self, k, margin):
        L, H, T = ti.static(self.blade)
        return self.bon[None] == 1 and k[1] >= 0.0 and k[1] <= L and k[2] >= 0.0 and k[2] <= H \
            and ti.abs(k[0]) < 0.5 * T + margin

    @ti.func
    def _under_edge(self, k):
        """a blade-local point in the thin layer under the edge (one cell deep, as wide as the crack band)"""
        L, H, T = ti.static(self.blade)
        return self.bon[None] == 1 and k[1] >= 0.0 and k[1] <= L and k[2] < 0.0 and k[2] > -self.dx \
            and ti.abs(k[0]) < 0.75 * self.dx          # = the crack band: pressing wider squashed whole tofu beside it

    # ---------------------------------------------------------------- one substep
    @ti.kernel
    def _bbox(self):
        self.bmin[None] = ti.Vector([1 << 20, 1 << 20, 1 << 20])
        self.bmax[None] = ti.Vector([-1, -1, -1])
        for p in range(self.np):
            if self.alive[p] == 1:
                c = ti.cast(self.x[p] * self.inv_dx, ti.i32)
                ti.atomic_min(self.bmin[None], c)
                ti.atomic_max(self.bmax[None], c)

    def _update_box(self):
        self._bbox()
        lo, hi = self.bmin[None].to_numpy(), self.bmax[None].to_numpy()
        if hi[0] < 0:                                  # nothing left
            lo, hi = np.zeros(3, np.int32), np.ones(3, np.int32)
        self.box = (np.maximum(lo - 5, 0).astype(np.int32), np.minimum(hi + 6, self.n).astype(np.int32))

    @ti.kernel
    def substep(self, t: ti.f32, lo: ti.types.vector(3, ti.i32), hi: ti.types.vector(3, ti.i32)):
        dx, inv_dx, dt = ti.static(self.dx, self.inv_dx, self.dt)
        mu, lam, mu_v, relax, lam_c = ti.static(self.mu, self.lam, self.mu_neq, self.relax, self.crack_stretch)
        p_vol, p_mass = ti.static(self.p_vol, self.p_mass)
        n, damp, vmax = ti.static(self.n, self.damp, self.v_max)
        R, bp = self._blade_now(t)
        Rt = R.transpose()
        nrm = ti.Vector([R[0, 0], R[1, 0], R[2, 0]])        # blade plane normal (local x)
        for gi, gj, gk in ti.ndrange((lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2])):
            I = ti.Vector([gi, gj, gk])
            self.grid_v[I] = ti.Vector.zero(ti.f32, 3)
            self.grid_m[I] = 0.0
            self.grid_mc[I] = 0.0
            self.grid_a[I] = self._swept(Rt @ (ti.cast(I, ti.f32) * dx - bp))
        # P2G
        for p in range(self.np):
            if self.alive[p] != 1:                            # 0 = 잘려 나감, 2 = 얼림([ours 12-09])
                continue
            xp = self.x[p]
            kp = Rt @ (xp - bp)
            a_p = self._swept(kp)
            if a_p != 0 and ti.abs(kp[0]) < dx:
                self.crack[p] = 1
            base = ti.cast(xp * inv_dx - 0.5, ti.i32)
            fx = xp * inv_dx - ti.cast(base, ti.f32)
            w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
            dF = ti.Matrix.identity(ti.f32, 3) + dt * self.C[p]
            F = dF @ self.F[p]
            U, sig, V = ti.svd(F)
            e = ti.Vector([ti.log(ti.max(sig[0, 0], 1e-4)), ti.log(ti.max(sig[1, 1], 1e-4)), ti.log(ti.max(sig[2, 2], 1e-4))])
            # torn → from now on it only carries compression. Near the edge (the knife's crack front: within 1.5 cells of
            # the blade plane, from 2 cells under the edge to 1 above it) at the measured failure stretch; elsewhere only far beyond it
            # (a crack released anywhere unloads its neighbours dynamically and ran away as an avalanche, measured)
            smax = ti.max(sig[0, 0], sig[1, 1], sig[2, 2])
            L_, H_, T_ = ti.static(self.blade)
            front = self.bon[None] == 1 and ti.abs(kp[0]) < 0.75 * dx and kp[1] >= 0.0 and kp[1] <= L_ and kp[2] > -2.0 * dx and kp[2] < dx
            # the edge pressed to the board: the last layer under it (between edge and board) is cut against the board
            e_pt = bp + R @ ti.Vector([0.0, kp[1], 0.0])
            on_board = front and kp[2] < 0.0 and e_pt[2] - 3.0 * dx < 0.0025
            if (front and smax > lam_c) or smax > ti.static(TofuMPM.TEAR_STRETCH) or on_board:
                self.crack[p] = 1
            if self.crack[p] == 1:
                for d in ti.static(range(3)):
                    e[d] = ti.min(e[d], 0.0)
            sg = ti.Matrix([[ti.exp(e[0]), 0.0, 0.0], [0.0, ti.exp(e[1]), 0.0], [0.0, 0.0, ti.exp(e[2])]])
            F = U @ sg @ V.transpose()
            self.F[p] = F
            # Maxwell branch: trial, isochoric part of its log strain decays by exp(−dt/τ)
            Uv, sv, Vv = ti.svd(dF @ self.Fv[p])
            ev = ti.Vector([ti.log(ti.max(sv[0, 0], 1e-4)), ti.log(ti.max(sv[1, 1], 1e-4)), ti.log(ti.max(sv[2, 2], 1e-4))])
            ev = (ev - ev.sum() / 3.0) * relax
            if self.crack[p] == 1:
                for d in ti.static(range(3)):
                    ev[d] = ti.min(ev[d], 0.0)
            self.Fv[p] = Uv @ ti.Matrix([[ti.exp(ev[0]), 0.0, 0.0], [0.0, ti.exp(ev[1]), 0.0], [0.0, 0.0, ti.exp(ev[2])]]) @ Vv.transpose()
            # Kirchhoff stress (Hencky): U diag(2μ e + λ tr e) Uᵀ + Uv diag(2μ_v ev) Uvᵀ
            tr = e.sum()
            k_eq = ti.Matrix([[2.0 * mu * e[0] + lam * tr, 0.0, 0.0], [0.0, 2.0 * mu * e[1] + lam * tr, 0.0],
                              [0.0, 0.0, 2.0 * mu * e[2] + lam * tr]])
            k_v = ti.Matrix([[2.0 * mu_v * ev[0], 0.0, 0.0], [0.0, 2.0 * mu_v * ev[1], 0.0], [0.0, 0.0, 2.0 * mu_v * ev[2]]])
            stress = U @ k_eq @ U.transpose() + Uv @ k_v @ Uv.transpose()
            stress = (-dt * p_vol * 4.0 * inv_dx * inv_dx) * stress
            affine = stress + p_mass * self.C[p]
            for o in ti.static(ti.grouped(ti.ndrange(3, 3, 3))):
                node = base + o
                a_i = self.grid_a[node]
                if not (a_p != 0 and a_i != 0 and a_i != a_p):   # CPIC: skip pairs across the blade
                    dpos = (ti.cast(o, ti.f32) - fx) * dx
                    wt = w[o[0]][0] * w[o[1]][1] * w[o[2]][2]
                    self.grid_v[node] += wt * (p_mass * self.v[p] + affine @ dpos)
                    self.grid_m[node] += wt * p_mass
                    if self.crack[p] == 0:
                        self.grid_mc[node] += wt * p_mass
        # grid: velocity, damping, gravity, board, walls, blade faces
        for gi, gj, gk in ti.ndrange((lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2])):
            I = ti.Vector([gi, gj, gk])
            if self.grid_m[I] > 0:
                vg = self.grid_v[I] / self.grid_m[I] * damp
                vg[2] -= dt * 9.8
                if I[2] < 3 and vg[2] < 0:                   # board
                    if ti.static(self.board_mu < 0):         # sticky (tofu does not skate)
                        vg = ti.Vector.zero(ti.f32, 3)
                    else:                                    # Coulomb: tangential speed loses μ·(normal speed stopped)
                        vn_b = -vg[2]; vg[2] = 0.0
                        vt = ti.Vector([vg[0], vg[1], 0.0]); ts = vt.norm()
                        if ts <= ti.static(self.board_mu) * vn_b:
                            vg = ti.Vector.zero(ti.f32, 3)
                        else:
                            vg -= ti.static(self.board_mu) * vn_b * vt / ts
                for d in ti.static(range(2)):
                    if I[d] < 3 and vg[d] < 0:
                        vg[d] = 0
                    if I[d] > n - 3 and vg[d] > 0:
                        vg[d] = 0
                if I[2] > n - 3 and vg[2] > 0:
                    vg[2] = 0
                xi = ti.cast(I, ti.f32) * dx
                k = Rt @ (xi - bp)
                if ti.static(self.edge_press > 0) and self._under_edge(k):   # the edge presses on whole tofu
                    zk = ti.Vector([R[0, 2], R[1, 2], R[2, 2]])
                    vb = self.bv[None] + self.bw[None].cross(xi - bp)
                    rel = vg - vb
                    up = rel.dot(zk)
                    if up > 0:                                # weighted by how whole the material on this node is
                        vg -= ti.static(self.edge_press) * (self.grid_mc[I] / self.grid_m[I]) * up * zk
                if self._in_steel(k, 0.5 * dx):
                    s = 1.0 if k[0] >= 0 else -1.0
                    vb = self.bv[None] + self.bw[None].cross(xi - bp)
                    rel = vg - vb
                    vn = rel.dot(nrm * s)
                    if vn < 0:
                        rt = rel - vn * nrm * s                  # tangential slip along the face
                        if ti.static(self.blade_mu > 0):         # Coulomb friction: the face drags the tofu along
                            ts = rt.norm()
                            if ts <= -vn * ti.static(self.blade_mu):
                                rt = ti.Vector.zero(ti.f32, 3)
                            else:
                                rt -= (-vn * ti.static(self.blade_mu)) * rt / ts
                        vg = vb + rt
                if ti.static(self.film_tau > 0):             # [ours] 칼 면 물막: 떼기·미끄럼을 한도까지 붙잡음
                    L_f, H_f, T_f = ti.static(self.blade)
                    side_ok = 1                              # film_side ≠ 0 이면 그쪽 면만
                    if ti.static(self.film_side > 0):
                        side_ok = 1 if k[0] >= 0 else 0
                    if ti.static(self.film_side < 0):
                        side_ok = 1 if k[0] < 0 else 0
                    if self.bon[None] == 1 and side_ok == 1 and k[1] >= 0.0 and k[1] <= L_f and k[2] >= 0.0 and k[2] <= H_f \
                            and ti.abs(k[0]) < 0.5 * T_f + ti.static(self.film_d):
                        sf = 1.0 if k[0] >= 0 else -1.0
                        vbf = self.bv[None] + self.bw[None].cross(xi - bp)
                        relf = vg - vbf
                        nsf = nrm * sf
                        vnf = relf.dot(nsf)
                        rtf = relf - vnf * nsf
                        dvf = dt * dx * dx / self.grid_m[I]
                        if vnf > 0:
                            vnf = ti.max(vnf - ti.static(self.film_sigma) * dvf, 0.0)
                        tsf = rtf.norm()
                        capf = ti.static(self.film_tau) * dvf
                        if tsf <= capf:
                            rtf = ti.Vector.zero(ti.f32, 3)
                        else:
                            rtf -= capf * rtf / tsf
                        vg = vbf + rtf + vnf * nsf
                if self.wall_on[None] == 1 and xi.dot(self.wall_n[None]) > self.wall_d[None]:   # [ours 12-09] 얼린 부분에 붙음
                    vg = ti.Vector.zero(ti.f32, 3)
                self.grid_v[I] = vg
        # G2P
        for p in range(self.np):
            if self.alive[p] != 1:                            # 0 = 잘려 나감, 2 = 얼림([ours 12-09])
                continue
            xp = self.x[p]
            kp = Rt @ (xp - bp)
            a_p = self._swept(kp)
            base = ti.cast(xp * inv_dx - 0.5, ti.i32)
            fx = xp * inv_dx - ti.cast(base, ti.f32)
            w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
            vb = self.bv[None] + self.bw[None].cross(xp - bp)
            s = 1.0 if kp[0] >= 0 else -1.0
            rel = self.v[p] - vb                              # what an incompatible node is replaced by
            vn = rel.dot(nrm * s)
            if vn < 0:
                rel -= vn * nrm * s
            v_sub = vb + rel
            new_v = ti.Vector.zero(ti.f32, 3)
            new_C = ti.Matrix.zero(ti.f32, 3, 3)
            m_near = 0.0
            for o in ti.static(ti.grouped(ti.ndrange(3, 3, 3))):
                node = base + o
                a_i = self.grid_a[node]
                gv = self.grid_v[node]
                m_near += w[o[0]][0] * w[o[1]][1] * w[o[2]][2] * self.grid_m[node]
                if a_p != 0 and a_i != 0 and a_i != a_p:
                    gv = v_sub
                dpos = (ti.cast(o, ti.f32) - fx) * dx
                wt = w[o[0]][0] * w[o[1]][1] * w[o[2]][2]
                new_v += wt * gv
                new_C += 4.0 * inv_dx * inv_dx * wt * gv.outer_product(dpos)
            if self.crack[p] == 1:
                new_v *= ti.static(self.crack_damp)
            sp = new_v.norm()
            if sp > vmax:
                new_v *= vmax / sp
            self.v[p] = new_v
            self.C[p] = new_C
            xn = xp + dt * new_v
            kn = Rt @ (xn - bp)
            if self._in_steel(kn, 0.0):
                zk = ti.Vector([R[0, 2], R[1, 2], R[2, 2]])  # blade height axis: edge → spine
                if (vb - new_v).dot(zk) < 0:                  # the edge is advancing into it: kerf, gone
                    self.alive[p] = 0
                    self.n_kerf[None] += 1
                else:                                         # the blade withdrawing past it: back out to its side
                    kn[0] = s * (0.5 * ti.static(self.blade[2]) + 1e-4)
                    xn = R @ kn + bp
                    vn2 = (new_v - vb).dot(nrm * s)
                    if vn2 < 0:
                        self.v[p] = new_v - vn2 * nrm * s
            # a stray crumb on its own — but not next to the blade: there the grid across the steel is empty by
            # construction (CPIC, kerf) and sawing took whole tofu along the faces for crumbs (3582 of 4720 removed
            # particles in one sawn cut, measured 2026-12-08)
            if m_near < 1.5 * p_mass and self.alive[p] == 1 and not (self.bon[None] == 1 and ti.abs(kp[0]) < 3.0 * dx):
                self.alive[p] = 0
                self.n_crumb[None] += 1
            x_lo, x_hi = 2.0 * dx, (n - 2) * dx
            for d in ti.static(range(3)):
                xn[d] = ti.min(ti.max(xn[d], x_lo), x_hi)
            self.x[p] = xn

    # ---------------------------------------------------------------- per frame
    def set_knife(self, R, p, frame_dt):
        """Next knife pose (world frame). Motion from the previous pose is spread over the frame."""
        R = np.asarray(R, np.float64)
        p = np.asarray(p, np.float64) - self.origin
        R0, p0 = self.knife_pose if self.knife_pose is not None else (R, p)
        if np.linalg.norm(p - p0) > self.TELEPORT_M or np.arccos(np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1)) > self.TELEPORT_RAD:
            R0, p0 = R, p                      # a jump (robot switched, pose reset), not a motion: no sweep through the block
        dR = R @ R0.T
        ang = math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2)))
        if ang < 1e-7:
            wv = np.zeros(3)
        else:
            ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * math.sin(ang))
            wv = ax * ang
        self.bR0[None] = R0.astype(np.float32).tolist()
        self.bp0[None] = p0.astype(np.float32).tolist()
        self._bw, self._bv = wv / frame_dt, (p - p0) / frame_dt       # per second of the frame; scaled in step_frame
        self.bon[None] = 1
        self.knife_pose = (R, p)

    def knife_off(self):
        self.bon[None] = 0
        self.knife_pose = None

    def step_frame(self, frame_dt, max_substeps=None):
        """Advance one frame of knife motion. max_substeps < frame_dt/dt runs the frame in less simulated time
        (the knife then moves faster in simulated time; used to keep up with the wall clock)."""
        n = max(1, int(round(frame_dt / self.dt)))
        if max_substeps:
            n = min(n, max_substeps)
        self._update_box()
        lo, hi = self.box
        if self.knife_pose is not None:                # the knife moves over the frame in n substeps
            sc = frame_dt / (n * self.dt)
            self.bw[None] = (self._bw * sc).astype(np.float32).tolist()
            self.bv[None] = (self._bv * sc).astype(np.float32).tolist()
            self._bw, self._bv = np.zeros(3), np.zeros(3)  # a frame without a new pose: the knife holds still
        for i in range(n):
            self.substep((i + 1) * self.dt, lo.tolist(), hi.tolist())   # arguments, not field writes: no GPU sync per substep
        return n

    def particles(self):
        """(N×3 float32 world positions, N uint8 flags: bit0 cracked) for the particles still there"""
        al = self.alive.to_numpy().astype(bool)
        return (self.x.to_numpy()[al] + self.origin).astype(np.float32), self.crack.to_numpy()[al].astype(np.uint8)
