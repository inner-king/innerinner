"""[12-09 밤] mpm_tofu_film.py v3 — 두부 절단 품질 개선판(v2 원본은 그대로 둠).

v2 대비 고친 것:
  ① 칼 자국(kerf) 입자 삭제를 '실제 칼날 끝 부근(kn[2] < kerf_edge_cells * dx)'이 하강해 파고들 때로만 제한.
     v2 는 칼 옆면 전체 높이(5 cm)에서 (vb - new_v)·zk < 0 이면 모두 삭제해서 push(10 초)·saw 동안
     절단면 벽 입자가 계속 깎여 나갔다(이론 ~2 % 대신 두껍게 16 %·얇게 11 % 증발, 넓고 울퉁불퉁한 틈).
     칼 옆면 위쪽(kn[2] >= kerf_edge_cells * dx)에 닿은 입자는 옆면 밖으로 밀어낸다(기존 withdraw 분기).
  ② 부스러기(crumb) 삭제 임계값 조정:
     - 칼에서 먼 곳: 1.5 * p_mass → crumb_mass_far(기본 0.75 * p_mass). v2 에서는 칼이 빠진 뒤(move·rest)에도
       절단면 표면 입자가 연쇄로 지워졌다.
     - 칼 근처(|kp[0]| < 3*dx): 완전히 고립된 부유 가루(m_near < crumb_mass_near, 기본 0.40 * p_mass)만 지워
       칼 양옆·앞뒤로 흩날리는 회색 가루를 정리한다(벽면 입자는 유지).
  ③ 균열 띠 폭(crack_cells, 기본 0.75, v2 는 1.0): 얇은 편(두께 ~4칸)의 양면이 모두 인장 0 이 되어
     반죽처럼 뭉개지거나 찢어지는 현상을 완화한다.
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
    TEAR_STRETCH = 1.5
    TELEPORT_M, TELEPORT_RAD = 0.03, 0.35

    def __init__(self, centre=(0.0, 0.20), floor_z=0.0, size=0.18, n_grid=48,
                 tofu=(0.07, 0.05, 0.04), mu_eq=2.0e3, mu_neq=4.0e3, tau=0.3, nu=0.3, crack_stretch=1.15, rho=1060.0,
                 damping=2.0, blade_len=0.17, blade_h=0.04, blade_t=0.0015, dt=4.0e-4, v_max=0.6, crack_damping=40.0,
                 edge_press=0.0, blade_mu=0.0, board_mu=-1.0,
                 tofu_yaw=0.0, film_tau=0.0, film_sigma=-1.0, film_cells=1.0, film_side=0,
                 kerf_edge_cells=0.75, crack_cells=0.75, crumb_mass_far=0.75, crumb_mass_near=0.40):
        init_taichi()
        self.n = n_grid
        self.dx = size / n_grid
        self.inv_dx = 1.0 / self.dx
        self.size = size
        self.dt = dt
        self.floor_z = floor_z
        self.origin = np.array([centre[0] - size / 2, centre[1] - size / 2, floor_z - 3 * self.dx], np.float32)
        self.centre, self.tofu_size = centre, tofu
        self.mu, self.lam = mu_eq, 2 * mu_eq * nu / (1 - 2 * nu)
        self.mu_neq, self.relax = mu_neq, math.exp(-dt / tau)
        self.crack_stretch, self.rho = crack_stretch, rho
        self.blade_mu = float(blade_mu)
        self.board_mu = float(board_mu)
        self.edge_press = float(edge_press)
        self.material = {"mu_eq_kPa": mu_eq / 1e3, "mu_neq_kPa": mu_neq / 1e3, "tau_s": tau, "nu": nu, "rho": rho,
                         "crack_stretch": crack_stretch}
        self.damp = math.exp(-damping * dt)
        self.tofu_yaw = float(tofu_yaw)
        self.film_tau = float(film_tau)
        self.film_sigma = float(film_sigma if film_sigma >= 0 else 1.5 * film_tau)
        self.film_d = float(film_cells) * self.dx
        self.film_side = int(film_side)
        self.film = {"tau_Pa": self.film_tau, "sigma_Pa": self.film_sigma, "cells": float(film_cells), "side": self.film_side}
        self.kerf_edge_h = float(kerf_edge_cells) * self.dx
        self.crack_d = float(crack_cells) * self.dx
        self.crumb_mass_far = float(crumb_mass_far)
        self.crumb_mass_near = float(crumb_mass_near)
        self.v3_mpm = {"kerf_edge_cells": float(kerf_edge_cells), "crack_cells": float(crack_cells),
                       "crumb_mass_far": self.crumb_mass_far, "crumb_mass_near": self.crumb_mass_near}
        self.crack_damp = math.exp(-crack_damping * dt)
        self.v_max = v_max
        self.blade = (blade_len, blade_h, blade_t)

        sp = self.dx / 2
        nx, ny, nz = (max(2, int(round(s / sp))) for s in tofu)
        self.np = nx * ny * nz
        self.p_vol = sp ** 3
        self.p_mass = self.p_vol * rho
        self.x = ti.Vector.field(3, ti.f32, self.np)
        self.v = ti.Vector.field(3, ti.f32, self.np)
        self.C = ti.Matrix.field(3, 3, ti.f32, self.np)
        self.F = ti.Matrix.field(3, 3, ti.f32, self.np)
        self.Fv = ti.Matrix.field(3, 3, ti.f32, self.np)
        self.crack = ti.field(ti.i32, self.np)
        self.alive = ti.field(ti.i32, self.np)
        self.n_kerf = ti.field(ti.i32, ())
        self.n_crumb = ti.field(ti.i32, ())
        self.grid_v = ti.Vector.field(3, ti.f32, (self.n,) * 3)
        self.grid_m = ti.field(ti.f32, (self.n,) * 3)
        self.grid_mc = ti.field(ti.f32, (self.n,) * 3)
        self.grid_a = ti.field(ti.i32, (self.n,) * 3)
        self.bmin = ti.Vector.field(3, ti.i32, ())
        self.bmax = ti.Vector.field(3, ti.i32, ())
        self.box = (np.zeros(3, np.int32), np.full(3, n_grid, np.int32))
        self.bR0 = ti.Matrix.field(3, 3, ti.f32, ())
        self.bp0 = ti.Vector.field(3, ti.f32, ())
        self.bw = ti.Vector.field(3, ti.f32, ())
        self.bv = ti.Vector.field(3, ti.f32, ())
        self.bon = ti.field(ti.i32, ())
        self.wall_on = ti.field(ti.i32, ())
        self.wall_n = ti.Vector.field(3, ti.f32, ())
        self.wall_d = ti.field(ti.f32, ())
        self.freeze = None
        self._spacing = sp
        self._dims = (nx, ny, nz)
        self.knife_pose = None
        self._bw, self._bv = np.zeros(3), np.zeros(3)
        self.reset()

    def place(self, centre):
        self.centre = (float(centre[0]), float(centre[1]))
        self.origin[:2] = np.array(self.centre, np.float32) - self.size / 2
        self.reset()

    def reset(self):
        nx, ny, nz = self._dims
        sp = self._spacing
        g = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).reshape(-1, 3)
        pts = (g + 0.5) * sp - np.array([nx * sp / 2, ny * sp / 2, 0.0])
        if self.tofu_yaw:
            c_, s_ = math.cos(math.radians(self.tofu_yaw)), math.sin(math.radians(self.tofu_yaw))
            pts = pts @ np.array([[c_, s_, 0.0], [-s_, c_, 0.0], [0.0, 0.0, 1.0]])
        pts += np.array([self.centre[0], self.centre[1], self.floor_z])
        pts += (np.random.default_rng(0).random(pts.shape) - 0.5) * sp * 0.3
        self.x.from_numpy((pts - self.origin).astype(np.float32))
        self._reset_state()
        self.bon[None] = 0
        self.knife_pose = None
        self.wall_on[None] = 0
        self.freeze = None

    def freeze_beyond(self, u_left):
        c_, s_ = math.cos(math.radians(self.tofu_yaw)), math.sin(math.radians(self.tofu_yaw))
        u_ax = np.array([c_, s_])
        xs = self.x.to_numpy() + self.origin
        u = (xs[:, :2] - np.array(self.centre)) @ u_ax + self.tofu_size[0] / 2
        al = self.alive.to_numpy()
        m = (u > u_left) & (al == 1)
        al[m] = 2
        self.alive.from_numpy(al.astype(np.int32))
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
        self.n_kerf[None] = 0
        self.n_crumb[None] = 0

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
        L, H, T = ti.static(self.blade)
        return self.bon[None] == 1 and k[1] >= 0.0 and k[1] <= L and k[2] < 0.0 and k[2] > -self.dx \
            and ti.abs(k[0]) < 0.75 * self.dx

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
        if hi[0] < 0:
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
        nrm = ti.Vector([R[0, 0], R[1, 0], R[2, 0]])
        for gi, gj, gk in ti.ndrange((lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2])):
            I = ti.Vector([gi, gj, gk])
            self.grid_v[I] = ti.Vector.zero(ti.f32, 3)
            self.grid_m[I] = 0.0
            self.grid_mc[I] = 0.0
            self.grid_a[I] = self._swept(Rt @ (ti.cast(I, ti.f32) * dx - bp))
        # P2G
        for p in range(self.np):
            if self.alive[p] != 1:
                continue
            xp = self.x[p]
            kp = Rt @ (xp - bp)
            a_p = self._swept(kp)
            if a_p != 0 and ti.abs(kp[0]) < ti.static(self.crack_d):
                self.crack[p] = 1
            base = ti.cast(xp * inv_dx - 0.5, ti.i32)
            fx = xp * inv_dx - ti.cast(base, ti.f32)
            w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
            dF = ti.Matrix.identity(ti.f32, 3) + dt * self.C[p]
            F = dF @ self.F[p]
            U, sig, V = ti.svd(F)
            e = ti.Vector([ti.log(ti.max(sig[0, 0], 1e-4)), ti.log(ti.max(sig[1, 1], 1e-4)), ti.log(ti.max(sig[2, 2], 1e-4))])
            smax = ti.max(sig[0, 0], sig[1, 1], sig[2, 2])
            L_, H_, T_ = ti.static(self.blade)
            front = self.bon[None] == 1 and ti.abs(kp[0]) < ti.static(self.crack_d) and kp[1] >= 0.0 and kp[1] <= L_ and kp[2] > -2.0 * dx and kp[2] < dx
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
            Uv, sv, Vv = ti.svd(dF @ self.Fv[p])
            ev = ti.Vector([ti.log(ti.max(sv[0, 0], 1e-4)), ti.log(ti.max(sv[1, 1], 1e-4)), ti.log(ti.max(sv[2, 2], 1e-4))])
            ev = (ev - ev.sum() / 3.0) * relax
            if self.crack[p] == 1:
                for d in ti.static(range(3)):
                    ev[d] = ti.min(ev[d], 0.0)
            self.Fv[p] = Uv @ ti.Matrix([[ti.exp(ev[0]), 0.0, 0.0], [0.0, ti.exp(ev[1]), 0.0], [0.0, 0.0, ti.exp(ev[2])]]) @ Vv.transpose()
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
                if not (a_p != 0 and a_i != 0 and a_i != a_p):
                    dpos = (ti.cast(o, ti.f32) - fx) * dx
                    wt = w[o[0]][0] * w[o[1]][1] * w[o[2]][2]
                    self.grid_v[node] += wt * (p_mass * self.v[p] + affine @ dpos)
                    self.grid_m[node] += wt * p_mass
                    if self.crack[p] == 0:
                        self.grid_mc[node] += wt * p_mass
        # grid
        for gi, gj, gk in ti.ndrange((lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2])):
            I = ti.Vector([gi, gj, gk])
            if self.grid_m[I] > 0:
                vg = self.grid_v[I] / self.grid_m[I] * damp
                vg[2] -= dt * 9.8
                if I[2] < 3 and vg[2] < 0:
                    if ti.static(self.board_mu < 0):
                        vg = ti.Vector.zero(ti.f32, 3)
                    else:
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
                if ti.static(self.edge_press > 0) and self._under_edge(k):
                    zk = ti.Vector([R[0, 2], R[1, 2], R[2, 2]])
                    vb = self.bv[None] + self.bw[None].cross(xi - bp)
                    rel = vg - vb
                    up = rel.dot(zk)
                    if up > 0:
                        vg -= ti.static(self.edge_press) * (self.grid_mc[I] / self.grid_m[I]) * up * zk
                if self._in_steel(k, 0.5 * dx):
                    s = 1.0 if k[0] >= 0 else -1.0
                    vb = self.bv[None] + self.bw[None].cross(xi - bp)
                    rel = vg - vb
                    vn = rel.dot(nrm * s)
                    if vn < 0:
                        rt = rel - vn * nrm * s
                        if ti.static(self.blade_mu > 0):
                            ts = rt.norm()
                            if ts <= -vn * ti.static(self.blade_mu):
                                rt = ti.Vector.zero(ti.f32, 3)
                            else:
                                rt -= (-vn * ti.static(self.blade_mu)) * rt / ts
                        vg = vb + rt
                if ti.static(self.film_tau > 0):
                    L_f, H_f, T_f = ti.static(self.blade)
                    side_ok = 1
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
                        # [v3] 칼이 내려가며 두부를 썰거나 붙은 편이 아래 두부에 닿아 위로 밀릴 때(rtf·zk > 0)는
                        # 전단 끌림을 줄여(0.2×) 얕은 칼질 찢김·둘째 편 짓눌림을 막고, 들 때(중력으로 처질 때)는 온전한 접착을 유지한다.
                        zkf = ti.Vector([R[0, 2], R[1, 2], R[2, 2]])
                        shear_scale = 0.2 if rtf.dot(zkf) > 0.0 else 1.0
                        capf = ti.static(self.film_tau) * shear_scale * dvf
                        if tsf <= capf:
                            rtf = ti.Vector.zero(ti.f32, 3)
                        else:
                            rtf -= capf * rtf / tsf
                        vg = vbf + rtf + vnf * nsf
                if self.wall_on[None] == 1 and xi.dot(self.wall_n[None]) > self.wall_d[None]:
                    vg = ti.Vector.zero(ti.f32, 3)
                self.grid_v[I] = vg
        # G2P
        for p in range(self.np):
            if self.alive[p] != 1:
                continue
            xp = self.x[p]
            kp = Rt @ (xp - bp)
            a_p = self._swept(kp)
            base = ti.cast(xp * inv_dx - 0.5, ti.i32)
            fx = xp * inv_dx - ti.cast(base, ti.f32)
            w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
            vb = self.bv[None] + self.bw[None].cross(xp - bp)
            s = 1.0 if kp[0] >= 0 else -1.0
            rel = self.v[p] - vb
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
                zk = ti.Vector([R[0, 2], R[1, 2], R[2, 2]])
                # [v3] 칼날 끝 부근(kn[2] < kerf_edge_h)으로 칼날이 하강 진입할 때만 kerf 삭제;
                # 칼 옆면 위쪽(kn[2] >= kerf_edge_h)은 벽면 입자가 지워지지 않게 옆면 밖으로만 민다.
                if kn[2] < ti.static(self.kerf_edge_h) and (vb - new_v).dot(zk) < -1e-4:
                    self.alive[p] = 0
                    self.n_kerf[None] += 1
                else:
                    kn[0] = s * (0.5 * ti.static(self.blade[2]) + 1e-4)
                    xn = R @ kn + bp
                    vn2 = (new_v - vb).dot(nrm * s)
                    if vn2 < 0:
                        self.v[p] = new_v - vn2 * nrm * s
            # [v3] 부스러기 삭제: 칼에서 먼 곳은 절단면 연쇄 침식을 막도록 임계값 완화(0.75*p_mass),
            # 칼 근처도 완전히 고립된 부유 가루(0.40*p_mass)만 정리.
            if self.alive[p] == 1:
                near_blade = self.bon[None] == 1 and ti.abs(kp[0]) < 3.0 * dx
                if (near_blade and m_near < ti.static(self.crumb_mass_near) * p_mass) or \
                        ((not near_blade) and m_near < ti.static(self.crumb_mass_far) * p_mass):
                    self.alive[p] = 0
                    self.n_crumb[None] += 1
            x_lo, x_hi = 2.0 * dx, (n - 2) * dx
            for d in ti.static(range(3)):
                xn[d] = ti.min(ti.max(xn[d], x_lo), x_hi)
            self.x[p] = xn

    def set_knife(self, R, p, frame_dt):
        R = np.asarray(R, np.float64)
        p = np.asarray(p, np.float64) - self.origin
        R0, p0 = self.knife_pose if self.knife_pose is not None else (R, p)
        if np.linalg.norm(p - p0) > self.TELEPORT_M or np.arccos(np.clip((np.trace(R @ R0.T) - 1) / 2, -1, 1)) > self.TELEPORT_RAD:
            R0, p0 = R, p
        dR = R @ R0.T
        ang = math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2)))
        if ang < 1e-7:
            wv = np.zeros(3)
        else:
            ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * math.sin(ang))
            wv = ax * ang
        self.bR0[None] = R0.astype(np.float32).tolist()
        self.bp0[None] = p0.astype(np.float32).tolist()
        self._bw, self._bv = wv / frame_dt, (p - p0) / frame_dt
        self.bon[None] = 1
        self.knife_pose = (R, p)

    def knife_off(self):
        self.bon[None] = 0
        self.knife_pose = None

    def step_frame(self, frame_dt, max_substeps=None):
        n = max(1, int(round(frame_dt / self.dt)))
        if max_substeps:
            n = min(n, max_substeps)
        self._update_box()
        lo, hi = self.box
        if self.knife_pose is not None:
            sc = frame_dt / (n * self.dt)
            self.bw[None] = (self._bw * sc).astype(np.float32).tolist()
            self.bv[None] = (self._bv * sc).astype(np.float32).tolist()
            self._bw, self._bv = np.zeros(3), np.zeros(3)
        for i in range(n):
            self.substep((i + 1) * self.dt, lo.tolist(), hi.tolist())
        return n

    def particles(self):
        al = self.alive.to_numpy().astype(bool)
        return (self.x.to_numpy()[al] + self.origin).astype(np.float32), self.crack.to_numpy()[al].astype(np.uint8)
